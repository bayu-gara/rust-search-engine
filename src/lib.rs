//! Offline semantic retrieval with versioned local snapshots.
mod document;
pub mod embedding;
mod error;
pub mod evaluation;
pub mod snapshot;
mod vector;

pub use document::{Document, Format, ValidatedCorpus, read_corpus};
pub use embedding::{Embedding, Encoder, OnnxEncoder};
pub use error::{Error, Result};
use std::{
    io::BufRead,
    time::{Duration, Instant},
};
use vector::VectorStore;
pub use vector::{DIM, Hit, Scorer, UnitVector};

const BATCH_SIZE: usize = 8;

/// Rows and documents share source order and are immutable after construction.
#[derive(Debug)]
pub struct Index {
    corpus: ValidatedCorpus,
    vectors: VectorStore,
    scorer: Scorer,
    contract: &'static str,
    pub stats: BuildStats,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BuildStats {
    pub truncated_ids: Vec<String>,
    pub embedding_time: Duration,
}

pub struct SearchResults<'a> {
    pub hits: Vec<Hit<'a>>,
    pub query_truncated: bool,
}

impl SearchResults<'_> {
    /// Shared by CLI search and the warm text benchmark.
    pub fn report(&self, documents_encoded: usize, elapsed: Duration) -> serde_json::Value {
        serde_json::json!({
            "results": self.hits,
            "query_truncated": self.query_truncated,
            "document_embeddings_generated": documents_encoded,
            "elapsed_ms": elapsed.as_secs_f64() * 1000.0
        })
    }
}

/// Validate through EOF before calling the encoder. Any failure drops the
/// partially built buffers and returns an error to the caller.
pub fn build(reader: impl BufRead, format: Format, encoder: &mut impl Encoder) -> Result<Index> {
    let corpus = read_corpus(reader, format)?;
    Index::from_corpus(corpus, encoder)
}

impl Index {
    pub fn from_corpus(corpus: ValidatedCorpus, encoder: &mut impl Encoder) -> Result<Self> {
        let docs = corpus.documents();
        let mut vectors = VectorStore::with_rows(docs.len())?;
        let mut truncated_ids = Vec::new();
        let start = Instant::now();
        eprintln!("validated {} documents", docs.len());
        for (i, chunk) in docs.chunks(BATCH_SIZE).enumerate() {
            let completed = i * BATCH_SIZE;
            let batch_error = |source| Error::Batch {
                id: chunk[0].id.clone(),
                completed,
                source: Box::new(source),
            };
            let embeddings = encoder.encode_documents(chunk).map_err(batch_error)?;
            if embeddings.len() != chunk.len() {
                return Err(batch_error(Error::Encoder(format!(
                    "expected {} rows, got {}",
                    chunk.len(),
                    embeddings.len()
                ))));
            }
            for (doc, embedding) in chunk.iter().zip(embeddings) {
                if embedding.truncated {
                    truncated_ids.push(doc.id.clone());
                }
                vectors.push(&embedding.vector);
            }
            if (i + 1) % 50 == 0 {
                eprintln!("embedded {}/{}", completed + chunk.len(), docs.len());
            }
        }
        let embedding_time = start.elapsed();
        eprintln!(
            "embedded {} documents in {embedding_time:?} ({:.1} docs/s), {} truncated",
            docs.len(),
            docs.len() as f64 / embedding_time.as_secs_f64(),
            truncated_ids.len()
        );
        Ok(Self {
            corpus,
            vectors,
            scorer: Scorer::default(),
            contract: encoder.contract(),
            stats: BuildStats {
                truncated_ids,
                embedding_time,
            },
        })
    }

    pub fn documents(&self) -> &[Document] {
        self.corpus.documents()
    }

    /// Borrow the stored embedding for the document at this input position.
    pub fn vector(&self, row: usize) -> Option<&[f32]> {
        self.vectors.row(row)
    }

    pub fn source_sha256(&self) -> &[u8; 32] {
        self.corpus.source_sha256()
    }

    /// Select the runtime scorer without modifying the snapshot or copying rows.
    pub fn with_scorer(mut self, scorer: Scorer) -> Self {
        self.scorer = scorer;
        self
    }

    /// Full-sort exact search over every row. K must be in 1..=100.
    pub fn exact_top_k(&self, query: &UnitVector, k: usize) -> Result<Vec<Hit<'_>>> {
        self.vectors
            .rank(self.documents(), query, k, self.scorer, || {})
    }

    /// Only the returned documents borrow from the index. The mutable encoder
    /// can immediately be reused for a second query.
    pub fn search(
        &self,
        encoder: &mut impl Encoder,
        query: &str,
        k: usize,
    ) -> Result<SearchResults<'_>> {
        vector::validate_k(k)?;
        if query.trim().is_empty() || query.len() > 4096 {
            return Err(Error::Query(
                "expected nonblank text of at most 4096 UTF-8 bytes",
            ));
        }
        if encoder.contract() != self.contract {
            return Err(Error::Encoder(
                "query and document encoding contracts differ".into(),
            ));
        }
        let embedding = encoder.encode_query(query)?;
        Ok(SearchResults {
            hits: self.exact_top_k(&embedding.vector, k)?,
            query_truncated: embedding.truncated,
        })
    }
}
