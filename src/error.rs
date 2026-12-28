use std::path::PathBuf;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("evaluation: {0}")]
    Evaluation(String),
    #[error("snapshot I/O: {0}")]
    SnapshotIo(#[from] std::io::Error),
    #[error("invalid snapshot: {0}. Rebuild the index")]
    Snapshot(String),
    #[error("snapshot JSON: {0}")]
    SnapshotJson(#[from] serde_json::Error),
    #[error(
        "published, durability uncertain: directory sync failed ({0}). Revalidate the snapshot"
    )]
    Durability(#[source] std::io::Error),
    #[error("line {line}: {reason}")]
    Record { line: usize, reason: String },
    #[error("reading line {line}: {source}")]
    Read { line: usize, source: std::io::Error },
    #[error("empty corpus")]
    EmptyCorpus,
    #[error("invalid query: {0}")]
    Query(&'static str),
    #[error("top_k must be 1..=100, got {0}")]
    InvalidK(usize),
    #[error("invalid vector: {0}")]
    Vector(&'static str),
    #[error("asset {path}: {reason}")]
    Asset { path: PathBuf, reason: String },
    #[error("encoder: {0}")]
    Encoder(String),
    #[error("embedding batch starting at document {id:?} after {completed} rows: {source}")]
    Batch {
        id: String,
        completed: usize,
        source: Box<Error>,
    },
}
