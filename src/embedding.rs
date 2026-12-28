use crate::{DIM, Document, Error, Result, UnitVector};
use ort::{
    session::Session,
    value::{Tensor, TensorElementType},
};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::File,
    io,
    path::Path,
    time::{Duration, Instant},
};
use tokenizers::{EncodeOptions, PaddingParams, Tokenizer, TruncationParams};

const LIMIT: usize = 512;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const RUNTIME: &str = "onnxruntime-osx-arm64-1.24.4/lib/libonnxruntime.dylib";
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const RUNTIME: &str = "onnxruntime-linux-aarch64-1.24.4/lib/libonnxruntime.so.1.24.4";
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const RUNTIME: &str = "onnxruntime-linux-x64-1.24.4/lib/libonnxruntime.so.1.24.4";
#[cfg(not(any(
    all(target_os = "macos", target_arch = "aarch64"),
    all(
        target_os = "linux",
        any(target_arch = "aarch64", target_arch = "x86_64")
    )
)))]
compile_error!("Supported ONNX targets are macOS ARM64 and Linux ARM64/AMD64");
pub(crate) const CONTRACT: &str =
    "BAAI/bge-small-en-v1.5@5c38ec7c405ec4b44b94cc5a9bb96e735b38267a:cls-l2-v1";
const PREFIX: &str = "Represent this sentence for searching relevant passages: ";

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Bundle {
    root: std::path::PathBuf,
    encoding: serde_json::Value,
}

pub(crate) fn encoding() -> Result<serde_json::Value> {
    let bundle: Bundle =
        serde_json::from_str(include_str!("../stage1/bundle.json")).map_err(failure)?;
    Ok(bundle.encoding)
}

pub struct Embedding {
    pub vector: UnitVector,
    pub truncated: bool,
}

pub trait Encoder {
    /// Identifies compatible query and document encodings.
    fn contract(&self) -> &'static str;
    /// Return exactly one validated embedding per input, in the same order.
    fn encode_documents(&mut self, docs: &[Document]) -> Result<Vec<Embedding>>;
    fn encode_query(&mut self, query: &str) -> Result<Embedding>;
}

pub enum Input<'a> {
    Query(&'a str),
    Document { title: &'a str, content: &'a str },
}

impl Input<'_> {
    fn text(&self) -> String {
        match self {
            Input::Query(q) => {
                format!("{PREFIX}{q}")
            }
            Input::Document { title: "", content } => content.to_string(),
            Input::Document { title, content } => format!("{title}\n{content}"),
        }
    }
}

fn failure(e: impl std::fmt::Display) -> Error {
    Error::Encoder(e.to_string())
}

fn verify(path: &Path, expected: &str) -> Result<()> {
    let io_error = |e: io::Error| Error::Asset {
        path: path.to_owned(),
        reason: e.to_string(),
    };
    let mut file = File::open(path).map_err(io_error)?;
    let mut hash = Sha256::new();
    io::copy(&mut file, &mut hash).map_err(io_error)?;
    if format!("{:x}", hash.finalize()) != expected {
        return Err(Error::Asset {
            path: path.to_owned(),
            reason: "checksum mismatch".into(),
        });
    }
    Ok(())
}

pub struct Tokens {
    pub ids: Vec<u32>,
    pub mask: Vec<u8>,
    pub truncated: bool,
}

pub struct OnnxEncoder {
    tokenizer: Tokenizer,
    session: Session,
    documents_encoded: usize,
    pub(crate) last_tokenization: Duration,
    pub(crate) last_inference: Duration,
}

impl OnnxEncoder {
    /// Only the asset directory is relocatable. Version 1 supports the verified BGE contract.
    pub fn from_bundle(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|e| Error::Asset {
            path: path.into(),
            reason: e.to_string(),
        })?;
        let bundle: Bundle = serde_json::from_reader(file).map_err(failure)?;
        if bundle.encoding != encoding()? {
            return Err(failure(
                "incompatible bundle encoding. Use the pinned BGE configuration",
            ));
        }
        Self::open(&path.parent().unwrap_or(Path::new(".")).join(bundle.root))
    }

    /// Load only the hash-pinned files in the explicitly prepared directory.
    pub fn open(root: &Path) -> Result<Self> {
        let assets: BTreeMap<String, String> =
            serde_json::from_str(include_str!("../stage1/assets.json")).map_err(failure)?;
        for file in [RUNTIME, "model.onnx", "tokenizer.json"] {
            verify(
                &root.join(file),
                assets
                    .get(file)
                    .ok_or_else(|| failure(format!("no hash for {file}")))?,
            )?;
        }
        let tokenizer = tokenizers::from_file(root.join("tokenizer.json")).map_err(failure)?;
        let env = ort::init_from(root.join(RUNTIME))
            .map_err(failure)?
            .with_telemetry(false)
            .build()
            .map_err(failure)?;
        let session = Session::builder(&env)
            .map_err(failure)?
            .with_intra_threads(1)
            .map_err(failure)?
            .with_parallel_execution(false)
            .map_err(failure)?
            .commit_from_file(root.join("model.onnx"))
            .map_err(failure)?;
        let inputs = session.inputs();
        for name in ["input_ids", "attention_mask", "token_type_ids"] {
            if inputs.len() != 3
                || !inputs.iter().any(|p| {
                    p.name() == name
                        && p.dtype().tensor_type() == Some(TensorElementType::Int64)
                        && p.dtype().tensor_shape().is_some_and(|s| s[..] == [-1, -1])
                })
            {
                return Err(failure(format!(
                    "expected dynamic Int64 input {name} [batch, sequence]"
                )));
            }
        }
        if !session.outputs().iter().any(|p| {
            p.name() == "last_hidden_state"
                && p.dtype().tensor_type() == Some(TensorElementType::Float32)
                && p.dtype()
                    .tensor_shape()
                    .is_some_and(|s| s[..] == [-1, -1, DIM as i64])
        }) {
            return Err(failure(
                "expected dynamic Float32 last_hidden_state [batch, sequence, 384]",
            ));
        }
        Ok(Self {
            tokenizer,
            session,
            documents_encoded: 0,
            last_tokenization: Duration::ZERO,
            last_inference: Duration::ZERO,
        })
    }

    pub fn documents_encoded(&self) -> usize {
        self.documents_encoded
    }

    pub fn tokenize(&self, inputs: &[Input<'_>]) -> Result<Vec<Tokens>> {
        if inputs.is_empty() {
            return Err(failure("empty input batch"));
        }
        let texts: Vec<_> = inputs.iter().map(Input::text).collect();
        let options = EncodeOptions::default()
            .with_truncation(TruncationParams::new(LIMIT))
            .with_padding(PaddingParams::batch_longest());
        let rows = self
            .tokenizer
            .encode(texts, &options)
            .wait()
            .map_err(failure)?;
        if rows.len() != inputs.len() {
            return Err(failure("unexpected tokenizer batch size"));
        }
        rows.iter()
            .zip(inputs)
            .map(|(row, input)| {
                if row.is_empty() || row.len() > LIMIT {
                    return Err(failure("invalid sequence length"));
                }
                // Unpadded sequences omit their mask, but the graph requires one.
                let mask = row
                    .attention_mask()
                    .unwrap_or(&[1; LIMIT][..row.len()])
                    .to_vec();
                // A sequence exactly at the limit may have lost no tokens.
                let truncated = if mask.iter().filter(|&&m| m == 1).count() == LIMIT {
                    let full = EncodeOptions::default()
                        .without_padding()
                        .without_truncation();
                    let raw = self
                        .tokenizer
                        .encode(input.text(), &full)
                        .wait()
                        .map_err(failure)?;
                    raw.first()
                        .ok_or_else(|| failure("missing original sequence"))?
                        .len()
                        > LIMIT
                } else {
                    false
                };
                Ok(Tokens {
                    ids: row.ids().to_vec(),
                    mask,
                    truncated,
                })
            })
            .collect()
    }

    pub fn encode_batch(&mut self, inputs: &[Input<'_>]) -> Result<Vec<Embedding>> {
        let start = Instant::now();
        let tokens = self.tokenize(inputs)?;
        self.last_tokenization = start.elapsed();
        let width = tokens[0].ids.len();
        let batch = tokens.len();
        let shape = [batch, width];
        let mut ids = Vec::new();
        let mut masks = Vec::new();
        for row in &tokens {
            if row.ids.len() != width || row.mask.len() != width {
                return Err(failure("inconsistent padded lengths"));
            }
            ids.extend(row.ids.iter().copied().map(i64::from));
            masks.extend(row.mask.iter().copied().map(i64::from));
        }
        let types = vec![0i64; ids.len()];
        let inputs = ort::inputs![
            "input_ids" => Tensor::from_array((shape, ids)).map_err(failure)?,
            "attention_mask" => Tensor::from_array((shape, masks)).map_err(failure)?,
            "token_type_ids" => Tensor::from_array((shape, types)).map_err(failure)?,
        ];
        let start = Instant::now();
        let outputs = self.session.run(inputs).map_err(failure)?;
        self.last_inference = start.elapsed();
        let hidden = outputs
            .get("last_hidden_state")
            .ok_or_else(|| failure("missing last_hidden_state"))?;
        let (dims, values) = hidden.try_extract_tensor::<f32>().map_err(failure)?;
        if dims[..] != [batch as i64, width as i64, DIM as i64] {
            return Err(failure(format!(
                "expected [{batch}, {width}, {DIM}], got {dims:?}"
            )));
        }
        // The hidden-state slice borrows the session result. Only CLS vectors escape.
        values
            .chunks_exact(width * DIM)
            .zip(tokens)
            .map(|(seq, row)| {
                Ok(Embedding {
                    vector: UnitVector::normalize(&seq[..DIM])?,
                    truncated: row.truncated,
                })
            })
            .collect()
    }
}

impl Encoder for OnnxEncoder {
    fn contract(&self) -> &'static str {
        CONTRACT
    }

    fn encode_documents(&mut self, docs: &[Document]) -> Result<Vec<Embedding>> {
        let inputs: Vec<_> = docs
            .iter()
            .map(|doc| Input::Document {
                title: &doc.title,
                content: &doc.content,
            })
            .collect();
        let embeddings = self.encode_batch(&inputs)?;
        self.documents_encoded += embeddings.len();
        Ok(embeddings)
    }

    fn encode_query(&mut self, query: &str) -> Result<Embedding> {
        self.encode_batch(&[Input::Query(query)])?
            .pop()
            .ok_or_else(|| failure("missing query vector"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn persisted_contract_matches_local_encoder() {
        let config = encoding().unwrap();
        let assets: serde_json::Value =
            serde_json::from_str(include_str!("../stage1/assets.json")).unwrap();
        assert_eq!(config["model_sha256"], assets["model.onnx"]);
        assert_eq!(config["tokenizer_sha256"], assets["tokenizer.json"]);
        assert_eq!(config["max_tokens"], LIMIT);
        assert_eq!(config["dimensions"], DIM);
        assert_eq!(config["query_prefix"], PREFIX);
        assert_eq!(
            CONTRACT,
            format!(
                "{}@{}:cls-l2-v1",
                config["model"].as_str().unwrap(),
                config["revision"].as_str().unwrap()
            )
        );
    }

    #[test]
    fn fail_closed_on_asset_errors() {
        assert!(
            verify(Path::new("Cargo.toml"), "wrong")
                .unwrap_err()
                .to_string()
                .contains("checksum mismatch")
        );
        assert!(OnnxEncoder::open(Path::new(".stage1/nonexistent")).is_err());
    }
}
