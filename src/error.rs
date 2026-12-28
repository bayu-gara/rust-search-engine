use std::path::PathBuf;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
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
