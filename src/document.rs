use crate::{Error, Result};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, io::BufRead};

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    Native,
    Beir,
}

#[derive(Debug, PartialEq, serde::Serialize)]
pub struct Document {
    pub id: String,
    pub title: String,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Map<String, Value>>,
}

fn parse(line: &str, format: Format) -> std::result::Result<Document, String> {
    let mut fields: Map<String, Value> = serde_json::from_str(line).map_err(|e| e.to_string())?;
    let (id, content) = match format {
        Format::Native => ("id", "content"),
        Format::Beir => ("_id", "text"),
    };
    let mut required = |key: &str| match fields.remove(key) {
        Some(Value::String(s)) if key == "title" || !s.trim().is_empty() => Ok(s),
        Some(Value::String(_)) => Err(format!("blank {key}")),
        _ => Err(format!("expected required string field {key}")),
    };
    Ok(Document {
        id: required(id)?,
        title: required("title")?,
        content: required(content)?,
        url: match fields.remove("url") {
            Some(Value::String(s)) => Some(s),
            None => None,
            _ => return Err("expected string field url".into()),
        },
        metadata: match fields.remove("metadata") {
            Some(Value::Object(m)) => Some(m),
            None => None,
            _ => return Err("expected object field metadata".into()),
        },
    })
}

/// Only successful validation through EOF produces this value.
#[derive(Debug)]
pub struct ValidatedCorpus {
    documents: Vec<Document>,
    pub(crate) digest: [u8; 32],
    pub(crate) format: Format,
}

impl ValidatedCorpus {
    pub fn documents(&self) -> &[Document] {
        &self.documents
    }

    pub fn source_sha256(&self) -> &[u8; 32] {
        &self.digest
    }
}

/// Validate the whole input in source order. The digest includes original
/// line endings, and duplicate diagnostics use one-based line numbers.
pub fn read_corpus(mut reader: impl BufRead, format: Format) -> Result<ValidatedCorpus> {
    let mut documents = Vec::new();
    let mut first_seen = HashMap::new();
    let mut hash = Sha256::new();
    let mut buf = String::new();
    loop {
        let line = documents.len() + 1;
        buf.clear();
        if reader
            .read_line(&mut buf)
            .map_err(|source| Error::Read { line, source })?
            == 0
        {
            break;
        }
        hash.update(buf.as_bytes());
        let doc = parse(&buf, format).map_err(|reason| Error::Record { line, reason })?;
        if let Some(first) = first_seen.insert(doc.id.clone(), line) {
            return Err(Error::Record {
                line,
                reason: format!("duplicate ID {:?}, first seen on line {first}", doc.id),
            });
        }
        documents.push(doc);
    }
    if documents.is_empty() {
        return Err(Error::EmptyCorpus);
    }
    Ok(ValidatedCorpus {
        documents,
        format,
        digest: hash.finalize().into(),
    })
}
