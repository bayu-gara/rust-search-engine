//! Version 1. The only commit point is atomic replacement of the destination.
use crate::{
    BuildStats, DIM, Error, Format, Index, Result, UnitVector, VectorStore, embedding, read_corpus,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, BufReader, Read, Seek, SeekFrom, Write},
    path::Path,
};
use tempfile::NamedTempFile;

const MAGIC: &[u8; 8] = b"RSEINDEX";
const VERSION: u32 = 1;
const HEADER: u64 = 8 + 4 + 3 * 8;
const DIGEST: u64 = 32;
const ROW_BYTES: usize = DIM * 4;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    version: u32,
    source_schema: Format,
    // The exact corpus digest serves as its content-addressed dataset version.
    source_sha256: [u8; 32],
    count: usize,
    dimension: usize,
    scalar: String,
    row_order: String,
    similarity: String,
    encoding: serde_json::Value,
    runtime: String,
    truncation_count: usize,
    stats: BuildStats,
}

fn invalid(reason: &str) -> Error {
    Error::Snapshot(reason.into())
}

fn write_snapshot(mut writer: impl Write, index: &Index) -> Result<()> {
    if index.contract != embedding::CONTRACT {
        return Err(invalid("v1 only supports the verified BGE encoder"));
    }
    let manifest = serde_json::to_vec(&Manifest {
        version: VERSION,
        source_schema: index.corpus.format,
        source_sha256: *index.source_sha256(),
        count: index.documents().len(),
        dimension: DIM,
        scalar: "f32-le".into(),
        row_order: "source".into(),
        similarity: "cosine".into(),
        encoding: embedding::encoding()?,
        runtime: "ONNX Runtime CPU 1.24.4 / ort 2.0.0-rc.15".into(),
        truncation_count: index.stats.truncated_ids.len(),
        stats: index.stats.clone(),
    })?;
    let mut documents = Vec::new();
    for doc in index.documents() {
        serde_json::to_writer(&mut documents, doc)?;
        documents.push(b'\n');
    }
    let vector_len = index
        .documents()
        .len()
        .checked_mul(ROW_BYTES)
        .ok_or_else(|| invalid("vector length overflow"))?;
    let mut digest = Sha256::new();
    let mut emit = |bytes: &[u8]| -> io::Result<()> {
        writer.write_all(bytes)?;
        digest.update(bytes);
        Ok(())
    };
    emit(MAGIC)?;
    emit(&VERSION.to_le_bytes())?;
    for length in [manifest.len(), documents.len(), vector_len] {
        emit(&(length as u64).to_le_bytes())?;
    }
    emit(&manifest)?;
    emit(&documents)?;
    let mut bytes = [0; ROW_BYTES];
    for i in 0..index.documents().len() {
        let row = index.vector(i).ok_or_else(|| invalid("missing vector"))?;
        for (dst, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(row) {
            *dst = value.to_le_bytes();
        }
        emit(&bytes)?;
    }
    writer.write_all(&digest.finalize())?;
    writer.flush()?;
    Ok(())
}

fn read_bytes<const N: usize>(reader: &mut impl Read) -> Result<[u8; N]> {
    let mut bytes = [0; N];
    reader.read_exact(&mut bytes)?;
    Ok(bytes)
}

/// Verify the complete file before interpreting its JSON or allocating vector storage.
/// Keep one handle so an atomic replacement cannot mix generations during loading.
fn decode(file: File) -> Result<Index> {
    let size = file.metadata()?.len();
    if size < HEADER + DIGEST {
        return Err(invalid("incomplete header or digest"));
    }
    let mut reader = BufReader::new(file);
    if &read_bytes::<8>(&mut reader)? != MAGIC {
        return Err(invalid("wrong magic"));
    }
    let version = u32::from_le_bytes(read_bytes(&mut reader)?);
    if version != VERSION {
        return Err(invalid("unsupported format version"));
    }
    let mut lengths = [0; 3];
    let mut expected = HEADER + DIGEST;
    for len in &mut lengths {
        *len = u64::from_le_bytes(read_bytes(&mut reader)?);
        expected = expected
            .checked_add(*len)
            .ok_or_else(|| invalid("section length overflow"))?;
    }
    if expected != size {
        return Err(invalid("incomplete file or trailing bytes"));
    }
    let [manifest_len, docs_len, vector_len] = lengths;
    reader.rewind()?;
    let mut hash = Sha256::new();
    io::copy(&mut reader.by_ref().take(size - DIGEST), &mut hash)?;
    if read_bytes::<32>(&mut reader)? != <[u8; 32]>::from(hash.finalize()) {
        return Err(invalid("SHA-256 mismatch"));
    }

    reader.seek(SeekFrom::Start(HEADER))?;
    let m: Manifest = serde_json::from_reader(reader.by_ref().take(manifest_len))?;
    if m.version != version
        || m.scalar != "f32-le"
        || m.row_order != "source"
        || m.similarity != "cosine"
        || m.dimension != DIM
        || m.encoding != embedding::encoding()?
    {
        return Err(invalid("incompatible encoding or vector layout"));
    }
    if m.count == 0
        || m.count
            .checked_mul(ROW_BYTES)
            .and_then(|n| u64::try_from(n).ok())
            != Some(vector_len)
    {
        return Err(invalid("invalid document count or vector length"));
    }
    let mut corpus = read_corpus(reader.by_ref().take(docs_len), Format::Native)
        .map_err(|e| Error::Snapshot(format!("document section: {e}")))?;
    if corpus.documents().len() != m.count {
        return Err(invalid("document count mismatch"));
    }
    let mut truncated = m.stats.truncated_ids.iter().peekable();
    for doc in corpus.documents() {
        truncated.next_if_eq(&&doc.id);
    }
    if truncated.next().is_some() || m.truncation_count != m.stats.truncated_ids.len() {
        return Err(invalid("inconsistent truncated document IDs"));
    }
    corpus.digest = m.source_sha256;
    corpus.format = m.source_schema;
    let mut vectors = VectorStore::with_rows(m.count)?;
    for row in 0..m.count {
        let bytes = read_bytes::<ROW_BYTES>(&mut reader)?;
        let values: [f32; DIM] =
            std::array::from_fn(|i| f32::from_le_bytes(bytes.as_chunks::<4>().0[i]));
        let vector =
            UnitVector::new(&values).map_err(|e| Error::Snapshot(format!("row {row}: {e}")))?;
        vectors.push(&vector);
    }
    Ok(Index {
        corpus,
        vectors,
        scorer: crate::Scorer::default(),
        contract: embedding::CONTRACT,
        stats: m.stats,
    })
}

/// Validate and own all rows of a v1 snapshot without opening any model files.
pub fn load(path: &Path) -> Result<Index> {
    decode(File::open(path)?)
}

fn stage(
    path: &Path,
    index: &Index,
    write: impl FnOnce(&mut File, &Index) -> Result<()>,
) -> Result<NamedTempFile> {
    let mut temporary = NamedTempFile::new_in(path)?;
    write(temporary.as_file_mut(), index)?;
    temporary.as_file().sync_all()?;
    let check = decode(temporary.reopen()?)?;
    if check.documents() != index.documents()
        || check.corpus.format != index.corpus.format
        || check.source_sha256() != index.source_sha256()
        || check.stats != index.stats
        || check.vectors != index.vectors
    {
        return Err(invalid("round-trip validation failed"));
    }
    Ok(temporary)
}

fn commit(
    temporary: NamedTempFile,
    path: &Path,
    sync: impl FnOnce() -> io::Result<()>,
) -> Result<()> {
    temporary.persist(path).map_err(|e| e.error)?;
    // The new file is visible now. A sync failure cannot be presented as a rollback.
    sync().map_err(Error::Durability)
}

/// Publish on a local filesystem with one writer per destination.
/// Only `Error::Durability` means replacement already succeeded.
pub fn publish(path: &Path, index: &Index) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let temporary = stage(parent, index, |file, index| write_snapshot(file, index))?;
    commit(temporary, path, || File::open(parent)?.sync_all())
}

#[cfg(test)]
mod tests;
