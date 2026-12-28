use super::*;
use crate::{Document, Embedding, Encoder, build};
use serde_json::{Value, json};
use std::fs;
use tempfile::tempdir;

const ORIGINAL: &str = r#"{"_id":"z","title":"β","text":"first\nline","metadata":{"x":0.33434585351394147},"url":"https://example.org"}
{"_id":"a","title":"","text":"second"}"#;
const NEXT: &str = r#"{"_id":"b","title":"","text":"replacement"}"#;

#[derive(Default)]
struct Fixture {
    fail: bool,
    docs: usize,
    queries: usize,
}

fn embedding(truncated: bool) -> Embedding {
    let mut values = [0.0; DIM];
    values[0] = 1.0;
    Embedding {
        vector: UnitVector::new(&values).unwrap(),
        truncated,
    }
}

impl Encoder for Fixture {
    fn contract(&self) -> &'static str {
        embedding::CONTRACT
    }
    fn encode_documents(&mut self, docs: &[Document]) -> Result<Vec<Embedding>> {
        self.docs += docs.len();
        if self.fail {
            return Err(Error::Encoder("injected".into()));
        }
        Ok(docs.iter().map(|d| embedding(d.id == "z")).collect())
    }
    fn encode_query(&mut self, _: &str) -> Result<Embedding> {
        self.queries += 1;
        Ok(embedding(false))
    }
}

fn fixture(input: &str) -> Index {
    build(input.as_bytes(), Format::Beir, &mut Fixture::default()).unwrap()
}

#[test]
fn round_trip_preserves_rows_metadata_and_cutoff_ties() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("index");
    let before = fixture(ORIGINAL);
    publish(&path, &before).unwrap();
    let after = load(&path).unwrap();
    assert_eq!(before.documents(), after.documents());
    assert_eq!(after.corpus.format, Format::Beir);
    assert_eq!(before.source_sha256(), after.source_sha256());
    assert_eq!(before.vectors, after.vectors);
    assert_eq!(before.stats, after.stats);
    let mut encoder = Fixture::default();
    let hits = after.search(&mut encoder, "query", 1).unwrap().hits;
    assert_eq!(hits[0].document.id, "a");
    assert_eq!(hits[0].score, 1.0);
    assert_eq!((encoder.docs, encoder.queries), (0, 1));
}

#[test]
fn open_reader_keeps_its_generation_across_replacement() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("index");
    publish(&path, &fixture(ORIGINAL)).unwrap();
    let reader = File::open(&path).unwrap();
    publish(&path, &fixture(NEXT)).unwrap();
    assert_eq!(decode(reader).unwrap().documents()[0].id, "z");
    assert_eq!(load(&path).unwrap().documents()[0].id, "b");
}

#[test]
fn precommit_errors_preserve_destination_or_leave_it_absent() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("index");
    let new = fixture(NEXT);
    for existing in [false, true] {
        if existing {
            publish(&path, &fixture(ORIGINAL)).unwrap();
        }
        let previous = fs::read(&path).ok();
        let unchanged = || {
            assert_eq!(fs::read(&path).ok(), previous);
            if existing {
                assert_eq!(load(&path).unwrap().documents()[0].id, "z");
            } else {
                assert!(!path.exists());
            }
        };
        let mut encoder = Fixture {
            fail: true,
            ..Default::default()
        };
        let result = build(NEXT.as_bytes(), Format::Beir, &mut encoder)
            .and_then(|index| publish(&path, &index));
        assert!(matches!(result, Err(Error::Batch { .. })));
        unchanged();

        let partial = stage(dir.path(), &new, |file, _| {
            file.write_all(MAGIC)?;
            Err(io::Error::other("injected write failure").into())
        });
        assert!(matches!(partial, Err(Error::SnapshotIo(_))));
        unchanged();
        let incomplete = stage(dir.path(), &new, |file, _| Ok(file.write_all(MAGIC)?));
        assert!(matches!(incomplete, Err(Error::Snapshot(_))));
        unchanged();
        let wrong = stage(dir.path(), &new, |file, _| {
            write_snapshot(file, &fixture(ORIGINAL))
        });
        assert!(matches!(wrong, Err(Error::Snapshot(_))));
        unchanged();

        // Remove just the staged name to provoke a real rename failure.
        let temp = stage(dir.path(), &new, |file, index| write_snapshot(file, index)).unwrap();
        fs::remove_file(temp.path()).unwrap();
        let result = commit(temp, &path, || panic!("sync after failed rename"));
        assert!(matches!(result, Err(Error::SnapshotIo(_))));
        unchanged();
        assert_eq!(
            fs::read_dir(dir.path()).unwrap().count(),
            usize::from(existing)
        );
    }
}

#[test]
fn failed_directory_sync_reports_already_published() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("index");
    publish(&path, &fixture(ORIGINAL)).unwrap();
    let temp = stage(dir.path(), &fixture(NEXT), |file, index| {
        write_snapshot(file, index)
    })
    .unwrap();
    let result = commit(temp, &path, || {
        Err(io::Error::other("injected sync failure"))
    });
    assert!(matches!(result, Err(Error::Durability(_))));
    assert_eq!(load(&path).unwrap().documents()[0].id, "b");
}

fn bytes() -> Vec<u8> {
    let mut bytes = Vec::new();
    write_snapshot(&mut bytes, &fixture(ORIGINAL)).unwrap();
    bytes
}

fn rejected(bytes: &[u8], message: &str) {
    let file = NamedTempFile::new().unwrap();
    fs::write(file.path(), bytes).unwrap();
    let error = load(file.path()).unwrap_err().to_string();
    assert!(error.contains(message), "{error} did not contain {message}");
}

fn seal(bytes: &mut [u8]) {
    let (content, digest) = bytes.split_at_mut(bytes.len() - DIGEST as usize);
    digest.copy_from_slice(&Sha256::digest(content));
}

#[test]
fn rejects_incomplete_overflowing_and_corrupt_files() {
    let original = bytes();
    for end in [0, 8, 35, 100, original.len() - 32, original.len() - 1] {
        rejected(&original[..end], "incomplete");
    }
    for (offset, reason) in [
        (0, "magic"),
        (8, "version"),
        (36, "SHA-256"),
        (original.len() - 1, "SHA-256"),
    ] {
        let mut changed = original.clone();
        changed[offset] ^= 1;
        rejected(&changed, reason);
    }
    let mut changed = original.clone();
    changed.push(0);
    rejected(&changed, "trailing");
    changed[12..20].fill(255);
    rejected(&changed, "overflow");
}

#[test]
fn rejects_resealed_incompatible_manifests() {
    let original = bytes();
    let start = HEADER as usize;
    let end = start + u64::from_le_bytes(original[12..20].try_into().unwrap()) as usize;
    for (pointer, value, reason) in [
        ("/encoding/model", json!("other"), "incompatible"),
        ("/encoding/revision", json!("old"), "incompatible"),
        ("/encoding/tokenizer_sha256", json!("bad"), "incompatible"),
        ("/encoding/normalization", json!("none"), "incompatible"),
        ("/encoding/query_prefix", json!(""), "incompatible"),
        ("/dimension", json!(383), "incompatible"),
        ("/scalar", json!("f64"), "incompatible"),
        ("/version", json!(2), "incompatible"),
        ("/count", json!(u64::MAX), "count"),
        ("/stats/truncated_ids", json!(["unknown"]), "truncated"),
    ] {
        let mut manifest: Value = serde_json::from_slice(&original[start..end]).unwrap();
        *manifest.pointer_mut(pointer).unwrap() = value;
        let updated = serde_json::to_vec(&manifest).unwrap();
        let mut changed = original.clone();
        changed[12..20].copy_from_slice(&(updated.len() as u64).to_le_bytes());
        changed.splice(start..end, updated);
        seal(&mut changed);
        rejected(&changed, reason);
    }
}

#[test]
fn rejects_resealed_duplicate_ids_and_invalid_vectors() {
    let original = bytes();
    let mut changed = original.clone();
    let id = changed
        .windows(8)
        .position(|w| w == br#""id":"a""#)
        .unwrap();
    changed[id + 6] = b'z';
    seal(&mut changed);
    rejected(&changed, "duplicate");
    let row = original.len() - DIGEST as usize - ROW_BYTES;
    for value in [0.0, 2.0, f32::NAN, f32::INFINITY] {
        let mut changed = original.clone();
        changed[row..row + 4].copy_from_slice(&value.to_le_bytes());
        seal(&mut changed);
        rejected(&changed, "row 1");
    }
}
