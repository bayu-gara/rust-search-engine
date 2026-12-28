use rust_search_engine::{
    DIM, Document, Embedding, Encoder, Error, Format, Result, UnitVector, build, read_corpus,
};
use serde_json::json;
use sha2::{Digest, Sha256};

fn jsonl(ids: &[&str]) -> String {
    ids.iter()
        .map(|id| format!("{}\n", json!({"id":id,"title":"","content":id})))
        .collect()
}

fn vector(x: f32, y: f32) -> UnitVector {
    let mut values = [0f32; DIM];
    values[0] = x;
    values[1] = y;
    UnitVector::new(&values).unwrap()
}

#[derive(Default)]
struct Fake {
    batches: Vec<usize>,
    queries: usize,
    fail_on: Option<usize>,
    short: bool,
    incompatible: bool,
}

impl Encoder for Fake {
    fn contract(&self) -> &'static str {
        if self.incompatible {
            "other"
        } else {
            "fixture"
        }
    }

    fn encode_documents(&mut self, docs: &[Document]) -> Result<Vec<Embedding>> {
        self.batches.push(docs.len());
        if Some(self.batches.len()) == self.fail_on {
            return Err(Error::Encoder("injected failure".into()));
        }
        let mut rows = Vec::new();
        for doc in docs {
            let vector = match doc.content.as_str() {
                "opposite" => vector(-1., 0.),
                "orthogonal" => vector(0., 1.),
                "angled" => vector(0.6, 0.8),
                _ => vector(1., 0.),
            };
            rows.push(Embedding {
                vector,
                truncated: doc.content == "angled",
            });
        }
        if self.short {
            rows.pop();
        }
        Ok(rows)
    }

    fn encode_query(&mut self, _: &str) -> Result<Embedding> {
        self.queries += 1;
        Ok(Embedding {
            vector: vector(1., 0.),
            truncated: false,
        })
    }
}

#[test]
fn complete_validation_precedes_every_inference_call() {
    let prefix = jsonl(&["a", "b", "c", "d", "e", "f", "g", "h", "i"]);
    for bad in [
        "",
        "{}",
        "[]",
        "null",
        "{",
        r#"{"id":"a","title":"duplicate","content":"x"}"#,
        r#"{"title":"t","content":"x"}"#,
        r#"{"id":"j","content":"x"}"#,
        r#"{"id":"j","title":"t"}"#,
        r#"{"id":" ","title":"t","content":"x"}"#,
        r#"{"id":"j","title":"t","content":"  "}"#,
        r#"{"id":3,"title":"t","content":"x"}"#,
        r#"{"id":"j","title":null,"content":"x"}"#,
        r#"{"id":"j","title":"t","content":"x","url":null}"#,
        r#"{"id":"j","title":"t","content":"x","metadata":[]}"#,
        r#"{"_id":"j","title":"t","text":"x"}"#,
    ] {
        let input = format!("{prefix}{bad}\n");
        let mut fake = Fake::default();
        let error = build(input.as_bytes(), Format::Native, &mut fake).unwrap_err();
        assert!(matches!(error, Error::Record { line: 10, .. }), "{error}");
        if bad.contains("duplicate") {
            assert!(error.to_string().contains("first seen on line 1"));
        }
        assert!(fake.batches.is_empty());
    }
}

#[test]
fn rejects_empty_input_and_stops_at_first_invalid_line() {
    assert!(matches!(
        read_corpus(&b""[..], Format::Native),
        Err(Error::EmptyCorpus)
    ));
    assert!(matches!(
        read_corpus(&b"bad\n\xff"[..], Format::Beir),
        Err(Error::Record { line: 1, .. })
    ));
    let mut fake = Fake::default();
    let mut bytes = jsonl(&["a"]).into_bytes();
    bytes.push(0xff);
    assert!(matches!(
        build(&bytes[..], Format::Native, &mut fake),
        Err(Error::Read { line: 2, .. })
    ));
    assert!(fake.batches.is_empty());
}

#[test]
fn beir_preserves_fields_order_and_exact_source_bytes() {
    let source = concat!(
        r#"{"_id":"01","title":"  α ","text":" content ","url":"local","metadata":{"a":[1,2]},"extra":1}"#,
        "\r\n",
        r#"{"_id":"1","title":"","text":"other"}"#
    );
    let corpus = read_corpus(source.as_bytes(), Format::Beir).unwrap();
    let first = &corpus.documents()[0];
    assert_eq!(first.id, "01");
    assert_eq!(first.content, " content ");
    assert_eq!(first.title, "  α ");
    assert_eq!(first.url.as_deref(), Some("local"));
    assert_eq!(first.metadata.as_ref().unwrap()["a"], json!([1, 2]));
    assert_eq!(corpus.documents()[1].id, "1");
    assert!(corpus.documents()[1].url.is_none() && corpus.documents()[1].metadata.is_none());
    assert_eq!(corpus.source_sha256()[..], Sha256::digest(source)[..]);
    assert!(read_corpus(jsonl(&["native"]).as_bytes(), Format::Beir).is_err());
}

#[test]
fn batch_failure_or_wrong_count_aborts_build() {
    let input = jsonl(&[
        "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q",
    ]);
    let mut failing = Fake {
        fail_on: Some(2),
        ..Default::default()
    };
    let error = build(input.as_bytes(), Format::Native, &mut failing).unwrap_err();
    assert!(matches!(error,Error::Batch{completed:8,ref id,..} if id=="i"));
    assert_eq!(failing.batches, [8, 8]);
    let mut short = Fake {
        short: true,
        ..Default::default()
    };
    assert!(build(input.as_bytes(), Format::Native, &mut short).is_err());
    assert_eq!(short.batches, [8]);
    let mut valid = Fake::default();
    let index = build(input.as_bytes(), Format::Native, &mut valid).unwrap();
    assert_eq!(valid.batches, [8, 8, 1]);
    assert_eq!(index.documents()[16].id, "q");
    assert!(index.vector(16).is_some() && index.vector(17).is_none());
}

#[test]
fn exact_search_resolves_source_rows_and_orders_signed_scores() {
    let mut encoder = Fake::default();
    let index = build(
        jsonl(&["orthogonal", "opposite", "angled", "same"]).as_bytes(),
        Format::Native,
        &mut encoder,
    )
    .unwrap();
    assert_eq!(index.stats.truncated_ids, ["angled"]);
    assert_eq!(&index.vector(2).unwrap()[..2], &[0.6, 0.8]);
    let hits = index.search(&mut encoder, "query", 100).unwrap().hits;
    assert_eq!(hits.len(), 4);
    for (hit, (id, score)) in hits.iter().zip([
        ("same", 1.),
        ("angled", 0.6),
        ("orthogonal", 0.),
        ("opposite", -1.),
    ]) {
        assert_eq!(hit.document.id, id);
        assert!((hit.score - score).abs() < 1e-6);
    }
    // The product must be widened before multiplying, not just before summation.
    let angled = index.exact_top_k(&vector(0.6, 0.8), 1).unwrap();
    assert_eq!(
        angled[0].score,
        f64::from(0.6f32).powi(2) + f64::from(0.8f32).powi(2)
    );
}

#[test]
fn ties_across_cutoff_use_external_id_bytes_regardless_of_row_order() {
    for ids in [["2", "10", "é", "Z"], ["Z", "é", "10", "2"]] {
        let index = build(jsonl(&ids).as_bytes(), Format::Native, &mut Fake::default()).unwrap();
        let hits = index.exact_top_k(&vector(1., 0.), 2).unwrap();
        assert_eq!(
            hits.iter()
                .map(|h| h.document.id.as_str())
                .collect::<Vec<_>>(),
            ["10", "2"]
        );
    }
}

#[test]
fn near_equal_scores_are_ranked_by_value_before_id() {
    // The score gap is smaller than the test tolerance. Using that tolerance
    // as a ranking epsilon would incorrectly prefer "a" by ID.
    let index = build(
        jsonl(&["a", "angled"]).as_bytes(),
        Format::Native,
        &mut Fake::default(),
    )
    .unwrap();
    let query = vector(0.8944272, 0.44721377);
    let hits = index.exact_top_k(&query, 2).unwrap();
    assert_eq!(hits[0].document.id, "angled");
    let difference = hits[0].score - hits[1].score;
    assert!(difference > 0.0 && difference < 1e-6);
}

#[test]
fn invalid_query_or_contract_never_invokes_query_inference() {
    let mut encoder = Fake::default();
    let index = build(jsonl(&["one"]).as_bytes(), Format::Native, &mut encoder).unwrap();
    for k in [0, 101] {
        assert!(index.search(&mut encoder, "text", k).is_err());
        assert!(index.exact_top_k(&vector(1., 0.), k).is_err());
    }
    assert!(index.search(&mut encoder, " \t", 1).is_err());
    assert!(index.search(&mut encoder, &"é".repeat(2049), 1).is_err());
    encoder.incompatible = true;
    assert!(index.search(&mut encoder, "text", 1).is_err());
    assert_eq!(encoder.queries, 0);
    encoder.incompatible = false;
    assert_eq!(
        index
            .search(&mut encoder, &"é".repeat(2048), 1)
            .unwrap()
            .hits
            .len(),
        1
    );
}
