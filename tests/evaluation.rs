use rust_search_engine::{
    DIM, Document, Embedding, Encoder, Format, Result, UnitVector, build, evaluation,
};
use std::{fs, process::Command};
use tempfile::tempdir;

struct Identical {
    calls: usize,
}

fn unit() -> Embedding {
    let mut v = [0.; DIM];
    v[0] = 1.;
    Embedding {
        vector: UnitVector::new(&v).unwrap(),
        truncated: false,
    }
}

impl Encoder for Identical {
    fn contract(&self) -> &'static str {
        "fixture"
    }
    fn encode_documents(&mut self, docs: &[Document]) -> Result<Vec<Embedding>> {
        Ok(docs.iter().map(|_| unit()).collect())
    }
    fn encode_query(&mut self, _: &str) -> Result<Embedding> {
        self.calls += 1;
        Ok(unit())
    }
}

#[test]
fn evaluation_retrieves_once_per_judged_query_and_macro_averages() {
    let mut encoder = Identical { calls: 0 };
    let rows = (1..=101)
        .rev()
        .map(|i| format!("{{\"id\":\"{i:03}\",\"title\":\"\",\"content\":\"text\"}}\n"))
        .collect::<String>();
    let index = build(rows.as_bytes(), Format::Native, &mut encoder).unwrap();
    let dir = tempdir().unwrap();
    let input = dir.path().join("queries.jsonl");
    let train = dir.path().join("train.tsv");
    fs::write(
        &input,
        r#"{"_id":"b","text":"second"}
{"_id":"extra","text":"excluded"}
{"_id":"a","text":"first"}"#,
    )
    .unwrap();
    fs::write(
        &train,
        "query-id\tcorpus-id\tscore\na\t001\t1\nb\t100\t1\nb\t101\t1\n",
    )
    .unwrap();
    let report = evaluation::evaluate(&index, &mut encoder, &input, &train).unwrap();
    assert_eq!(encoder.calls, 2);
    assert_eq!(report["queries"][0]["id"], "a");
    assert_eq!(
        report["queries"][1]["ranked"].as_array().unwrap().len(),
        100
    );
    assert_eq!(report["queries"][1]["ranked"][99][0], "100");
    assert_eq!(report["mean"]["ndcg_at_10"], 0.5);
    assert_eq!(report["mean"]["mrr_at_10"], 0.5);
    assert_eq!(report["mean"]["recall_at_100"], 0.75);
}

#[test]
fn cli_rejects_test_judgments_and_nonstandard_benchmark_k() {
    for (command, flag, value) in [
        ("evaluate", "--qrels", "test.tsv"),
        ("bench", "--top-k", "100"),
    ] {
        let result = Command::new(env!("CARGO_BIN_EXE_rust-search-engine"))
            .args([
                command,
                "--index",
                "missing",
                "--bundle",
                "missing",
                "--queries",
                "missing",
                flag,
                value,
            ])
            .output()
            .unwrap();
        assert_eq!(result.status.code(), Some(2));
        assert!(result.stdout.is_empty());
    }
}
