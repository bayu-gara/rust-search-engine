use rust_search_engine::snapshot;
use serde_json::{Value, json};
use std::{
    fs,
    path::Path,
    process::{Command, Output},
};
use tempfile::tempdir;

const BUNDLE: &str = "stage1/bundle.json";
const DOC: &str = r#"{"id":"z","title":"Same","content":"Rust 🦀"}"#;

fn cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_rust-search-engine"))
        .args(args)
        .output()
        .unwrap()
}

fn failure(output: Output, code: i32, reason: &str) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(code), "{stderr}");
    assert!(output.stdout.is_empty());
    assert!(stderr.contains(reason), "{stderr}");
}

fn success(output: Output) -> Value {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn build(corpus: &Path, index: &Path, bundle: &str) -> Output {
    cli(&[
        "build",
        "--format",
        "native",
        "--corpus",
        corpus.to_str().unwrap(),
        "--index",
        index.to_str().unwrap(),
        "--bundle",
        bundle,
    ])
}

fn search(index: &Path, bundle: &str, query: &str) -> Output {
    cli(&[
        "search",
        "--index",
        index.to_str().unwrap(),
        "--bundle",
        bundle,
        "--query",
        query,
    ])
}

#[test]
fn invalid_arguments_fail_before_opening_files() {
    for query in ["", "  ", &"é".repeat(2049)] {
        failure(search(Path::new("missing"), "missing", query), 2, "--query");
    }
    for k in ["0", "101", "-1", "many"] {
        failure(
            cli(&[
                "search", "--index", "missing", "--bundle", "missing", "--query", "q", "--top-k", k,
            ]),
            2,
            "error",
        );
    }
    failure(cli(&["build", "--format", "invalid"]), 2, "--format");
    failure(cli(&["unknown"]), 2, "error");
}

#[test]
fn validates_corpus_and_snapshot_before_loading_assets() {
    let dir = tempdir().unwrap();
    let corpus = dir.path().join("corpus");
    let index = dir.path().join("index");
    fs::write(&corpus, format!("{DOC}\nbroken")).unwrap();
    failure(build(&corpus, &index, "missing"), 1, "line 2");
    assert!(!index.exists());
    fs::write(&corpus, DOC).unwrap();
    failure(build(&corpus, &index, "missing"), 1, "missing");
    assert!(!index.exists());
    failure(build(&corpus, &corpus, "missing"), 2, "--index");
    assert_eq!(fs::read_to_string(&corpus).unwrap(), DOC);
    fs::write(&index, b"RSEINDEX").unwrap();
    failure(search(&index, "missing", "q"), 1, "incomplete");
}

#[test]
#[ignore = "requires prepared Stage 1 assets"]
fn offline_restart_and_failed_rebuilds() {
    let dir = tempdir().unwrap();
    let corpus = dir.path().join("corpus");
    let index = dir.path().join("index");
    let doc = json!({"id":"a","title":"Same","content":"Rust 🦀","url":"https://example.org","metadata":{"x":[1,2]}});
    fs::write(&corpus, format!("{DOC}\n{doc}\n")).unwrap();
    let result = success(build(&corpus, &index, BUNDLE));
    assert_eq!(result["document_count"], 2);
    assert_eq!(result["document_embeddings_generated"], 2);
    assert_eq!(result["truncation_count"], 0);
    let original = fs::read(&index).unwrap();

    let mut bundle: Value = serde_json::from_slice(&fs::read(BUNDLE).unwrap()).unwrap();
    bundle["encoding"]["pooling"] = json!("mean");
    let changed = dir.path().join("changed.json");
    fs::write(&changed, bundle.to_string()).unwrap();
    let changed = changed.to_str().unwrap();
    failure(build(&corpus, &index, changed), 1, "incompatible");
    failure(search(&index, changed, "q"), 1, "incompatible");
    fs::write(&corpus, format!("{DOC}\n{DOC}")).unwrap();
    failure(build(&corpus, &index, BUNDLE), 1, "duplicate");
    assert_eq!(fs::read(&index).unwrap(), original);
    fs::remove_file(corpus).unwrap();

    let result = success(search(&index, BUNDLE, "Rust"));
    assert_eq!(result["document_embeddings_generated"], 0);
    assert_eq!(result["query_truncated"], false);
    let hits = result["results"].as_array().unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0]["score"], hits[1]["score"]);
    for key in ["id", "title", "content", "url", "metadata"] {
        assert_eq!(hits[0][key], doc[key]);
    }
    assert_eq!(hits[1]["id"], "z");
    assert!(hits[1].get("url").is_none() && hits[1].get("metadata").is_none());
    let result = success(search(&index, BUNDLE, &"test ".repeat(512)));
    assert_eq!(result["query_truncated"], true);
    assert_eq!(snapshot::load(&index).unwrap().documents().len(), 2);
}

// Independent full-precision results from the in-memory Stage 2 release run.
// See docs/stage-3.md for the matching corpus digest and reproduction commands.
#[test]
#[ignore = "requires the offline CLI build of .stage1/scifact.rse and Stage 1 assets"]
fn offline_scifact_reload() {
    let path = Path::new(".stage1/scifact.rse");
    let index = snapshot::load(path).unwrap();
    assert_eq!(index.documents().len(), 5183);
    assert_eq!(index.stats.truncated_ids.len(), 455);
    let digest = index
        .source_sha256()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    assert_eq!(
        digest,
        "dec31c8182f3d744c7d2c09423756fd1d17cbef75808db13ba01cc0aab4d1ac6"
    );
    let result = success(search(path, BUNDLE, "How does aspirin affect platelets?"));
    assert_eq!(result["document_embeddings_generated"], 0);
    assert_eq!(result["query_truncated"], false);
    let expected = [
        ("17897801", 0.7612009379859938),
        ("44387884", 0.7530145096439114),
        ("5238341", 0.7455002773383749),
        ("39903312", 0.7337102689652971),
        ("15648443", 0.7319372807729617),
        ("23195674", 0.7309037104813322),
        ("2842550", 0.7293682752648433),
        ("24735908", 0.7269969411689443),
        ("7613033", 0.7267791928001057),
        ("7873737", 0.7180852935732809),
    ];
    let hits = result["results"].as_array().unwrap();
    assert_eq!(hits.len(), expected.len());
    let mut max_error = 0.0_f64;
    for (hit, (id, score)) in hits.iter().zip(expected) {
        assert_eq!(hit["id"], id);
        let actual = hit["score"].as_f64().unwrap();
        max_error = max_error.max((actual - score).abs());
        println!("{id} {actual:?}");
    }
    println!("maximum absolute score error {max_error:e}");
    assert!(max_error <= 1e-6);
}
