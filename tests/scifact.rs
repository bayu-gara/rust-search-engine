use rust_search_engine::{Format, OnnxEncoder, build};
use std::{fs::File, io::BufReader, path::Path};

#[test]
#[ignore = "requires local SciFact corpus and pinned ONNX assets"]
fn offline_scifact() -> Result<(), Box<dyn std::error::Error>> {
    let root = Path::new(".stage1");
    let mut encoder = OnnxEncoder::open(root)?;
    let reader = BufReader::new(File::open(root.join("scifact/corpus.jsonl"))?);
    let index = build(reader, Format::Beir, &mut encoder)?;
    assert_eq!(index.documents().len(), 5183);
    assert_eq!(
        index
            .source_sha256()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>(),
        "dec31c8182f3d744c7d2c09423756fd1d17cbef75808db13ba01cc0aab4d1ac6"
    );
    assert!(index.vector(5182).is_some());
    assert!(index.vector(5183).is_none());
    let results = index.search(&mut encoder, "How does aspirin affect platelets?", 10)?;
    assert_eq!(results.hits.len(), 10);
    assert!(
        results
            .hits
            .windows(2)
            .all(|pair| pair[0].score >= pair[1].score)
    );
    for hit in results.hits.iter().take(3) {
        println!(
            "{} {:.6} {}",
            hit.document.id, hit.score, hit.document.title
        );
    }
    Ok(())
}
