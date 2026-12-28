//! Compare the library against independent Python fixtures. See stage1/README.md.
use rust_search_engine::{DIM, Encoder, Format, OnnxEncoder, build, embedding::Input};
use serde::Deserialize;
use std::{error::Error, fs, path::Path};

#[derive(Deserialize)]
struct Case {
    query: Option<String>,
    title: Option<String>,
    body: Option<String>,
    ids: Vec<u32>,
    mask: Vec<u8>,
    vector: Vec<f32>,
}

impl Case {
    fn input(&self) -> Input<'_> {
        match &self.query {
            Some(q) => Input::Query(q),
            None => Input::Document {
                title: self.title.as_deref().unwrap(),
                content: self.body.as_deref().unwrap(),
            },
        }
    }
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), DIM);
    assert_eq!(b.len(), DIM);
    assert!(a.iter().chain(b).all(|x| x.is_finite()));
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0., f32::max)
}

fn check_tokens(encoder: &OnnxEncoder, cases: &[Case]) -> Result<(), Box<dyn Error>> {
    let inputs: Vec<_> = cases.iter().map(Case::input).collect();
    let rows = encoder.tokenize(&inputs)?;
    let width = cases.iter().map(|c| c.ids.len()).max().unwrap();
    assert_eq!(rows.len(), cases.len());
    for (row, case) in rows.iter().zip(cases) {
        let mut ids = case.ids.clone();
        let mut mask = case.mask.clone();
        ids.resize(width, 0);
        mask.resize(width, 0);
        assert_eq!(row.ids, ids);
        assert_eq!(row.mask, mask);
    }
    Ok(())
}

#[test]
#[ignore = "requires explicit Stage 1 asset preparation"]
fn offline_parity() -> Result<(), Box<dyn Error>> {
    let root = Path::new(".stage1");
    let cases: Vec<Case> = serde_json::from_slice(&fs::read(root.join("reference.json"))?)?;
    assert_eq!(cases.len(), 7);
    let mut encoder = OnnxEncoder::open(root)?;
    check_tokens(&encoder, &cases)?;
    let inputs: Vec<_> = cases.iter().map(Case::input).collect();
    let batch = encoder.encode_batch(&inputs)?;
    assert_eq!(batch.len(), cases.len());
    let mut parity = 0f32;
    let mut padding = 0f32;
    let mut drift = 0f64;
    for (i, (case, row)) in cases.iter().zip(&batch).enumerate() {
        check_tokens(&encoder, std::slice::from_ref(case))?;
        let single = encoder.encode_batch(&[case.input()])?;
        assert_eq!(row.truncated, i == 6);
        assert_eq!(single[0].truncated, row.truncated);
        padding = padding.max(max_diff(row.vector.values(), single[0].vector.values()));
        for actual in [row.vector.values(), single[0].vector.values()] {
            parity = parity.max(max_diff(actual, &case.vector));
            let norm = actual
                .iter()
                .map(|&x| f64::from(x).powi(2))
                .sum::<f64>()
                .sqrt();
            drift = drift.max((norm - 1.).abs());
        }
    }
    println!("max errors: reference={parity:e} single_vs_batch={padding:e} norm={drift:e}");
    assert!(parity <= 1e-4 && padding <= 1e-4 && drift <= 1e-5);

    // Exercise the public ingestion and query paths across a partial last batch.
    let mut jsonl = String::new();
    let doc_cases: Vec<_> = cases
        .iter()
        .filter(|c| c.query.is_none())
        .cycle()
        .take(9)
        .collect();
    for (i, c) in doc_cases.iter().enumerate() {
        let doc = serde_json::json!({"_id": i.to_string(), "title":c.title,"text":c.body});
        jsonl.push_str(&format!("{doc}\n"));
    }
    let index = build(jsonl.as_bytes(), Format::Beir, &mut encoder)?;
    assert_eq!(index.stats.truncated_ids, ["4"]);
    for (i, c) in doc_cases.iter().enumerate() {
        assert!(max_diff(index.vector(i).unwrap(), &c.vector) <= 1e-4);
    }
    let query = cases[0].query.as_deref().unwrap();
    assert!(
        max_diff(
            encoder.encode_query(query)?.vector.values(),
            &cases[0].vector
        ) <= 1e-4
    );
    let result = index.search(&mut encoder, query, 10)?;
    assert!(!result.query_truncated);
    assert_eq!(result.hits.len(), 9);
    for hit in result.hits {
        let i = hit.document.id.parse::<usize>()?;
        let expected: f64 = cases[0]
            .vector
            .iter()
            .zip(&doc_cases[i].vector)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum();
        assert!((hit.score - expected).abs() < 1e-4);
    }
    let long_query = "test ".repeat(512);
    assert!(index.search(&mut encoder, &long_query, 1)?.query_truncated);
    Ok(())
}
