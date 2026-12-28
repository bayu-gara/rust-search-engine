//! Offline Stage 1 integration experiment. See stage1/README.md for setup.
use ort::{session::Session, value::Tensor};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{error::Error, fs, io, path::Path};
use tokenizers::{EncodeOptions, PaddingParams, Tokenizer, TruncationParams};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const DIM: usize = 384;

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
    fn text(&self) -> String {
        if let Some(q) = &self.query {
            return format!("Represent this sentence for searching relevant passages: {q}");
        }
        let body = self.body.as_ref().expect("fixture must contain a document");
        match self.title.as_deref() {
            Some("") => body.clone(),
            Some(title) => format!("{title}\n{body}"),
            None => panic!("missing fixture title"),
        }
    }
}

fn verify(path: &Path, expected: &str) -> Result<()> {
    let mut file = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut hash = Sha256::new();
    io::copy(&mut file, &mut hash)?;
    if format!("{:x}", hash.finalize()) != expected {
        return Err(format!("checksum mismatch: {}", path.display()).into());
    }
    Ok(())
}

fn norm(row: &[f32]) -> f64 {
    row.iter()
        .map(|&x| f64::from(x).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn normalize(cls: &[f32]) -> Result<Vec<f32>> {
    let length = norm(cls);
    if cls.len() != DIM || !length.is_finite() || length == 0.0 {
        return Err("invalid CLS shape or norm".into());
    }
    Ok(cls
        .iter()
        .map(|&x| (f64::from(x) / length) as f32)
        .collect())
}

fn infer(session: &mut Session, tokenizer: &Tokenizer, cases: &[Case]) -> Result<Vec<Vec<f32>>> {
    let options = EncodeOptions::default()
        .with_truncation(TruncationParams::new(512))
        .with_padding(PaddingParams::batch_longest());
    let texts: Vec<_> = cases.iter().map(Case::text).collect();
    let rows = tokenizer
        .encode(texts, &options)
        .wait()
        .map_err(|e| e as Box<dyn Error>)?;
    let width = cases.iter().map(|c| c.ids.len()).max().unwrap();
    let batch = cases.len();
    assert_eq!(rows.len(), batch);
    let mut ids = Vec::new();
    let mut masks = Vec::new();
    for (row, case) in rows.iter().zip(cases) {
        let mut expected_ids = case.ids.clone();
        let mut expected_mask = case.mask.clone();
        expected_ids.resize(width, 0);
        expected_mask.resize(width, 0);
        assert_eq!(row.ids(), expected_ids);
        // Tokenizers omits the mask for unpadded rows. ONNX still requires it.
        let mask = row.attention_mask().unwrap_or(&[1u8; 512][..width]);
        assert_eq!(mask, expected_mask);
        ids.extend(row.ids().iter().copied().map(i64::from));
        masks.extend(mask.iter().copied().map(i64::from));
    }
    let shape = [batch, width];
    let mut inputs = ort::inputs![
        "input_ids" => Tensor::from_array((shape, ids))?,
        "attention_mask" => Tensor::from_array((shape, masks))?,
    ];
    if session
        .inputs()
        .iter()
        .any(|i| i.name() == "token_type_ids")
    {
        let types = Tensor::from_array((shape, vec![0i64; batch * width]))?;
        inputs.push(("token_type_ids".into(), types.into()));
    }
    let outputs = session.run(inputs)?;
    let hidden = outputs
        .get("last_hidden_state")
        .ok_or("missing last_hidden_state")?;
    let (dims, values) = hidden.try_extract_tensor::<f32>()?;
    assert_eq!(&dims[..], [batch as i64, width as i64, DIM as i64]);
    println!("last_hidden_state {dims:?}");
    // Borrow the first token per sequence. Only the normalized CLS rows escape.
    values
        .chunks_exact(width * DIM)
        .map(|seq| normalize(&seq[..DIM]))
        .collect()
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

#[test]
#[ignore = "requires explicit Stage 1 asset preparation"]
fn offline_parity() -> Result<()> {
    let root = Path::new(".stage1");
    let assets: std::collections::BTreeMap<String, String> =
        serde_json::from_str(include_str!("../stage1/assets.json"))?;
    let runtime = "onnxruntime-osx-arm64-1.24.4/lib/libonnxruntime.dylib";
    for file in [runtime, "model.onnx", "tokenizer.json"] {
        verify(&root.join(file), &assets[file])?;
    }
    let cases: Vec<Case> = serde_json::from_slice(&fs::read(root.join("reference.json"))?)?;
    assert_eq!(cases.len(), 7);
    let tokenizer =
        tokenizers::from_file(root.join("tokenizer.json")).map_err(|e| e as Box<dyn Error>)?;
    let env = ort::init_from(root.join(runtime))?
        .with_telemetry(false)
        .build()?;
    let mut session = Session::builder(&env)?
        .with_intra_threads(1)?
        .with_parallel_execution(false)?
        .commit_from_file(root.join("model.onnx"))?;
    for port in session.inputs().iter().chain(session.outputs()) {
        println!("{} {:?}", port.name(), port.dtype());
    }
    let batch = infer(&mut session, &tokenizer, &cases)?;
    assert_eq!(batch.len(), cases.len());
    let mut parity = 0f32;
    let mut padding = 0f32;
    let mut drift = 0f64;
    for (case, row) in cases.iter().zip(&batch) {
        let single = infer(&mut session, &tokenizer, std::slice::from_ref(case))?;
        padding = padding.max(max_diff(row, &single[0]));
        for actual in [row, &single[0]] {
            parity = parity.max(max_diff(actual, &case.vector));
            drift = drift.max((norm(actual) - 1.).abs());
        }
    }
    println!("max errors: reference={parity:e} single_vs_batch={padding:e} norm={drift:e}");
    assert!(parity <= 1e-4 && padding <= 1e-4 && drift <= 1e-5);
    Ok(())
}

#[test]
fn reject_invalid_output() {
    for x in [0., f32::NAN, f32::INFINITY] {
        assert!(normalize(&[x; DIM]).is_err());
    }
    assert!(normalize(&[1.; DIM - 1]).is_err());
}

#[test]
fn fail_closed_on_asset_errors() {
    let existing = Path::new("Cargo.toml");
    assert!(
        verify(existing, "wrong")
            .unwrap_err()
            .to_string()
            .contains("checksum mismatch")
    );
    assert!(verify(Path::new(".stage1/nonexistent.onnx"), "wrong").is_err());
}
