use super::{Queries, identity, queries, read};
use crate::{
    Document, Encoder, Error, Index, OnnxEncoder, Result, Scorer, UnitVector, VectorStore,
};
use serde::Serialize;
use serde_json::{Value, json};
use std::{hint::black_box, path::Path, process::Command, time::Instant};

const K: usize = 10;
const PASSES: usize = 3;

#[derive(Serialize)]
struct Counters {
    cpu_ms: u64,
    rss_bytes: u64,
}

// macOS ps reports process user + system time in hundredths and RSS in KiB.
// The child counter process is excluded. Never invoke ps in a per-query timer.
fn counters() -> Result<Counters> {
    let output = Command::new("/bin/ps")
        .env("LC_ALL", "C")
        .args(["-o", "time=,rss=", "-p", &std::process::id().to_string()])
        .output()
        .map_err(|e| Error::Evaluation(format!("cannot run ps: {e}")))?;
    if !output.status.success() {
        return Err(Error::Evaluation(format!(
            "ps failed: {}",
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    parse_counters(&String::from_utf8_lossy(&output.stdout))
        .ok_or_else(|| Error::Evaluation("expected macOS ps time and RSS counters".into()))
}

fn parse_counters(line: &str) -> Option<Counters> {
    let mut fields = line.split_whitespace();
    let (clock, fraction) = fields.next()?.split_once('.')?;
    if fraction.len() != 2 {
        return None;
    }
    let seconds = clock.split(':').try_fold(0u64, |s, part| {
        s.checked_mul(60)?.checked_add(part.parse().ok()?)
    })?;
    let cpu_ms = seconds
        .checked_mul(1000)?
        .checked_add(fraction.parse::<u64>().ok()? * 10)?;
    let rss_bytes = fields.next()?.parse::<u64>().ok()?.checked_mul(1024)?;
    Some(Counters { cpu_ms, rss_bytes })
}

#[derive(Serialize)]
struct Latency {
    mean_ns: f64,
    p50_ns: u64,
    p95_ns: u64,
    p99_ns: u64,
}

fn latency(mut samples: Vec<u64>) -> Latency {
    samples.sort_unstable();
    let percentile = |p: usize| samples[(p * samples.len()).div_ceil(100) - 1];
    Latency {
        mean_ns: samples.iter().sum::<u64>() as f64 / samples.len() as f64,
        p50_ns: percentile(50),
        p95_ns: percentile(95),
        p99_ns: percentile(99),
    }
}

#[derive(Serialize)]
struct Sample {
    elapsed_ns: u64,
    #[serde(flatten)]
    stages: Stages,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Stages {
    Vector {
        scoring_ns: u64,
        selection_ns: u64,
    },
    Text {
        tokenization_ns: u64,
        onnx_ns: u64,
        serialization_ns: u64,
    },
}

#[derive(Serialize)]
struct Pass {
    before: Counters,
    after: Counters,
    wall_ns: u64,
    cpu_ms_per_query: f64,
    qps: f64,
    latency: Latency,
    samples: Vec<Sample>,
}

fn profile(
    selected: &Queries,
    mut run: impl FnMut(usize, &str) -> Result<Sample>,
) -> Result<Value> {
    for (i, text) in selected.values().enumerate() {
        run(i, text)?;
    }
    let n = selected.len() as f64;
    let mut passes = Vec::new();
    for _ in 0..PASSES {
        let mut samples = Vec::with_capacity(selected.len());
        let before = counters()?;
        let start = Instant::now();
        for (i, (id, text)) in selected.iter().enumerate() {
            samples.push(run(i, text).map_err(|e| Error::Evaluation(format!("query {id}: {e}")))?);
        }
        let wall_ns = start.elapsed().as_nanos() as u64;
        let after = counters()?;
        let cpu = after
            .cpu_ms
            .checked_sub(before.cpu_ms)
            .ok_or_else(|| Error::Evaluation("process CPU counter decreased".into()))?;
        passes.push(Pass {
            before,
            after,
            wall_ns,
            cpu_ms_per_query: cpu as f64 / n,
            qps: n * 1e9 / wall_ns as f64,
            latency: latency(samples.iter().map(|s| s.elapsed_ns).collect()),
            samples,
        });
    }
    let all = passes.iter().flat_map(|pass| &pass.samples);
    let total_ns = passes.iter().map(|p| p.wall_ns).sum::<u64>();
    Ok(
        json!({"latency":latency(all.map(|s|s.elapsed_ns).collect()),
        "qps":n*PASSES as f64*1e9/total_ns as f64,
        "cpu_ms_per_query":passes.iter().map(|p|p.cpu_ms_per_query).sum::<f64>()/PASSES as f64,
        "errors":0,"passes":passes}),
    )
}

fn time_vector(
    store: &VectorStore,
    docs: &[Document],
    query: &UnitVector,
    scorer: Scorer,
) -> Result<Sample> {
    let start = Instant::now();
    let mut scoring_ns = 0;
    let hits = store.rank(docs, query, K, scorer, || {
        scoring_ns = start.elapsed().as_nanos() as u64;
    })?;
    let elapsed_ns = start.elapsed().as_nanos() as u64;
    black_box(hits);
    Ok(Sample {
        elapsed_ns,
        stages: Stages::Vector {
            scoring_ns,
            selection_ns: elapsed_ns - scoring_ns,
        },
    })
}

/// Each profile is sequential and closed-loop. A failed call invalidates the run.
pub fn bench(index: &Index, encoder: &mut OnnxEncoder, path: &Path) -> Result<Value> {
    let input = read(path)?;
    let selected = queries(&input, None)?;
    let precomputed = selected
        .values()
        .map(|text| encoder.encode_query(text))
        .collect::<Result<Vec<_>>>()?;
    let truncated = precomputed.iter().filter(|e| e.truncated).count();
    let vector = profile(&selected, |i, _| {
        time_vector(
            &index.vectors,
            index.documents(),
            &precomputed[i].vector,
            index.scorer,
        )
    })?;
    drop(precomputed);
    let text = profile(&selected, |_, text| {
        let start = Instant::now();
        let results = index.search(encoder, text, K)?;
        let serialization = start.elapsed();
        let output = results
            .report(encoder.documents_encoded(), serialization)
            .to_string();
        let elapsed_ns = start.elapsed().as_nanos() as u64;
        black_box(output);
        Ok(Sample {
            elapsed_ns,
            stages: Stages::Text {
                tokenization_ns: encoder.last_tokenization.as_nanos() as u64,
                onnx_ns: encoder.last_inference.as_nanos() as u64,
                serialization_ns: elapsed_ns - serialization.as_nanos() as u64,
            },
        })
    })?;
    Ok(json!({"workload":identity(index,&input,&selected,K)?,
        "query_ids":selected.keys().collect::<Vec<_>>(),
        "truncated_queries":truncated,"warmup_passes":1,"measured_passes":PASSES,
        "clients":1,"response_cache":false,"vector_capacity_bytes":index.vectors.capacity_bytes(),
        "vector":vector,"text":text}))
}

#[cfg(test)]
mod synthetic;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn process_time_and_rss_units() {
        let sample = parse_counters("   1:02.34 1024\n").unwrap();
        assert_eq!((sample.cpu_ms, sample.rss_bytes), (62340, 1048576));
        assert!(parse_counters("invalid").is_none());
    }

    #[test]
    fn nearest_rank() {
        let l = latency((1..=101).rev().collect());
        assert_eq!((l.p50_ns, l.p95_ns, l.p99_ns), (51, 96, 100));
        assert_eq!(latency(vec![7]).p99_ns, 7);
    }
}
