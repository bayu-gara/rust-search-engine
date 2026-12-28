//! SciFact development evaluation. The official test judgments are never needed.
use crate::{Encoder, Error, Index, Result, embedding};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

mod benchmark;
pub use benchmark::bench;

type Queries = BTreeMap<String, String>;
type Judgments = BTreeMap<String, BTreeSet<String>>;

fn read(path: &Path) -> Result<String> {
    fs::read_to_string(path).map_err(|e| Error::Evaluation(format!("{}: {e}", path.display())))
}

#[derive(Deserialize)]
struct Query {
    #[serde(rename = "_id")]
    id: String,
    text: String,
}

fn queries(input: &str, filter: Option<&Judgments>) -> Result<Queries> {
    let mut result = Queries::new();
    for (i, line) in input.lines().enumerate() {
        let Query { id, text } = serde_json::from_str(line)
            .map_err(|e| Error::Evaluation(format!("query line {}: {e}", i + 1)))?;
        if filter.is_some_and(|f| !f.contains_key(&id)) {
            continue;
        }
        if id.trim().is_empty() || text.trim().is_empty() || text.len() > 4096 {
            return Err(Error::Evaluation(format!(
                "invalid query on line {}",
                i + 1
            )));
        }
        if result.insert(id.clone(), text).is_some() {
            return Err(Error::Evaluation(format!("duplicate query {id}")));
        }
    }
    if let Some(judgments) = filter {
        for id in judgments.keys() {
            if !result.contains_key(id) {
                return Err(Error::Evaluation(format!("missing query {id}")));
            }
        }
    }
    if result.is_empty() {
        return Err(Error::Evaluation("empty workload".into()));
    }
    Ok(result)
}

fn judgments(input: &str, documents: &BTreeSet<&str>) -> Result<Judgments> {
    let mut lines = input.lines();
    if lines.next() != Some("query-id\tcorpus-id\tscore") {
        return Err(Error::Evaluation("expected BEIR qrels header".into()));
    }
    let mut result = Judgments::new();
    let mut seen = BTreeSet::new();
    for (i, line) in lines.enumerate() {
        let mut fields = line.split('\t');
        let invalid = || Error::Evaluation(format!("invalid binary judgment on line {}", i + 2));
        let (Some(q), Some(doc), Some(score), None) =
            (fields.next(), fields.next(), fields.next(), fields.next())
        else {
            return Err(invalid());
        };
        if q.trim().is_empty() || !matches!(score, "0" | "1") {
            return Err(invalid());
        }
        if !documents.contains(doc) {
            return Err(Error::Evaluation(format!(
                "unknown document {doc} for query {q}"
            )));
        }
        if !seen.insert((q, doc)) {
            return Err(Error::Evaluation(format!(
                "duplicate or conflicting judgment {q}/{doc}"
            )));
        }
        let relevant = result.entry(q.to_owned()).or_default();
        if score == "1" {
            relevant.insert(doc.to_owned());
        }
    }
    if result.is_empty() || result.values().any(BTreeSet::is_empty) {
        return Err(Error::Evaluation(
            "expected positive judgments for every query".into(),
        ));
    }
    Ok(result)
}

#[derive(Default, Serialize)]
struct Metrics {
    ndcg_at_10: f64,
    recall_at_100: f64,
    mrr_at_10: f64,
}

fn metrics<'a>(ids: impl Iterator<Item = &'a str>, relevant: &BTreeSet<String>) -> Metrics {
    let discount = |rank: usize| 1.0 / ((rank + 1) as f64).log2();
    let ideal: f64 = (1..=10.min(relevant.len())).map(discount).sum();
    let mut dcg = 0.;
    let mut found = 0;
    let mut rr = 0.;
    for (i, id) in ids.take(100).enumerate() {
        if relevant.contains(id) {
            found += 1;
            if i < 10 {
                dcg += discount(i + 1);
                if rr == 0. {
                    rr = 1.0 / (i + 1) as f64;
                }
            }
        }
    }
    Metrics {
        ndcg_at_10: dcg / ideal,
        recall_at_100: found as f64 / relevant.len() as f64,
        mrr_at_10: rr,
    }
}

fn identity(index: &Index, input: &str, selected: &Queries, k: usize) -> Result<Value> {
    Ok(json!({
        "corpus_sha256":index.source_sha256().iter().map(|b| format!("{b:02x}")).collect::<String>(),
        "documents":index.documents().len(),"encoding":embedding::encoding()?,
        "queries_sha256":format!("{:x}",Sha256::digest(input)),
        "query_count":selected.len(),"order":"ascending UTF-8 ID","k":k,
        "retrieval":"exhaustive f64 dot product, full sort, ID ties", "scorer":index.scorer
    }))
}

/// One ranking per judged query. Store IDs and scores for later paired comparisons.
pub fn evaluate(
    index: &Index,
    encoder: &mut impl Encoder,
    query_path: &Path,
    qrels: &Path,
) -> Result<Value> {
    let input = read(query_path)?;
    let labels = read(qrels)?;
    let documents = index
        .documents()
        .iter()
        .map(|doc| doc.id.as_str())
        .collect();
    let truth = judgments(&labels, &documents)?;
    let selected = queries(&input, Some(&truth))?;
    let mut totals = Metrics::default();
    let mut rows = Vec::with_capacity(selected.len());
    for (id, text) in &selected {
        let result = index
            .search(encoder, text, 100)
            .map_err(|e| Error::Evaluation(format!("query {id}: {e}")))?;
        let relevant = &truth[id];
        let scored = metrics(
            result.hits.iter().map(|hit| hit.document.id.as_str()),
            relevant,
        );
        totals.ndcg_at_10 += scored.ndcg_at_10;
        totals.recall_at_100 += scored.recall_at_100;
        totals.mrr_at_10 += scored.mrr_at_10;
        let ranked: Vec<_> = result
            .hits
            .iter()
            .map(|hit| (&hit.document.id, hit.score))
            .collect();
        rows.push(
            json!({"id":id,"truncated":result.query_truncated,"metrics":scored,
            "relevant":relevant,"ranked":ranked}),
        );
    }
    let n = selected.len() as f64;
    totals.ndcg_at_10 /= n;
    totals.recall_at_100 /= n;
    totals.mrr_at_10 /= n;
    Ok(json!({"workload":identity(index,&input,&selected,100)?,
        "qrels_sha256":format!("{:x}",Sha256::digest(labels)),
        "mean":totals,"queries":rows}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_gain_discounts_and_misses() {
        let relevant = BTreeSet::from(["a".into(), "b".into()]);
        let m = metrics(["x", "a"].into_iter(), &relevant);
        assert!((m.ndcg_at_10 - 0.38685280723454163).abs() < 1e-12);
        assert_eq!(m.recall_at_100, 0.5);
        assert_eq!(m.mrr_at_10, 0.5);
        let mut ids = vec!["other"; 101];
        ids[99] = "a";
        ids[100] = "b";
        let m = metrics(ids.into_iter(), &relevant);
        assert_eq!((m.ndcg_at_10, m.recall_at_100, m.mrr_at_10), (0., 0.5, 0.));
        let m = metrics(["miss"].into_iter(), &relevant);
        assert_eq!((m.ndcg_at_10, m.recall_at_100, m.mrr_at_10), (0., 0., 0.));
    }

    #[test]
    fn validates_references_and_selects_judged_ids_only() {
        let parse = |rows: &str| {
            judgments(
                &format!("query-id\tcorpus-id\tscore\r\n{rows}"),
                &BTreeSet::from(["doc"]),
            )
        };
        for invalid in [
            "",
            "missing",
            "q\tbad\t1",
            "q\tdoc\t2",
            "q\tdoc\t0",
            "q\tdoc\t1\nq\tdoc\t0",
        ] {
            assert!(parse(invalid).is_err());
        }
        let truth = parse("q\tdoc\t1").unwrap();
        let query = r#"{"_id":"q","text":"one"}"#;
        let extra = r#"{"_id":"extra","text":"two"}"#;
        assert!(queries(extra, Some(&truth)).is_err());
        assert!(queries(&format!("{query}\n{query}"), Some(&truth)).is_err());
        assert_eq!(
            queries(&format!("{extra}\n{query}"), Some(&truth))
                .unwrap()
                .len(),
            1
        );
    }
}
