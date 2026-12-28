//! Optional CPU and memory experiment only. No corpus, model, or relevance labels.
use super::*;
use crate::DIM;
use Scorer::{Interleaved, Reference};

#[test]
#[ignore = "100K release benchmark, requires macOS ps"]
fn synthetic_100k() -> Result<()> {
    const N: usize = 100_000;
    const SEED: u64 = 0x5c1fac7;
    let mut state = SEED;
    let mut next = || {
        let values: [f32; DIM] = std::array::from_fn(|_| {
            // xorshift64, upper 24 bits mapped to [-1, 1).
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / 8_388_608.0 - 1.0
        });
        UnitVector::normalize(&values)
    };
    let mut store = VectorStore::with_rows(N)?;
    let mut docs = Vec::with_capacity(N);
    for i in 0..N {
        store.push(&next()?);
        docs.push(Document {
            id: i.to_string(),
            title: String::new(),
            content: String::new(),
            url: None,
            metadata: None,
        });
    }
    let queries = (0..64).map(|_| next()).collect::<Result<Vec<_>>>()?;
    for query in &queries {
        let a = store.rank(&docs, query, K, Reference, || {})?;
        let b = store.rank(&docs, query, K, Interleaved, || {})?;
        assert_eq!(a.len(), K);
        assert_eq!(b.len(), K);
        for (x, y) in a.iter().zip(b) {
            assert_eq!(x.document.id, y.document.id);
            assert_eq!(x.score.to_bits(), y.score.to_bits());
        }
    }
    let ids: Queries = (0..queries.len())
        .map(|i| (format!("{i:02}"), String::new()))
        .collect();
    let mut runs = Vec::new();
    for scorer in [Reference, Interleaved, Interleaved, Reference].repeat(2) {
        let vector = profile(&ids, |i, _| time_vector(&store, &docs, &queries[i], scorer))?;
        runs.push(json!({"scorer":scorer,"vector":vector}));
    }
    println!(
        "{}",
        json!({"seed":SEED,"documents":N,"dimension":DIM,"queries":queries.len(),
        "k":K,"vector_capacity_bytes":store.capacity_bytes(),"runs":runs})
    );
    Ok(())
}
