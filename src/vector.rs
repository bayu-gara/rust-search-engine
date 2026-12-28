use crate::{Document, Error, Result};

pub const DIM: usize = 384;

/// Both scorers visit every row and share the same full sort.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Scorer {
    Reference,
    #[default]
    Interleaved,
}

fn norm(row: &[f32]) -> f64 {
    row.iter()
        .map(|&x| f64::from(x).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// Checked once on construction. No mutable access to validated components.
#[derive(Debug)]
pub struct UnitVector([f32; DIM]);

impl UnitVector {
    pub fn new(row: &[f32]) -> Result<Self> {
        let values = row
            .try_into()
            .map_err(|_| Error::Vector("expected 384 components"))?;
        let length = norm(row);
        if !length.is_finite() || (length - 1.0).abs() > 1e-5 {
            return Err(Error::Vector("expected finite unit norm"));
        }
        Ok(Self(values))
    }

    pub(crate) fn normalize(cls: &[f32]) -> Result<Self> {
        let length = norm(cls);
        if cls.len() != DIM || !length.is_finite() || length == 0.0 {
            return Err(Error::Vector("invalid CLS shape or norm"));
        }
        let values: [f32; DIM] = std::array::from_fn(|i| (f64::from(cls[i]) / length) as f32);
        Self::new(&values)
    }

    pub fn values(&self) -> &[f32; DIM] {
        &self.0
    }
}

#[derive(Debug, PartialEq)]
pub(crate) struct VectorStore(Vec<f32>);

impl VectorStore {
    pub fn with_rows(rows: usize) -> Result<Self> {
        let count = rows
            .checked_mul(DIM)
            .ok_or(Error::Vector("row count overflow"))?;
        let mut data = Vec::new();
        data.try_reserve_exact(count)
            .map_err(|_| Error::Vector("cannot allocate vector store"))?;
        Ok(Self(data))
    }

    pub fn push(&mut self, vector: &UnitVector) {
        self.0.extend_from_slice(vector.values());
    }

    fn rows(&self) -> &[[f32; DIM]] {
        // Only UnitVector values can be appended, so there is no partial row.
        self.0.as_chunks::<DIM>().0
    }

    pub fn row(&self, index: usize) -> Option<&[f32]> {
        self.rows().get(index).map(|row| row.as_slice())
    }

    pub fn capacity_bytes(&self) -> usize {
        self.0.capacity() * size_of::<f32>()
    }

    /// The benchmark observes the boundary between scoring and selection.
    pub fn rank<'a>(
        &self,
        docs: &'a [Document],
        query: &UnitVector,
        k: usize,
        scorer: Scorer,
        scored: impl FnOnce(),
    ) -> Result<Vec<Hit<'a>>> {
        validate_k(k)?;
        if docs.len() != self.rows().len() {
            return Err(Error::Vector("document and vector counts differ"));
        }
        let mut hits = Vec::with_capacity(docs.len());
        if scorer == Scorer::Interleaved {
            for [a, b, c, d] in self.rows().as_chunks::<4>().0 {
                // One dependency chain per document. No reassociation across dimensions.
                let mut sums = [0.0_f64; 4];
                for (i, &component) in query.values().iter().enumerate() {
                    let q = f64::from(component);
                    sums[0] += f64::from(a[i]) * q;
                    sums[1] += f64::from(b[i]) * q;
                    sums[2] += f64::from(c[i]) * q;
                    sums[3] += f64::from(d[i]) * q;
                }
                for score in sums {
                    if !score.is_finite() {
                        return Err(Error::Vector("non-finite similarity"));
                    }
                    hits.push(Hit {
                        document: &docs[hits.len()],
                        score,
                    });
                }
            }
        }
        // The original scalar loop scores all reference rows or the final 0–3 rows.
        let start = hits.len();
        for (document, row) in docs[start..].iter().zip(&self.rows()[start..]) {
            let mut score = 0.0_f64;
            for (&x, &y) in row.iter().zip(query.values()) {
                score += f64::from(x) * f64::from(y);
            }
            if !score.is_finite() {
                return Err(Error::Vector("non-finite similarity"));
            }
            hits.push(Hit { document, score });
        }
        scored();
        // Signed zeros tie. The secondary key is the original UTF-8 ID, never row order.
        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .expect("finite scores")
                .then_with(|| a.document.id.cmp(&b.document.id))
        });
        hits.truncate(k);
        Ok(hits)
    }
}

pub(crate) fn validate_k(k: usize) -> Result<()> {
    if !(1..=100).contains(&k) {
        return Err(Error::InvalidK(k));
    }
    Ok(())
}

#[derive(Debug, serde::Serialize)]
pub struct Hit<'a> {
    #[serde(flatten)]
    pub document: &'a Document,
    pub score: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiling_boundary_preserves_exact_ranking() {
        let docs = (0..12)
            .rev()
            .map(|n| Document {
                id: n.to_string(),
                title: String::new(),
                content: "content".into(),
                url: None,
                metadata: None,
            })
            .collect::<Vec<_>>();
        let query = UnitVector::normalize(&[1.; DIM]).unwrap();
        let mut store = VectorStore::with_rows(docs.len()).unwrap();
        for _ in &docs {
            store.push(&query);
        }
        let mut calls = 0;
        let profiled = store
            .rank(&docs, &query, 10, Scorer::Interleaved, || calls += 1)
            .unwrap();
        let reference = store
            .rank(&docs, &query, 10, Scorer::Reference, || {})
            .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(profiled.len(), 10);
        for (a, b) in profiled.iter().zip(reference) {
            assert_eq!((&a.document.id, a.score), (&b.document.id, b.score));
        }
    }

    #[test]
    fn interleaving_preserves_signed_scores_and_every_tail_length() {
        let mut docs = Vec::new();
        let mut store = VectorStore::with_rows(15).unwrap();
        let query =
            UnitVector::normalize(&std::array::from_fn::<_, DIM, _>(|i| (i % 13) as f32 - 6.))
                .unwrap();
        for n in 0..15 {
            let mut values = [0.; DIM];
            for (i, x) in values.iter_mut().enumerate() {
                *x = ((i * (n + 1) + n) % 23) as f32 - 11.;
            }
            store.push(&UnitVector::normalize(&values).unwrap());
            docs.push(Document {
                id: n.to_string(),
                title: String::new(),
                content: "text".into(),
                url: None,
                metadata: None,
            });
            for k in [1, 3, 10, 100] {
                let rank = |scorer| store.rank(&docs, &query, k, scorer, || {}).unwrap();
                let reference = rank(Scorer::Reference);
                let actual = rank(Scorer::Interleaved);
                assert_eq!(reference.len(), actual.len());
                for (a, b) in reference.iter().zip(actual) {
                    assert_eq!(a.document.id, b.document.id);
                    assert_eq!(a.score.to_bits(), b.score.to_bits());
                }
            }
        }
    }

    #[test]
    fn reject_invalid_output() {
        for x in [0., f32::NAN, f32::INFINITY] {
            assert!(UnitVector::normalize(&[x; DIM]).is_err());
            assert!(UnitVector::new(&[x; DIM]).is_err());
        }
        assert!(UnitVector::normalize(&[1.; DIM - 1]).is_err());
        assert!(UnitVector::new(&[1.; DIM]).is_err());
        assert!(UnitVector::new(&[1.]).is_err());
        assert!(VectorStore::with_rows(usize::MAX).is_err());
    }
}
