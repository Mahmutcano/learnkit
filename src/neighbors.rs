//! k-nearest-neighbour models — the `sklearn.neighbors` counterpart.
//!
//! Distances are Euclidean and found by brute force, which is exact and fast
//! enough for small and medium data sets.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::error::{LearnError, Result};
use crate::params::{ParamValue, Params, unknown};
use crate::traits::Estimator;
use crate::validation::{check_n_features, check_x_finite, check_xy, label_index, unique_sorted};

/// How neighbours are weighted in the vote or average.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Weights {
    /// Every neighbour counts the same (default).
    Uniform,
    /// Closer neighbours count more (`1 / distance`). Exact matches win outright.
    Distance,
}

impl Weights {
    fn as_str(self) -> &'static str {
        match self {
            Weights::Uniform => "uniform",
            Weights::Distance => "distance",
        }
    }
    fn parse(s: &str) -> Result<Self> {
        match s {
            "uniform" => Ok(Weights::Uniform),
            "distance" => Ok(Weights::Distance),
            other => Err(LearnError::InvalidParameter(format!(
                "weights must be \"uniform\" or \"distance\", got {other:?}"
            ))),
        }
    }
}

#[derive(Debug, Clone)]
struct Fitted {
    x: Array2<f64>,
    y: Array1<f64>,
    // squared norm of every training row, cached for fast distance computation
    sq: Array1<f64>,
}

/// For every row of `queries`, the indices and weights of its `k` nearest
/// training rows, closest first.
///
/// Candidates are found with the fast `‖a‖² + ‖b‖² − 2a·b` expansion (one matrix
/// product per block of queries); the distances of the chosen neighbours are
/// then recomputed exactly so that weights and exact matches are precise.
fn neighbours(
    train: &Array2<f64>,
    train_sq: &Array1<f64>,
    queries: ArrayView2<'_, f64>,
    k: usize,
    weights: Weights,
) -> Vec<Vec<(usize, f64)>> {
    const BLOCK: usize = 256;
    let k = k.min(train.nrows());
    let mut out = Vec::with_capacity(queries.nrows());
    let mut cand: Vec<(usize, f64)> = Vec::with_capacity(train.nrows());
    for start in (0..queries.nrows()).step_by(BLOCK) {
        let end = (start + BLOCK).min(queries.nrows());
        let q = queries.slice(ndarray::s![start..end, ..]);
        let cross = q.dot(&train.t());
        for (r, qrow) in q.rows().into_iter().enumerate() {
            let q_sq = qrow.dot(&qrow);
            cand.clear();
            cand.extend(
                cross
                    .row(r)
                    .iter()
                    .zip(train_sq)
                    .enumerate()
                    .map(|(i, (&c, &t))| (i, (q_sq + t - 2.0 * c).max(0.0))),
            );
            cand.select_nth_unstable_by(k - 1, |a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
            let mut d: Vec<(usize, f64)> = cand[..k]
                .iter()
                .map(|&(i, _)| {
                    let dist = train
                        .row(i)
                        .iter()
                        .zip(qrow)
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum::<f64>()
                        .sqrt();
                    (i, dist)
                })
                .collect();
            d.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
            out.push(match weights {
                Weights::Uniform => d.into_iter().map(|(i, _)| (i, 1.0)).collect(),
                Weights::Distance if d.iter().any(|&(_, dist)| dist == 0.0) => d
                    .into_iter()
                    .map(|(i, dist)| (i, if dist == 0.0 { 1.0 } else { 0.0 }))
                    .collect(),
                Weights::Distance => d.into_iter().map(|(i, dist)| (i, 1.0 / dist)).collect(),
            });
        }
    }
    out
}

macro_rules! knn_common {
    ($t:ident, $label:literal) => {
        impl Default for $t {
            fn default() -> Self {
                Self::new()
            }
        }

        impl $t {
            /// A model that uses the 5 nearest neighbours with uniform weights.
            pub fn new() -> Self {
                Self {
                    n_neighbors: 5,
                    weights: Weights::Uniform,
                    fitted: None,
                    classes: Vec::new(),
                }
            }

            /// Sets the number of neighbours.
            pub fn n_neighbors(mut self, k: usize) -> Self {
                self.n_neighbors = k;
                self
            }

            /// Sets the weighting scheme.
            pub fn weights(mut self, w: Weights) -> Self {
                self.weights = w;
                self
            }

            fn store(&mut self, x: ArrayView2<'_, f64>, y: ArrayView1<'_, f64>) -> Result<()> {
                if self.n_neighbors == 0 {
                    return Err(LearnError::InvalidParameter(
                        "n_neighbors must be at least 1".into(),
                    ));
                }
                check_xy(x, y, $label)?;
                if self.n_neighbors > x.nrows() {
                    return Err(LearnError::InvalidParameter(format!(
                        "n_neighbors = {} but only {} training samples",
                        self.n_neighbors,
                        x.nrows()
                    )));
                }
                self.fitted = Some(Fitted {
                    x: x.to_owned(),
                    y: y.to_owned(),
                    sq: x.rows().into_iter().map(|r| r.dot(&r)).collect(),
                });
                Ok(())
            }

            fn train(&self, x: ArrayView2<'_, f64>) -> Result<&Fitted> {
                let f = self.fitted.as_ref().ok_or(LearnError::NotFitted($label))?;
                check_x_finite(x, $label)?;
                check_n_features(x, f.x.ncols(), $label)?;
                Ok(f)
            }
        }

        impl Params for $t {
            fn name(&self) -> &'static str {
                $label
            }
            fn get_params(&self) -> Vec<(String, ParamValue)> {
                vec![
                    ("n_neighbors".into(), self.n_neighbors.into()),
                    ("weights".into(), self.weights.as_str().into()),
                ]
            }
            fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
                match name {
                    "n_neighbors" => self.n_neighbors = value.as_usize(name)?,
                    "weights" => self.weights = Weights::parse(value.as_str(name)?)?,
                    _ => return Err(unknown(name, $label)),
                }
                Ok(())
            }
        }
    };
}

/// Classifies by majority vote of the nearest training samples —
/// `sklearn.neighbors.KNeighborsClassifier`.
#[derive(Debug, Clone)]
pub struct KNeighborsClassifier {
    /// Number of neighbours (default `5`).
    pub n_neighbors: usize,
    /// Weighting scheme (default [`Weights::Uniform`]).
    pub weights: Weights,
    fitted: Option<Fitted>,
    classes: Vec<f64>,
}

knn_common!(KNeighborsClassifier, "KNeighborsClassifier");

impl Estimator for KNeighborsClassifier {
    fn fit(&mut self, x: ArrayView2<'_, f64>, y: ArrayView1<'_, f64>) -> Result<()> {
        self.store(x, y)?;
        self.classes = unique_sorted(y);
        Ok(())
    }

    fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        let proba = self.predict_proba(x)?;
        Ok(proba
            .rows()
            .into_iter()
            .map(|r| {
                let mut best = 0;
                for (j, &v) in r.iter().enumerate() {
                    if v > r[best] {
                        best = j;
                    }
                }
                self.classes[best]
            })
            .collect())
    }

    fn predict_proba(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        let f = self.train(x)?;
        let mut out = Array2::<f64>::zeros((x.nrows(), self.classes.len()));
        for (i, nb) in neighbours(&f.x, &f.sq, x, self.n_neighbors, self.weights)
            .into_iter()
            .enumerate()
        {
            for (j, w) in nb {
                let c = label_index(&self.classes, f.y[j]).expect("label seen in fit");
                out[[i, c]] += w;
            }
            let mut row = out.row_mut(i);
            let s = row.sum();
            row /= s;
        }
        Ok(out)
    }

    fn is_classifier(&self) -> bool {
        true
    }

    fn classes(&self) -> Option<&[f64]> {
        self.fitted.as_ref().map(|_| self.classes.as_slice())
    }
}

/// Predicts the (weighted) mean target of the nearest training samples —
/// `sklearn.neighbors.KNeighborsRegressor`.
#[derive(Debug, Clone)]
pub struct KNeighborsRegressor {
    /// Number of neighbours (default `5`).
    pub n_neighbors: usize,
    /// Weighting scheme (default [`Weights::Uniform`]).
    pub weights: Weights,
    fitted: Option<Fitted>,
    // Unused by the regressor; present so both KNN types share one constructor.
    #[allow(dead_code)]
    classes: Vec<f64>,
}

knn_common!(KNeighborsRegressor, "KNeighborsRegressor");

impl Estimator for KNeighborsRegressor {
    fn fit(&mut self, x: ArrayView2<'_, f64>, y: ArrayView1<'_, f64>) -> Result<()> {
        self.store(x, y)
    }

    fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        let f = self.train(x)?;
        Ok(neighbours(&f.x, &f.sq, x, self.n_neighbors, self.weights)
            .into_iter()
            .map(|nb| {
                let wsum: f64 = nb.iter().map(|(_, w)| w).sum();
                nb.iter().map(|&(j, w)| w * f.y[j]).sum::<f64>() / wsum
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    #[test]
    fn classifier_matches_sklearn_docs() {
        // sklearn docs: X = [[0], [1], [2], [3]], y = [0, 0, 1, 1], n_neighbors=3
        let x = array![[0.0], [1.0], [2.0], [3.0]];
        let y = array![0.0, 0.0, 1.0, 1.0];
        let mut m = KNeighborsClassifier::new().n_neighbors(3);
        m.fit(x.view(), y.view()).unwrap();
        assert_eq!(m.predict(array![[1.1]].view()).unwrap(), array![0.0]);
        let p = m.predict_proba(array![[0.9]].view()).unwrap();
        assert_abs_diff_eq!(p, array![[2.0 / 3.0, 1.0 / 3.0]], epsilon = 1e-12);
    }

    #[test]
    fn regressor_matches_sklearn_docs() {
        let x = array![[0.0], [1.0], [2.0], [3.0]];
        let y = array![0.0, 0.0, 1.0, 1.0];
        let mut m = KNeighborsRegressor::new().n_neighbors(2);
        m.fit(x.view(), y.view()).unwrap();
        assert_abs_diff_eq!(m.predict(array![[1.5]].view()).unwrap()[0], 0.5);
    }

    #[test]
    fn distance_weights_exact_match() {
        let x = array![[0.0], [1.0], [2.0]];
        let y = array![10.0, 20.0, 30.0];
        let mut m = KNeighborsRegressor::new()
            .n_neighbors(3)
            .weights(Weights::Distance);
        m.fit(x.view(), y.view()).unwrap();
        assert_eq!(m.predict(array![[1.0]].view()).unwrap()[0], 20.0);
    }

    #[test]
    fn too_many_neighbours() {
        let mut m = KNeighborsClassifier::new();
        assert!(
            m.fit(array![[0.0], [1.0]].view(), array![0.0, 1.0].view())
                .is_err()
        );
    }
}
