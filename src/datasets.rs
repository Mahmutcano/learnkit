//! Synthetic data generators for examples and tests — the
//! `sklearn.datasets.make_*` counterparts.

use ndarray::{Array1, Array2};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn rng(seed: Option<u64>) -> StdRng {
    match seed {
        Some(s) => StdRng::seed_from_u64(s),
        None => StdRng::from_os_rng(),
    }
}

/// One standard-normal draw (Box–Muller).
fn normal(r: &mut StdRng) -> f64 {
    let u1: f64 = r.random::<f64>().max(f64::MIN_POSITIVE);
    let u2: f64 = r.random();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Gaussian clusters for classification — `sklearn.datasets.make_blobs`.
///
/// Returns `(X, y)` with `n_samples` rows spread as evenly as possible over
/// `centers` clusters. Cluster centres are drawn uniformly from `[-10, 10]`;
/// labels are `0.0, 1.0, …`.
pub fn make_blobs(
    n_samples: usize,
    n_features: usize,
    centers: usize,
    cluster_std: f64,
    seed: Option<u64>,
) -> (Array2<f64>, Array1<f64>) {
    assert!(centers > 0, "make_blobs needs at least one centre");
    let mut r = rng(seed);
    let centre: Vec<Vec<f64>> = (0..centers)
        .map(|_| {
            (0..n_features)
                .map(|_| r.random_range(-10.0..10.0))
                .collect()
        })
        .collect();
    let mut x = Array2::<f64>::zeros((n_samples, n_features));
    let mut y = Array1::<f64>::zeros(n_samples);
    for i in 0..n_samples {
        let c = i % centers;
        y[i] = c as f64;
        for j in 0..n_features {
            x[[i, j]] = centre[c][j] + cluster_std * normal(&mut r);
        }
    }
    (x, y)
}

/// A random linear regression problem — `sklearn.datasets.make_regression`.
///
/// Features are standard normal; the target is a random linear combination
/// (weights in `[0, 100)`) plus Gaussian noise with standard deviation `noise`.
pub fn make_regression(
    n_samples: usize,
    n_features: usize,
    noise: f64,
    seed: Option<u64>,
) -> (Array2<f64>, Array1<f64>) {
    let mut r = rng(seed);
    let x = Array2::from_shape_simple_fn((n_samples, n_features), || normal(&mut r));
    let w = Array1::from_shape_simple_fn(n_features, || r.random_range(0.0..100.0));
    let mut y = x.dot(&w);
    y.mapv_inplace(|v| v + noise * normal(&mut r));
    (x, y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_and_reproducibility() {
        let (x, y) = make_blobs(10, 3, 2, 1.0, Some(1));
        assert_eq!(x.dim(), (10, 3));
        assert_eq!(y.iter().filter(|&&v| v == 1.0).count(), 5);
        let (x2, _) = make_blobs(10, 3, 2, 1.0, Some(1));
        assert_eq!(x, x2);
        let (x, y) = make_regression(7, 2, 0.0, Some(3));
        assert_eq!((x.nrows(), y.len()), (7, 7));
    }
}
