//! Small dense linear-algebra helpers, written in pure Rust so the crate
//! needs no BLAS/LAPACK installation.

use ndarray::{Array1, Array2};

use crate::error::{LearnError, Result};

/// Solves `A x = b` for a symmetric positive (semi-)definite `A` using a
/// Cholesky factorisation. If `A` is singular, a growing ridge (`jitter · I`)
/// is added until the factorisation succeeds.
pub(crate) fn solve_spd(a: &Array2<f64>, b: &Array1<f64>) -> Result<Array1<f64>> {
    let n = a.nrows();
    debug_assert_eq!(n, a.ncols());
    debug_assert_eq!(n, b.len());

    let scale = (0..n)
        .map(|i| a[[i, i]].abs())
        .fold(0.0_f64, f64::max)
        .max(1.0);
    let mut jitter = 0.0;
    for _ in 0..10 {
        if let Some(l) = cholesky(a, jitter) {
            return Ok(cholesky_solve(&l, b));
        }
        jitter = if jitter == 0.0 {
            scale * 1e-12
        } else {
            jitter * 100.0
        };
    }
    Err(LearnError::Numerical(
        "matrix is not positive definite, even after regularisation".into(),
    ))
}

/// Lower-triangular `L` with `L Lᵀ = A + jitter·I`, or `None` if not positive definite.
fn cholesky(a: &Array2<f64>, jitter: f64) -> Option<Array2<f64>> {
    let n = a.nrows();
    let mut l = Array2::<f64>::zeros((n, n));
    for j in 0..n {
        let mut d = a[[j, j]] + jitter;
        for k in 0..j {
            d -= l[[j, k]] * l[[j, k]];
        }
        if !d.is_finite() || d <= 0.0 {
            return None;
        }
        let d = d.sqrt();
        l[[j, j]] = d;
        for i in (j + 1)..n {
            let mut s = a[[i, j]];
            for k in 0..j {
                s -= l[[i, k]] * l[[j, k]];
            }
            l[[i, j]] = s / d;
        }
    }
    Some(l)
}

fn cholesky_solve(l: &Array2<f64>, b: &Array1<f64>) -> Array1<f64> {
    let n = l.nrows();
    // Forward: L z = b
    let mut z = Array1::<f64>::zeros(n);
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[[i, k]] * z[k];
        }
        z[i] = s / l[[i, i]];
    }
    // Backward: Lᵀ x = z
    let mut x = Array1::<f64>::zeros(n);
    for i in (0..n).rev() {
        let mut s = z[i];
        for k in (i + 1)..n {
            s -= l[[k, i]] * x[k];
        }
        x[i] = s / l[[i, i]];
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    #[test]
    fn solves_spd_system() {
        let a = array![[4.0, 2.0], [2.0, 3.0]];
        let b = array![2.0, 1.0];
        let x = solve_spd(&a, &b).unwrap();
        let back = a.dot(&x);
        assert_abs_diff_eq!(back[0], 2.0, epsilon = 1e-10);
        assert_abs_diff_eq!(back[1], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn singular_matrix_is_regularised() {
        let a = array![[1.0, 1.0], [1.0, 1.0]];
        let b = array![2.0, 2.0];
        let x = solve_spd(&a, &b).unwrap();
        assert!(x.iter().all(|v| v.is_finite()));
        assert_abs_diff_eq!(x[0] + x[1], 2.0, epsilon = 1e-6);
    }
}
