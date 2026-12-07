//! Input checks shared by estimators.

use ndarray::{ArrayView1, ArrayView2};

use crate::error::{LearnError, Result};

/// `x` must have at least one row and one column.
pub(crate) fn check_x(x: ArrayView2<'_, f64>, who: &str) -> Result<()> {
    if x.nrows() == 0 {
        return Err(LearnError::EmptyInput(format!("{who} received 0 samples")));
    }
    if x.ncols() == 0 {
        return Err(LearnError::EmptyInput(format!("{who} received 0 features")));
    }
    Ok(())
}

/// `x` must be non-empty and finite.
pub(crate) fn check_x_finite(x: ArrayView2<'_, f64>, who: &str) -> Result<()> {
    check_x(x, who)?;
    if x.iter().any(|v| !v.is_finite()) {
        return Err(LearnError::NonFinite(format!(
            "{who}: X contains NaN or infinity (use SimpleImputer first)"
        )));
    }
    Ok(())
}

/// `x` and `y` must be non-empty, finite and have the same number of rows.
pub(crate) fn check_xy(x: ArrayView2<'_, f64>, y: ArrayView1<'_, f64>, who: &str) -> Result<()> {
    check_x_finite(x, who)?;
    if x.nrows() != y.len() {
        return Err(LearnError::ShapeMismatch(format!(
            "{who}: X has {} rows but y has {} values",
            x.nrows(),
            y.len()
        )));
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(LearnError::NonFinite(format!(
            "{who}: y contains NaN or infinity"
        )));
    }
    Ok(())
}

/// The number of columns in `x` must match what was seen during `fit`.
pub(crate) fn check_n_features(x: ArrayView2<'_, f64>, expected: usize, who: &str) -> Result<()> {
    if x.ncols() != expected {
        return Err(LearnError::ShapeMismatch(format!(
            "{who} was fitted with {expected} features but X has {}",
            x.ncols()
        )));
    }
    Ok(())
}

/// Two vectors of labels/values must be the same, non-zero length.
pub(crate) fn check_same_len(
    a: ArrayView1<'_, f64>,
    b: ArrayView1<'_, f64>,
    who: &str,
) -> Result<()> {
    if a.is_empty() {
        return Err(LearnError::EmptyInput(format!(
            "{who} received empty arrays"
        )));
    }
    if a.len() != b.len() {
        return Err(LearnError::ShapeMismatch(format!(
            "{who}: y_true has {} values but y_pred has {}",
            a.len(),
            b.len()
        )));
    }
    Ok(())
}

/// Sorted distinct values of `y`.
pub(crate) fn unique_sorted(y: ArrayView1<'_, f64>) -> Vec<f64> {
    let mut v: Vec<f64> = y.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    v.dedup();
    v
}

/// Index of `value` in a sorted slice of labels.
pub(crate) fn label_index(labels: &[f64], value: f64) -> Option<usize> {
    labels.binary_search_by(|p| p.total_cmp(&value)).ok()
}
