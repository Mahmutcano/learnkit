use ndarray::ArrayView1;

use crate::error::Result;
use crate::validation::check_same_len;

/// Mean of squared errors — `sklearn.metrics.mean_squared_error`.
pub fn mean_squared_error(y_true: ArrayView1<'_, f64>, y_pred: ArrayView1<'_, f64>) -> Result<f64> {
    check_same_len(y_true, y_pred, "mean_squared_error")?;
    Ok(y_true
        .iter()
        .zip(y_pred)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        / y_true.len() as f64)
}

/// Square root of [`mean_squared_error`] — `sklearn.metrics.root_mean_squared_error`.
pub fn root_mean_squared_error(
    y_true: ArrayView1<'_, f64>,
    y_pred: ArrayView1<'_, f64>,
) -> Result<f64> {
    mean_squared_error(y_true, y_pred).map(f64::sqrt)
}

/// Mean of absolute errors — `sklearn.metrics.mean_absolute_error`.
pub fn mean_absolute_error(
    y_true: ArrayView1<'_, f64>,
    y_pred: ArrayView1<'_, f64>,
) -> Result<f64> {
    check_same_len(y_true, y_pred, "mean_absolute_error")?;
    Ok(y_true
        .iter()
        .zip(y_pred)
        .map(|(a, b)| (a - b).abs())
        .sum::<f64>()
        / y_true.len() as f64)
}

/// Coefficient of determination R² — `sklearn.metrics.r2_score`.
///
/// 1.0 is a perfect fit; it can be negative for models worse than predicting the
/// mean. If `y_true` is constant, returns 1.0 for a perfect prediction and 0.0
/// otherwise (as scikit-learn does).
pub fn r2_score(y_true: ArrayView1<'_, f64>, y_pred: ArrayView1<'_, f64>) -> Result<f64> {
    check_same_len(y_true, y_pred, "r2_score")?;
    let mean = y_true.mean().expect("non-empty");
    let ss_res: f64 = y_true
        .iter()
        .zip(y_pred)
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    let ss_tot: f64 = y_true.iter().map(|a| (a - mean) * (a - mean)).sum();
    if ss_tot == 0.0 {
        return Ok(if ss_res == 0.0 { 1.0 } else { 0.0 });
    }
    Ok(1.0 - ss_res / ss_tot)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    #[test]
    fn sklearn_doc_values() {
        let t = array![3.0, -0.5, 2.0, 7.0];
        let p = array![2.5, 0.0, 2.0, 8.0];
        assert_abs_diff_eq!(mean_squared_error(t.view(), p.view()).unwrap(), 0.375);
        assert_abs_diff_eq!(mean_absolute_error(t.view(), p.view()).unwrap(), 0.5);
        assert_abs_diff_eq!(
            r2_score(t.view(), p.view()).unwrap(),
            0.9486081370449679,
            epsilon = 1e-12
        );
        assert_abs_diff_eq!(
            root_mean_squared_error(t.view(), p.view()).unwrap(),
            0.375_f64.sqrt()
        );
    }

    #[test]
    fn errors() {
        assert!(r2_score(array![1.0].view(), array![1.0, 2.0].view()).is_err());
        assert!(mean_squared_error(array![].view(), array![].view()).is_err());
    }
}
