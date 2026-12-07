use ndarray::{Array1, Array2, ArrayView2, Axis};

use crate::error::{LearnError, Result};
use crate::params::{ParamValue, Params, unknown};
use crate::traits::Transformer;
use crate::validation::{check_n_features, check_x_finite};

/// Standardises each feature to zero mean and unit variance.
///
/// Same as `sklearn.preprocessing.StandardScaler`: the standard deviation uses
/// `n` (not `n - 1`), and constant features are left unscaled.
///
/// ```
/// use learnkit::prelude::*;
/// use ndarray::array;
///
/// let x = array![[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]];
/// let mut scaler = StandardScaler::new();
/// let z = scaler.fit_transform(x.view()).unwrap();
/// assert!((z[[0, 0]] + 1.2247).abs() < 1e-3);
/// ```
#[derive(Debug, Clone)]
pub struct StandardScaler {
    /// Subtract the mean (default `true`).
    pub with_mean: bool,
    /// Divide by the standard deviation (default `true`).
    pub with_std: bool,
    mean: Option<Array1<f64>>,
    scale: Option<Array1<f64>>,
}

impl Default for StandardScaler {
    fn default() -> Self {
        Self::new()
    }
}

impl StandardScaler {
    /// A scaler that centres and scales.
    pub fn new() -> Self {
        Self {
            with_mean: true,
            with_std: true,
            mean: None,
            scale: None,
        }
    }

    /// Turns centring on or off.
    pub fn with_mean(mut self, on: bool) -> Self {
        self.with_mean = on;
        self
    }

    /// Turns scaling on or off.
    pub fn with_std(mut self, on: bool) -> Self {
        self.with_std = on;
        self
    }

    /// Per-feature means learned by `fit`.
    pub fn mean(&self) -> Option<&Array1<f64>> {
        self.mean.as_ref()
    }

    /// Per-feature scale (standard deviation, or 1 for constant features).
    pub fn scale(&self) -> Option<&Array1<f64>> {
        self.scale.as_ref()
    }

    fn fitted(&self) -> Result<(&Array1<f64>, &Array1<f64>)> {
        match (&self.mean, &self.scale) {
            (Some(m), Some(s)) => Ok((m, s)),
            _ => Err(LearnError::NotFitted("StandardScaler")),
        }
    }
}

impl Params for StandardScaler {
    fn name(&self) -> &'static str {
        "StandardScaler"
    }
    fn get_params(&self) -> Vec<(String, ParamValue)> {
        vec![
            ("with_mean".into(), self.with_mean.into()),
            ("with_std".into(), self.with_std.into()),
        ]
    }
    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        match name {
            "with_mean" => self.with_mean = value.as_bool(name)?,
            "with_std" => self.with_std = value.as_bool(name)?,
            _ => return Err(unknown(name, self.name())),
        }
        Ok(())
    }
}

impl Transformer for StandardScaler {
    fn fit(&mut self, x: ArrayView2<'_, f64>) -> Result<()> {
        check_x_finite(x, "StandardScaler")?;
        let mean = x.mean_axis(Axis(0)).expect("non-empty");
        let std = x.std_axis(Axis(0), 0.0);
        let scale = std.mapv(|s| if s > f64::EPSILON { s } else { 1.0 });
        self.mean = Some(if self.with_mean {
            mean
        } else {
            Array1::zeros(x.ncols())
        });
        self.scale = Some(if self.with_std {
            scale
        } else {
            Array1::ones(x.ncols())
        });
        Ok(())
    }

    fn transform(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        let (mean, scale) = self.fitted()?;
        check_n_features(x, mean.len(), "StandardScaler")?;
        Ok((&x - mean) / scale)
    }

    fn inverse_transform(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        let (mean, scale) = self.fitted()?;
        check_n_features(x, mean.len(), "StandardScaler")?;
        Ok(&x * scale + mean)
    }
}

/// Rescales each feature to a range, `[0, 1]` by default.
///
/// Same as `sklearn.preprocessing.MinMaxScaler`. Constant features map to the
/// lower end of the range.
#[derive(Debug, Clone)]
pub struct MinMaxScaler {
    /// Lower end of the output range.
    pub min: f64,
    /// Upper end of the output range.
    pub max: f64,
    data_min: Option<Array1<f64>>,
    data_range: Option<Array1<f64>>,
}

impl Default for MinMaxScaler {
    fn default() -> Self {
        Self::new()
    }
}

impl MinMaxScaler {
    /// A scaler to `[0, 1]`.
    pub fn new() -> Self {
        Self {
            min: 0.0,
            max: 1.0,
            data_min: None,
            data_range: None,
        }
    }

    /// Sets the output range.
    pub fn feature_range(mut self, min: f64, max: f64) -> Self {
        self.min = min;
        self.max = max;
        self
    }

    fn fitted(&self) -> Result<(&Array1<f64>, &Array1<f64>)> {
        match (&self.data_min, &self.data_range) {
            (Some(m), Some(r)) => Ok((m, r)),
            _ => Err(LearnError::NotFitted("MinMaxScaler")),
        }
    }
}

impl Params for MinMaxScaler {
    fn name(&self) -> &'static str {
        "MinMaxScaler"
    }
    fn get_params(&self) -> Vec<(String, ParamValue)> {
        vec![
            ("min".into(), self.min.into()),
            ("max".into(), self.max.into()),
        ]
    }
    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        match name {
            "min" => self.min = value.as_f64(name)?,
            "max" => self.max = value.as_f64(name)?,
            _ => return Err(unknown(name, self.name())),
        }
        Ok(())
    }
}

impl Transformer for MinMaxScaler {
    fn fit(&mut self, x: ArrayView2<'_, f64>) -> Result<()> {
        if self.min.is_nan() || self.max.is_nan() || self.min >= self.max {
            return Err(LearnError::InvalidParameter(format!(
                "MinMaxScaler range must satisfy min < max, got ({}, {})",
                self.min, self.max
            )));
        }
        check_x_finite(x, "MinMaxScaler")?;
        let lo = x.fold_axis(Axis(0), f64::INFINITY, |a, &b| a.min(b));
        let hi = x.fold_axis(Axis(0), f64::NEG_INFINITY, |a, &b| a.max(b));
        let range = (&hi - &lo).mapv(|r| if r > f64::EPSILON { r } else { 1.0 });
        self.data_min = Some(lo);
        self.data_range = Some(range);
        Ok(())
    }

    fn transform(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        let (lo, range) = self.fitted()?;
        check_n_features(x, lo.len(), "MinMaxScaler")?;
        Ok((&x - lo) / range * (self.max - self.min) + self.min)
    }

    fn inverse_transform(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        let (lo, range) = self.fitted()?;
        check_n_features(x, lo.len(), "MinMaxScaler")?;
        Ok((&x - self.min) / (self.max - self.min) * range + lo)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    #[test]
    fn standard_scaler_matches_sklearn() {
        // sklearn: StandardScaler().fit_transform([[0, 0], [0, 0], [1, 1], [1, 1]])
        let x = array![[0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0]];
        let mut s = StandardScaler::new();
        let z = s.fit_transform(x.view()).unwrap();
        assert_abs_diff_eq!(
            z,
            array![[-1.0, -1.0], [-1.0, -1.0], [1.0, 1.0], [1.0, 1.0]],
            epsilon = 1e-12
        );
        let back = s.inverse_transform(z.view()).unwrap();
        assert_abs_diff_eq!(back, x, epsilon = 1e-12);
    }

    #[test]
    fn standard_scaler_constant_column() {
        let x = array![[5.0, 1.0], [5.0, 2.0]];
        let z = StandardScaler::new().fit_transform(x.view()).unwrap();
        assert_abs_diff_eq!(z.column(0).to_owned(), array![0.0, 0.0]);
    }

    #[test]
    fn standard_scaler_not_fitted_and_shape() {
        let s = StandardScaler::new();
        assert_eq!(
            s.transform(array![[1.0]].view()),
            Err(LearnError::NotFitted("StandardScaler"))
        );
        let mut s = StandardScaler::new();
        s.fit(array![[1.0, 2.0]].view()).unwrap();
        assert!(matches!(
            s.transform(array![[1.0]].view()),
            Err(LearnError::ShapeMismatch(_))
        ));
    }

    #[test]
    fn minmax_scaler() {
        let x = array![[-1.0, 2.0], [-0.5, 6.0], [0.0, 10.0], [1.0, 18.0]];
        let mut s = MinMaxScaler::new();
        let z = s.fit_transform(x.view()).unwrap();
        // sklearn docs example output
        let expected = array![[0.0, 0.0], [0.25, 0.25], [0.5, 0.5], [1.0, 1.0]];
        assert_abs_diff_eq!(z, expected, epsilon = 1e-12);
        let back = s.inverse_transform(z.view()).unwrap();
        assert_abs_diff_eq!(back, x, epsilon = 1e-12);

        let z2 = MinMaxScaler::new()
            .feature_range(-1.0, 1.0)
            .fit_transform(x.view())
            .unwrap();
        assert_abs_diff_eq!(z2[[0, 0]], -1.0);
        assert_abs_diff_eq!(z2[[3, 1]], 1.0);
    }

    #[test]
    fn rejects_nan() {
        let x = array![[f64::NAN, 1.0]];
        assert!(matches!(
            StandardScaler::new().fit(x.view()),
            Err(LearnError::NonFinite(_))
        ));
    }
}
