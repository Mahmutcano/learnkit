use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

use crate::error::{LearnError, Result};
use crate::linalg::solve_spd;
use crate::params::{ParamValue, Params, unknown};
use crate::traits::Estimator;
use crate::validation::{check_n_features, check_x_finite, check_xy};

/// Least-squares fit of `y ≈ X·w + b` with an L2 penalty `alpha·‖w‖²`.
/// The intercept is never penalised.
fn fit_ridge(
    x: ArrayView2<'_, f64>,
    y: ArrayView1<'_, f64>,
    alpha: f64,
    fit_intercept: bool,
) -> Result<(Array1<f64>, f64)> {
    let (x_mean, y_mean) = if fit_intercept {
        (
            x.mean_axis(Axis(0)).expect("non-empty"),
            y.mean().expect("non-empty"),
        )
    } else {
        (Array1::zeros(x.ncols()), 0.0)
    };
    let xc = &x - &x_mean;
    let yc = &y - y_mean;
    let mut gram: Array2<f64> = xc.t().dot(&xc);
    for i in 0..gram.nrows() {
        gram[[i, i]] += alpha;
    }
    let rhs = xc.t().dot(&yc);
    let coef = solve_spd(&gram, &rhs)?;
    let intercept = if fit_intercept {
        y_mean - x_mean.dot(&coef)
    } else {
        0.0
    };
    Ok((coef, intercept))
}

macro_rules! linear_predict {
    ($self:ident, $x:ident, $who:literal) => {{
        let coef = $self.coef.as_ref().ok_or(LearnError::NotFitted($who))?;
        check_x_finite($x, $who)?;
        check_n_features($x, coef.len(), $who)?;
        Ok($x.dot(coef) + $self.intercept)
    }};
}

/// Ordinary least squares — `sklearn.linear_model.LinearRegression`.
///
/// Solved in closed form. If features are perfectly collinear, a tiny ridge is
/// added automatically so a solution is still returned.
#[derive(Debug, Clone)]
pub struct LinearRegression {
    /// Fit an intercept term (default `true`).
    pub fit_intercept: bool,
    coef: Option<Array1<f64>>,
    intercept: f64,
}

impl Default for LinearRegression {
    fn default() -> Self {
        Self::new()
    }
}

impl LinearRegression {
    /// A model with an intercept.
    pub fn new() -> Self {
        Self {
            fit_intercept: true,
            coef: None,
            intercept: 0.0,
        }
    }

    /// Turns the intercept on or off.
    pub fn fit_intercept(mut self, on: bool) -> Self {
        self.fit_intercept = on;
        self
    }

    /// Learned weights, one per feature.
    pub fn coef(&self) -> Option<&Array1<f64>> {
        self.coef.as_ref()
    }

    /// Learned intercept (0 if `fit_intercept` is off).
    pub fn intercept(&self) -> f64 {
        self.intercept
    }
}

impl Params for LinearRegression {
    fn name(&self) -> &'static str {
        "LinearRegression"
    }
    fn get_params(&self) -> Vec<(String, ParamValue)> {
        vec![("fit_intercept".into(), self.fit_intercept.into())]
    }
    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        match name {
            "fit_intercept" => self.fit_intercept = value.as_bool(name)?,
            _ => return Err(unknown(name, self.name())),
        }
        Ok(())
    }
}

impl Estimator for LinearRegression {
    fn fit(&mut self, x: ArrayView2<'_, f64>, y: ArrayView1<'_, f64>) -> Result<()> {
        check_xy(x, y, "LinearRegression")?;
        let (c, b) = fit_ridge(x, y, 0.0, self.fit_intercept)?;
        self.coef = Some(c);
        self.intercept = b;
        Ok(())
    }

    fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        linear_predict!(self, x, "LinearRegression")
    }
}

/// Least squares with an L2 penalty — `sklearn.linear_model.Ridge`.
///
/// Minimises `‖y − Xw − b‖² + alpha·‖w‖²`.
#[derive(Debug, Clone)]
pub struct Ridge {
    /// Regularisation strength (default `1.0`). Must be ≥ 0.
    pub alpha: f64,
    /// Fit an intercept term (default `true`).
    pub fit_intercept: bool,
    coef: Option<Array1<f64>>,
    intercept: f64,
}

impl Default for Ridge {
    fn default() -> Self {
        Self::new()
    }
}

impl Ridge {
    /// A ridge model with `alpha = 1.0`.
    pub fn new() -> Self {
        Self {
            alpha: 1.0,
            fit_intercept: true,
            coef: None,
            intercept: 0.0,
        }
    }

    /// Sets the regularisation strength.
    pub fn alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// Turns the intercept on or off.
    pub fn fit_intercept(mut self, on: bool) -> Self {
        self.fit_intercept = on;
        self
    }

    /// Learned weights, one per feature.
    pub fn coef(&self) -> Option<&Array1<f64>> {
        self.coef.as_ref()
    }

    /// Learned intercept.
    pub fn intercept(&self) -> f64 {
        self.intercept
    }
}

impl Params for Ridge {
    fn name(&self) -> &'static str {
        "Ridge"
    }
    fn get_params(&self) -> Vec<(String, ParamValue)> {
        vec![
            ("alpha".into(), self.alpha.into()),
            ("fit_intercept".into(), self.fit_intercept.into()),
        ]
    }
    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        match name {
            "alpha" => self.alpha = value.as_f64(name)?,
            "fit_intercept" => self.fit_intercept = value.as_bool(name)?,
            _ => return Err(unknown(name, self.name())),
        }
        Ok(())
    }
}

impl Estimator for Ridge {
    fn fit(&mut self, x: ArrayView2<'_, f64>, y: ArrayView1<'_, f64>) -> Result<()> {
        if !self.alpha.is_finite() || self.alpha < 0.0 {
            return Err(LearnError::InvalidParameter(format!(
                "Ridge alpha must be a finite number ≥ 0, got {}",
                self.alpha
            )));
        }
        check_xy(x, y, "Ridge")?;
        let (c, b) = fit_ridge(x, y, self.alpha, self.fit_intercept)?;
        self.coef = Some(c);
        self.intercept = b;
        Ok(())
    }

    fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        linear_predict!(self, x, "Ridge")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    #[test]
    fn ols_recovers_exact_line() {
        let x = array![[1.0, 1.0], [1.0, 2.0], [2.0, 2.0], [2.0, 3.0]];
        let y = x.dot(&array![1.0, 2.0]) + 3.0;
        let mut m = LinearRegression::new();
        m.fit(x.view(), y.view()).unwrap();
        assert_abs_diff_eq!(m.coef().unwrap(), &array![1.0, 2.0], epsilon = 1e-9);
        assert_abs_diff_eq!(m.intercept(), 3.0, epsilon = 1e-9);
        assert_abs_diff_eq!(
            m.predict(array![[3.0, 5.0]].view()).unwrap()[0],
            16.0,
            epsilon = 1e-9
        );
    }

    #[test]
    fn ridge_matches_sklearn() {
        // sklearn.linear_model.Ridge(alpha=1.0).fit(X, y) with
        // X = [[0, 0], [0, 0], [1, 1]], y = [0, .1, 1]
        // coef_ = [0.27142857, 0.27142857], intercept_ = 0.18571429
        let x = array![[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]];
        let y = array![0.0, 0.1, 1.0];
        let mut m = Ridge::new();
        m.fit(x.view(), y.view()).unwrap();
        assert_abs_diff_eq!(
            m.coef().unwrap(),
            &array![0.27142857, 0.27142857],
            epsilon = 1e-7
        );
        assert_abs_diff_eq!(m.intercept(), 0.18571429, epsilon = 1e-7);
    }

    #[test]
    fn errors() {
        let m = LinearRegression::new();
        assert!(matches!(
            m.predict(array![[1.0]].view()),
            Err(LearnError::NotFitted(_))
        ));
        let mut m = Ridge::new().alpha(-1.0);
        assert!(m.fit(array![[1.0]].view(), array![1.0].view()).is_err());
        let mut m = LinearRegression::new();
        assert!(
            m.fit(array![[1.0], [2.0]].view(), array![1.0].view())
                .is_err()
        );
    }
}
