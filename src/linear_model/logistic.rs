use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};

use crate::error::{LearnError, Result};
use crate::linalg::solve_spd;
use crate::params::{ParamValue, Params, unknown};
use crate::traits::Estimator;
use crate::validation::{check_n_features, check_x_finite, check_xy, unique_sorted};

/// L2-regularised logistic regression — `sklearn.linear_model.LogisticRegression`.
///
/// Minimises `C · Σ log-loss + ½‖w‖²` (the intercept is not penalised), the same
/// objective as scikit-learn, using Newton's method with a line search.
/// More than two classes are handled one-vs-rest; the per-class probabilities
/// are normalised to sum to 1.
///
/// ```
/// use learnkit::prelude::*;
/// use ndarray::array;
///
/// let x = array![[0.0], [1.0], [2.0], [3.0]];
/// let y = array![0.0, 0.0, 1.0, 1.0];
/// let mut clf = LogisticRegression::new();
/// clf.fit(x.view(), y.view()).unwrap();
/// assert_eq!(clf.predict(array![[-1.0], [4.0]].view()).unwrap(), array![0.0, 1.0]);
/// ```
#[derive(Debug, Clone)]
pub struct LogisticRegression {
    /// Inverse regularisation strength (default `1.0`); smaller means stronger regularisation.
    pub c: f64,
    /// Fit an intercept term (default `true`).
    pub fit_intercept: bool,
    /// Maximum Newton iterations per class (default `100`).
    pub max_iter: usize,
    /// Stop when the largest gradient entry falls below this (default `1e-6`).
    pub tol: f64,
    classes: Vec<f64>,
    // one row per binary sub-problem: [w_1 … w_p, b]
    weights: Option<Array2<f64>>,
}

impl Default for LogisticRegression {
    fn default() -> Self {
        Self::new()
    }
}

fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

/// `log(1 + exp(z))` without overflow.
fn log1p_exp(z: f64) -> f64 {
    if z > 0.0 {
        z + (-z).exp().ln_1p()
    } else {
        z.exp().ln_1p()
    }
}

impl LogisticRegression {
    /// A model with `C = 1.0`, an intercept and at most 100 iterations.
    pub fn new() -> Self {
        Self {
            c: 1.0,
            fit_intercept: true,
            max_iter: 100,
            tol: 1e-6,
            classes: Vec::new(),
            weights: None,
        }
    }

    /// Sets the inverse regularisation strength.
    pub fn c(mut self, c: f64) -> Self {
        self.c = c;
        self
    }

    /// Turns the intercept on or off.
    pub fn fit_intercept(mut self, on: bool) -> Self {
        self.fit_intercept = on;
        self
    }

    /// Sets the iteration limit.
    pub fn max_iter(mut self, n: usize) -> Self {
        self.max_iter = n;
        self
    }

    /// Learned weights: one row per class (one row in total for two classes).
    pub fn coef(&self) -> Option<Array2<f64>> {
        self.weights
            .as_ref()
            .map(|w| w.slice(s![.., ..w.ncols() - 1]).to_owned())
    }

    /// Learned intercepts, one per row of [`coef`](Self::coef).
    pub fn intercept(&self) -> Option<Array1<f64>> {
        self.weights
            .as_ref()
            .map(|w| w.column(w.ncols() - 1).to_owned())
    }

    /// `C·Σ log-loss + ½‖w‖²` for one binary problem.
    fn objective(&self, x: ArrayView2<'_, f64>, y: &Array1<f64>, beta: &Array1<f64>) -> f64 {
        let p = x.ncols();
        let w = beta.slice(s![..p]);
        let z = x.dot(&w) + beta[p];
        let loss: f64 = z
            .iter()
            .zip(y)
            .map(|(&zi, &yi)| log1p_exp(zi) - yi * zi)
            .sum();
        self.c * loss + 0.5 * w.dot(&w)
    }

    /// Newton's method for one binary problem with labels in {0, 1}.
    fn fit_binary(&self, x: ArrayView2<'_, f64>, y: &Array1<f64>) -> Result<Array1<f64>> {
        let p = x.ncols();
        let mut beta = Array1::<f64>::zeros(p + 1);
        let mut obj = self.objective(x, y, &beta);
        for _ in 0..self.max_iter {
            let z = x.dot(&beta.slice(s![..p])) + beta[p];
            let prob = z.mapv(sigmoid);
            let resid = &prob - y;
            // gradient
            let mut g = Array1::<f64>::zeros(p + 1);
            g.slice_mut(s![..p])
                .assign(&(x.t().dot(&resid) * self.c + beta.slice(s![..p])));
            if self.fit_intercept {
                g[p] = self.c * resid.sum();
            }
            if g.iter().fold(0.0_f64, |m, v| m.max(v.abs())) < self.tol {
                break;
            }
            // Hessian
            let wdiag = prob.mapv(|q| (q * (1.0 - q)).max(1e-12)) * self.c;
            let mut h = Array2::<f64>::zeros((p + 1, p + 1));
            let xw = &x * &wdiag.view().insert_axis(Axis(1));
            h.slice_mut(s![..p, ..p]).assign(&(x.t().dot(&xw)));
            for j in 0..p {
                h[[j, j]] += 1.0;
            }
            if self.fit_intercept {
                let col = xw.sum_axis(Axis(0));
                h.slice_mut(s![..p, p]).assign(&col);
                h.slice_mut(s![p, ..p]).assign(&col);
                h[[p, p]] = wdiag.sum();
            } else {
                h[[p, p]] = 1.0;
            }
            let step = solve_spd(&h, &g)?;
            // backtracking line search
            let mut t = 1.0;
            let mut accepted = false;
            for _ in 0..30 {
                let cand = &beta - &(&step * t);
                let cand_obj = self.objective(x, y, &cand);
                if cand_obj <= obj - 1e-4 * t * g.dot(&step) || cand_obj < obj {
                    beta = cand;
                    obj = cand_obj;
                    accepted = true;
                    break;
                }
                t *= 0.5;
            }
            if !accepted || step.iter().fold(0.0_f64, |m, v| m.max(v.abs())) * t < self.tol * 1e-3 {
                break;
            }
        }
        Ok(beta)
    }

    fn scores(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        let w = self
            .weights
            .as_ref()
            .ok_or(LearnError::NotFitted("LogisticRegression"))?;
        check_x_finite(x, "LogisticRegression")?;
        check_n_features(x, w.ncols() - 1, "LogisticRegression")?;
        let p = w.ncols() - 1;
        let z = x.dot(&w.slice(s![.., ..p]).t()) + w.column(p);
        Ok(z)
    }
}

impl Params for LogisticRegression {
    fn name(&self) -> &'static str {
        "LogisticRegression"
    }
    fn get_params(&self) -> Vec<(String, ParamValue)> {
        vec![
            ("c".into(), self.c.into()),
            ("fit_intercept".into(), self.fit_intercept.into()),
            ("max_iter".into(), self.max_iter.into()),
            ("tol".into(), self.tol.into()),
        ]
    }
    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        match name {
            "c" | "C" => self.c = value.as_f64(name)?,
            "fit_intercept" => self.fit_intercept = value.as_bool(name)?,
            "max_iter" => self.max_iter = value.as_usize(name)?,
            "tol" => self.tol = value.as_f64(name)?,
            _ => return Err(unknown(name, self.name())),
        }
        Ok(())
    }
}

impl Estimator for LogisticRegression {
    fn fit(&mut self, x: ArrayView2<'_, f64>, y: ArrayView1<'_, f64>) -> Result<()> {
        if !self.c.is_finite() || self.c <= 0.0 {
            return Err(LearnError::InvalidParameter(format!(
                "LogisticRegression C must be a finite number > 0, got {}",
                self.c
            )));
        }
        check_xy(x, y, "LogisticRegression")?;
        let classes = unique_sorted(y);
        if classes.len() < 2 {
            return Err(LearnError::InvalidParameter(format!(
                "LogisticRegression needs at least 2 classes, got {}",
                classes.len()
            )));
        }
        let targets: Vec<f64> = if classes.len() == 2 {
            vec![classes[1]]
        } else {
            classes.clone()
        };
        let p = x.ncols();
        let mut weights = Array2::<f64>::zeros((targets.len(), p + 1));
        for (k, &cls) in targets.iter().enumerate() {
            let yk = y.mapv(|v| if v == cls { 1.0 } else { 0.0 });
            weights.row_mut(k).assign(&self.fit_binary(x, &yk)?);
        }
        self.classes = classes;
        self.weights = Some(weights);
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
        let z = self.scores(x)?;
        if self.classes.len() == 2 {
            let p1 = z.column(0).mapv(sigmoid);
            let mut out = Array2::<f64>::zeros((x.nrows(), 2));
            out.column_mut(0).assign(&p1.mapv(|v| 1.0 - v));
            out.column_mut(1).assign(&p1);
            Ok(out)
        } else {
            let mut out = z.mapv(sigmoid);
            for mut row in out.rows_mut() {
                let s = row.sum();
                if s > 0.0 {
                    row /= s;
                }
            }
            Ok(out)
        }
    }

    fn is_classifier(&self) -> bool {
        true
    }

    fn classes(&self) -> Option<&[f64]> {
        if self.weights.is_some() {
            Some(&self.classes)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    #[test]
    fn binary_matches_sklearn() {
        // sklearn.linear_model.LogisticRegression(C=1.0, tol=1e-10).fit(X, y)
        // coef_ = [[0.76705372]], intercept_ = [-1.91763431]
        let x = array![[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]];
        let y = array![0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
        let mut m = LogisticRegression::new();
        m.fit(x.view(), y.view()).unwrap();
        assert_abs_diff_eq!(m.coef().unwrap()[[0, 0]], 0.76705372, epsilon = 1e-6);
        assert_abs_diff_eq!(m.intercept().unwrap()[0], -1.91763431, epsilon = 1e-6);
        let p = m.predict_proba(x.view()).unwrap();
        let expected = array![
            0.1281256, 0.24038305, 0.40527654, 0.59472346, 0.75961695, 0.8718744
        ];
        assert_abs_diff_eq!(p.column(1).to_owned(), expected, epsilon = 1e-6);
        for row in p.rows() {
            assert_abs_diff_eq!(row.sum(), 1.0, epsilon = 1e-12);
        }
    }

    #[test]
    fn one_vs_rest_matches_sklearn() {
        // sklearn OneVsRestClassifier(LogisticRegression(C=1.0, tol=1e-10))
        let x = array![
            [0.0, 0.0],
            [0.2, 0.1],
            [5.0, 0.0],
            [5.1, 0.3],
            [0.0, 5.0],
            [0.3, 5.2],
            [1.0, 1.0],
            [4.0, 1.0],
            [1.0, 4.0]
        ];
        let y = array![0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 0.0, 1.0, 2.0];
        let mut m = LogisticRegression::new();
        m.fit(x.view(), y.view()).unwrap();
        let coef = array![
            [-0.95706599, -0.95481144],
            [1.15676854, -0.2737129],
            [-0.279746, 1.1491097]
        ];
        assert_abs_diff_eq!(m.coef().unwrap(), coef, epsilon = 1e-6);
        assert_abs_diff_eq!(
            m.intercept().unwrap(),
            array![2.54176019, -2.94857614, -2.91998474],
            epsilon = 1e-6
        );
        let p = m.predict_proba(array![[2.0, 2.0]].view()).unwrap();
        assert_abs_diff_eq!(
            p,
            array![[0.31633587, 0.34167413, 0.34199001]],
            epsilon = 1e-6
        );
    }

    #[test]
    fn separable_data_stays_finite() {
        let x = array![[0.0], [1.0], [10.0], [11.0]];
        let y = array![0.0, 0.0, 1.0, 1.0];
        let mut m = LogisticRegression::new().c(1e4);
        m.fit(x.view(), y.view()).unwrap();
        assert!(m.coef().unwrap().iter().all(|v| v.is_finite()));
        assert_eq!(m.predict(x.view()).unwrap(), y);
    }

    #[test]
    fn multiclass() {
        let x = array![
            [0.0, 0.0],
            [0.2, 0.1],
            [5.0, 0.0],
            [5.1, 0.3],
            [0.0, 5.0],
            [0.3, 5.2]
        ];
        let y = array![0.0, 0.0, 1.0, 1.0, 2.0, 2.0];
        let mut m = LogisticRegression::new();
        m.fit(x.view(), y.view()).unwrap();
        assert_eq!(m.predict(x.view()).unwrap(), y);
        assert_eq!(m.classes().unwrap(), &[0.0, 1.0, 2.0]);
        assert_eq!(m.coef().unwrap().nrows(), 3);
    }

    #[test]
    fn needs_two_classes() {
        let mut m = LogisticRegression::new();
        assert!(
            m.fit(array![[1.0], [2.0]].view(), array![1.0, 1.0].view())
                .is_err()
        );
    }
}
