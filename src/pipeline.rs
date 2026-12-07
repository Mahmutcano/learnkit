//! Chain preprocessing steps and a final model into one estimator —
//! the `sklearn.pipeline.Pipeline` counterpart.
//!
//! A pipeline is fitted, cross-validated and grid-searched as a single unit, so
//! preprocessing is learned only on the training folds (no data leakage).

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::error::{LearnError, Result};
use crate::params::{ParamValue, Params, split_nested, unknown};
use crate::traits::{Estimator, Transformer};

/// A sequence of named [`Transformer`]s followed by a named [`Estimator`].
///
/// Hyper-parameters of a step are addressed as `"step__param"`.
///
/// ```
/// use learnkit::prelude::*;
/// use ndarray::array;
///
/// let x = array![[1.0, 200.0], [2.0, 180.0], [8.0, 20.0], [9.0, 10.0]];
/// let y = array![0.0, 0.0, 1.0, 1.0];
///
/// let mut model = Pipeline::new()
///     .transform("scale", StandardScaler::new())
///     .estimator("clf", LogisticRegression::new());
///
/// model.fit(x.view(), y.view()).unwrap();
/// assert_eq!(model.predict(x.view()).unwrap(), y);
///
/// model.set_param("clf__c", 0.5.into()).unwrap();
/// ```
#[derive(Clone, Default)]
pub struct Pipeline {
    steps: Vec<(String, Box<dyn Transformer>)>,
    estimator: Option<(String, Box<dyn Estimator>)>,
}

impl std::fmt::Debug for Pipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut l = f.debug_list();
        for (n, t) in &self.steps {
            l.entry(&format_args!("{n}: {}", t.name()));
        }
        if let Some((n, e)) = &self.estimator {
            l.entry(&format_args!("{n}: {}", e.name()));
        }
        l.finish()
    }
}

impl Pipeline {
    /// An empty pipeline.
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a transformer step.
    ///
    /// # Panics
    /// If the name is empty, contains `"__"`, or is already used.
    pub fn transform(mut self, name: impl Into<String>, step: impl Transformer + 'static) -> Self {
        let name = name.into();
        self.check_name(&name);
        self.steps.push((name, Box::new(step)));
        self
    }

    /// Sets the final estimator.
    ///
    /// # Panics
    /// If the name is empty, contains `"__"`, or is already used.
    pub fn estimator(mut self, name: impl Into<String>, est: impl Estimator + 'static) -> Self {
        let name = name.into();
        if self.estimator.is_some() {
            panic!("Pipeline already has a final estimator");
        }
        self.check_name(&name);
        self.estimator = Some((name, Box::new(est)));
        self
    }

    fn check_name(&self, name: &str) {
        assert!(!name.is_empty(), "Pipeline step names must not be empty");
        assert!(
            !name.contains("__"),
            "Pipeline step name {name:?} must not contain \"__\""
        );
        assert!(
            self.step_names().all(|n| n != name),
            "Pipeline step name {name:?} is used twice"
        );
    }

    /// The names of all steps, in order.
    pub fn step_names(&self) -> impl Iterator<Item = &str> {
        self.steps
            .iter()
            .map(|(n, _)| n.as_str())
            .chain(self.estimator.iter().map(|(n, _)| n.as_str()))
    }

    /// The final estimator, e.g. to read coefficients after fitting.
    pub fn final_estimator(&self) -> Option<&dyn Estimator> {
        self.estimator.as_ref().map(|(_, e)| e.as_ref())
    }

    /// A transformer step by name.
    pub fn named_transformer(&self, name: &str) -> Option<&dyn Transformer> {
        self.steps
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, t)| t.as_ref())
    }

    /// Runs `x` through the fitted transformer steps only (no final estimator).
    pub fn transform_only(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        let mut cur = x.to_owned();
        for (_, t) in &self.steps {
            cur = t.transform(cur.view())?;
        }
        Ok(cur)
    }

    fn est(&self) -> Result<&dyn Estimator> {
        self.estimator
            .as_ref()
            .map(|(_, e)| e.as_ref())
            .ok_or_else(|| LearnError::InvalidParameter("Pipeline has no final estimator".into()))
    }
}

impl Params for Pipeline {
    fn name(&self) -> &'static str {
        "Pipeline"
    }

    fn get_params(&self) -> Vec<(String, ParamValue)> {
        let mut out = Vec::new();
        for (n, t) in &self.steps {
            out.extend(
                t.get_params()
                    .into_iter()
                    .map(|(k, v)| (format!("{n}__{k}"), v)),
            );
        }
        if let Some((n, e)) = &self.estimator {
            out.extend(
                e.get_params()
                    .into_iter()
                    .map(|(k, v)| (format!("{n}__{k}"), v)),
            );
        }
        out
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let (step, rest) = split_nested(name).ok_or_else(|| unknown(name, "Pipeline"))?;
        if let Some((_, t)) = self.steps.iter_mut().find(|(n, _)| n == step) {
            return t.set_param(rest, value);
        }
        if let Some((n, e)) = self.estimator.as_mut() {
            if n == step {
                return e.set_param(rest, value);
            }
        }
        Err(unknown(name, "Pipeline"))
    }
}

impl Estimator for Pipeline {
    fn fit(&mut self, x: ArrayView2<'_, f64>, y: ArrayView1<'_, f64>) -> Result<()> {
        if self.estimator.is_none() {
            return Err(LearnError::InvalidParameter(
                "Pipeline has no final estimator; add one with `.estimator(name, model)`".into(),
            ));
        }
        let mut cur = x.to_owned();
        for (_, t) in &mut self.steps {
            cur = t.fit_transform(cur.view())?;
        }
        let (_, e) = self.estimator.as_mut().expect("checked above");
        e.fit(cur.view(), y)
    }

    fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        let est = self.est()?;
        let z = self.transform_only(x)?;
        est.predict(z.view())
    }

    fn predict_proba(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        let est = self.est()?;
        let z = self.transform_only(x)?;
        est.predict_proba(z.view())
    }

    fn is_classifier(&self) -> bool {
        self.estimator
            .as_ref()
            .is_some_and(|(_, e)| e.is_classifier())
    }

    fn classes(&self) -> Option<&[f64]> {
        self.estimator.as_ref().and_then(|(_, e)| e.classes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear_model::LinearRegression;
    use crate::preprocessing::{SimpleImputer, StandardScaler};
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    #[test]
    fn fits_and_predicts() {
        let x = array![[1.0, f64::NAN], [2.0, 4.0], [3.0, 6.0], [4.0, 8.0]];
        let y = array![3.0, 5.0, 7.0, 9.0];
        let mut p = Pipeline::new()
            .transform("impute", SimpleImputer::default())
            .transform("scale", StandardScaler::new())
            .estimator("lr", LinearRegression::new());
        p.fit(x.view(), y.view()).unwrap();
        let pred = p.predict(array![[5.0, 10.0]].view()).unwrap();
        assert_abs_diff_eq!(pred[0], 11.0, epsilon = 1e-6);
    }

    #[test]
    fn nested_params() {
        let mut p = Pipeline::new()
            .transform("scale", StandardScaler::new())
            .estimator("lr", LinearRegression::new());
        p.set_param("scale__with_mean", false.into()).unwrap();
        p.set_param("lr__fit_intercept", false.into()).unwrap();
        let params = p.get_params();
        assert!(params.contains(&("scale__with_mean".into(), false.into())));
        assert!(params.contains(&("lr__fit_intercept".into(), false.into())));
        assert!(p.set_param("nope__x", 1.into()).is_err());
        assert!(p.set_param("scale", 1.into()).is_err());
        assert_eq!(p.step_names().collect::<Vec<_>>(), vec!["scale", "lr"]);
    }

    #[test]
    fn missing_estimator() {
        let mut p = Pipeline::new().transform("scale", StandardScaler::new());
        assert!(p.fit(array![[1.0]].view(), array![1.0].view()).is_err());
    }

    #[test]
    #[should_panic(expected = "used twice")]
    fn duplicate_names_panic() {
        let _ = Pipeline::new()
            .transform("a", StandardScaler::new())
            .transform("a", StandardScaler::new());
    }
}
