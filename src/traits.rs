//! The two traits everything else is built on.
//!
//! * [`Transformer`]: learns something from `X` and changes `X` (scalers, imputers, encoders).
//! * [`Estimator`]: learns from `X` and `y` and predicts `y` (regressors and classifiers).
//!
//! Any type that implements one of these, and derives `Clone`, can be used in a
//! [`Pipeline`](crate::pipeline::Pipeline), cross-validated and grid-searched.
//!
//! Data conventions, the same as scikit-learn:
//! * `X` is an `n_samples × n_features` matrix of `f64`.
//! * `y` is a vector of `f64`. For classification each class is a number
//!   (`0.0`, `1.0`, `2.0`, …).

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::error::{LearnError, Result};
use crate::params::Params;

/// Learns a transformation from data, then applies it.
///
/// Implement `fit` and `transform`; derive `Clone` and the boxing is automatic.
pub trait Transformer: Params + TransformerClone + Send + Sync {
    /// Learns whatever the transformation needs (means, categories, …) from `x`.
    fn fit(&mut self, x: ArrayView2<'_, f64>) -> Result<()>;

    /// Applies the learned transformation.
    fn transform(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>>;

    /// `fit` followed by `transform` on the same data.
    fn fit_transform(&mut self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        self.fit(x)?;
        self.transform(x)
    }

    /// Reverses `transform` where that is possible.
    fn inverse_transform(&self, _x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        Err(LearnError::NotSupported(format!(
            "{} has no inverse_transform",
            self.name()
        )))
    }
}

/// Learns from features and targets, then predicts targets.
///
/// Implement `fit` and `predict`; classifiers also override `is_classifier`,
/// `classes` and usually `predict_proba`. Derive `Clone` and the boxing is automatic.
pub trait Estimator: Params + EstimatorClone + Send + Sync {
    /// Learns the model from `x` (samples × features) and `y` (one target per sample).
    fn fit(&mut self, x: ArrayView2<'_, f64>, y: ArrayView1<'_, f64>) -> Result<()>;

    /// Predicts one target per row of `x`.
    fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Array1<f64>>;

    /// Class probabilities, one column per entry of [`classes`](Self::classes).
    fn predict_proba(&self, _x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        Err(LearnError::NotSupported(format!(
            "{} has no predict_proba",
            self.name()
        )))
    }

    /// `true` for classifiers. Used to pick stratified folds and the default score.
    fn is_classifier(&self) -> bool {
        false
    }

    /// The sorted class labels seen during `fit` (classifiers only).
    fn classes(&self) -> Option<&[f64]> {
        None
    }
}

/// Lets `Box<dyn Transformer>` be cloned. Implemented automatically for every
/// `Transformer + Clone`; you never need to implement it yourself.
pub trait TransformerClone {
    /// Clones `self` into a new box.
    fn clone_box(&self) -> Box<dyn Transformer>;
}

impl<T: Transformer + Clone + 'static> TransformerClone for T {
    fn clone_box(&self) -> Box<dyn Transformer> {
        Box::new(self.clone())
    }
}

impl Clone for Box<dyn Transformer> {
    fn clone(&self) -> Self {
        (**self).clone_box()
    }
}

/// Lets `Box<dyn Estimator>` be cloned. Implemented automatically for every
/// `Estimator + Clone`; you never need to implement it yourself.
pub trait EstimatorClone {
    /// Clones `self` into a new box.
    fn clone_box(&self) -> Box<dyn Estimator>;
}

impl<T: Estimator + Clone + 'static> EstimatorClone for T {
    fn clone_box(&self) -> Box<dyn Estimator> {
        Box::new(self.clone())
    }
}

impl Clone for Box<dyn Estimator> {
    fn clone(&self) -> Self {
        (**self).clone_box()
    }
}

// Boxes forward to their contents, so `Box<dyn Estimator>` is itself an estimator.
impl Params for Box<dyn Estimator> {
    fn name(&self) -> &'static str {
        (**self).name()
    }
    fn get_params(&self) -> Vec<(String, crate::params::ParamValue)> {
        (**self).get_params()
    }
    fn set_param(&mut self, name: &str, value: crate::params::ParamValue) -> Result<()> {
        (**self).set_param(name, value)
    }
}

impl Estimator for Box<dyn Estimator> {
    fn fit(&mut self, x: ArrayView2<'_, f64>, y: ArrayView1<'_, f64>) -> Result<()> {
        (**self).fit(x, y)
    }
    fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        (**self).predict(x)
    }
    fn predict_proba(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        (**self).predict_proba(x)
    }
    fn is_classifier(&self) -> bool {
        (**self).is_classifier()
    }
    fn classes(&self) -> Option<&[f64]> {
        (**self).classes()
    }
}
