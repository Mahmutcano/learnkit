use ndarray::{ArrayView1, ArrayView2};

use crate::error::{LearnError, Result};
use crate::metrics::{self, Average};
use crate::traits::Estimator;

/// What cross-validation and grid search maximise. Higher is always better,
/// so error metrics are negated (as scikit-learn's `neg_*` scorers are).
#[derive(Debug, Clone, Copy)]
pub enum Scoring {
    /// Accuracy (default for classifiers).
    Accuracy,
    /// Binary F1 with positive label `1.0`.
    F1,
    /// Macro-averaged F1.
    F1Macro,
    /// Weighted F1.
    F1Weighted,
    /// Binary precision with positive label `1.0`.
    Precision,
    /// Binary recall with positive label `1.0`.
    Recall,
    /// ROC AUC from `predict_proba` (binary classifiers).
    RocAuc,
    /// R² (default for regressors).
    R2,
    /// Negative mean squared error.
    NegMeanSquaredError,
    /// Negative root mean squared error.
    NegRootMeanSquaredError,
    /// Negative mean absolute error.
    NegMeanAbsoluteError,
    /// Your own function of `(y_true, y_pred)`; higher must be better.
    Custom(fn(ArrayView1<'_, f64>, ArrayView1<'_, f64>) -> Result<f64>),
}

impl Scoring {
    /// Accuracy for classifiers, R² for regressors.
    pub fn default_for(est: &dyn Estimator) -> Scoring {
        if est.is_classifier() {
            Scoring::Accuracy
        } else {
            Scoring::R2
        }
    }

    /// Scores a fitted estimator on `(x, y)`.
    pub fn score(
        &self,
        est: &dyn Estimator,
        x: ArrayView2<'_, f64>,
        y: ArrayView1<'_, f64>,
    ) -> Result<f64> {
        if let Scoring::RocAuc = self {
            let proba = est.predict_proba(x)?;
            if proba.ncols() != 2 {
                return Err(LearnError::InvalidParameter(
                    "Scoring::RocAuc needs a binary classifier".into(),
                ));
            }
            return metrics::roc_auc_score(y, proba.column(1));
        }
        let pred = est.predict(x)?;
        let p = pred.view();
        match self {
            Scoring::Accuracy => metrics::accuracy_score(y, p),
            Scoring::F1 => metrics::f1_score(y, p, Average::BINARY),
            Scoring::F1Macro => metrics::f1_score(y, p, Average::Macro),
            Scoring::F1Weighted => metrics::f1_score(y, p, Average::Weighted),
            Scoring::Precision => metrics::precision_score(y, p, Average::BINARY),
            Scoring::Recall => metrics::recall_score(y, p, Average::BINARY),
            Scoring::R2 => metrics::r2_score(y, p),
            Scoring::NegMeanSquaredError => metrics::mean_squared_error(y, p).map(|v| -v),
            Scoring::NegRootMeanSquaredError => metrics::root_mean_squared_error(y, p).map(|v| -v),
            Scoring::NegMeanAbsoluteError => metrics::mean_absolute_error(y, p).map(|v| -v),
            Scoring::Custom(f) => f(y, p),
            Scoring::RocAuc => unreachable!(),
        }
    }
}
