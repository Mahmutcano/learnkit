//! Scoring functions — the `sklearn.metrics` counterpart.

mod classification;
mod regression;

pub use classification::{
    Average, accuracy_score, classification_report, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
};
pub use regression::{mean_absolute_error, mean_squared_error, r2_score, root_mean_squared_error};
