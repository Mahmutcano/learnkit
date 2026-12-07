//! Splitting, cross-validation and hyper-parameter search — the
//! `sklearn.model_selection` counterpart.

mod scoring;
mod search;
mod split;

pub use scoring::Scoring;
pub use search::{CvResults, GridSearchCV, ParamGrid, cross_val_score, default_cv};
pub use split::{
    CrossValidator, Fold, KFold, StratifiedKFold, TrainTestSplit, train_test_split,
    train_test_split_stratified,
};
