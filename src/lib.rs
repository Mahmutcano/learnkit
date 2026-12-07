//! # learnkit
//!
//! scikit-learn style machine learning for Rust: one consistent `fit` /
//! `predict` / `transform` API, pipelines, column transformers,
//! cross-validation, grid search and metrics.
//!
//! If you know scikit-learn, you already know learnkit:
//!
//! ```
//! use learnkit::prelude::*;
//! use learnkit::datasets::make_blobs;
//!
//! let (x, y) = make_blobs(200, 4, 2, 2.0, Some(42));
//! let split = train_test_split_stratified(x.view(), y.view(), 0.25, Some(42)).unwrap();
//!
//! let mut model = Pipeline::new()
//!     .transform("scale", StandardScaler::new())
//!     .estimator("clf", LogisticRegression::new());
//!
//! model.fit(split.x_train.view(), split.y_train.view()).unwrap();
//! let pred = model.predict(split.x_test.view()).unwrap();
//! let acc = accuracy_score(split.y_test.view(), pred.view()).unwrap();
//! assert!(acc > 0.9);
//! ```
//!
//! ## Conventions
//!
//! * `X` is an [`ndarray::Array2<f64>`] of shape `(n_samples, n_features)`.
//! * `y` is an [`ndarray::Array1<f64>`]. Class labels are numbers (`0.0`, `1.0`, …).
//! * Hyper-parameters are public fields, builder methods, and also reachable by
//!   name through [`Params`](params::Params) — that is what makes
//!   [`GridSearchCV`](model_selection::GridSearchCV) work.
//! * Missing values are `NaN`; only [`SimpleImputer`](preprocessing::SimpleImputer)
//!   accepts them.
//!
//! ## Bring your own model
//!
//! Implement [`Estimator`](traits::Estimator) (or [`Transformer`](traits::Transformer))
//! and [`Params`](params::Params), derive `Clone`, and your type works in pipelines,
//! cross-validation and grid search.

#![warn(missing_docs)]

pub mod compose;
pub mod datasets;
pub mod ensemble;
pub mod error;
mod linalg;
pub mod linear_model;
pub mod metrics;
pub mod model_selection;
pub mod neighbors;
pub mod params;
pub mod pipeline;
pub mod preprocessing;
pub mod traits;
pub mod tree;
mod validation;

/// Everything you normally need, in one import: `use learnkit::prelude::*;`
pub mod prelude {
    pub use crate::compose::{ColumnTransformer, Remainder};
    pub use crate::ensemble::{RandomForestClassifier, RandomForestRegressor};
    pub use crate::error::{LearnError, Result};
    pub use crate::linear_model::{LinearRegression, LogisticRegression, Ridge};
    pub use crate::metrics::{
        Average, accuracy_score, classification_report, confusion_matrix, f1_score,
        mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score,
        roc_auc_score, root_mean_squared_error,
    };
    pub use crate::model_selection::{
        CrossValidator, GridSearchCV, KFold, ParamGrid, Scoring, StratifiedKFold, cross_val_score,
        train_test_split, train_test_split_stratified,
    };
    pub use crate::neighbors::{KNeighborsClassifier, KNeighborsRegressor, Weights};
    pub use crate::params::{ParamValue, Params};
    pub use crate::pipeline::Pipeline;
    pub use crate::preprocessing::{
        HandleUnknown, ImputeStrategy, MinMaxScaler, OneHotEncoder, SimpleImputer, StandardScaler,
    };
    pub use crate::traits::{Estimator, Transformer};
    pub use crate::tree::{Criterion, DecisionTreeClassifier, DecisionTreeRegressor, MaxFeatures};
}
