//! Error type shared by every part of the crate.

use thiserror::Error;

/// Everything that can go wrong while fitting, transforming, predicting or scoring.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum LearnError {
    /// The input has no rows (or no columns where columns are required).
    #[error("empty input: {0}")]
    EmptyInput(String),

    /// Two inputs that must agree in size do not.
    #[error("shape mismatch: {0}")]
    ShapeMismatch(String),

    /// `transform`/`predict` was called before `fit`.
    #[error("{0} is not fitted yet; call `fit` first")]
    NotFitted(&'static str),

    /// A parameter has a value outside its allowed range.
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),

    /// `set_param` was called with a name the estimator does not have.
    #[error("unknown parameter `{name}` for {estimator}")]
    UnknownParameter {
        /// The parameter name that was not recognised.
        name: String,
        /// The estimator that rejected it.
        estimator: &'static str,
    },

    /// The data contains NaN or infinite values where they are not allowed.
    #[error("input contains NaN or infinite values: {0}")]
    NonFinite(String),

    /// The operation is not available for this estimator (e.g. `predict_proba` on a regressor).
    #[error("not supported: {0}")]
    NotSupported(String),

    /// A numerical routine failed (e.g. a singular matrix).
    #[error("numerical error: {0}")]
    Numerical(String),
}

/// Shorthand for `Result<T, LearnError>`.
pub type Result<T> = std::result::Result<T, LearnError>;
