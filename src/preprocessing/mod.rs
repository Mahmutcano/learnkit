//! Scalers, imputers and encoders — the `sklearn.preprocessing` and
//! `sklearn.impute` counterparts.

mod encoder;
mod imputer;
mod scalers;

pub use encoder::{HandleUnknown, OneHotEncoder};
pub use imputer::{ImputeStrategy, SimpleImputer};
pub use scalers::{MinMaxScaler, StandardScaler};
