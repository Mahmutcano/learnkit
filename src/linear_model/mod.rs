//! Linear models — the `sklearn.linear_model` counterpart.

mod linear;
mod logistic;

pub use linear::{LinearRegression, Ridge};
pub use logistic::LogisticRegression;
