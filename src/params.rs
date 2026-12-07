//! Hyper-parameters that can be read and changed by name.
//!
//! This is what lets [`GridSearchCV`](crate::model_selection::GridSearchCV) try many
//! settings, and what lets a [`Pipeline`](crate::pipeline::Pipeline) route
//! `"step__param"` names to the right step, exactly like scikit-learn.

use std::fmt;

use crate::error::{LearnError, Result};

/// A single hyper-parameter value.
#[derive(Debug, Clone, PartialEq)]
pub enum ParamValue {
    /// A floating point value, e.g. a regularisation strength.
    Float(f64),
    /// An integer value, e.g. a number of neighbours.
    Int(i64),
    /// A boolean switch, e.g. `fit_intercept`.
    Bool(bool),
    /// A named option, e.g. a strategy such as `"median"`.
    Str(String),
}

impl ParamValue {
    /// Reads the value as `f64`. Integers are converted.
    pub fn as_f64(&self, name: &str) -> Result<f64> {
        match self {
            ParamValue::Float(v) => Ok(*v),
            ParamValue::Int(v) => Ok(*v as f64),
            other => Err(type_error(name, "a number", other)),
        }
    }

    /// Reads the value as a non-negative integer.
    pub fn as_usize(&self, name: &str) -> Result<usize> {
        match self {
            ParamValue::Int(v) if *v >= 0 => Ok(*v as usize),
            ParamValue::Float(v) if *v >= 0.0 && v.fract() == 0.0 => Ok(*v as usize),
            other => Err(type_error(name, "a non-negative integer", other)),
        }
    }

    /// Reads the value as `bool`.
    pub fn as_bool(&self, name: &str) -> Result<bool> {
        match self {
            ParamValue::Bool(v) => Ok(*v),
            other => Err(type_error(name, "a boolean", other)),
        }
    }

    /// Reads the value as a string.
    pub fn as_str(&self, name: &str) -> Result<&str> {
        match self {
            ParamValue::Str(v) => Ok(v),
            other => Err(type_error(name, "a string", other)),
        }
    }
}

fn type_error(name: &str, expected: &str, got: &ParamValue) -> LearnError {
    LearnError::InvalidParameter(format!("`{name}` must be {expected}, got {got}"))
}

impl fmt::Display for ParamValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParamValue::Float(v) => write!(f, "{v}"),
            ParamValue::Int(v) => write!(f, "{v}"),
            ParamValue::Bool(v) => write!(f, "{v}"),
            ParamValue::Str(v) => write!(f, "{v:?}"),
        }
    }
}

impl From<f64> for ParamValue {
    fn from(v: f64) -> Self {
        ParamValue::Float(v)
    }
}
impl From<f32> for ParamValue {
    fn from(v: f32) -> Self {
        ParamValue::Float(v as f64)
    }
}
impl From<i64> for ParamValue {
    fn from(v: i64) -> Self {
        ParamValue::Int(v)
    }
}
impl From<i32> for ParamValue {
    fn from(v: i32) -> Self {
        ParamValue::Int(v as i64)
    }
}
impl From<usize> for ParamValue {
    fn from(v: usize) -> Self {
        ParamValue::Int(v as i64)
    }
}
impl From<bool> for ParamValue {
    fn from(v: bool) -> Self {
        ParamValue::Bool(v)
    }
}
impl From<&str> for ParamValue {
    fn from(v: &str) -> Self {
        ParamValue::Str(v.to_string())
    }
}
impl From<String> for ParamValue {
    fn from(v: String) -> Self {
        ParamValue::Str(v)
    }
}

/// Read and change hyper-parameters by name.
///
/// Every estimator and transformer implements this. Composite objects such as
/// [`Pipeline`](crate::pipeline::Pipeline) expose their children's parameters as
/// `"child__param"`.
pub trait Params {
    /// A short type name used in error messages, e.g. `"StandardScaler"`.
    fn name(&self) -> &'static str;

    /// All current hyper-parameters, in a stable order.
    fn get_params(&self) -> Vec<(String, ParamValue)>;

    /// Changes one hyper-parameter. Unknown names return
    /// [`LearnError::UnknownParameter`].
    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()>;

    /// Changes several hyper-parameters at once.
    fn set_params(&mut self, params: &[(String, ParamValue)]) -> Result<()> {
        for (k, v) in params {
            self.set_param(k, v.clone())?;
        }
        Ok(())
    }
}

/// Splits `"step__rest"` into `("step", "rest")`.
pub(crate) fn split_nested(name: &str) -> Option<(&str, &str)> {
    name.split_once("__")
}

pub(crate) fn unknown(name: &str, estimator: &'static str) -> LearnError {
    LearnError::UnknownParameter {
        name: name.to_string(),
        estimator,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversions() {
        assert_eq!(ParamValue::from(3).as_usize("k").unwrap(), 3);
        assert_eq!(ParamValue::from(2.0).as_usize("k").unwrap(), 2);
        assert!(ParamValue::from(-1).as_usize("k").is_err());
        assert_eq!(ParamValue::from(2).as_f64("c").unwrap(), 2.0);
        assert!(ParamValue::from("x").as_f64("c").is_err());
        assert!(ParamValue::from(true).as_bool("b").unwrap());
        assert_eq!(ParamValue::from("mean").as_str("s").unwrap(), "mean");
    }

    #[test]
    fn nested() {
        assert_eq!(split_nested("clf__c"), Some(("clf", "c")));
        assert_eq!(split_nested("a__b__c"), Some(("a", "b__c")));
        assert_eq!(split_nested("c"), None);
    }
}
