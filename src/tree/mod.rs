//! Decision trees — the `sklearn.tree` counterpart.
//!
//! Trees use the CART algorithm with the same defaults and splitting rules as
//! scikit-learn's `DecisionTreeClassifier` and `DecisionTreeRegressor`.

pub(crate) mod builder;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rand::SeedableRng;
use rand::rngs::StdRng;

pub use builder::{Criterion, MaxFeatures};
use builder::{GrowParams, Target, Tree};

use crate::error::{LearnError, Result};
use crate::params::{ParamValue, Params, unknown};
use crate::traits::Estimator;
use crate::validation::{check_n_features, check_x_finite, check_xy, label_index, unique_sorted};

/// Hyper-parameters shared by every tree-based model.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TreeSettings {
    pub criterion: Criterion,
    pub max_depth: Option<usize>,
    pub min_samples_split: usize,
    pub min_samples_leaf: usize,
    pub max_features: MaxFeatures,
    pub min_impurity_decrease: f64,
}

impl TreeSettings {
    pub fn new(criterion: Criterion, max_features: MaxFeatures) -> Self {
        Self {
            criterion,
            max_depth: None,
            min_samples_split: 2,
            min_samples_leaf: 1,
            max_features,
            min_impurity_decrease: 0.0,
        }
    }

    pub fn validate(&self, classifier: bool) -> Result<GrowParams> {
        let ok_criterion = if classifier {
            matches!(self.criterion, Criterion::Gini | Criterion::Entropy)
        } else {
            self.criterion == Criterion::SquaredError
        };
        if !ok_criterion {
            return Err(LearnError::InvalidParameter(format!(
                "criterion {:?} is not valid for a {}",
                self.criterion.as_str(),
                if classifier {
                    "classifier (use gini or entropy)"
                } else {
                    "regressor (use squared_error)"
                }
            )));
        }
        if self.min_samples_split < 2 {
            return Err(LearnError::InvalidParameter(
                "min_samples_split must be at least 2".into(),
            ));
        }
        if self.min_samples_leaf < 1 {
            return Err(LearnError::InvalidParameter(
                "min_samples_leaf must be at least 1".into(),
            ));
        }
        if self.max_depth == Some(0) {
            return Err(LearnError::InvalidParameter(
                "max_depth must be at least 1 (or None)".into(),
            ));
        }
        match self.max_features {
            MaxFeatures::Fraction(f) if !(f > 0.0 && f <= 1.0) => {
                return Err(LearnError::InvalidParameter(format!(
                    "max_features fraction must be in (0, 1], got {f}"
                )));
            }
            MaxFeatures::Count(0) => {
                return Err(LearnError::InvalidParameter(
                    "max_features must be at least 1".into(),
                ));
            }
            _ => {}
        }
        if !self.min_impurity_decrease.is_finite() || self.min_impurity_decrease < 0.0 {
            return Err(LearnError::InvalidParameter(
                "min_impurity_decrease must be ≥ 0".into(),
            ));
        }
        Ok(GrowParams {
            criterion: self.criterion,
            max_depth: self.max_depth,
            min_samples_split: self.min_samples_split,
            min_samples_leaf: self.min_samples_leaf,
            max_features: self.max_features,
            min_impurity_decrease: self.min_impurity_decrease,
        })
    }

    pub fn get_params(&self) -> Vec<(String, ParamValue)> {
        vec![
            ("criterion".into(), self.criterion.as_str().into()),
            (
                "max_depth".into(),
                match self.max_depth {
                    Some(d) => d.into(),
                    None => "none".into(),
                },
            ),
            ("min_samples_split".into(), self.min_samples_split.into()),
            ("min_samples_leaf".into(), self.min_samples_leaf.into()),
            (
                "max_features".into(),
                match self.max_features {
                    MaxFeatures::All => "all".into(),
                    MaxFeatures::Sqrt => "sqrt".into(),
                    MaxFeatures::Log2 => "log2".into(),
                    MaxFeatures::Fraction(f) => f.into(),
                    MaxFeatures::Count(c) => c.into(),
                },
            ),
            (
                "min_impurity_decrease".into(),
                self.min_impurity_decrease.into(),
            ),
        ]
    }

    /// Returns `Ok(true)` if the name was a tree setting.
    pub fn set_param(&mut self, name: &str, value: &ParamValue) -> Result<bool> {
        match name {
            "criterion" => {
                self.criterion = match value.as_str(name)? {
                    "gini" => Criterion::Gini,
                    "entropy" => Criterion::Entropy,
                    "squared_error" => Criterion::SquaredError,
                    other => {
                        return Err(LearnError::InvalidParameter(format!(
                            "unknown criterion {other:?} (use gini, entropy or squared_error)"
                        )));
                    }
                }
            }
            "max_depth" => {
                self.max_depth = match value {
                    ParamValue::Str(s) if s.eq_ignore_ascii_case("none") => None,
                    v => Some(v.as_usize(name)?),
                }
            }
            "min_samples_split" => self.min_samples_split = value.as_usize(name)?,
            "min_samples_leaf" => self.min_samples_leaf = value.as_usize(name)?,
            "max_features" => {
                self.max_features = match value {
                    ParamValue::Str(s) => match s.as_str() {
                        "all" | "none" => MaxFeatures::All,
                        "sqrt" => MaxFeatures::Sqrt,
                        "log2" => MaxFeatures::Log2,
                        other => {
                            return Err(LearnError::InvalidParameter(format!(
                                "unknown max_features {other:?} (use all, sqrt, log2, a fraction or a count)"
                            )));
                        }
                    },
                    ParamValue::Float(f) => MaxFeatures::Fraction(*f),
                    ParamValue::Int(_) => MaxFeatures::Count(value.as_usize(name)?),
                    ParamValue::Bool(_) => {
                        return Err(LearnError::InvalidParameter(
                            "max_features cannot be a boolean".into(),
                        ));
                    }
                }
            }
            "min_impurity_decrease" => self.min_impurity_decrease = value.as_f64(name)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

/// Column-major copy of `x` so each feature can be scanned contiguously.
pub(crate) fn columns(x: ArrayView2<'_, f64>) -> Array2<f64> {
    x.t().as_standard_layout().to_owned()
}

/// Sorted class labels and the class index of every sample.
pub(crate) fn encode_classes(y: ArrayView1<'_, f64>) -> (Vec<f64>, Vec<usize>) {
    let classes = unique_sorted(y);
    let idx = y
        .iter()
        .map(|&v| label_index(&classes, v).expect("seen"))
        .collect();
    (classes, idx)
}

pub(crate) fn argmax(row: ArrayView1<'_, f64>) -> usize {
    let mut best = 0;
    for (j, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = j;
        }
    }
    best
}

#[derive(Debug, Clone)]
struct FittedTree {
    tree: Tree,
    n_features: usize,
}

macro_rules! tree_common {
    ($t:ident, $label:literal) => {
        impl $t {
            /// Sets the maximum depth (`None` grows until leaves are pure).
            pub fn max_depth(mut self, depth: Option<usize>) -> Self {
                self.settings.max_depth = depth;
                self
            }

            /// Sets the minimum number of samples needed to split a node (default 2).
            pub fn min_samples_split(mut self, n: usize) -> Self {
                self.settings.min_samples_split = n;
                self
            }

            /// Sets the minimum number of samples in each leaf (default 1).
            pub fn min_samples_leaf(mut self, n: usize) -> Self {
                self.settings.min_samples_leaf = n;
                self
            }

            /// Sets how many features each split may consider.
            pub fn max_features(mut self, m: MaxFeatures) -> Self {
                self.settings.max_features = m;
                self
            }

            /// Sets the seed for feature shuffling (results are always
            /// deterministic for a given seed).
            pub fn random_state(mut self, seed: u64) -> Self {
                self.random_state = seed;
                self
            }

            /// How much each feature reduced impurity, normalised to sum to 1.
            pub fn feature_importances(&self) -> Option<Array1<f64>> {
                self.fitted
                    .as_ref()
                    .map(|f| Array1::from(f.tree.normalized_importances()))
            }

            /// Depth of the fitted tree.
            pub fn depth(&self) -> Option<usize> {
                self.fitted.as_ref().map(|f| f.tree.max_depth)
            }

            /// Number of leaves of the fitted tree.
            pub fn n_leaves(&self) -> Option<usize> {
                self.fitted
                    .as_ref()
                    .map(|f| f.tree.nodes.iter().filter(|n| n.is_leaf).count())
            }

            fn fitted(&self, x: ArrayView2<'_, f64>) -> Result<&FittedTree> {
                let f = self.fitted.as_ref().ok_or(LearnError::NotFitted($label))?;
                check_x_finite(x, $label)?;
                check_n_features(x, f.n_features, $label)?;
                Ok(f)
            }
        }

        impl Params for $t {
            fn name(&self) -> &'static str {
                $label
            }
            fn get_params(&self) -> Vec<(String, ParamValue)> {
                let mut p = self.settings.get_params();
                p.push(("random_state".into(), (self.random_state as i64).into()));
                p
            }
            fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
                if name == "random_state" {
                    self.random_state = value.as_usize(name)? as u64;
                    return Ok(());
                }
                if self.settings.set_param(name, &value)? {
                    Ok(())
                } else {
                    Err(unknown(name, $label))
                }
            }
        }
    };
}

/// A classification tree — `sklearn.tree.DecisionTreeClassifier`.
///
/// ```
/// use learnkit::prelude::*;
/// use ndarray::array;
///
/// let x = array![[1.0, 0.0], [2.0, 1.0], [3.0, 0.0], [4.0, 1.0]];
/// let y = array![0.0, 0.0, 1.0, 1.0];
/// let mut tree = DecisionTreeClassifier::new().max_depth(Some(2));
/// tree.fit(x.view(), y.view()).unwrap();
/// assert_eq!(tree.predict(x.view()).unwrap(), y);
/// ```
#[derive(Debug, Clone)]
pub struct DecisionTreeClassifier {
    settings: TreeSettings,
    random_state: u64,
    classes: Vec<f64>,
    fitted: Option<FittedTree>,
}

impl Default for DecisionTreeClassifier {
    fn default() -> Self {
        Self::new()
    }
}

impl DecisionTreeClassifier {
    /// A Gini tree grown until its leaves are pure.
    pub fn new() -> Self {
        Self {
            settings: TreeSettings::new(Criterion::Gini, MaxFeatures::All),
            random_state: 0,
            classes: Vec::new(),
            fitted: None,
        }
    }

    /// Sets the split criterion (`Gini` or `Entropy`).
    pub fn criterion(mut self, c: Criterion) -> Self {
        self.settings.criterion = c;
        self
    }
}

tree_common!(DecisionTreeClassifier, "DecisionTreeClassifier");

impl Estimator for DecisionTreeClassifier {
    fn fit(&mut self, x: ArrayView2<'_, f64>, y: ArrayView1<'_, f64>) -> Result<()> {
        let params = self.settings.validate(true)?;
        check_xy(x, y, "DecisionTreeClassifier")?;
        let (classes, idx) = encode_classes(y);
        let cols = columns(x);
        let weights = vec![1.0; x.nrows()];
        let mut rng = StdRng::seed_from_u64(self.random_state);
        let tree = builder::grow(
            &cols,
            &Target::Classes(&idx, classes.len()),
            &weights,
            &params,
            &mut rng,
        );
        self.classes = classes;
        self.fitted = Some(FittedTree {
            tree,
            n_features: x.ncols(),
        });
        Ok(())
    }

    fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        let proba = self.predict_proba(x)?;
        Ok(proba
            .rows()
            .into_iter()
            .map(|r| self.classes[argmax(r)])
            .collect())
    }

    fn predict_proba(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        let f = self.fitted(x)?;
        let mut out = Array2::<f64>::zeros((x.nrows(), self.classes.len()));
        for (i, row) in x.rows().into_iter().enumerate() {
            for (j, &p) in f.tree.leaf(row).value.iter().enumerate() {
                out[[i, j]] = p;
            }
        }
        Ok(out)
    }

    fn is_classifier(&self) -> bool {
        true
    }

    fn classes(&self) -> Option<&[f64]> {
        self.fitted.as_ref().map(|_| self.classes.as_slice())
    }
}

/// A regression tree — `sklearn.tree.DecisionTreeRegressor`.
#[derive(Debug, Clone)]
pub struct DecisionTreeRegressor {
    settings: TreeSettings,
    random_state: u64,
    fitted: Option<FittedTree>,
}

impl Default for DecisionTreeRegressor {
    fn default() -> Self {
        Self::new()
    }
}

impl DecisionTreeRegressor {
    /// A squared-error tree grown until its leaves are pure.
    pub fn new() -> Self {
        Self {
            settings: TreeSettings::new(Criterion::SquaredError, MaxFeatures::All),
            random_state: 0,
            fitted: None,
        }
    }
}

tree_common!(DecisionTreeRegressor, "DecisionTreeRegressor");

impl Estimator for DecisionTreeRegressor {
    fn fit(&mut self, x: ArrayView2<'_, f64>, y: ArrayView1<'_, f64>) -> Result<()> {
        let params = self.settings.validate(false)?;
        check_xy(x, y, "DecisionTreeRegressor")?;
        let cols = columns(x);
        let weights = vec![1.0; x.nrows()];
        let mut rng = StdRng::seed_from_u64(self.random_state);
        let tree = builder::grow(&cols, &Target::Values(y), &weights, &params, &mut rng);
        self.fitted = Some(FittedTree {
            tree,
            n_features: x.ncols(),
        });
        Ok(())
    }

    fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        let f = self.fitted(x)?;
        Ok(x.rows()
            .into_iter()
            .map(|r| f.tree.leaf(r).value[0])
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn classifier_fits_xor_with_depth_two() {
        let x = array![[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]];
        let y = array![0.0, 1.0, 1.0, 0.0];
        let mut t = DecisionTreeClassifier::new();
        t.fit(x.view(), y.view()).unwrap();
        assert_eq!(t.predict(x.view()).unwrap(), y);
        assert_eq!(t.depth(), Some(2));
        assert_eq!(t.n_leaves(), Some(4));
    }

    #[test]
    fn max_depth_and_leaf_size_limit_growth() {
        let x = array![[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]];
        let y = array![0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
        let mut t = DecisionTreeClassifier::new().max_depth(Some(1));
        t.fit(x.view(), y.view()).unwrap();
        assert_eq!(t.depth(), Some(1));
        let mut t = DecisionTreeClassifier::new().min_samples_leaf(3);
        t.fit(x.view(), y.view()).unwrap();
        assert!(t.n_leaves().unwrap() <= 2);
    }

    #[test]
    fn params_round_trip_and_validation() {
        let mut t = DecisionTreeClassifier::new();
        t.set_param("max_depth", 3.into()).unwrap();
        t.set_param("criterion", "entropy".into()).unwrap();
        t.set_param("max_features", "sqrt".into()).unwrap();
        t.set_param("max_depth", "none".into()).unwrap();
        assert!(
            t.get_params()
                .contains(&("criterion".into(), "entropy".into()))
        );
        assert!(t.set_param("criterion", "squared_error".into()).is_ok());
        assert!(
            t.fit(array![[1.0], [2.0]].view(), array![0.0, 1.0].view())
                .is_err()
        );
        assert!(t.set_param("bogus", 1.into()).is_err());
    }

    #[test]
    fn regressor_predicts_step_function() {
        let x = array![[1.0], [2.0], [3.0], [4.0]];
        let y = array![5.0, 5.0, 9.0, 9.0];
        let mut t = DecisionTreeRegressor::new();
        t.fit(x.view(), y.view()).unwrap();
        assert_eq!(
            t.predict(array![[1.5], [3.5]].view()).unwrap(),
            array![5.0, 9.0]
        );
        assert_eq!(t.feature_importances().unwrap(), array![1.0]);
    }
}
