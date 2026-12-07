//! Random forests — the `sklearn.ensemble` counterpart.
//!
//! Each tree is trained on a bootstrap sample with a random subset of features
//! per split, exactly as in scikit-learn. With the default `parallel` feature,
//! trees are trained and evaluated on all CPU cores.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::error::{LearnError, Result};
use crate::params::{ParamValue, Params, unknown};
use crate::traits::Estimator;
use crate::tree::builder::{self, GrowParams, Target, Tree};
use crate::tree::{Criterion, MaxFeatures, TreeSettings, argmax, columns, encode_classes};
use crate::validation::{check_n_features, check_x_finite, check_xy};

/// Settings shared by both forests.
#[derive(Debug, Clone, Copy)]
struct ForestSettings {
    tree: TreeSettings,
    n_estimators: usize,
    bootstrap: bool,
    max_samples: Option<f64>,
    random_state: u64,
}

impl ForestSettings {
    fn get_params(&self) -> Vec<(String, ParamValue)> {
        let mut p = vec![
            ("n_estimators".to_string(), self.n_estimators.into()),
            ("bootstrap".into(), self.bootstrap.into()),
            (
                "max_samples".into(),
                match self.max_samples {
                    Some(f) => f.into(),
                    None => "none".into(),
                },
            ),
            ("random_state".into(), (self.random_state as i64).into()),
        ];
        p.extend(self.tree.get_params());
        p
    }

    fn set_param(&mut self, name: &str, value: ParamValue, who: &'static str) -> Result<()> {
        match name {
            "n_estimators" => self.n_estimators = value.as_usize(name)?,
            "bootstrap" => self.bootstrap = value.as_bool(name)?,
            "random_state" => self.random_state = value.as_usize(name)? as u64,
            "max_samples" => {
                self.max_samples = match &value {
                    ParamValue::Str(s) if s.eq_ignore_ascii_case("none") => None,
                    v => Some(v.as_f64(name)?),
                }
            }
            _ => {
                if !self.tree.set_param(name, &value)? {
                    return Err(unknown(name, who));
                }
            }
        }
        Ok(())
    }

    fn validate(&self, classifier: bool) -> Result<GrowParams> {
        if self.n_estimators == 0 {
            return Err(LearnError::InvalidParameter(
                "n_estimators must be at least 1".into(),
            ));
        }
        if let Some(f) = self.max_samples {
            if !(f > 0.0 && f <= 1.0) {
                return Err(LearnError::InvalidParameter(format!(
                    "max_samples must be a fraction in (0, 1], got {f}"
                )));
            }
        }
        self.tree.validate(classifier)
    }

    /// Per-tree seeds derived from `random_state`, so results do not depend on
    /// how many threads run.
    fn seeds(&self) -> Vec<u64> {
        let mut r = StdRng::seed_from_u64(self.random_state);
        (0..self.n_estimators).map(|_| r.random()).collect()
    }

    /// Bootstrap weights: how many times each sample was drawn.
    fn sample_weights(&self, n: usize, rng: &mut StdRng) -> Vec<f64> {
        if !self.bootstrap {
            return vec![1.0; n];
        }
        let draws = self
            .max_samples
            .map_or(n, |f| ((f * n as f64).round() as usize).max(1));
        let mut w = vec![0.0; n];
        for _ in 0..draws {
            w[rng.random_range(0..n)] += 1.0;
        }
        w
    }
}

/// Trains every tree, in parallel when the `parallel` feature is on.
fn grow_all(
    settings: &ForestSettings,
    params: &GrowParams,
    cols: &Array2<f64>,
    target: &Target<'_>,
) -> Vec<Tree> {
    let n = cols.ncols();
    let one = |seed: u64| {
        let mut rng = StdRng::seed_from_u64(seed);
        let weights = settings.sample_weights(n, &mut rng);
        builder::grow(cols, target, &weights, params, &mut rng)
    };
    let seeds = settings.seeds();
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        seeds.into_par_iter().map(one).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        seeds.into_iter().map(one).collect()
    }
}

/// Averages each tree's leaf values for every row of `x`.
fn average_leaves(trees: &[Tree], x: ArrayView2<'_, f64>, width: usize) -> Array2<f64> {
    let row_mean = |row: ArrayView1<'_, f64>| {
        let mut acc = vec![0.0; width];
        for t in trees {
            for (a, v) in acc.iter_mut().zip(&t.leaf(row).value) {
                *a += v;
            }
        }
        acc.into_iter()
            .map(|v| v / trees.len() as f64)
            .collect::<Vec<_>>()
    };
    let rows: Vec<Vec<f64>> = {
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            (0..x.nrows())
                .into_par_iter()
                .map(|i| row_mean(x.row(i)))
                .collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            (0..x.nrows()).map(|i| row_mean(x.row(i))).collect()
        }
    };
    let mut out = Array2::<f64>::zeros((x.nrows(), width));
    for (i, r) in rows.into_iter().enumerate() {
        for (j, v) in r.into_iter().enumerate() {
            out[[i, j]] = v;
        }
    }
    out
}

fn mean_importances(trees: &[Tree], n_features: usize) -> Array1<f64> {
    let mut acc = Array1::<f64>::zeros(n_features);
    for t in trees {
        acc += &Array1::from(t.normalized_importances());
    }
    let total = acc.sum();
    if total > 0.0 { acc / total } else { acc }
}

#[derive(Debug, Clone)]
struct Fitted {
    trees: Vec<Tree>,
    n_features: usize,
}

macro_rules! forest_common {
    ($t:ident, $label:literal) => {
        impl $t {
            /// Sets the number of trees (default 100).
            pub fn n_estimators(mut self, n: usize) -> Self {
                self.settings.n_estimators = n;
                self
            }

            /// Sets the maximum depth of each tree (`None` = grow until pure).
            pub fn max_depth(mut self, depth: Option<usize>) -> Self {
                self.settings.tree.max_depth = depth;
                self
            }

            /// Sets the minimum number of samples needed to split a node (default 2).
            pub fn min_samples_split(mut self, n: usize) -> Self {
                self.settings.tree.min_samples_split = n;
                self
            }

            /// Sets the minimum number of samples in each leaf (default 1).
            pub fn min_samples_leaf(mut self, n: usize) -> Self {
                self.settings.tree.min_samples_leaf = n;
                self
            }

            /// Sets how many features each split may consider.
            pub fn max_features(mut self, m: MaxFeatures) -> Self {
                self.settings.tree.max_features = m;
                self
            }

            /// Turns bootstrap sampling on or off (default on).
            pub fn bootstrap(mut self, on: bool) -> Self {
                self.settings.bootstrap = on;
                self
            }

            /// Draws this fraction of the samples for each tree's bootstrap.
            pub fn max_samples(mut self, fraction: Option<f64>) -> Self {
                self.settings.max_samples = fraction;
                self
            }

            /// Sets the seed. The same seed always gives the same forest,
            /// whatever the number of threads.
            pub fn random_state(mut self, seed: u64) -> Self {
                self.settings.random_state = seed;
                self
            }

            /// Mean impurity-decrease importance of each feature, summing to 1.
            pub fn feature_importances(&self) -> Option<Array1<f64>> {
                self.fitted
                    .as_ref()
                    .map(|f| mean_importances(&f.trees, f.n_features))
            }

            fn fitted(&self, x: ArrayView2<'_, f64>) -> Result<&Fitted> {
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
                self.settings.get_params()
            }
            fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
                self.settings.set_param(name, value, $label)
            }
        }
    };
}

/// A random forest classifier — `sklearn.ensemble.RandomForestClassifier`.
///
/// Defaults match scikit-learn: 100 trees, Gini, `max_features = sqrt`,
/// bootstrap sampling, trees grown until their leaves are pure.
///
/// ```
/// use learnkit::prelude::*;
/// use learnkit::datasets::make_blobs;
///
/// let (x, y) = make_blobs(200, 4, 3, 3.0, Some(0));
/// let mut forest = RandomForestClassifier::new().n_estimators(50).random_state(42);
/// forest.fit(x.view(), y.view()).unwrap();
/// let acc = accuracy_score(y.view(), forest.predict(x.view()).unwrap().view()).unwrap();
/// assert!(acc > 0.9);
/// ```
#[derive(Debug, Clone)]
pub struct RandomForestClassifier {
    settings: ForestSettings,
    classes: Vec<f64>,
    fitted: Option<Fitted>,
}

impl Default for RandomForestClassifier {
    fn default() -> Self {
        Self::new()
    }
}

impl RandomForestClassifier {
    /// 100 Gini trees with `sqrt(n_features)` features per split.
    pub fn new() -> Self {
        Self {
            settings: ForestSettings {
                tree: TreeSettings::new(Criterion::Gini, MaxFeatures::Sqrt),
                n_estimators: 100,
                bootstrap: true,
                max_samples: None,
                random_state: 0,
            },
            classes: Vec::new(),
            fitted: None,
        }
    }

    /// Sets the split criterion (`Gini` or `Entropy`).
    pub fn criterion(mut self, c: Criterion) -> Self {
        self.settings.tree.criterion = c;
        self
    }
}

forest_common!(RandomForestClassifier, "RandomForestClassifier");

impl Estimator for RandomForestClassifier {
    fn fit(&mut self, x: ArrayView2<'_, f64>, y: ArrayView1<'_, f64>) -> Result<()> {
        let params = self.settings.validate(true)?;
        check_xy(x, y, "RandomForestClassifier")?;
        let (classes, idx) = encode_classes(y);
        let cols = columns(x);
        let trees = grow_all(
            &self.settings,
            &params,
            &cols,
            &Target::Classes(&idx, classes.len()),
        );
        self.classes = classes;
        self.fitted = Some(Fitted {
            trees,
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
        Ok(average_leaves(&f.trees, x, self.classes.len()))
    }

    fn is_classifier(&self) -> bool {
        true
    }

    fn classes(&self) -> Option<&[f64]> {
        self.fitted.as_ref().map(|_| self.classes.as_slice())
    }
}

/// A random forest regressor — `sklearn.ensemble.RandomForestRegressor`.
///
/// Defaults match scikit-learn: 100 trees, squared error, all features per
/// split, bootstrap sampling.
#[derive(Debug, Clone)]
pub struct RandomForestRegressor {
    settings: ForestSettings,
    fitted: Option<Fitted>,
}

impl Default for RandomForestRegressor {
    fn default() -> Self {
        Self::new()
    }
}

impl RandomForestRegressor {
    /// 100 squared-error trees using every feature per split.
    pub fn new() -> Self {
        Self {
            settings: ForestSettings {
                tree: TreeSettings::new(Criterion::SquaredError, MaxFeatures::All),
                n_estimators: 100,
                bootstrap: true,
                max_samples: None,
                random_state: 0,
            },
            fitted: None,
        }
    }
}

forest_common!(RandomForestRegressor, "RandomForestRegressor");

impl Estimator for RandomForestRegressor {
    fn fit(&mut self, x: ArrayView2<'_, f64>, y: ArrayView1<'_, f64>) -> Result<()> {
        let params = self.settings.validate(false)?;
        check_xy(x, y, "RandomForestRegressor")?;
        let cols = columns(x);
        let trees = grow_all(&self.settings, &params, &cols, &Target::Values(y));
        self.fitted = Some(Fitted {
            trees,
            n_features: x.ncols(),
        });
        Ok(())
    }

    fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        let f = self.fitted(x)?;
        Ok(average_leaves(&f.trees, x, 1).column(0).to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::datasets::{make_blobs, make_regression};
    use crate::metrics::{accuracy_score, r2_score};
    use crate::model_selection::{GridSearchCV, ParamGrid};
    use crate::traits::Estimator;

    #[test]
    fn classifier_is_accurate_and_deterministic() {
        let (x, y) = make_blobs(300, 5, 3, 4.0, Some(1));
        let mut a = RandomForestClassifier::new()
            .n_estimators(30)
            .random_state(7);
        let mut b = a.clone();
        a.fit(x.view(), y.view()).unwrap();
        b.fit(x.view(), y.view()).unwrap();
        let pa = a.predict_proba(x.view()).unwrap();
        assert_eq!(pa, b.predict_proba(x.view()).unwrap());
        for row in pa.rows() {
            assert!((row.sum() - 1.0).abs() < 1e-9);
        }
        let acc = accuracy_score(y.view(), a.predict(x.view()).unwrap().view()).unwrap();
        assert!(acc > 0.95, "{acc}");
        let imp = a.feature_importances().unwrap();
        assert!((imp.sum() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn regressor_fits_linear_signal() {
        let (x, y) = make_regression(300, 4, 1.0, Some(2));
        let mut f = RandomForestRegressor::new()
            .n_estimators(40)
            .random_state(3);
        f.fit(x.view(), y.view()).unwrap();
        let r2 = r2_score(y.view(), f.predict(x.view()).unwrap().view()).unwrap();
        assert!(r2 > 0.9, "{r2}");
    }

    #[test]
    fn works_in_grid_search_and_validates() {
        let (x, y) = make_blobs(90, 3, 2, 2.0, Some(4));
        let grid = ParamGrid::new()
            .add("max_depth", [2, 4])
            .add("n_estimators", [5, 10]);
        let mut gs = GridSearchCV::new(RandomForestClassifier::new(), grid);
        gs.fit(x.view(), y.view()).unwrap();
        assert!(gs.best_score().unwrap() > 0.9);

        let mut bad = RandomForestClassifier::new().n_estimators(0);
        assert!(bad.fit(x.view(), y.view()).is_err());
        let mut bad = RandomForestRegressor::new().criterion_for_test(Criterion::Gini);
        assert!(bad.fit(x.view(), y.view()).is_err());
    }

    impl RandomForestRegressor {
        fn criterion_for_test(mut self, c: Criterion) -> Self {
            self.settings.tree.criterion = c;
            self
        }
    }
}
