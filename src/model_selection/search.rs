use std::sync::Arc;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

use super::scoring::Scoring;
use super::split::{CrossValidator, Fold, KFold, StratifiedKFold};
use crate::error::{LearnError, Result};
use crate::params::{ParamValue, Params, split_nested, unknown};
use crate::traits::Estimator;

/// 5-fold stratified CV for classifiers, 5-fold plain CV otherwise —
/// scikit-learn's `cv=5` default.
pub fn default_cv(est: &dyn Estimator) -> Arc<dyn CrossValidator> {
    if est.is_classifier() {
        Arc::new(StratifiedKFold::new(5))
    } else {
        Arc::new(KFold::new(5))
    }
}

/// Fits a fresh clone of `est` on the training part of a fold and scores it on the test part.
fn fit_and_score(
    est: &dyn Estimator,
    params: &[(String, ParamValue)],
    x: ArrayView2<'_, f64>,
    y: ArrayView1<'_, f64>,
    fold: &Fold,
    scoring: Scoring,
) -> Result<f64> {
    let mut model = est.clone_box();
    model.set_params(params)?;
    let (train, test) = fold;
    let xt = x.select(Axis(0), train);
    let yt = y.select(Axis(0), train);
    model.fit(xt.view(), yt.view())?;
    let xv = x.select(Axis(0), test);
    let yv = y.select(Axis(0), test);
    scoring.score(model.as_ref(), xv.view(), yv.view())
}

/// Runs `f` over `jobs`, on all cores when the `parallel` feature is on.
fn run<J: Sync, T: Send>(jobs: &[J], f: impl Fn(&J) -> Result<T> + Sync + Send) -> Result<Vec<T>> {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        jobs.par_iter().map(f).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        jobs.iter().map(f).collect()
    }
}

/// Scores an estimator with cross-validation —
/// `sklearn.model_selection.cross_val_score`.
///
/// The estimator itself is not changed; each fold trains a fresh clone. With the
/// default `parallel` feature, folds run on all CPU cores.
///
/// ```
/// use learnkit::prelude::*;
/// use learnkit::datasets::make_regression;
///
/// let (x, y) = make_regression(100, 3, 0.1, Some(0));
/// let scores = cross_val_score(&LinearRegression::new(), x.view(), y.view(),
///                              &KFold::new(5), Scoring::R2).unwrap();
/// assert_eq!(scores.len(), 5);
/// assert!(scores.mean().unwrap() > 0.9);
/// ```
pub fn cross_val_score(
    est: &dyn Estimator,
    x: ArrayView2<'_, f64>,
    y: ArrayView1<'_, f64>,
    cv: &dyn CrossValidator,
    scoring: Scoring,
) -> Result<Array1<f64>> {
    if x.nrows() != y.len() {
        return Err(LearnError::ShapeMismatch(format!(
            "X has {} rows but y has {} values",
            x.nrows(),
            y.len()
        )));
    }
    let folds = cv.split(x.nrows(), Some(y))?;
    let scores = run(&folds, |fold| fit_and_score(est, &[], x, y, fold, scoring))?;
    Ok(Array1::from(scores))
}

/// The hyper-parameter values to try in a [`GridSearchCV`]. Every combination
/// is tried.
///
/// ```
/// use learnkit::model_selection::ParamGrid;
///
/// let grid = ParamGrid::new()
///     .add("clf__c", [0.1, 1.0, 10.0])
///     .add("clf__fit_intercept", [true, false]);
/// assert_eq!(grid.candidates().len(), 6);
/// ```
#[derive(Debug, Clone, Default)]
pub struct ParamGrid {
    entries: Vec<(String, Vec<ParamValue>)>,
}

impl ParamGrid {
    /// An empty grid (one candidate: the estimator as it is).
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a parameter and the values to try for it.
    pub fn add<V: Into<ParamValue>>(
        mut self,
        name: impl Into<String>,
        values: impl IntoIterator<Item = V>,
    ) -> Self {
        self.entries
            .push((name.into(), values.into_iter().map(Into::into).collect()));
        self
    }

    /// Every combination of values, in a stable order (last parameter varies fastest).
    pub fn candidates(&self) -> Vec<Vec<(String, ParamValue)>> {
        let mut out: Vec<Vec<(String, ParamValue)>> = vec![Vec::new()];
        for (name, values) in &self.entries {
            let mut next = Vec::with_capacity(out.len() * values.len());
            for base in &out {
                for v in values {
                    let mut c = base.clone();
                    c.push((name.clone(), v.clone()));
                    next.push(c);
                }
            }
            out = next;
        }
        out
    }
}

/// Everything [`GridSearchCV`] measured, one entry per candidate.
#[derive(Debug, Clone)]
pub struct CvResults {
    /// The parameters of each candidate.
    pub params: Vec<Vec<(String, ParamValue)>>,
    /// Mean score over folds.
    pub mean_test_score: Vec<f64>,
    /// Standard deviation of the score over folds.
    pub std_test_score: Vec<f64>,
    /// The score on every fold.
    pub split_test_scores: Vec<Vec<f64>>,
    /// Rank of each candidate (1 = best).
    pub rank_test_score: Vec<usize>,
}

/// Tries every combination in a [`ParamGrid`] with cross-validation and keeps the
/// best — `sklearn.model_selection.GridSearchCV`.
///
/// After `fit`, the best estimator is refitted on all the data, and
/// `GridSearchCV` itself predicts with it. With the default `parallel` feature,
/// every candidate × fold runs on all CPU cores.
///
/// If any candidate fails to fit, `fit` returns that error.
///
/// ```
/// use learnkit::prelude::*;
/// use learnkit::datasets::make_blobs;
///
/// let (x, y) = make_blobs(120, 2, 2, 1.0, Some(3));
/// let pipe = Pipeline::new()
///     .transform("scale", StandardScaler::new())
///     .estimator("knn", KNeighborsClassifier::new());
///
/// let mut search = GridSearchCV::new(pipe, ParamGrid::new().add("knn__n_neighbors", [1, 5, 15]));
/// search.fit(x.view(), y.view()).unwrap();
/// println!("best: {:?} -> {:.3}", search.best_params().unwrap(), search.best_score().unwrap());
/// ```
#[derive(Clone)]
pub struct GridSearchCV {
    estimator: Box<dyn Estimator>,
    grid: ParamGrid,
    cv: Option<Arc<dyn CrossValidator>>,
    scoring: Option<Scoring>,
    /// Refit the best candidate on all data after the search (default `true`).
    pub refit: bool,
    results: Option<CvResults>,
    best_index: Option<usize>,
    best_estimator: Option<Box<dyn Estimator>>,
}

impl std::fmt::Debug for GridSearchCV {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GridSearchCV")
            .field("estimator", &self.estimator.name())
            .field("grid", &self.grid)
            .field("scoring", &self.scoring)
            .field("refit", &self.refit)
            .finish()
    }
}

impl GridSearchCV {
    /// A search over `grid` for `estimator`, with 5-fold CV and the default score.
    pub fn new(estimator: impl Estimator + 'static, grid: ParamGrid) -> Self {
        Self {
            estimator: Box::new(estimator),
            grid,
            cv: None,
            scoring: None,
            refit: true,
            results: None,
            best_index: None,
            best_estimator: None,
        }
    }

    /// Uses a different splitter, e.g. `KFold::new(10).shuffle(0)`.
    pub fn cv(mut self, cv: impl CrossValidator + 'static) -> Self {
        self.cv = Some(Arc::new(cv));
        self
    }

    /// Uses a different score (default: accuracy for classifiers, R² otherwise).
    pub fn scoring(mut self, scoring: Scoring) -> Self {
        self.scoring = Some(scoring);
        self
    }

    /// Turns refitting the best candidate on or off.
    pub fn refit(mut self, on: bool) -> Self {
        self.refit = on;
        self
    }

    /// All measurements, after `fit`.
    pub fn cv_results(&self) -> Option<&CvResults> {
        self.results.as_ref()
    }

    /// The best candidate's parameters, after `fit`.
    pub fn best_params(&self) -> Option<&[(String, ParamValue)]> {
        let (r, i) = (self.results.as_ref()?, self.best_index?);
        Some(&r.params[i])
    }

    /// The best candidate's mean CV score, after `fit`.
    pub fn best_score(&self) -> Option<f64> {
        let (r, i) = (self.results.as_ref()?, self.best_index?);
        Some(r.mean_test_score[i])
    }

    /// The best candidate refitted on all data (needs `refit`), after `fit`.
    pub fn best_estimator(&self) -> Option<&dyn Estimator> {
        self.best_estimator.as_deref()
    }

    fn fitted(&self) -> Result<&dyn Estimator> {
        self.best_estimator
            .as_deref()
            .ok_or(if self.results.is_some() {
                LearnError::NotSupported(
                    "GridSearchCV was created with refit(false), so it cannot predict".into(),
                )
            } else {
                LearnError::NotFitted("GridSearchCV")
            })
    }
}

impl Params for GridSearchCV {
    fn name(&self) -> &'static str {
        "GridSearchCV"
    }
    fn get_params(&self) -> Vec<(String, ParamValue)> {
        let mut out = vec![("refit".to_string(), self.refit.into())];
        out.extend(
            self.estimator
                .get_params()
                .into_iter()
                .map(|(k, v)| (format!("estimator__{k}"), v)),
        );
        out
    }
    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        if name == "refit" {
            self.refit = value.as_bool(name)?;
            return Ok(());
        }
        match split_nested(name) {
            Some(("estimator", rest)) => self.estimator.set_param(rest, value),
            _ => Err(unknown(name, "GridSearchCV")),
        }
    }
}

impl Estimator for GridSearchCV {
    fn fit(&mut self, x: ArrayView2<'_, f64>, y: ArrayView1<'_, f64>) -> Result<()> {
        if x.nrows() != y.len() {
            return Err(LearnError::ShapeMismatch(format!(
                "X has {} rows but y has {} values",
                x.nrows(),
                y.len()
            )));
        }
        let est = self.estimator.as_ref();
        let cv = self.cv.clone().unwrap_or_else(|| default_cv(est));
        let scoring = self.scoring.unwrap_or_else(|| Scoring::default_for(est));
        let candidates = self.grid.candidates();
        // Check every name up front so typos fail fast with a clear message.
        for c in &candidates {
            est.clone_box().set_params(c)?;
        }
        let folds = cv.split(x.nrows(), Some(y))?;
        let jobs: Vec<(usize, usize)> = (0..candidates.len())
            .flat_map(|c| (0..folds.len()).map(move |f| (c, f)))
            .collect();
        let flat = run(&jobs, |&(c, f)| {
            fit_and_score(est, &candidates[c], x, y, &folds[f], scoring)
        })?;

        let k = folds.len();
        let split_test_scores: Vec<Vec<f64>> = flat.chunks(k).map(|c| c.to_vec()).collect();
        let mean: Vec<f64> = split_test_scores
            .iter()
            .map(|s| s.iter().sum::<f64>() / k as f64)
            .collect();
        let std: Vec<f64> = split_test_scores
            .iter()
            .zip(&mean)
            .map(|(s, m)| (s.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / k as f64).sqrt())
            .collect();
        // Means closer than 1e-12 count as equal, so floating-point noise does not
        // decide the winner; among equals the earliest candidate wins.
        let tie = |a: f64, b: f64| (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.0);
        let rank: Vec<usize> = mean
            .iter()
            .map(|&m| 1 + mean.iter().filter(|&&o| o > m && !tie(o, m)).count())
            .collect();
        let best = rank
            .iter()
            .position(|&r| r == 1)
            .expect("at least one candidate");

        self.best_estimator = if self.refit {
            let mut m = self.estimator.clone_box();
            m.set_params(&candidates[best])?;
            m.fit(x, y)?;
            Some(m)
        } else {
            None
        };
        self.best_index = Some(best);
        self.results = Some(CvResults {
            params: candidates,
            mean_test_score: mean,
            std_test_score: std,
            split_test_scores,
            rank_test_score: rank,
        });
        Ok(())
    }

    fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        self.fitted()?.predict(x)
    }

    fn predict_proba(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        self.fitted()?.predict_proba(x)
    }

    fn is_classifier(&self) -> bool {
        self.estimator.is_classifier()
    }

    fn classes(&self) -> Option<&[f64]> {
        self.best_estimator.as_ref().and_then(|e| e.classes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::datasets::{make_blobs, make_regression};
    use crate::linear_model::{LogisticRegression, Ridge};
    use crate::neighbors::KNeighborsClassifier;
    use crate::pipeline::Pipeline;
    use crate::preprocessing::StandardScaler;

    #[test]
    fn grid_candidates_order() {
        let g = ParamGrid::new().add("a", [1, 2]).add("b", ["x", "y"]);
        let c = g.candidates();
        assert_eq!(c.len(), 4);
        assert_eq!(
            c[1],
            vec![("a".to_string(), 1.into()), ("b".to_string(), "y".into())]
        );
        assert_eq!(ParamGrid::new().candidates().len(), 1);
    }

    #[test]
    fn cross_val_score_regression() {
        let (x, y) = make_regression(80, 4, 0.5, Some(1));
        let s = cross_val_score(
            &Ridge::new(),
            x.view(),
            y.view(),
            &KFold::new(4),
            Scoring::R2,
        )
        .unwrap();
        assert_eq!(s.len(), 4);
        assert!(s.iter().all(|&v| v > 0.9), "{s:?}");
    }

    #[test]
    fn grid_search_picks_sensible_k() {
        let (x, y) = make_blobs(150, 2, 3, 1.5, Some(5));
        let pipe = Pipeline::new()
            .transform("scale", StandardScaler::new())
            .estimator("knn", KNeighborsClassifier::new());
        let mut gs = GridSearchCV::new(pipe, ParamGrid::new().add("knn__n_neighbors", [1, 7, 25]))
            .cv(StratifiedKFold::new(5).shuffle(0));
        gs.fit(x.view(), y.view()).unwrap();
        let r = gs.cv_results().unwrap();
        assert_eq!(r.mean_test_score.len(), 3);
        assert_eq!(r.split_test_scores[0].len(), 5);
        assert!(r.rank_test_score.contains(&1));
        assert!(gs.best_score().unwrap() > 0.8);
        let pred = gs.predict(x.view()).unwrap();
        assert_eq!(pred.len(), 150);
        assert!(gs.is_classifier());
    }

    #[test]
    fn grid_search_rejects_typos_and_roc_auc_works() {
        let (x, y) = make_blobs(60, 2, 2, 1.0, Some(2));
        let mut gs =
            GridSearchCV::new(LogisticRegression::new(), ParamGrid::new().add("cc", [1.0]));
        assert!(matches!(
            gs.fit(x.view(), y.view()),
            Err(LearnError::UnknownParameter { .. })
        ));

        let mut gs = GridSearchCV::new(
            LogisticRegression::new(),
            ParamGrid::new().add("c", [0.01, 1.0]),
        )
        .scoring(Scoring::RocAuc)
        .refit(false);
        gs.fit(x.view(), y.view()).unwrap();
        assert!(gs.best_score().unwrap() > 0.9);
        assert!(matches!(
            gs.predict(x.view()),
            Err(LearnError::NotSupported(_))
        ));
    }
}
