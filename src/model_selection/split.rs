use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;

use crate::error::{LearnError, Result};
use crate::validation::unique_sorted;

/// `(train_indices, test_indices)` for one fold.
pub type Fold = (Vec<usize>, Vec<usize>);

/// Anything that splits `n` samples into cross-validation folds.
pub trait CrossValidator: Send + Sync {
    /// Produces the folds. `y` is used by stratified splitters and ignored by others.
    fn split(&self, n_samples: usize, y: Option<ArrayView1<'_, f64>>) -> Result<Vec<Fold>>;
}

fn rng(seed: Option<u64>) -> StdRng {
    match seed {
        Some(s) => StdRng::seed_from_u64(s),
        None => StdRng::from_os_rng(),
    }
}

/// Splits samples into `k` consecutive folds — `sklearn.model_selection.KFold`.
///
/// The first `n % k` folds get one extra sample, as in scikit-learn.
#[derive(Debug, Clone)]
pub struct KFold {
    /// Number of folds (≥ 2).
    pub n_splits: usize,
    /// Shuffle before splitting.
    pub shuffle: bool,
    /// Seed for the shuffle; `None` uses fresh randomness.
    pub seed: Option<u64>,
}

impl KFold {
    /// `n_splits` folds without shuffling.
    pub fn new(n_splits: usize) -> Self {
        Self {
            n_splits,
            shuffle: false,
            seed: None,
        }
    }

    /// Shuffles with the given seed before splitting.
    pub fn shuffle(mut self, seed: u64) -> Self {
        self.shuffle = true;
        self.seed = Some(seed);
        self
    }
}

fn check_splits(n_splits: usize, n: usize) -> Result<()> {
    if n_splits < 2 {
        return Err(LearnError::InvalidParameter(format!(
            "n_splits must be at least 2, got {n_splits}"
        )));
    }
    if n_splits > n {
        return Err(LearnError::InvalidParameter(format!(
            "cannot make {n_splits} folds from {n} samples"
        )));
    }
    Ok(())
}

impl CrossValidator for KFold {
    fn split(&self, n: usize, _y: Option<ArrayView1<'_, f64>>) -> Result<Vec<Fold>> {
        check_splits(self.n_splits, n)?;
        let mut idx: Vec<usize> = (0..n).collect();
        if self.shuffle {
            idx.shuffle(&mut rng(self.seed));
        }
        let mut folds = Vec::with_capacity(self.n_splits);
        let mut start = 0;
        for f in 0..self.n_splits {
            let size = n / self.n_splits + usize::from(f < n % self.n_splits);
            let test: Vec<usize> = idx[start..start + size].to_vec();
            let train: Vec<usize> = idx[..start]
                .iter()
                .chain(&idx[start + size..])
                .copied()
                .collect();
            folds.push((train, test));
            start += size;
        }
        Ok(folds)
    }
}

/// Like [`KFold`] but keeps each class's share the same in every fold —
/// `sklearn.model_selection.StratifiedKFold`. Use it for classification.
#[derive(Debug, Clone)]
pub struct StratifiedKFold {
    /// Number of folds (≥ 2).
    pub n_splits: usize,
    /// Shuffle within each class before splitting.
    pub shuffle: bool,
    /// Seed for the shuffle; `None` uses fresh randomness.
    pub seed: Option<u64>,
}

impl StratifiedKFold {
    /// `n_splits` stratified folds without shuffling.
    pub fn new(n_splits: usize) -> Self {
        Self {
            n_splits,
            shuffle: false,
            seed: None,
        }
    }

    /// Shuffles with the given seed before splitting.
    pub fn shuffle(mut self, seed: u64) -> Self {
        self.shuffle = true;
        self.seed = Some(seed);
        self
    }
}

impl CrossValidator for StratifiedKFold {
    fn split(&self, n: usize, y: Option<ArrayView1<'_, f64>>) -> Result<Vec<Fold>> {
        check_splits(self.n_splits, n)?;
        let y = y.ok_or_else(|| LearnError::InvalidParameter("StratifiedKFold needs y".into()))?;
        if y.len() != n {
            return Err(LearnError::ShapeMismatch(format!(
                "StratifiedKFold: y has {} values for {n} samples",
                y.len()
            )));
        }
        let mut r = rng(self.seed);
        // Deal each class's samples round-robin across folds, continuing where
        // the previous class stopped, so fold sizes differ by at most one.
        let mut fold_of = vec![0usize; n];
        let mut next = 0usize;
        for label in unique_sorted(y) {
            let mut members: Vec<usize> = (0..n).filter(|&i| y[i] == label).collect();
            if self.shuffle {
                members.shuffle(&mut r);
            }
            for i in members {
                fold_of[i] = next % self.n_splits;
                next += 1;
            }
        }
        Ok((0..self.n_splits)
            .map(|f| {
                let test: Vec<usize> = (0..n).filter(|&i| fold_of[i] == f).collect();
                let train: Vec<usize> = (0..n).filter(|&i| fold_of[i] != f).collect();
                (train, test)
            })
            .collect())
    }
}

/// The four arrays returned by [`train_test_split`].
#[derive(Debug, Clone)]
pub struct TrainTestSplit {
    /// Training features.
    pub x_train: Array2<f64>,
    /// Test features.
    pub x_test: Array2<f64>,
    /// Training targets.
    pub y_train: Array1<f64>,
    /// Test targets.
    pub y_test: Array1<f64>,
}

/// Randomly splits data into a training and a test part —
/// `sklearn.model_selection.train_test_split`.
///
/// `test_size` is the fraction of samples (0 < test_size < 1) put in the test
/// part, rounded up as in scikit-learn. Pass a `seed` for a reproducible split.
///
/// ```
/// use learnkit::model_selection::train_test_split;
/// use ndarray::{Array1, Array2};
///
/// let x = Array2::<f64>::zeros((10, 2));
/// let y = Array1::<f64>::zeros(10);
/// let s = train_test_split(x.view(), y.view(), 0.3, Some(42)).unwrap();
/// assert_eq!((s.x_train.nrows(), s.x_test.nrows()), (7, 3));
/// ```
pub fn train_test_split(
    x: ArrayView2<'_, f64>,
    y: ArrayView1<'_, f64>,
    test_size: f64,
    seed: Option<u64>,
) -> Result<TrainTestSplit> {
    let n = check_tts(x, y, test_size)?;
    let mut idx: Vec<usize> = (0..n).collect();
    idx.shuffle(&mut rng(seed));
    let n_test = ((n as f64) * test_size).ceil() as usize;
    let (test, train) = idx.split_at(n_test);
    Ok(take(x, y, train, test))
}

/// Like [`train_test_split`] but keeps the class proportions of `y` in both
/// parts (`stratify=y` in scikit-learn).
pub fn train_test_split_stratified(
    x: ArrayView2<'_, f64>,
    y: ArrayView1<'_, f64>,
    test_size: f64,
    seed: Option<u64>,
) -> Result<TrainTestSplit> {
    let n = check_tts(x, y, test_size)?;
    let mut r = rng(seed);
    let (mut train, mut test) = (Vec::new(), Vec::new());
    for label in unique_sorted(y) {
        let mut members: Vec<usize> = (0..n).filter(|&i| y[i] == label).collect();
        members.shuffle(&mut r);
        let k = ((members.len() as f64) * test_size).round() as usize;
        let k = k.clamp(
            usize::from(members.len() > 1),
            members.len().saturating_sub(1),
        );
        test.extend_from_slice(&members[..k]);
        train.extend_from_slice(&members[k..]);
    }
    train.shuffle(&mut r);
    test.shuffle(&mut r);
    Ok(take(x, y, &train, &test))
}

fn check_tts(x: ArrayView2<'_, f64>, y: ArrayView1<'_, f64>, test_size: f64) -> Result<usize> {
    if !(test_size > 0.0 && test_size < 1.0) {
        return Err(LearnError::InvalidParameter(format!(
            "test_size must be between 0 and 1, got {test_size}"
        )));
    }
    if x.nrows() != y.len() {
        return Err(LearnError::ShapeMismatch(format!(
            "X has {} rows but y has {} values",
            x.nrows(),
            y.len()
        )));
    }
    if x.nrows() < 2 {
        return Err(LearnError::EmptyInput(
            "need at least 2 samples to split".into(),
        ));
    }
    Ok(x.nrows())
}

fn take(
    x: ArrayView2<'_, f64>,
    y: ArrayView1<'_, f64>,
    train: &[usize],
    test: &[usize],
) -> TrainTestSplit {
    TrainTestSplit {
        x_train: x.select(Axis(0), train),
        x_test: x.select(Axis(0), test),
        y_train: y.select(Axis(0), train),
        y_test: y.select(Axis(0), test),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array, array};

    #[test]
    fn kfold_sizes_and_coverage() {
        let folds = KFold::new(3).split(10, None).unwrap();
        let sizes: Vec<usize> = folds.iter().map(|f| f.1.len()).collect();
        assert_eq!(sizes, vec![4, 3, 3]);
        let mut all: Vec<usize> = folds.iter().flat_map(|f| f.1.clone()).collect();
        all.sort();
        assert_eq!(all, (0..10).collect::<Vec<_>>());
        for (train, test) in &folds {
            assert_eq!(train.len() + test.len(), 10);
        }
        assert_eq!(folds[0].1, vec![0, 1, 2, 3]);
    }

    #[test]
    fn kfold_shuffle_is_reproducible() {
        let a = KFold::new(4).shuffle(7).split(20, None).unwrap();
        let b = KFold::new(4).shuffle(7).split(20, None).unwrap();
        assert_eq!(a, b);
        assert!(KFold::new(1).split(5, None).is_err());
        assert!(KFold::new(6).split(5, None).is_err());
    }

    #[test]
    fn stratified_keeps_proportions() {
        let y = array![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let folds = StratifiedKFold::new(3).split(9, Some(y.view())).unwrap();
        for (_, test) in &folds {
            let ones = test.iter().filter(|&&i| y[i] == 1.0).count();
            assert_eq!(test.len(), 3);
            assert_eq!(ones, 1);
        }
    }

    #[test]
    fn train_test_split_sizes() {
        let x = Array::from_shape_fn((10, 2), |(i, j)| (i * 2 + j) as f64);
        let y = Array::from_iter((0..10).map(|i| i as f64));
        let s = train_test_split(x.view(), y.view(), 0.25, Some(0)).unwrap();
        assert_eq!(s.x_test.nrows(), 3);
        assert_eq!(s.x_train.nrows(), 7);
        // rows stay aligned with targets
        for (row, &t) in s.x_train.rows().into_iter().zip(&s.y_train) {
            assert_eq!(row[0], t * 2.0);
        }
        assert!(train_test_split(x.view(), y.view(), 1.5, None).is_err());
    }

    #[test]
    fn stratified_split() {
        let x = Array::from_shape_fn((20, 1), |(i, _)| i as f64);
        let y = Array::from_iter((0..20).map(|i| if i < 10 { 0.0 } else { 1.0 }));
        let s = train_test_split_stratified(x.view(), y.view(), 0.2, Some(1)).unwrap();
        assert_eq!(s.y_test.iter().filter(|&&v| v == 1.0).count(), 2);
        assert_eq!(s.y_test.len(), 4);
    }
}
