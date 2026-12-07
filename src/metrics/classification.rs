use std::fmt::Write as _;

use ndarray::{Array2, ArrayView1};

use crate::error::{LearnError, Result};
use crate::validation::{check_same_len, label_index, unique_sorted};

/// How per-class scores are combined in [`precision_score`], [`recall_score`]
/// and [`f1_score`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Average {
    /// Score only the given positive class (binary problems).
    Binary {
        /// The label treated as positive, usually `1.0`.
        pos_label: f64,
    },
    /// Unweighted mean over classes.
    Macro,
    /// Computed from total true/false positives over all classes.
    Micro,
    /// Mean over classes weighted by how often each class occurs in `y_true`.
    Weighted,
}

impl Average {
    /// `Binary { pos_label: 1.0 }`, scikit-learn's default.
    pub const BINARY: Average = Average::Binary { pos_label: 1.0 };
}

/// Fraction of correct predictions — `sklearn.metrics.accuracy_score`.
pub fn accuracy_score(y_true: ArrayView1<'_, f64>, y_pred: ArrayView1<'_, f64>) -> Result<f64> {
    check_same_len(y_true, y_pred, "accuracy_score")?;
    let hits = y_true.iter().zip(y_pred).filter(|(a, b)| a == b).count();
    Ok(hits as f64 / y_true.len() as f64)
}

/// Confusion matrix — `sklearn.metrics.confusion_matrix`.
///
/// Returns the matrix (rows = true class, columns = predicted class) and the
/// sorted labels that index it.
pub fn confusion_matrix(
    y_true: ArrayView1<'_, f64>,
    y_pred: ArrayView1<'_, f64>,
) -> Result<(Array2<usize>, Vec<f64>)> {
    check_same_len(y_true, y_pred, "confusion_matrix")?;
    let mut labels: Vec<f64> = y_true.iter().chain(y_pred.iter()).copied().collect();
    labels.sort_by(|a, b| a.total_cmp(b));
    labels.dedup();
    let mut m = Array2::<usize>::zeros((labels.len(), labels.len()));
    for (&t, &p) in y_true.iter().zip(y_pred) {
        let i = label_index(&labels, t).expect("present");
        let j = label_index(&labels, p).expect("present");
        m[[i, j]] += 1;
    }
    Ok((m, labels))
}

/// Per-class counts: (true positives, predicted positives, actual positives).
fn counts(
    y_true: ArrayView1<'_, f64>,
    y_pred: ArrayView1<'_, f64>,
    labels: &[f64],
) -> Vec<(f64, f64, f64)> {
    labels
        .iter()
        .map(|&l| {
            let mut tp = 0.0;
            let mut pp = 0.0;
            let mut ap = 0.0;
            for (&t, &p) in y_true.iter().zip(y_pred) {
                if p == l {
                    pp += 1.0;
                }
                if t == l {
                    ap += 1.0;
                    if p == l {
                        tp += 1.0;
                    }
                }
            }
            (tp, pp, ap)
        })
        .collect()
}

fn div(a: f64, b: f64) -> f64 {
    if b == 0.0 { 0.0 } else { a / b }
}

fn f1_from(p: f64, r: f64) -> f64 {
    div(2.0 * p * r, p + r)
}

#[derive(Clone, Copy)]
enum Kind {
    Precision,
    Recall,
    F1,
}

fn score(
    y_true: ArrayView1<'_, f64>,
    y_pred: ArrayView1<'_, f64>,
    avg: Average,
    kind: Kind,
    who: &str,
) -> Result<f64> {
    check_same_len(y_true, y_pred, who)?;
    let per = |tp: f64, pp: f64, ap: f64| {
        let p = div(tp, pp);
        let r = div(tp, ap);
        match kind {
            Kind::Precision => p,
            Kind::Recall => r,
            Kind::F1 => f1_from(p, r),
        }
    };
    match avg {
        Average::Binary { pos_label } => {
            let labels = {
                let mut l: Vec<f64> = y_true.iter().chain(y_pred.iter()).copied().collect();
                l.sort_by(|a, b| a.total_cmp(b));
                l.dedup();
                l
            };
            if labels.len() > 2 {
                return Err(LearnError::InvalidParameter(format!(
                    "{who}: Average::Binary needs at most 2 classes, found {}; use Macro, Micro or Weighted",
                    labels.len()
                )));
            }
            let (tp, pp, ap) = counts(y_true, y_pred, &[pos_label])[0];
            Ok(per(tp, pp, ap))
        }
        Average::Micro => {
            let mut labels: Vec<f64> = y_true.iter().chain(y_pred.iter()).copied().collect();
            labels.sort_by(|a, b| a.total_cmp(b));
            labels.dedup();
            let c = counts(y_true, y_pred, &labels);
            let (tp, pp, ap) = c
                .iter()
                .fold((0.0, 0.0, 0.0), |s, x| (s.0 + x.0, s.1 + x.1, s.2 + x.2));
            Ok(per(tp, pp, ap))
        }
        Average::Macro | Average::Weighted => {
            let mut labels: Vec<f64> = y_true.iter().chain(y_pred.iter()).copied().collect();
            labels.sort_by(|a, b| a.total_cmp(b));
            labels.dedup();
            let c = counts(y_true, y_pred, &labels);
            if avg == Average::Macro {
                Ok(c.iter().map(|&(tp, pp, ap)| per(tp, pp, ap)).sum::<f64>() / c.len() as f64)
            } else {
                let total: f64 = c.iter().map(|x| x.2).sum();
                Ok(c.iter()
                    .map(|&(tp, pp, ap)| per(tp, pp, ap) * ap)
                    .sum::<f64>()
                    / total)
            }
        }
    }
}

/// Precision, `tp / (tp + fp)` — `sklearn.metrics.precision_score`.
/// Returns 0 when there are no predicted positives.
pub fn precision_score(
    y_true: ArrayView1<'_, f64>,
    y_pred: ArrayView1<'_, f64>,
    average: Average,
) -> Result<f64> {
    score(y_true, y_pred, average, Kind::Precision, "precision_score")
}

/// Recall, `tp / (tp + fn)` — `sklearn.metrics.recall_score`.
/// Returns 0 when there are no actual positives.
pub fn recall_score(
    y_true: ArrayView1<'_, f64>,
    y_pred: ArrayView1<'_, f64>,
    average: Average,
) -> Result<f64> {
    score(y_true, y_pred, average, Kind::Recall, "recall_score")
}

/// Harmonic mean of precision and recall — `sklearn.metrics.f1_score`.
pub fn f1_score(
    y_true: ArrayView1<'_, f64>,
    y_pred: ArrayView1<'_, f64>,
    average: Average,
) -> Result<f64> {
    score(y_true, y_pred, average, Kind::F1, "f1_score")
}

/// Area under the ROC curve for a binary problem — `sklearn.metrics.roc_auc_score`.
///
/// `y_true` must contain exactly two classes; the larger label is treated as
/// positive. `y_score` is the score or probability of the positive class.
/// Ties in `y_score` count as half, matching scikit-learn.
pub fn roc_auc_score(y_true: ArrayView1<'_, f64>, y_score: ArrayView1<'_, f64>) -> Result<f64> {
    check_same_len(y_true, y_score, "roc_auc_score")?;
    let labels = unique_sorted(y_true);
    if labels.len() != 2 {
        return Err(LearnError::InvalidParameter(format!(
            "roc_auc_score needs exactly 2 classes in y_true, found {}",
            labels.len()
        )));
    }
    if y_score.iter().any(|v| !v.is_finite()) {
        return Err(LearnError::NonFinite("roc_auc_score: y_score".into()));
    }
    let pos = labels[1];
    // Mann–Whitney U with average ranks for ties.
    let mut idx: Vec<usize> = (0..y_score.len()).collect();
    idx.sort_by(|&a, &b| y_score[a].total_cmp(&y_score[b]));
    let mut ranks = vec![0.0; idx.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && y_score[idx[j + 1]] == y_score[idx[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for k in i..=j {
            ranks[idx[k]] = avg;
        }
        i = j + 1;
    }
    let n_pos = y_true.iter().filter(|&&v| v == pos).count() as f64;
    let n_neg = y_true.len() as f64 - n_pos;
    let rank_sum: f64 = y_true
        .iter()
        .zip(&ranks)
        .filter(|(t, _)| **t == pos)
        .map(|(_, r)| r)
        .sum();
    Ok((rank_sum - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))
}

/// Text report with precision, recall, F1 and support per class —
/// `sklearn.metrics.classification_report`.
pub fn classification_report(
    y_true: ArrayView1<'_, f64>,
    y_pred: ArrayView1<'_, f64>,
) -> Result<String> {
    check_same_len(y_true, y_pred, "classification_report")?;
    let mut labels: Vec<f64> = y_true.iter().chain(y_pred.iter()).copied().collect();
    labels.sort_by(|a, b| a.total_cmp(b));
    labels.dedup();
    let c = counts(y_true, y_pred, &labels);
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{:>12} {:>9} {:>9} {:>9} {:>9}",
        "", "precision", "recall", "f1-score", "support"
    );
    let _ = writeln!(out);
    for (l, &(tp, pp, ap)) in labels.iter().zip(&c) {
        let p = div(tp, pp);
        let r = div(tp, ap);
        let _ = writeln!(
            out,
            "{:>12} {:>9.2} {:>9.2} {:>9.2} {:>9}",
            l,
            p,
            r,
            f1_from(p, r),
            ap as usize
        );
    }
    let n = y_true.len();
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "{:>12} {:>9} {:>9} {:>9.2} {:>9}",
        "accuracy",
        "",
        "",
        accuracy_score(y_true, y_pred)?,
        n
    );
    for (name, avg) in [
        ("macro avg", Average::Macro),
        ("weighted avg", Average::Weighted),
    ] {
        let _ = writeln!(
            out,
            "{:>12} {:>9.2} {:>9.2} {:>9.2} {:>9}",
            name,
            precision_score(y_true, y_pred, avg)?,
            recall_score(y_true, y_pred, avg)?,
            f1_score(y_true, y_pred, avg)?,
            n
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    #[test]
    fn accuracy_and_confusion() {
        let t = array![0.0, 1.0, 2.0, 3.0];
        let p = array![0.0, 2.0, 1.0, 3.0];
        assert_abs_diff_eq!(accuracy_score(t.view(), p.view()).unwrap(), 0.5);
        let (m, labels) = confusion_matrix(
            array![2.0, 0.0, 2.0, 2.0, 0.0, 1.0].view(),
            array![0.0, 0.0, 2.0, 2.0, 0.0, 2.0].view(),
        )
        .unwrap();
        assert_eq!(labels, vec![0.0, 1.0, 2.0]);
        assert_eq!(m, array![[2, 0, 0], [0, 0, 1], [1, 0, 2]]);
    }

    #[test]
    fn averaged_scores_match_sklearn_docs() {
        // sklearn docs: y_true = [0, 1, 2, 0, 1, 2], y_pred = [0, 2, 1, 0, 0, 1]
        let t = array![0.0, 1.0, 2.0, 0.0, 1.0, 2.0];
        let p = array![0.0, 2.0, 1.0, 0.0, 0.0, 1.0];
        assert_abs_diff_eq!(
            precision_score(t.view(), p.view(), Average::Macro).unwrap(),
            0.2222222222,
            epsilon = 1e-9
        );
        assert_abs_diff_eq!(
            precision_score(t.view(), p.view(), Average::Micro).unwrap(),
            0.3333333333,
            epsilon = 1e-9
        );
        assert_abs_diff_eq!(
            precision_score(t.view(), p.view(), Average::Weighted).unwrap(),
            0.2222222222,
            epsilon = 1e-9
        );
        assert_abs_diff_eq!(
            recall_score(t.view(), p.view(), Average::Macro).unwrap(),
            0.3333333333,
            epsilon = 1e-9
        );
        assert_abs_diff_eq!(
            f1_score(t.view(), p.view(), Average::Macro).unwrap(),
            0.2666666666,
            epsilon = 1e-9
        );
        assert_abs_diff_eq!(
            f1_score(t.view(), p.view(), Average::Weighted).unwrap(),
            0.2666666666,
            epsilon = 1e-9
        );
        assert!(f1_score(t.view(), p.view(), Average::BINARY).is_err());
    }

    #[test]
    fn binary_scores() {
        let t = array![0.0, 1.0, 1.0, 0.0, 1.0];
        let p = array![0.0, 1.0, 0.0, 1.0, 1.0];
        assert_abs_diff_eq!(
            precision_score(t.view(), p.view(), Average::BINARY).unwrap(),
            2.0 / 3.0
        );
        assert_abs_diff_eq!(
            recall_score(t.view(), p.view(), Average::BINARY).unwrap(),
            2.0 / 3.0
        );
    }

    #[test]
    fn roc_auc_matches_sklearn_docs() {
        // sklearn docs: y = [0, 0, 1, 1], scores = [0.1, 0.4, 0.35, 0.8] -> 0.75
        let auc = roc_auc_score(
            array![0.0, 0.0, 1.0, 1.0].view(),
            array![0.1, 0.4, 0.35, 0.8].view(),
        )
        .unwrap();
        assert_abs_diff_eq!(auc, 0.75);
        let tied = roc_auc_score(array![0.0, 1.0].view(), array![0.5, 0.5].view()).unwrap();
        assert_abs_diff_eq!(tied, 0.5);
    }

    #[test]
    fn report_renders() {
        let r = classification_report(array![0.0, 1.0, 1.0].view(), array![0.0, 1.0, 0.0].view())
            .unwrap();
        assert!(r.contains("precision") && r.contains("macro avg") && r.contains("accuracy"));
    }
}
