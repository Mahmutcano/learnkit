//! The CART tree builder shared by decision trees and random forests.
//!
//! It follows scikit-learn's `BestSplitter` closely: features are visited in a
//! random order, constant features are skipped, thresholds are midpoints
//! between consecutive distinct values, `x <= threshold` goes left, and a node
//! stops splitting when it is pure, too small or too deep.

use ndarray::{Array2, ArrayView1};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;

/// Values closer than this are treated as equal when choosing thresholds
/// (scikit-learn's `FEATURE_THRESHOLD`).
const FEATURE_THRESHOLD: f64 = 1e-7;

/// How the quality of a split is measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Criterion {
    /// Gini impurity (classification, default).
    Gini,
    /// Shannon entropy in bits (classification).
    Entropy,
    /// Mean squared error (regression, default).
    SquaredError,
}

impl Criterion {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Criterion::Gini => "gini",
            Criterion::Entropy => "entropy",
            Criterion::SquaredError => "squared_error",
        }
    }
}

/// How many features each split may look at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MaxFeatures {
    /// Every feature (default for decision trees and forest regressors).
    All,
    /// `sqrt(n_features)` (default for forest classifiers).
    Sqrt,
    /// `log2(n_features)`.
    Log2,
    /// A fraction of the features, in `(0, 1]`.
    Fraction(f64),
    /// A fixed number of features.
    Count(usize),
}

impl MaxFeatures {
    pub(crate) fn resolve(self, n_features: usize) -> usize {
        let k = match self {
            MaxFeatures::All => n_features,
            MaxFeatures::Sqrt => (n_features as f64).sqrt() as usize,
            MaxFeatures::Log2 => (n_features as f64).log2() as usize,
            MaxFeatures::Fraction(f) => (f * n_features as f64) as usize,
            MaxFeatures::Count(c) => c,
        };
        k.clamp(1, n_features.max(1))
    }
}

/// Settings that control how a single tree grows.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GrowParams {
    pub criterion: Criterion,
    pub max_depth: Option<usize>,
    pub min_samples_split: usize,
    pub min_samples_leaf: usize,
    pub max_features: MaxFeatures,
    pub min_impurity_decrease: f64,
}

/// What the tree is predicting.
pub(crate) enum Target<'a> {
    /// Class index per sample, and the number of classes.
    Classes(&'a [usize], usize),
    /// A real value per sample.
    Values(ArrayView1<'a, f64>),
}

/// One node of a fitted tree, stored in a flat vector.
#[derive(Debug, Clone)]
pub(crate) struct Node {
    pub feature: usize,
    pub threshold: f64,
    pub left: usize,
    pub right: usize,
    pub is_leaf: bool,
    /// Class probabilities (classification) or `[mean]` (regression).
    pub value: Vec<f64>,
}

/// A fitted tree: nodes plus unnormalised impurity-decrease importances.
#[derive(Debug, Clone)]
pub(crate) struct Tree {
    pub nodes: Vec<Node>,
    pub importances: Vec<f64>,
    pub max_depth: usize,
}

impl Tree {
    /// The leaf that `row` falls into.
    pub fn leaf(&self, row: ArrayView1<'_, f64>) -> &Node {
        let mut i = 0;
        loop {
            let n = &self.nodes[i];
            if n.is_leaf {
                return n;
            }
            i = if row[n.feature] <= n.threshold {
                n.left
            } else {
                n.right
            };
        }
    }

    /// Importances normalised to sum to 1 (all zeros for a single-leaf tree).
    pub fn normalized_importances(&self) -> Vec<f64> {
        let total: f64 = self.importances.iter().sum();
        if total > 0.0 {
            self.importances.iter().map(|v| v / total).collect()
        } else {
            vec![0.0; self.importances.len()]
        }
    }
}

/// Weighted statistics of a set of samples, enough to compute impurity.
#[derive(Clone)]
enum Stats {
    Classes { counts: Vec<f64>, weight: f64 },
    Values { sum: f64, sum_sq: f64, weight: f64 },
}

impl Stats {
    fn empty_like(&self) -> Stats {
        match self {
            Stats::Classes { counts, .. } => Stats::Classes {
                counts: vec![0.0; counts.len()],
                weight: 0.0,
            },
            Stats::Values { .. } => Stats::Values {
                sum: 0.0,
                sum_sq: 0.0,
                weight: 0.0,
            },
        }
    }

    fn weight(&self) -> f64 {
        match self {
            Stats::Classes { weight, .. } | Stats::Values { weight, .. } => *weight,
        }
    }

    fn add(&mut self, target: &Target<'_>, i: usize, w: f64) {
        match (self, target) {
            (Stats::Classes { counts, weight }, Target::Classes(c, _)) => {
                counts[c[i]] += w;
                *weight += w;
            }
            (
                Stats::Values {
                    sum,
                    sum_sq,
                    weight,
                },
                Target::Values(y),
            ) => {
                *sum += w * y[i];
                *sum_sq += w * y[i] * y[i];
                *weight += w;
            }
            _ => unreachable!("target kind matches stats kind"),
        }
    }

    fn sub(&mut self, target: &Target<'_>, i: usize, w: f64) {
        self.add(target, i, -w);
    }

    fn impurity(&self, criterion: Criterion) -> f64 {
        match self {
            Stats::Classes { counts, weight } => {
                if *weight <= 0.0 {
                    return 0.0;
                }
                match criterion {
                    Criterion::Entropy => counts
                        .iter()
                        .filter(|&&c| c > 0.0)
                        .map(|&c| {
                            let p = c / weight;
                            -p * p.log2()
                        })
                        .sum(),
                    _ => {
                        1.0 - counts
                            .iter()
                            .map(|&c| (c / weight) * (c / weight))
                            .sum::<f64>()
                    }
                }
            }
            Stats::Values {
                sum,
                sum_sq,
                weight,
            } => {
                if *weight <= 0.0 {
                    return 0.0;
                }
                let mean = sum / weight;
                (sum_sq / weight - mean * mean).max(0.0)
            }
        }
    }

    fn value(&self) -> Vec<f64> {
        match self {
            Stats::Classes { counts, weight } => counts.iter().map(|c| c / weight).collect(),
            Stats::Values { sum, weight, .. } => vec![sum / weight],
        }
    }
}

/// A node still to be built: sample range, depth, and (parent, is_left).
type Pending = (usize, usize, usize, Option<(usize, bool)>);

struct Split {
    feature: usize,
    threshold: f64,
    /// Position in the node's sample slice where the right child starts.
    pos: usize,
    improvement_proxy: f64,
}

/// Grows one tree.
///
/// `cols` holds the features column by column (shape `n_features × n_samples`,
/// standard layout) so that scanning one feature is a contiguous read.
/// `weights` is the weight of each sample; samples with weight 0 are ignored.
pub(crate) fn grow(
    cols: &Array2<f64>,
    target: &Target<'_>,
    weights: &[f64],
    params: &GrowParams,
    rng: &mut StdRng,
) -> Tree {
    let n_features = cols.nrows();
    let mut samples: Vec<usize> = (0..cols.ncols()).filter(|&i| weights[i] > 0.0).collect();
    let root_stats = stats_of(target, &samples, weights);
    let total_weight = root_stats.weight();
    let max_features = params.max_features.resolve(n_features);

    let mut nodes: Vec<Node> = Vec::new();
    let mut importances = vec![0.0; n_features];
    let mut max_depth_seen = 0;
    let mut feature_order: Vec<usize> = (0..n_features).collect();
    let mut buf: Vec<(f64, usize)> = Vec::with_capacity(samples.len());

    let mut stack: Vec<Pending> = vec![(0, samples.len(), 0, None)];

    while let Some((start, end, depth, parent)) = stack.pop() {
        let node_samples = &samples[start..end];
        let stats = stats_of(target, node_samples, weights);
        let impurity = stats.impurity(params.criterion);
        let id = nodes.len();
        nodes.push(Node {
            feature: 0,
            threshold: 0.0,
            left: 0,
            right: 0,
            is_leaf: true,
            value: stats.value(),
        });
        if let Some((p, is_left)) = parent {
            if is_left {
                nodes[p].left = id;
            } else {
                nodes[p].right = id;
            }
        }
        max_depth_seen = max_depth_seen.max(depth);

        let n = end - start;
        let stop = params.max_depth.is_some_and(|d| depth >= d)
            || n < params.min_samples_split
            || n < 2 * params.min_samples_leaf
            || impurity <= f64::EPSILON;
        if stop {
            continue;
        }

        let Some(split) = best_split(
            cols,
            target,
            weights,
            &samples[start..end],
            &stats,
            params,
            max_features,
            &mut feature_order,
            &mut buf,
            rng,
        ) else {
            continue;
        };

        // Partition the node's samples so that the left child comes first.
        let slice = &mut samples[start..end];
        let col = cols.row(split.feature);
        slice.sort_by(|&a, &b| col[a].total_cmp(&col[b]));
        let mid = start + split.pos;

        let left_stats = stats_of(target, &samples[start..mid], weights);
        let right_stats = stats_of(target, &samples[mid..end], weights);
        let w_node = stats.weight();
        // Weighted impurity decrease of this split (scikit-learn's definition).
        let gain = w_node * impurity
            - left_stats.weight() * left_stats.impurity(params.criterion)
            - right_stats.weight() * right_stats.impurity(params.criterion);
        if gain / total_weight + f64::EPSILON < params.min_impurity_decrease {
            continue;
        }
        importances[split.feature] += gain;

        let node = &mut nodes[id];
        node.is_leaf = false;
        node.feature = split.feature;
        node.threshold = split.threshold;
        // Right is pushed first so the left subtree is built (and numbered) first.
        stack.push((mid, end, depth + 1, Some((id, false))));
        stack.push((start, mid, depth + 1, Some((id, true))));
    }

    Tree {
        nodes,
        importances,
        max_depth: max_depth_seen,
    }
}

fn stats_of(target: &Target<'_>, samples: &[usize], weights: &[f64]) -> Stats {
    let mut s = match target {
        Target::Classes(_, k) => Stats::Classes {
            counts: vec![0.0; *k],
            weight: 0.0,
        },
        Target::Values(_) => Stats::Values {
            sum: 0.0,
            sum_sq: 0.0,
            weight: 0.0,
        },
    };
    for &i in samples {
        s.add(target, i, weights[i]);
    }
    s
}

#[allow(clippy::too_many_arguments)]
fn best_split(
    cols: &Array2<f64>,
    target: &Target<'_>,
    weights: &[f64],
    samples: &[usize],
    node_stats: &Stats,
    params: &GrowParams,
    max_features: usize,
    feature_order: &mut [usize],
    buf: &mut Vec<(f64, usize)>,
    rng: &mut StdRng,
) -> Option<Split> {
    let n = samples.len();
    let min_leaf = params.min_samples_leaf;
    feature_order.shuffle(rng);

    let mut best: Option<Split> = None;
    let mut visited_non_constant = 0;
    for &f in feature_order.iter() {
        // Like scikit-learn, keep drawing features until `max_features`
        // non-constant ones have been evaluated.
        if visited_non_constant >= max_features {
            break;
        }
        let col = cols.row(f);
        buf.clear();
        buf.extend(samples.iter().map(|&i| (col[i], i)));
        buf.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        if buf[n - 1].0 <= buf[0].0 + FEATURE_THRESHOLD {
            continue; // constant in this node
        }
        visited_non_constant += 1;

        let mut left = node_stats.empty_like();
        let mut right = node_stats.clone();
        for p in 0..n - 1 {
            let (v, i) = buf[p];
            left.add(target, i, weights[i]);
            right.sub(target, i, weights[i]);
            let next = buf[p + 1].0;
            if next <= v + FEATURE_THRESHOLD {
                continue;
            }
            let n_left = p + 1;
            if n_left < min_leaf || n - n_left < min_leaf {
                continue;
            }
            let proxy = -(left.weight() * left.impurity(params.criterion)
                + right.weight() * right.impurity(params.criterion));
            if best.as_ref().is_none_or(|b| proxy > b.improvement_proxy) {
                let mut threshold = v / 2.0 + next / 2.0;
                if threshold == next || !threshold.is_finite() {
                    threshold = v;
                }
                best = Some(Split {
                    feature: f,
                    threshold,
                    pos: n_left,
                    improvement_proxy: proxy,
                });
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use rand::SeedableRng;

    fn params(criterion: Criterion) -> GrowParams {
        GrowParams {
            criterion,
            max_depth: None,
            min_samples_split: 2,
            min_samples_leaf: 1,
            max_features: MaxFeatures::All,
            min_impurity_decrease: 0.0,
        }
    }

    #[test]
    fn splits_a_simple_threshold() {
        // feature 0 separates the classes at 2.5
        let x = array![[1.0, 5.0], [2.0, 5.0], [3.0, 5.0], [4.0, 5.0]];
        let cols = x.t().as_standard_layout().to_owned();
        let y = [0, 0, 1, 1];
        let w = [1.0; 4];
        let mut rng = StdRng::seed_from_u64(0);
        let t = grow(
            &cols,
            &Target::Classes(&y, 2),
            &w,
            &params(Criterion::Gini),
            &mut rng,
        );
        assert_eq!(t.nodes.len(), 3);
        assert_eq!(t.nodes[0].feature, 0);
        assert_eq!(t.nodes[0].threshold, 2.5);
        assert_eq!(t.normalized_importances(), vec![1.0, 0.0]);
        assert_eq!(t.leaf(x.row(0)).value, vec![1.0, 0.0]);
        assert_eq!(t.leaf(x.row(3)).value, vec![0.0, 1.0]);
    }

    #[test]
    fn regression_leaf_is_the_mean() {
        let x = array![[0.0], [0.0], [1.0], [1.0]];
        let cols = x.t().as_standard_layout().to_owned();
        let y = array![1.0, 3.0, 10.0, 14.0];
        let w = [1.0; 4];
        let mut rng = StdRng::seed_from_u64(0);
        let t = grow(
            &cols,
            &Target::Values(y.view()),
            &w,
            &params(Criterion::SquaredError),
            &mut rng,
        );
        assert_eq!(t.leaf(x.row(0)).value, vec![2.0]);
        assert_eq!(t.leaf(x.row(2)).value, vec![12.0]);
    }

    #[test]
    fn max_features_resolution() {
        assert_eq!(MaxFeatures::Sqrt.resolve(16), 4);
        assert_eq!(MaxFeatures::Log2.resolve(16), 4);
        assert_eq!(MaxFeatures::Fraction(0.5).resolve(10), 5);
        assert_eq!(MaxFeatures::Count(100).resolve(10), 10);
        assert_eq!(MaxFeatures::Sqrt.resolve(1), 1);
    }
}
