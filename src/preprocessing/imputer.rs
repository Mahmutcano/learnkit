use ndarray::{Array1, Array2, ArrayView2};

use crate::error::{LearnError, Result};
use crate::params::{ParamValue, Params, unknown};
use crate::traits::Transformer;
use crate::validation::{check_n_features, check_x};

/// How [`SimpleImputer`] picks the fill value for each column.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ImputeStrategy {
    /// Mean of the observed values.
    Mean,
    /// Median of the observed values.
    Median,
    /// Most frequent observed value (the smallest one on ties, like scikit-learn).
    MostFrequent,
    /// A fixed value.
    Constant(f64),
}

/// Replaces missing values (`NaN`) column by column.
///
/// Same as `sklearn.impute.SimpleImputer` with `missing_values=np.nan`.
/// A column with no observed values is an error for the `Mean`, `Median` and
/// `MostFrequent` strategies.
///
/// ```
/// use learnkit::prelude::*;
/// use ndarray::array;
///
/// let x = array![[1.0, f64::NAN], [3.0, 4.0], [f64::NAN, 6.0]];
/// let filled = SimpleImputer::new(ImputeStrategy::Mean).fit_transform(x.view()).unwrap();
/// assert_eq!(filled, array![[1.0, 5.0], [3.0, 4.0], [2.0, 6.0]]);
/// ```
#[derive(Debug, Clone)]
pub struct SimpleImputer {
    /// How the fill value is chosen.
    pub strategy: ImputeStrategy,
    statistics: Option<Array1<f64>>,
}

impl Default for SimpleImputer {
    fn default() -> Self {
        Self::new(ImputeStrategy::Mean)
    }
}

impl SimpleImputer {
    /// An imputer with the given strategy.
    pub fn new(strategy: ImputeStrategy) -> Self {
        Self {
            strategy,
            statistics: None,
        }
    }

    /// The fill value learned for each column.
    pub fn statistics(&self) -> Option<&Array1<f64>> {
        self.statistics.as_ref()
    }
}

impl Params for SimpleImputer {
    fn name(&self) -> &'static str {
        "SimpleImputer"
    }
    fn get_params(&self) -> Vec<(String, ParamValue)> {
        let (s, fill) = match self.strategy {
            ImputeStrategy::Mean => ("mean", None),
            ImputeStrategy::Median => ("median", None),
            ImputeStrategy::MostFrequent => ("most_frequent", None),
            ImputeStrategy::Constant(v) => ("constant", Some(v)),
        };
        let mut p = vec![("strategy".to_string(), ParamValue::from(s))];
        if let Some(v) = fill {
            p.push(("fill_value".into(), v.into()));
        }
        p
    }
    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        match name {
            "strategy" => {
                self.strategy = match value.as_str(name)? {
                    "mean" => ImputeStrategy::Mean,
                    "median" => ImputeStrategy::Median,
                    "most_frequent" => ImputeStrategy::MostFrequent,
                    "constant" => ImputeStrategy::Constant(match self.strategy {
                        ImputeStrategy::Constant(v) => v,
                        _ => 0.0,
                    }),
                    other => {
                        return Err(LearnError::InvalidParameter(format!(
                            "unknown imputation strategy `{other}` (use mean, median, most_frequent or constant)"
                        )));
                    }
                }
            }
            "fill_value" => self.strategy = ImputeStrategy::Constant(value.as_f64(name)?),
            _ => return Err(unknown(name, self.name())),
        }
        Ok(())
    }
}

fn median(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

fn most_frequent(sorted: &[f64]) -> f64 {
    let (mut best, mut best_count) = (sorted[0], 0usize);
    let mut i = 0;
    while i < sorted.len() {
        let mut j = i;
        while j < sorted.len() && sorted[j] == sorted[i] {
            j += 1;
        }
        if j - i > best_count {
            best = sorted[i];
            best_count = j - i;
        }
        i = j;
    }
    best
}

impl Transformer for SimpleImputer {
    fn fit(&mut self, x: ArrayView2<'_, f64>) -> Result<()> {
        check_x(x, "SimpleImputer")?;
        if x.iter().any(|v| v.is_infinite()) {
            return Err(LearnError::NonFinite(
                "SimpleImputer: X contains infinity".into(),
            ));
        }
        let mut stats = Array1::<f64>::zeros(x.ncols());
        for (j, col) in x.columns().into_iter().enumerate() {
            if let ImputeStrategy::Constant(v) = self.strategy {
                stats[j] = v;
                continue;
            }
            let mut seen: Vec<f64> = col.iter().copied().filter(|v| !v.is_nan()).collect();
            if seen.is_empty() {
                return Err(LearnError::InvalidParameter(format!(
                    "SimpleImputer: column {j} has no observed values; use ImputeStrategy::Constant"
                )));
            }
            seen.sort_by(|a, b| a.total_cmp(b));
            stats[j] = match self.strategy {
                ImputeStrategy::Mean => seen.iter().sum::<f64>() / seen.len() as f64,
                ImputeStrategy::Median => median(&seen),
                ImputeStrategy::MostFrequent => most_frequent(&seen),
                ImputeStrategy::Constant(_) => unreachable!(),
            };
        }
        self.statistics = Some(stats);
        Ok(())
    }

    fn transform(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        let stats = self
            .statistics
            .as_ref()
            .ok_or(LearnError::NotFitted("SimpleImputer"))?;
        check_n_features(x, stats.len(), "SimpleImputer")?;
        let mut out = x.to_owned();
        for (j, mut col) in out.columns_mut().into_iter().enumerate() {
            col.mapv_inplace(|v| if v.is_nan() { stats[j] } else { v });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    const N: f64 = f64::NAN;

    #[test]
    fn strategies() {
        let x = array![[1.0, 2.0], [N, 2.0], [7.0, 5.0], [4.0, N]];
        let mean = SimpleImputer::new(ImputeStrategy::Mean)
            .fit_transform(x.view())
            .unwrap();
        assert_eq!(mean[[1, 0]], 4.0);
        assert_eq!(mean[[3, 1]], 3.0);

        let med = SimpleImputer::new(ImputeStrategy::Median)
            .fit_transform(x.view())
            .unwrap();
        assert_eq!(med[[1, 0]], 4.0);
        assert_eq!(med[[3, 1]], 2.0);

        let mf = SimpleImputer::new(ImputeStrategy::MostFrequent)
            .fit_transform(x.view())
            .unwrap();
        assert_eq!(mf[[1, 0]], 1.0); // tie -> smallest
        assert_eq!(mf[[3, 1]], 2.0);

        let c = SimpleImputer::new(ImputeStrategy::Constant(-1.0))
            .fit_transform(x.view())
            .unwrap();
        assert_eq!(c[[1, 0]], -1.0);
    }

    #[test]
    fn all_missing_column_errors() {
        let x = array![[N, 1.0], [N, 2.0]];
        assert!(SimpleImputer::default().fit(x.view()).is_err());
        assert!(
            SimpleImputer::new(ImputeStrategy::Constant(0.0))
                .fit(x.view())
                .is_ok()
        );
    }

    #[test]
    fn set_params() {
        let mut imp = SimpleImputer::default();
        imp.set_param("strategy", "median".into()).unwrap();
        assert_eq!(imp.strategy, ImputeStrategy::Median);
        imp.set_param("fill_value", 3.0.into()).unwrap();
        assert_eq!(imp.strategy, ImputeStrategy::Constant(3.0));
        assert!(imp.set_param("strategy", "bogus".into()).is_err());
    }
}
