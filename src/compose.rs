//! Apply different preprocessing to different columns — the
//! `sklearn.compose.ColumnTransformer` counterpart.

use ndarray::{Array2, ArrayView2, Axis, concatenate};

use crate::error::{LearnError, Result};
use crate::params::{ParamValue, Params, split_nested, unknown};
use crate::traits::Transformer;
use crate::validation::{check_n_features, check_x};

/// What happens to the columns no transformer was given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Remainder {
    /// Leave them out of the output (the default, like scikit-learn).
    Drop,
    /// Append them unchanged after the transformed columns.
    Passthrough,
}

/// Runs each transformer on its own set of columns and joins the results
/// side by side.
///
/// ```
/// use learnkit::prelude::*;
/// use ndarray::array;
///
/// // column 0: numeric with a gap, column 1: category code
/// let x = array![[1.0, 0.0], [f64::NAN, 1.0], [3.0, 0.0]];
///
/// let mut ct = ColumnTransformer::new()
///     .add("num", SimpleImputer::new(ImputeStrategy::Mean), [0])
///     .add("cat", OneHotEncoder::new(), [1]);
///
/// let z = ct.fit_transform(x.view()).unwrap();
/// assert_eq!(z.row(1).to_vec(), vec![2.0, 0.0, 1.0]);
/// ```
#[derive(Clone)]
pub struct ColumnTransformer {
    parts: Vec<(String, Box<dyn Transformer>, Vec<usize>)>,
    /// Handling of columns not listed in any part.
    pub remainder: Remainder,
    n_features: Option<usize>,
    remainder_cols: Vec<usize>,
}

impl std::fmt::Debug for ColumnTransformer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut l = f.debug_list();
        for (n, t, c) in &self.parts {
            l.entry(&format_args!("{n}: {} on {c:?}", t.name()));
        }
        l.entry(&self.remainder);
        l.finish()
    }
}

impl Default for ColumnTransformer {
    fn default() -> Self {
        Self::new()
    }
}

impl ColumnTransformer {
    /// An empty column transformer that drops unlisted columns.
    pub fn new() -> Self {
        Self {
            parts: Vec::new(),
            remainder: Remainder::Drop,
            n_features: None,
            remainder_cols: Vec::new(),
        }
    }

    /// Adds a transformer that runs on the given column indices.
    ///
    /// # Panics
    /// If the name is empty, contains `"__"`, or is already used, or if no columns are given.
    pub fn add(
        mut self,
        name: impl Into<String>,
        transformer: impl Transformer + 'static,
        columns: impl IntoIterator<Item = usize>,
    ) -> Self {
        let name = name.into();
        assert!(
            !name.is_empty(),
            "ColumnTransformer part names must not be empty"
        );
        assert!(
            !name.contains("__"),
            "part name {name:?} must not contain \"__\""
        );
        assert!(
            self.parts.iter().all(|(n, _, _)| *n != name),
            "part name {name:?} is used twice"
        );
        let columns: Vec<usize> = columns.into_iter().collect();
        assert!(
            !columns.is_empty(),
            "part {name:?} needs at least one column"
        );
        self.parts.push((name, Box::new(transformer), columns));
        self
    }

    /// Sets how unlisted columns are handled.
    pub fn remainder(mut self, r: Remainder) -> Self {
        self.remainder = r;
        self
    }

    fn select(x: ArrayView2<'_, f64>, cols: &[usize]) -> Array2<f64> {
        x.select(Axis(1), cols)
    }
}

impl Params for ColumnTransformer {
    fn name(&self) -> &'static str {
        "ColumnTransformer"
    }
    fn get_params(&self) -> Vec<(String, ParamValue)> {
        let mut out = vec![(
            "remainder".to_string(),
            ParamValue::from(match self.remainder {
                Remainder::Drop => "drop",
                Remainder::Passthrough => "passthrough",
            }),
        )];
        for (n, t, _) in &self.parts {
            out.extend(
                t.get_params()
                    .into_iter()
                    .map(|(k, v)| (format!("{n}__{k}"), v)),
            );
        }
        out
    }
    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        if name == "remainder" {
            self.remainder = match value.as_str(name)? {
                "drop" => Remainder::Drop,
                "passthrough" => Remainder::Passthrough,
                other => {
                    return Err(LearnError::InvalidParameter(format!(
                        "remainder must be \"drop\" or \"passthrough\", got {other:?}"
                    )));
                }
            };
            return Ok(());
        }
        let (part, rest) = split_nested(name).ok_or_else(|| unknown(name, "ColumnTransformer"))?;
        match self.parts.iter_mut().find(|(n, _, _)| n == part) {
            Some((_, t, _)) => t.set_param(rest, value),
            None => Err(unknown(name, "ColumnTransformer")),
        }
    }
}

impl Transformer for ColumnTransformer {
    fn fit(&mut self, x: ArrayView2<'_, f64>) -> Result<()> {
        self.fit_transform(x).map(|_| ())
    }

    fn fit_transform(&mut self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        check_x(x, "ColumnTransformer")?;
        if self.parts.is_empty() {
            return Err(LearnError::InvalidParameter(
                "ColumnTransformer has no parts; add one with `.add(name, transformer, columns)`"
                    .into(),
            ));
        }
        let n = x.ncols();
        let mut used = vec![false; n];
        for (name, _, cols) in &self.parts {
            for &c in cols {
                if c >= n {
                    return Err(LearnError::ShapeMismatch(format!(
                        "ColumnTransformer part {name:?} uses column {c}, but X has {n} columns"
                    )));
                }
                used[c] = true;
            }
        }
        self.remainder_cols = (0..n).filter(|&c| !used[c]).collect();
        self.n_features = Some(n);

        let mut blocks = Vec::with_capacity(self.parts.len() + 1);
        for (_, t, cols) in &mut self.parts {
            blocks.push(t.fit_transform(Self::select(x, cols).view())?);
        }
        if self.remainder == Remainder::Passthrough && !self.remainder_cols.is_empty() {
            blocks.push(Self::select(x, &self.remainder_cols));
        }
        join(blocks, x.nrows())
    }

    fn transform(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        let n = self
            .n_features
            .ok_or(LearnError::NotFitted("ColumnTransformer"))?;
        check_n_features(x, n, "ColumnTransformer")?;
        let mut blocks = Vec::with_capacity(self.parts.len() + 1);
        for (_, t, cols) in &self.parts {
            blocks.push(t.transform(Self::select(x, cols).view())?);
        }
        if self.remainder == Remainder::Passthrough && !self.remainder_cols.is_empty() {
            blocks.push(Self::select(x, &self.remainder_cols));
        }
        join(blocks, x.nrows())
    }
}

fn join(blocks: Vec<Array2<f64>>, nrows: usize) -> Result<Array2<f64>> {
    let views: Vec<_> = blocks.iter().map(|b| b.view()).collect();
    if views.is_empty() {
        return Ok(Array2::zeros((nrows, 0)));
    }
    concatenate(Axis(1), &views).map_err(|e| LearnError::ShapeMismatch(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preprocessing::{OneHotEncoder, StandardScaler};
    use ndarray::array;

    #[test]
    fn remainder_modes() {
        let x = array![[1.0, 0.0, 7.0], [3.0, 1.0, 8.0]];
        let mut drop = ColumnTransformer::new().add("s", StandardScaler::new(), [0]);
        assert_eq!(drop.fit_transform(x.view()).unwrap(), array![[-1.0], [1.0]]);

        let mut pass = ColumnTransformer::new()
            .add("s", StandardScaler::new(), [0])
            .add("c", OneHotEncoder::new(), [1])
            .remainder(Remainder::Passthrough);
        let z = pass.fit_transform(x.view()).unwrap();
        assert_eq!(z, array![[-1.0, 1.0, 0.0, 7.0], [1.0, 0.0, 1.0, 8.0]]);
        assert_eq!(pass.transform(x.view()).unwrap(), z);
    }

    #[test]
    fn params_and_errors() {
        let mut ct = ColumnTransformer::new().add("s", StandardScaler::new(), [0]);
        ct.set_param("s__with_std", false.into()).unwrap();
        ct.set_param("remainder", "passthrough".into()).unwrap();
        assert_eq!(ct.remainder, Remainder::Passthrough);
        assert!(ct.set_param("x__y", 1.into()).is_err());
        assert!(ct.transform(array![[1.0]].view()).is_err());
        let mut bad = ColumnTransformer::new().add("s", StandardScaler::new(), [5]);
        assert!(bad.fit(array![[1.0]].view()).is_err());
    }
}
