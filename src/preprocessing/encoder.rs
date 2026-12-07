use ndarray::{Array2, ArrayView2};

use crate::error::{LearnError, Result};
use crate::params::{ParamValue, Params, unknown};
use crate::traits::Transformer;
use crate::validation::{check_n_features, check_x_finite, label_index};

/// What [`OneHotEncoder`] does with a category it did not see during `fit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandleUnknown {
    /// Return an error (the default, like scikit-learn).
    Error,
    /// Encode the row as all zeros for that feature.
    Ignore,
}

/// Turns each categorical column into one 0/1 column per category.
///
/// Same as `sklearn.preprocessing.OneHotEncoder(sparse_output=False)`. Categories
/// are numbers (e.g. codes `0.0, 1.0, 2.0`) and are sorted per column. Use it on
/// the categorical columns only, via [`ColumnTransformer`](crate::compose::ColumnTransformer).
///
/// ```
/// use learnkit::prelude::*;
/// use ndarray::array;
///
/// let x = array![[0.0], [2.0], [1.0], [2.0]];
/// let onehot = OneHotEncoder::new().fit_transform(x.view()).unwrap();
/// assert_eq!(onehot.row(1).to_vec(), vec![0.0, 0.0, 1.0]);
/// ```
#[derive(Debug, Clone)]
pub struct OneHotEncoder {
    /// What to do with unseen categories.
    pub handle_unknown: HandleUnknown,
    /// Leave out the first category of every feature (avoids collinearity in linear models).
    pub drop_first: bool,
    categories: Option<Vec<Vec<f64>>>,
}

impl Default for OneHotEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl OneHotEncoder {
    /// An encoder that errors on unknown categories and keeps every column.
    pub fn new() -> Self {
        Self {
            handle_unknown: HandleUnknown::Error,
            drop_first: false,
            categories: None,
        }
    }

    /// Sets how unseen categories are handled.
    pub fn handle_unknown(mut self, h: HandleUnknown) -> Self {
        self.handle_unknown = h;
        self
    }

    /// Drops the first category of each feature.
    pub fn drop_first(mut self, on: bool) -> Self {
        self.drop_first = on;
        self
    }

    /// The sorted categories learned for each input column.
    pub fn categories(&self) -> Option<&[Vec<f64>]> {
        self.categories.as_deref()
    }
}

impl Params for OneHotEncoder {
    fn name(&self) -> &'static str {
        "OneHotEncoder"
    }
    fn get_params(&self) -> Vec<(String, ParamValue)> {
        let h = match self.handle_unknown {
            HandleUnknown::Error => "error",
            HandleUnknown::Ignore => "ignore",
        };
        vec![
            ("handle_unknown".into(), h.into()),
            ("drop_first".into(), self.drop_first.into()),
        ]
    }
    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        match name {
            "handle_unknown" => {
                self.handle_unknown = match value.as_str(name)? {
                    "error" => HandleUnknown::Error,
                    "ignore" => HandleUnknown::Ignore,
                    other => {
                        return Err(LearnError::InvalidParameter(format!(
                            "handle_unknown must be \"error\" or \"ignore\", got {other:?}"
                        )));
                    }
                }
            }
            "drop_first" => self.drop_first = value.as_bool(name)?,
            _ => return Err(unknown(name, self.name())),
        }
        Ok(())
    }
}

impl Transformer for OneHotEncoder {
    fn fit(&mut self, x: ArrayView2<'_, f64>) -> Result<()> {
        check_x_finite(x, "OneHotEncoder")?;
        let cats = x
            .columns()
            .into_iter()
            .map(crate::validation::unique_sorted)
            .collect();
        self.categories = Some(cats);
        Ok(())
    }

    fn transform(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        let cats = self
            .categories
            .as_ref()
            .ok_or(LearnError::NotFitted("OneHotEncoder"))?;
        check_n_features(x, cats.len(), "OneHotEncoder")?;
        let skip = usize::from(self.drop_first);
        let widths: Vec<usize> = cats.iter().map(|c| c.len().saturating_sub(skip)).collect();
        let mut out = Array2::<f64>::zeros((x.nrows(), widths.iter().sum()));
        for (i, row) in x.rows().into_iter().enumerate() {
            let mut offset = 0;
            for (j, &v) in row.iter().enumerate() {
                match label_index(&cats[j], v) {
                    Some(k) if k >= skip => out[[i, offset + k - skip]] = 1.0,
                    Some(_) => {}
                    None => {
                        if self.handle_unknown == HandleUnknown::Error {
                            return Err(LearnError::InvalidParameter(format!(
                                "OneHotEncoder: unknown category {v} in column {j} \
                                 (set handle_unknown to Ignore to allow this)"
                            )));
                        }
                    }
                }
                offset += widths[j];
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn encodes_multiple_columns() {
        let x = array![[0.0, 10.0], [1.0, 20.0], [0.0, 30.0]];
        let mut enc = OneHotEncoder::new();
        let z = enc.fit_transform(x.view()).unwrap();
        assert_eq!(
            z,
            array![
                [1.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0, 0.0, 1.0]
            ]
        );
    }

    #[test]
    fn unknown_categories() {
        let mut enc = OneHotEncoder::new();
        enc.fit(array![[0.0], [1.0]].view()).unwrap();
        assert!(enc.transform(array![[5.0]].view()).is_err());
        let mut enc = OneHotEncoder::new().handle_unknown(HandleUnknown::Ignore);
        enc.fit(array![[0.0], [1.0]].view()).unwrap();
        assert_eq!(
            enc.transform(array![[5.0]].view()).unwrap(),
            array![[0.0, 0.0]]
        );
    }

    #[test]
    fn drop_first() {
        let mut enc = OneHotEncoder::new().drop_first(true);
        let z = enc
            .fit_transform(array![[0.0], [1.0], [2.0]].view())
            .unwrap();
        assert_eq!(z, array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]);
    }
}
