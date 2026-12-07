# learnkit

**scikit-learn's workflow, in Rust.** One consistent `fit` / `predict` / `transform` API,
pipelines, column transformers, cross-validation, grid search and metrics — pure Rust,
no BLAS, no Python.

[![CI](https://github.com/Mahmutcano/learnkit/actions/workflows/ci.yml/badge.svg)](https://github.com/Mahmutcano/learnkit/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

```rust
use learnkit::prelude::*;

let mut model = Pipeline::new()
    .transform("scale", StandardScaler::new())
    .estimator("clf", LogisticRegression::new());

let mut search = GridSearchCV::new(model, ParamGrid::new().add("clf__c", [0.01, 0.1, 1.0, 10.0]));
search.fit(x.view(), y.view())?;

println!("best {:?} -> {:.3}", search.best_params().unwrap(), search.best_score().unwrap());
let pred = search.predict(x_test.view())?;
```

## Why

Rust has good algorithm crates, but no equivalent of the part of scikit-learn
people use every day: the **glue**. Pipelines that stop data leakage,
`ColumnTransformer` for mixed numeric and categorical data, stratified
cross-validation, `"step__param"` grid search, and a classification report.
learnkit provides that layer, with names and defaults you already know.

* **Same API as scikit-learn.** `StandardScaler`, `Pipeline`, `GridSearchCV`,
  `cross_val_score`, `f1_score`… If you know the Python version, you know this one.
* **Same numbers as scikit-learn.** Results are tested against scikit-learn
  ([`tests/sklearn_parity.rs`](tests/sklearn_parity.rs)).
* **Fast.** Cross-validation and grid search run every fold on all CPU cores.
* **Easy to install.** Pure Rust: no BLAS, LAPACK, Python or system libraries.
* **Open to other crates.** Implement one trait and any model works in
  pipelines, cross-validation and grid search.

## Install

```toml
[dependencies]
learnkit = { git = "https://github.com/Mahmutcano/learnkit" }
ndarray = "0.16"
```

## What's included

| scikit-learn | learnkit |
|---|---|
| `preprocessing.StandardScaler`, `MinMaxScaler`, `OneHotEncoder` | `preprocessing::*` |
| `impute.SimpleImputer` (mean, median, most_frequent, constant) | `preprocessing::SimpleImputer` |
| `pipeline.Pipeline` | `pipeline::Pipeline` |
| `compose.ColumnTransformer` | `compose::ColumnTransformer` |
| `linear_model.LinearRegression`, `Ridge`, `LogisticRegression` | `linear_model::*` |
| `neighbors.KNeighborsClassifier`, `KNeighborsRegressor` | `neighbors::*` |
| `model_selection.train_test_split` (+ `stratify`) | `train_test_split`, `train_test_split_stratified` |
| `model_selection.KFold`, `StratifiedKFold` | `model_selection::*` |
| `model_selection.cross_val_score`, `GridSearchCV` | `model_selection::*` |
| `metrics.accuracy_score`, `precision/recall/f1_score`, `roc_auc_score`, `confusion_matrix`, `classification_report` | `metrics::*` |
| `metrics.mean_squared_error`, `mean_absolute_error`, `r2_score`, `root_mean_squared_error` | `metrics::*` |
| `datasets.make_blobs`, `make_regression` | `datasets::*` |

## Examples

```sh
cargo run --example pipeline            # split, pipeline, classification report, CV
cargo run --example column_transformer  # mixed numeric/categorical data with missing values
cargo run --release --example grid_search
```

### Mixed data with missing values

```rust
use learnkit::prelude::*;

// columns: area, age (with NaN gaps), district code
let preprocess = ColumnTransformer::new()
    .add("numeric", SimpleImputer::new(ImputeStrategy::Median), [0, 1])
    .add("district", OneHotEncoder::new().handle_unknown(HandleUnknown::Ignore), [2]);

let mut model = Pipeline::new()
    .transform("prep", preprocess)
    .transform("scale", StandardScaler::new())
    .estimator("ridge", Ridge::new().alpha(0.1));

let scores = cross_val_score(&model, x.view(), y.view(), &KFold::new(5), Scoring::NegMeanAbsoluteError)?;
```

### Bring your own model

Any type that implements `Estimator` + `Params` and derives `Clone` works everywhere:

```rust
use learnkit::prelude::*;
use ndarray::{Array1, ArrayView1, ArrayView2};

#[derive(Clone)]
struct MeanRegressor { mean: f64 }

impl Params for MeanRegressor {
    fn name(&self) -> &'static str { "MeanRegressor" }
    fn get_params(&self) -> Vec<(String, ParamValue)> { vec![] }
    fn set_param(&mut self, name: &str, _: ParamValue) -> Result<()> {
        Err(LearnError::UnknownParameter { name: name.into(), estimator: "MeanRegressor" })
    }
}

impl Estimator for MeanRegressor {
    fn fit(&mut self, _x: ArrayView2<f64>, y: ArrayView1<f64>) -> Result<()> {
        self.mean = y.mean().unwrap_or(0.0);
        Ok(())
    }
    fn predict(&self, x: ArrayView2<f64>) -> Result<Array1<f64>> {
        Ok(Array1::from_elem(x.nrows(), self.mean))
    }
}
```

Adapters for crates such as [linfa](https://github.com/rust-ml/linfa) and
[perpetual](https://github.com/perpetual-ml/perpetual) are on the roadmap.

## Performance

Grid search over a `StandardScaler → model` pipeline, 5-fold CV, 5,000 samples ×
20 features (`sklearn.datasets.make_classification`). Both libraries found the
same best parameters and the same CV scores.

| Search | learnkit | scikit-learn 1.x (`n_jobs=1`) |
|---|---|---|
| `LogisticRegression`, 6 values of `C` | **47 ms** | 196 ms |
| `KNeighborsClassifier`, 2 values of `k` | 115 ms | 113 ms |

Measured on a 2-core Linux VM with `cargo run --release`. Your numbers will
differ; benchmarks on more cores and more models are welcome.

## Conventions

* `X` is `ndarray::Array2<f64>` with shape `(n_samples, n_features)`; `y` is `Array1<f64>`.
* Class labels are numbers (`0.0`, `1.0`, …).
* Missing values are `NaN`. Only `SimpleImputer` accepts them; everything else returns an error.
* Hyper-parameters are public fields and builder methods, and can be set by name
  (`set_param("clf__c", 0.5.into())`), which is what grid search uses.
* `LogisticRegression` handles more than two classes one-vs-rest (like
  `OneVsRestClassifier`); a multinomial solver is planned.

## Roadmap

Contributions are very welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

- [ ] Polars `DataFrame` input/output (feature flag)
- [ ] Adapters for linfa and perpetual (gradient boosting)
- [ ] `RandomizedSearchCV`, `cross_validate`, `learning_curve`
- [ ] `RobustScaler`, `PolynomialFeatures`, `LabelEncoder`, `OrdinalEncoder`
- [ ] `Lasso` / `ElasticNet`, multinomial `LogisticRegression`
- [ ] `DecisionTreeClassifier` / `RandomForestClassifier`
- [ ] Model persistence (serde)
- [ ] Python-style `classification_report` as a struct, `precision_recall_curve`, `roc_curve`

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in this crate, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.

learnkit is an independent project and is not affiliated with scikit-learn.
