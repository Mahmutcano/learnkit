<p align="center">
  <img src="assets/banner.svg" width="100%" alt="learnkit — scikit-learn's workflow, in pure Rust"/>
</p>

<p align="center">
  <a href="https://github.com/Mahmutcano/learnkit/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/Mahmutcano/learnkit/ci.yml?branch=main&style=flat-square&logo=github&label=CI" alt="CI"/></a>
  <img src="https://img.shields.io/badge/rust-1.85%2B-orange?style=flat-square&logo=rust" alt="Rust 1.85+"/>
  <img src="https://img.shields.io/badge/BLAS-not%20needed-brightgreen?style=flat-square" alt="No BLAS"/>
  <img src="https://img.shields.io/badge/license-MIT%20%7C%20Apache--2.0-blue?style=flat-square" alt="License"/>
  <a href="https://github.com/Mahmutcano/learnkit/stargazers"><img src="https://img.shields.io/github/stars/Mahmutcano/learnkit?style=flat-square&logo=github&color=f59e0b" alt="Stars"/></a>
</p>

<p align="center">
  <b>Pipelines · ColumnTransformer · Cross-validation · GridSearchCV · Metrics</b><br/>
  The part of scikit-learn you use every day — with the same names, the same defaults and the same numbers.
</p>

<p align="center">
  <a href="#-quick-start">Quick start</a> ·
  <a href="#-whats-inside">What's inside</a> ·
  <a href="#-same-results-as-scikit-learn">Parity</a> ·
  <a href="#-performance">Performance</a> ·
  <a href="#%EF%B8%8F-roadmap">Roadmap</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

---

## 🐍 ➜ 🦀 If you know scikit-learn, you already know learnkit

<table>
<tr>
<th width="50%">Python · scikit-learn</th>
<th width="50%">Rust · learnkit</th>
</tr>
<tr>
<td valign="top">

```python
pipe = Pipeline([
    ("scale", StandardScaler()),
    ("clf", LogisticRegression()),
])

search = GridSearchCV(
    pipe,
    {"clf__C": [0.1, 1.0, 10.0]},
    cv=5,
)
search.fit(X, y)

print(search.best_params_)
pred = search.predict(X_test)
```

</td>
<td valign="top">

```rust
let pipe = Pipeline::new()
    .transform("scale", StandardScaler::new())
    .estimator("clf", LogisticRegression::new());


let mut search = GridSearchCV::new(
    pipe,
    ParamGrid::new().add("clf__c", [0.1, 1.0, 10.0]),
);

search.fit(x.view(), y.view())?;

println!("{:?}", search.best_params());
let pred = search.predict(x_test.view())?;
```

</td>
</tr>
</table>

## ✨ Why learnkit?

Rust already has good machine learning *algorithms*. What it was missing is the **glue** that makes scikit-learn so productive:

|  | |
|---|---|
| 🧩 **Pipelines without data leakage** | Preprocessing is learned on the training folds only, automatically. |
| 🗂️ **Mixed data, one object** | `ColumnTransformer` imputes, scales and one-hot encodes different columns side by side. |
| 🔍 **Grid search on everything** | Tune any step with `"step__param"` names, exactly like scikit-learn. |
| ✅ **Trustworthy numbers** | Results are tested against scikit-learn on the same data. |
| ⚡ **All your cores** | Cross-validation folds and grid-search candidates run in parallel. |
| 📦 **Zero system dependencies** | Pure Rust. No BLAS, LAPACK, Python or C compiler needed. |
| 🔌 **Bring your own model** | Implement one trait and any model works in pipelines and grid search. |

## 🚀 Quick start

```toml
[dependencies]
learnkit = { git = "https://github.com/Mahmutcano/learnkit" }
ndarray = "0.16"
```

```rust
use learnkit::datasets::make_blobs;
use learnkit::prelude::*;

fn main() -> Result<()> {
    // 1. Data: 300 samples, 4 features, 3 classes
    let (x, y) = make_blobs(300, 4, 3, 5.0, Some(7));
    let split = train_test_split_stratified(x.view(), y.view(), 0.25, Some(7))?;

    // 2. A model: scale the features, then classify
    let model = Pipeline::new()
        .transform("scale", StandardScaler::new())
        .estimator("clf", LogisticRegression::new());

    // 3. Find the best regularisation with 5-fold cross-validation
    let grid = ParamGrid::new().add("clf__c", [0.01, 0.1, 1.0, 10.0]);
    let mut search = GridSearchCV::new(model, grid).scoring(Scoring::F1Macro);
    search.fit(split.x_train.view(), split.y_train.view())?;

    // 4. Evaluate on data the model has never seen
    let pred = search.predict(split.x_test.view())?;
    let report = classification_report(split.y_test.view(), pred.view())?;
    println!("best params: {:?}", search.best_params().unwrap());
    println!("{report}");
    Ok(())
}
```

```text
best params: [("clf__c", Float(1.0))]
             precision    recall  f1-score   support

           0      0.89      0.96      0.92        25
           1      0.90      0.76      0.83        25
           2      0.81      0.88      0.85        25

    accuracy                          0.87        75
   macro avg      0.87      0.87      0.87        75
weighted avg      0.87      0.87      0.87        75
```

More runnable examples in [`examples/`](examples):

```sh
cargo run --example pipeline            # split → pipeline → report → cross-validation
cargo run --example column_transformer  # mixed numeric + categorical data with missing values
cargo run --release --example grid_search
cargo run --release --example random_forest
```

## 📦 What's inside

```mermaid
flowchart LR
    D[("X, y")] --> CT
    subgraph P["Pipeline"]
        direction LR
        CT["ColumnTransformer<br/>SimpleImputer · OneHotEncoder"] --> S["StandardScaler"] --> M["LogisticRegression"]
    end
    P --> CV["GridSearchCV<br/>StratifiedKFold · Scoring"]
    CV --> R["best model<br/>+ metrics"]
```

| Module | scikit-learn equivalent | Included |
|---|---|---|
| `preprocessing` | `sklearn.preprocessing`, `sklearn.impute` | `StandardScaler`, `MinMaxScaler`, `OneHotEncoder`, `SimpleImputer` |
| `pipeline` | `sklearn.pipeline` | `Pipeline` |
| `compose` | `sklearn.compose` | `ColumnTransformer` |
| `linear_model` | `sklearn.linear_model` | `LinearRegression`, `Ridge`, `LogisticRegression` |
| `neighbors` | `sklearn.neighbors` | `KNeighborsClassifier`, `KNeighborsRegressor` |
| `tree` | `sklearn.tree` | `DecisionTreeClassifier`, `DecisionTreeRegressor` |
| `ensemble` | `sklearn.ensemble` | `RandomForestClassifier`, `RandomForestRegressor` (parallel) |
| `model_selection` | `sklearn.model_selection` | `train_test_split`, `KFold`, `StratifiedKFold`, `cross_val_score`, `GridSearchCV` |
| `metrics` | `sklearn.metrics` | accuracy, precision, recall, F1, ROC AUC, confusion matrix, `classification_report`, MSE, RMSE, MAE, R² |
| `datasets` | `sklearn.datasets` | `make_blobs`, `make_regression` |

<details>
<summary><b>🗂️ Example: mixed data with missing values</b></summary>

```rust
use learnkit::prelude::*;

// columns: area, age (with NaN gaps), district code
let preprocess = ColumnTransformer::new()
    .add("numeric", SimpleImputer::new(ImputeStrategy::Median), [0, 1])
    .add("district", OneHotEncoder::new().handle_unknown(HandleUnknown::Ignore), [2]);

let model = Pipeline::new()
    .transform("prep", preprocess)
    .transform("scale", StandardScaler::new())
    .estimator("ridge", Ridge::new().alpha(0.1));

let scores = cross_val_score(&model, x.view(), y.view(), &KFold::new(5), Scoring::NegMeanAbsoluteError)?;
```

> **What the CV score alone can hide.** Because the whole pipeline is refitted on each training fold, a district that appears only in the validation fold gets an all-zero one-hot block and the column count stays the same (3 columns in the test below). Fitting the encoder on all rows instead would quietly add a 4th column for the held-out district: a leak that a good-looking CV score would not reveal. [`tests/unseen_category.rs`](tests/unseen_category.rs) checks both cases, and that `HandleUnknown::Error` rejects the unseen district during cross-validation.

</details>

<details>
<summary><b>🔌 Example: plug in your own model</b></summary>

Any type that implements `Estimator` + `Params` and derives `Clone` works in pipelines, cross-validation and grid search:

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

</details>

## ✅ Same results as scikit-learn

Correctness comes first. [`tests/sklearn_parity.rs`](tests/sklearn_parity.rs) runs learnkit and compares it with values produced by scikit-learn on the same data — coefficients, probabilities and scores:

| Checked against scikit-learn | Tolerance |
|---|---|
| `LinearRegression`, `Ridge` coefficients and intercepts | 1e-9 |
| `LogisticRegression` coefficients (binary and one-vs-rest) and probabilities | 1e-6 |
| `StandardScaler`, `MinMaxScaler` outputs | 1e-12 |
| `KNeighbors*` predictions and probabilities | 1e-12 |
| `DecisionTree*` structure, predictions, probabilities and feature importances (depth-limited) | exact / 1e-9 |
| `roc_auc_score`, `f1_score`, `r2_score`, `confusion_matrix` | 1e-12 |

## ⚡ Performance

**Random forests, 100 trees**, 15,000 training samples × 20 features (`make_classification` / `make_regression`):

| Fit time | learnkit | scikit-learn (`n_jobs=-1`) | scikit-learn (`n_jobs=1`) |
|---|---|---|---|
| `RandomForestClassifier` | **0.93 s** | 1.98 s | 3.87 s |
| `RandomForestRegressor` | **3.42 s** | 6.56 s | 13.26 s |

Test accuracy 0.9634 vs 0.9624 and R² 0.8780 vs 0.8777 — the same quality. Prediction is currently a little slower than scikit-learn (71 ms vs 44 ms for 5,000 rows); that is next on the list.

**Grid search** over a `StandardScaler → model` pipeline, 5-fold CV, 5,000 samples × 20 features. Both libraries found the **same best parameters and the same scores**.

| Search | learnkit | scikit-learn (`n_jobs=1`) |
|---|---|---|
| `LogisticRegression`, 6 values of `C` | **47 ms** | 196 ms |
| `KNeighborsClassifier`, 2 values of `k` | 115 ms | 113 ms |

<sub>Measured on a 2-core Linux VM with <code>--release</code>. Your numbers will differ — benchmarks on more machines are very welcome.</sub>

## 🗺️ Roadmap

- [x] Core traits, `Pipeline`, `ColumnTransformer`
- [x] Scalers, imputer, one-hot encoder
- [x] Linear models and k-nearest neighbours
- [x] Cross-validation, `GridSearchCV`, metrics
- [ ] 🐻‍❄️ Polars `DataFrame` input and output
- [x] 🌳 `DecisionTree` and `RandomForest`
- [ ] ⚡ Faster forest prediction, out-of-bag score
- [ ] 🔗 Adapters for [linfa](https://github.com/rust-ml/linfa) and [perpetual](https://github.com/perpetual-ml/perpetual) (gradient boosting)
- [ ] 💾 Saving and loading models (serde)
- [ ] `RandomizedSearchCV`, `cross_validate`, `learning_curve`
- [ ] `Lasso`, `ElasticNet`, multinomial `LogisticRegression`
- [ ] `RobustScaler`, `PolynomialFeatures`, `OrdinalEncoder`

Want one of these? 👍 the matching issue, or pick it up — see below.

## 🤝 Contributing

learnkit is young, and this is the best time to shape it. Good first contributions:

- 🧪 **Add a transformer** such as `RobustScaler` — a self-contained first PR
- 📊 **Run the benchmarks** on your machine and share the numbers
- 🐛 **Compare with scikit-learn** on your own data and report any difference
- 💬 **Tell us what's missing** for your use case in an issue

Read [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow. The rule of thumb: **same names, same defaults, same numbers as scikit-learn.**

If learnkit is useful to you, a ⭐ helps other Rust developers find it.

<p align="center">
  <a href="https://star-history.com/#Mahmutcano/learnkit&Date">
    <img src="https://api.star-history.com/svg?repos=Mahmutcano/learnkit&type=Date&theme=dark" width="600" alt="Star history"/>
  </a>
</p>

## 📄 License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.

<sub>learnkit is an independent project and is not affiliated with scikit-learn.</sub>
