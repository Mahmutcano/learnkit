# Changelog

## Unreleased

## 0.1.0

First release.

- Core traits: `Estimator`, `Transformer`, `Params` with `"step__param"` names.
- Preprocessing: `StandardScaler`, `MinMaxScaler`, `SimpleImputer`, `OneHotEncoder`.
- Composition: `Pipeline`, `ColumnTransformer`.
- Models: `LinearRegression`, `Ridge`, `LogisticRegression` (one-vs-rest),
  `KNeighborsClassifier`, `KNeighborsRegressor`.
- Model selection: `train_test_split` (plain and stratified), `KFold`,
  `StratifiedKFold`, `cross_val_score`, `GridSearchCV` (parallel with the default
  `parallel` feature).
- Metrics: accuracy, precision, recall, F1 (binary/macro/micro/weighted),
  ROC AUC, confusion matrix, classification report, MSE, RMSE, MAE, R².
- Datasets: `make_blobs`, `make_regression`.
