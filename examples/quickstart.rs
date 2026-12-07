//! The quick-start example from the README.
//!
//! cargo run --example quickstart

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
