//! Random forest: train, evaluate, read feature importances, tune with grid search.
//!
//! cargo run --release --example random_forest

use learnkit::datasets::make_blobs;
use learnkit::prelude::*;

fn main() -> Result<()> {
    let (x, y) = make_blobs(2000, 8, 4, 6.0, Some(11));
    let split = train_test_split_stratified(x.view(), y.view(), 0.25, Some(11))?;

    // 1. Train a forest (100 trees, on all CPU cores)
    let mut forest = RandomForestClassifier::new().random_state(42);
    let start = std::time::Instant::now();
    forest.fit(split.x_train.view(), split.y_train.view())?;
    println!("trained 100 trees in {:.2?}", start.elapsed());

    // 2. Evaluate on unseen data
    let pred = forest.predict(split.x_test.view())?;
    let report = classification_report(split.y_test.view(), pred.view())?;
    println!("{report}");

    // 3. Which features mattered?
    let importances = forest.feature_importances().unwrap();
    for (i, v) in importances.iter().enumerate() {
        println!("feature {i}: {v:.3} {}", "█".repeat((v * 60.0) as usize));
    }

    // 4. Tune depth and leaf size with cross-validation
    let grid = ParamGrid::new()
        .add("max_depth", [ParamValue::from(6), ParamValue::from("none")])
        .add("min_samples_leaf", [1, 5]);
    let mut search = GridSearchCV::new(RandomForestClassifier::new().n_estimators(50), grid)
        .cv(StratifiedKFold::new(3).shuffle(0));
    search.fit(split.x_train.view(), split.y_train.view())?;
    println!(
        "\nbest params: {:?} (CV accuracy {:.3})",
        search.best_params().unwrap(),
        search.best_score().unwrap()
    );
    Ok(())
}
