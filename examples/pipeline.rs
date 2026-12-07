//! Train/test split, a preprocessing + model pipeline, and a report.
//!
//! cargo run --example pipeline

use learnkit::datasets::make_blobs;
use learnkit::prelude::*;

fn main() -> Result<()> {
    let (x, y) = make_blobs(300, 4, 3, 2.5, Some(7));
    let split = train_test_split_stratified(x.view(), y.view(), 0.25, Some(7))?;

    let mut model = Pipeline::new()
        .transform("scale", StandardScaler::new())
        .estimator("clf", LogisticRegression::new().c(0.5));

    model.fit(split.x_train.view(), split.y_train.view())?;
    let pred = model.predict(split.x_test.view())?;

    println!("{model:?}");
    println!(
        "accuracy: {:.3}\n",
        accuracy_score(split.y_test.view(), pred.view())?
    );
    println!(
        "{}",
        classification_report(split.y_test.view(), pred.view())?
    );

    let scores = cross_val_score(
        &model,
        x.view(),
        y.view(),
        &StratifiedKFold::new(5).shuffle(0),
        Scoring::F1Macro,
    )?;
    println!(
        "5-fold macro F1: {scores:.3} (mean {:.3})",
        scores.mean().unwrap()
    );
    Ok(())
}
