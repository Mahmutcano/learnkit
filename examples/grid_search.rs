//! Hyper-parameter search over a whole pipeline.
//!
//! cargo run --release --example grid_search

use learnkit::datasets::make_blobs;
use learnkit::prelude::*;

fn main() -> Result<()> {
    let (x, y) = make_blobs(600, 5, 4, 7.0, Some(1));

    let pipe = Pipeline::new()
        .transform("scale", StandardScaler::new())
        .estimator("knn", KNeighborsClassifier::new());

    let grid = ParamGrid::new()
        .add("knn__n_neighbors", [1, 3, 5, 11, 21, 41])
        .add("knn__weights", ["uniform", "distance"]);

    let mut search = GridSearchCV::new(pipe, grid)
        .cv(StratifiedKFold::new(5).shuffle(42))
        .scoring(Scoring::Accuracy);

    let start = std::time::Instant::now();
    search.fit(x.view(), y.view())?;
    println!(
        "searched 12 candidates × 5 folds in {:?}\n",
        start.elapsed()
    );

    let r = search.cv_results().unwrap();
    println!("{:>4}  {:>7}  {:>6}  params", "rank", "mean", "std");
    let mut order: Vec<usize> = (0..r.params.len()).collect();
    order.sort_by_key(|&i| r.rank_test_score[i]);
    for i in order {
        let p: Vec<String> = r.params[i]
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        println!(
            "{:>4}  {:>7.4}  {:>6.4}  {}",
            r.rank_test_score[i],
            r.mean_test_score[i],
            r.std_test_score[i],
            p.join(", ")
        );
    }
    println!("\nbest: {:?}", search.best_params().unwrap());
    Ok(())
}
