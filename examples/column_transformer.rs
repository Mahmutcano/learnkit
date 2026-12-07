//! Mixed numeric + categorical data with missing values, like a typical
//! tabular data set.
//!
//! cargo run --example column_transformer

use learnkit::prelude::*;
use ndarray::array;

fn main() -> Result<()> {
    const NA: f64 = f64::NAN;
    // columns: square metres, age in years, district code (0, 1, 2)
    let x = array![
        [120.0, 5.0, 0.0],
        [85.0, NA, 1.0],
        [60.0, 30.0, 2.0],
        [150.0, 2.0, 0.0],
        [NA, 15.0, 1.0],
        [95.0, 8.0, 2.0],
        [70.0, 25.0, 1.0],
        [130.0, 10.0, 0.0],
    ];
    // price in thousands
    let y = array![450.0, 300.0, 180.0, 560.0, 260.0, 280.0, 230.0, 470.0];

    let preprocess = ColumnTransformer::new()
        .add(
            "num_impute",
            SimpleImputer::new(ImputeStrategy::Median),
            [0, 1],
        )
        .add(
            "district",
            OneHotEncoder::new().handle_unknown(HandleUnknown::Ignore),
            [2],
        );

    let mut model = Pipeline::new()
        .transform("prep", preprocess)
        .transform("scale", StandardScaler::new())
        .estimator("ridge", Ridge::new().alpha(0.1));

    model.fit(x.view(), y.view())?;

    let new_flat = array![[100.0, 12.0, 1.0]];
    println!(
        "predicted price: {:.0}k",
        model.predict(new_flat.view())?[0]
    );

    let scores = cross_val_score(
        &model,
        x.view(),
        y.view(),
        &KFold::new(4).shuffle(3),
        Scoring::NegMeanAbsoluteError,
    )?;
    println!("4-fold MAE: {:.1}k", -scores.mean().unwrap());

    println!("\nparameters:");
    for (k, v) in model.get_params() {
        println!("  {k} = {v}");
    }
    Ok(())
}
