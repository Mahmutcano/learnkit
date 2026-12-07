//! A category that appears only in the validation fold.
//!
//! The encoder must be fitted on the training fold alone. Then:
//! * with `HandleUnknown::Ignore`, the validation row keeps the training column
//!   count and its one-hot block is all zeros (as in scikit-learn);
//! * with `HandleUnknown::Error`, cross-validation fails, which proves the encoder
//!   never saw the validation fold (no leakage).

use learnkit::prelude::*;
use ndarray::{Array2, Axis, array};

/// Columns: area, district code. District 2 appears only in the last row.
fn data() -> (Array2<f64>, ndarray::Array1<f64>) {
    let x = array![
        [120.0, 0.0],
        [85.0, 1.0],
        [60.0, 0.0],
        [150.0, 1.0],
        [95.0, 0.0],
        [70.0, 2.0],
    ];
    let y = array![450.0, 300.0, 180.0, 560.0, 280.0, 230.0];
    (x, y)
}

fn preprocess(unknown: HandleUnknown) -> ColumnTransformer {
    ColumnTransformer::new()
        .add("area", StandardScaler::new(), [0])
        .add(
            "district",
            OneHotEncoder::new().handle_unknown(unknown),
            [1],
        )
}

#[test]
fn unseen_category_keeps_training_width_with_zero_block() {
    let (x, _) = data();
    let train = x.select(Axis(0), &[0, 1, 2, 3, 4]);
    let valid = x.select(Axis(0), &[5]);

    let mut ct = preprocess(HandleUnknown::Ignore);
    let z_train = ct.fit_transform(train.view()).unwrap();
    let z_valid = ct.transform(valid.view()).unwrap();

    // 1 scaled column + 2 districts seen in training (0 and 1)
    assert_eq!(z_train.ncols(), 3);
    assert_eq!(z_valid.ncols(), z_train.ncols());
    assert_eq!(
        z_valid.row(0).slice(ndarray::s![1..]).to_vec(),
        vec![0.0, 0.0]
    );

    // Fitting on all rows would add a third district column: a different width
    // is exactly what a leaky pipeline would produce.
    let z_all = preprocess(HandleUnknown::Ignore)
        .fit_transform(x.view())
        .unwrap();
    assert_eq!(z_all.ncols(), 4);
}

#[test]
fn cross_validation_fits_the_encoder_on_training_folds_only() {
    let (x, y) = data();
    // Unshuffled 3-fold CV puts rows 4 and 5 in the last validation fold,
    // so district 2 is never in the training part of that fold.
    let cv = KFold::new(3);

    let ignore = Pipeline::new()
        .transform("prep", preprocess(HandleUnknown::Ignore))
        .estimator("ridge", Ridge::new());
    let scores = cross_val_score(
        &ignore,
        x.view(),
        y.view(),
        &cv,
        Scoring::NegMeanAbsoluteError,
    )
    .unwrap();
    assert_eq!(scores.len(), 3);
    assert!(scores.iter().all(|s| s.is_finite()));

    // With Error, the unseen district must be rejected. If the encoder had been
    // fitted on all the data (leakage), this would wrongly succeed.
    let strict = Pipeline::new()
        .transform("prep", preprocess(HandleUnknown::Error))
        .estimator("ridge", Ridge::new());
    let err = cross_val_score(
        &strict,
        x.view(),
        y.view(),
        &cv,
        Scoring::NegMeanAbsoluteError,
    )
    .unwrap_err();
    assert!(
        matches!(err, LearnError::InvalidParameter(ref m) if m.contains("unknown category 2")),
        "{err}"
    );
}
