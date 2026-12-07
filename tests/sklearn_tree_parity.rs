//! Decision trees compared with scikit-learn 1.9.1 on the same data.
//!
//! `tests/data/clf.csv` and `reg.csv` come from `make_classification` and
//! `make_regression`; the first 200 rows train, the last 100 test. Expected
//! values were produced with `DecisionTree*(random_state=0, ...)`.
//!
//! Depth-limited trees have no tied splits here, so they must match exactly.
//! Full-depth trees do have ties, which scikit-learn breaks with its random
//! feature order; those are checked against scikit-learn's range over seeds.

use learnkit::prelude::*;
use ndarray::{Array1, Array2, s};

fn load(file: &str) -> (Array2<f64>, Array1<f64>) {
    let path = format!("{}/tests/data/{file}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(path).unwrap();
    let rows: Vec<Vec<f64>> = text
        .lines()
        .map(|l| l.split(',').map(|v| v.parse().unwrap()).collect())
        .collect();
    let p = rows[0].len() - 1;
    let x = Array2::from_shape_fn((rows.len(), p), |(i, j)| rows[i][j]);
    let y = rows.iter().map(|r| r[p]).collect();
    (x, y)
}

fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= tol * (1.0 + y.abs()),
            "index {i}: {x} vs {y}"
        );
    }
}

#[test]
fn clf_full_depth_matches_sklearn_seed_range() {
    // Full-depth trees hit exact ties between candidate splits; scikit-learn
    // breaks them by its random feature order, so its own test accuracy ranges
    // from 0.63 to 0.70 over random_state 0..20. learnkit must land in that range.
    let (x, y) = load("clf.csv");
    let (xtr, ytr, xte, yte) = (
        x.slice(s![..200, ..]),
        y.slice(s![..200]),
        x.slice(s![200.., ..]),
        y.slice(s![200..]),
    );
    let mut m = DecisionTreeClassifier::new();
    m.fit(xtr, ytr).unwrap();
    assert_eq!(
        m.predict(xtr).unwrap(),
        ytr,
        "a full tree must fit the training data"
    );
    let acc = accuracy_score(yte, m.predict(xte).unwrap().view()).unwrap();
    assert!((0.63..=0.70).contains(&acc), "accuracy {acc}");
}
#[test]
fn clf_depth4_leaf5() {
    let (x, y) = load("clf.csv");
    let (xtr, ytr, xte) = (
        x.slice(s![..200, ..]),
        y.slice(s![..200]),
        x.slice(s![200.., ..]),
    );
    let mut m = DecisionTreeClassifier::new()
        .max_depth(Some(4))
        .min_samples_leaf(5);
    m.fit(xtr, ytr).unwrap();
    assert_eq!(
        m.predict(xte).unwrap().to_vec(),
        vec![
            1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, 2.0,
            2.0, 2.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 1.0, 1.0, 0.0, 1.0, 2.0,
            0.0, 0.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 2.0, 0.0, 1.0, 0.0, 0.0, 2.0, 1.0, 0.0, 2.0,
            0.0, 1.0, 0.0, 2.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0, 0.0, 2.0, 1.0,
            1.0, 1.0, 2.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 1.0,
            1.0, 2.0, 2.0, 0.0, 1.0, 0.0, 2.0, 2.0, 1.0, 1.0, 1.0, 0.0, 2.0, 0.0, 0.0
        ]
    );
    assert_eq!((m.depth(), m.n_leaves()), (Some(4), Some(13)));
    let proba = m.predict_proba(xte).unwrap();
    let expected = [
        [0.0, 0.8947368421052632, 0.10526315789473684],
        [0.0, 0.8947368421052632, 0.10526315789473684],
        [0.0, 1.0, 0.0],
        [0.0, 0.8333333333333334, 0.16666666666666666],
        [0.1, 0.4, 0.5],
    ];
    for (i, row) in expected.iter().enumerate() {
        for (j, v) in row.iter().enumerate() {
            assert!((proba[[i, j]] - v).abs() < 1e-12);
        }
    }
    close(
        &m.feature_importances().unwrap().to_vec(),
        &[
            0.180381467948799,
            0.1592320078150388,
            0.0,
            0.3794438628838854,
            0.18293990036091531,
            0.09800276099136153,
        ],
        1e-9,
    );
}
#[test]
fn clf_entropy_matches_sklearn_seed_range() {
    // scikit-learn: 0.68 to 0.75 over random_state 0..20.
    let (x, y) = load("clf.csv");
    let (xtr, ytr, xte, yte) = (
        x.slice(s![..200, ..]),
        y.slice(s![..200]),
        x.slice(s![200.., ..]),
        y.slice(s![200..]),
    );
    let mut m = DecisionTreeClassifier::new()
        .criterion(Criterion::Entropy)
        .max_depth(Some(6));
    m.fit(xtr, ytr).unwrap();
    assert_eq!(m.depth(), Some(6));
    let acc = accuracy_score(yte, m.predict(xte).unwrap().view()).unwrap();
    assert!((0.68..=0.75).contains(&acc), "accuracy {acc}");
}
#[test]
fn reg_full_depth_matches_sklearn_seed_range() {
    // scikit-learn: R² 0.6217 to 0.6907 over random_state 0..20.
    let (x, y) = load("reg.csv");
    let (xtr, ytr, xte, yte) = (
        x.slice(s![..200, ..]),
        y.slice(s![..200]),
        x.slice(s![200.., ..]),
        y.slice(s![200..]),
    );
    let mut m = DecisionTreeRegressor::new();
    m.fit(xtr, ytr).unwrap();
    assert_eq!(
        m.n_leaves(),
        Some(200),
        "a full tree has one leaf per distinct sample"
    );
    let r2 = r2_score(yte, m.predict(xte).unwrap().view()).unwrap();
    assert!((0.6217..=0.6907).contains(&r2), "R² {r2}");
}
#[test]
fn reg_depth5() {
    let (x, y) = load("reg.csv");
    let (xtr, ytr, xte) = (
        x.slice(s![..200, ..]),
        y.slice(s![..200]),
        x.slice(s![200.., ..]),
    );
    let mut m = DecisionTreeRegressor::new()
        .max_depth(Some(5))
        .min_samples_split(10);
    m.fit(xtr, ytr).unwrap();
    close(
        &m.predict(xte).unwrap().to_vec(),
        &[
            -172.09583466666666,
            -264.01723212499996,
            -143.7072561904762,
            22.603779250000002,
            43.10916181249999,
            -144.19649266666667,
            -264.01723212499996,
            -144.19649266666667,
            77.32421916666665,
            43.10916181249999,
            5.316038470588235,
            163.8307515714286,
            381.70923924999994,
            -48.621485,
            -264.01723212499996,
            222.16276349999998,
            5.316038470588235,
            -143.7072561904762,
            5.316038470588235,
            -143.7072561904762,
            -145.03647608333333,
            26.64281325,
            26.64281325,
            26.64281325,
            43.10916181249999,
            -264.01723212499996,
            -145.03647608333333,
            323.34959133333336,
            199.53877100000003,
            208.75327249999998,
            5.316038470588235,
            -108.82923266666667,
            -264.01723212499996,
            43.10916181249999,
            5.316038470588235,
            43.10916181249999,
            5.316038470588235,
            -145.03647608333333,
            5.316038470588235,
            -145.03647608333333,
            -130.65174766666667,
            5.316038470588235,
            5.316038470588235,
            22.603779250000002,
            -130.65174766666667,
            43.10916181249999,
            -264.01723212499996,
            5.316038470588235,
            43.10916181249999,
            98.09185557142857,
            163.8307515714286,
            -143.7072561904762,
            -264.01723212499996,
            -143.7072561904762,
            5.316038470588235,
            -143.7072561904762,
            -143.7072561904762,
            26.64281325,
            43.10916181249999,
            -143.7072561904762,
            -264.01723212499996,
            5.316038470588235,
            -143.7072561904762,
            181.52091399999998,
            208.75327249999998,
            5.316038470588235,
            381.70923924999994,
            381.70923924999994,
            -145.03647608333333,
            -130.65174766666667,
            199.53877100000003,
            -264.01723212499996,
            222.16276349999998,
            22.603779250000002,
            43.10916181249999,
            -143.7072561904762,
            43.10916181249999,
            222.16276349999998,
            17.137852875,
            163.8307515714286,
            -145.03647608333333,
            17.137852875,
            26.64281325,
            26.64281325,
            163.8307515714286,
            17.137852875,
            5.316038470588235,
            17.137852875,
            323.34959133333336,
            -264.01723212499996,
            77.32421916666665,
            -130.65174766666667,
            -264.01723212499996,
            -143.7072561904762,
            43.10916181249999,
            22.603779250000002,
            5.316038470588235,
            -144.19649266666667,
            -143.7072561904762,
            381.70923924999994,
        ],
        1e-6,
    );
    assert_eq!((m.depth(), m.n_leaves()), (Some(5), Some(24)));
    close(
        &m.feature_importances().unwrap().to_vec(),
        &[
            0.12457301761000407,
            0.20307779403781112,
            0.20458729881329102,
            0.2972606140996258,
            0.14246967737864158,
            0.02803159806062658,
        ],
        1e-9,
    );
}
