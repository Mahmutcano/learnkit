//! Results checked against scikit-learn 1.x on the same data.
//!
//! Reference values were produced with:
//! ```python
//! rng = np.random.RandomState(0)
//! X = np.round(rng.randn(12, 3), 3)
//! y = np.round(X @ [1.5, -2, 0.5] + 0.3 * rng.randn(12) + 1, 3)
//! yc = (X[:, 0] - X[:, 2] > 0.3).astype(float)
//! ```

use approx::assert_abs_diff_eq;
use learnkit::prelude::*;
use ndarray::{Array1, Array2, array};

fn data() -> (Array2<f64>, Array1<f64>, Array1<f64>) {
    let x = array![
        [1.764, 0.4, 0.979],
        [2.241, 1.868, -0.977],
        [0.95, -0.151, -0.103],
        [0.411, 0.144, 1.454],
        [0.761, 0.122, 0.444],
        [0.334, 1.494, -0.205],
        [0.313, -0.854, -2.553],
        [0.654, 0.864, -0.742],
        [2.27, -1.454, 0.046],
        [-0.187, 1.533, 1.469],
        [0.155, 0.378, -0.888],
        [-1.981, -0.348, 0.156]
    ];
    let y = array![
        3.705, 0.498, 2.559, 1.965, 1.805, -2.016, 1.389, 0.467, 7.183, -1.743, -0.343, -0.964
    ];
    let yc = array![1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0];
    (x, y, yc)
}

#[test]
fn linear_regression() {
    let (x, y, _) = data();
    let mut m = LinearRegression::new();
    m.fit(x.view(), y.view()).unwrap();
    assert_abs_diff_eq!(
        m.coef().unwrap(),
        &array![1.54765069938115, -1.9110063915609234, 0.5484901521381873],
        epsilon = 1e-9
    );
    assert_abs_diff_eq!(m.intercept(), 0.8960247379917039, epsilon = 1e-9);
}

#[test]
fn ridge_and_r2() {
    let (x, y, _) = data();
    let mut m = Ridge::new().alpha(0.5);
    m.fit(x.view(), y.view()).unwrap();
    assert_abs_diff_eq!(
        m.coef().unwrap(),
        &array![1.4922954946943152, -1.8181292906277997, 0.5123907396173564],
        epsilon = 1e-9
    );
    assert_abs_diff_eq!(m.intercept(), 0.8977794374225705, epsilon = 1e-9);
    let pred = m.predict(x.view()).unwrap();
    assert_abs_diff_eq!(
        r2_score(y.view(), pred.view()).unwrap(),
        0.9812689451743575,
        epsilon = 1e-9
    );
}

#[test]
fn scalers() {
    let (x, _, _) = data();
    let z = StandardScaler::new().fit_transform(x.view()).unwrap();
    assert_abs_diff_eq!(
        z.row(0).to_owned(),
        array![1.0173761494674043, 0.0705810226197871, 0.9688259705102404],
        epsilon = 1e-12
    );
    let z = MinMaxScaler::new().fit_transform(x.view()).unwrap();
    assert_abs_diff_eq!(
        z.row(1).to_owned(),
        array![0.9931780757468831, 1.0, 0.3918448533068125],
        epsilon = 1e-12
    );
}

#[test]
fn logistic_regression() {
    let (x, _, yc) = data();
    let mut m = LogisticRegression::new().c(0.5);
    m.fit(x.view(), yc.view()).unwrap();
    assert_abs_diff_eq!(
        m.coef().unwrap(),
        array![[
            0.7801177113950963,
            -0.027914705755565396,
            -0.7662578718000744
        ]],
        epsilon = 1e-6
    );
    assert_abs_diff_eq!(
        m.intercept().unwrap()[0],
        0.8809969706016437,
        epsilon = 1e-6
    );
}

#[test]
fn knn() {
    let (x, y, yc) = data();
    let q = array![[0.1, 0.2, -0.3], [1.0, -1.0, 0.5]];
    let mut c = KNeighborsClassifier::new()
        .n_neighbors(4)
        .weights(Weights::Distance);
    c.fit(x.view(), yc.view()).unwrap();
    assert_abs_diff_eq!(
        c.predict_proba(q.view()).unwrap(),
        array![[0.0, 1.0], [0.197758658519705, 0.8022413414802949]],
        epsilon = 1e-12
    );
    let mut r = KNeighborsRegressor::new().n_neighbors(3);
    r.fit(x.view(), y.view()).unwrap();
    assert_abs_diff_eq!(
        r.predict(q.view()).unwrap(),
        array![0.8943333333333334, 3.849],
        epsilon = 1e-12
    );
}

#[test]
fn classification_metrics() {
    let (x, _, yc) = data();
    let score = &x.column(1) + &(&x.column(0) * 0.5);
    assert_abs_diff_eq!(
        roc_auc_score(yc.view(), score.view()).unwrap(),
        0.6296296296296297,
        epsilon = 1e-12
    );
    let pred = score.mapv(|s| if s > 0.5 { 1.0 } else { 0.0 });
    assert_abs_diff_eq!(
        f1_score(yc.view(), pred.view(), Average::BINARY).unwrap(),
        0.6666666666666666,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        f1_score(yc.view(), pred.view(), Average::Weighted).unwrap(),
        0.611111111111111,
        epsilon = 1e-12
    );
    let (cm, _) = confusion_matrix(yc.view(), pred.view()).unwrap();
    assert_eq!(cm, array![[2, 1], [4, 5]]);
}
