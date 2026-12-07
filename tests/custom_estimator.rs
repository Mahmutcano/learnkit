//! A user-defined model works in pipelines, cross-validation and grid search.
//! (This is the example from the README.)

use learnkit::prelude::*;
use ndarray::{Array1, ArrayView1, ArrayView2, array};

#[derive(Clone)]
struct MeanRegressor {
    mean: f64,
}

impl Params for MeanRegressor {
    fn name(&self) -> &'static str {
        "MeanRegressor"
    }
    fn get_params(&self) -> Vec<(String, ParamValue)> {
        vec![]
    }
    fn set_param(&mut self, name: &str, _: ParamValue) -> Result<()> {
        Err(LearnError::UnknownParameter {
            name: name.into(),
            estimator: "MeanRegressor",
        })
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

#[test]
fn custom_model_everywhere() {
    let x = array![[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]];
    let y = array![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut pipe = Pipeline::new()
        .transform("scale", StandardScaler::new())
        .estimator("mean", MeanRegressor { mean: 0.0 });
    pipe.fit(x.view(), y.view()).unwrap();
    assert_eq!(pipe.predict(array![[10.0]].view()).unwrap()[0], 3.5);

    let s = cross_val_score(
        &pipe,
        x.view(),
        y.view(),
        &KFold::new(3),
        Scoring::NegMeanAbsoluteError,
    )
    .unwrap();
    assert_eq!(s.len(), 3);

    let mut gs = GridSearchCV::new(
        pipe,
        ParamGrid::new().add("scale__with_mean", [true, false]),
    )
    .cv(KFold::new(3));
    gs.fit(x.view(), y.view()).unwrap();
    assert!(gs.best_params().is_some());
}
