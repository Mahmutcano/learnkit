# Contributing to learnkit

Thanks for helping! learnkit aims to be the scikit-learn workflow for Rust, so the
guiding rule is: **same names, same defaults, same numbers as scikit-learn**,
unless there is a good Rust reason not to.

## Getting started

```sh
git clone https://github.com/Mahmutcano/learnkit
cd learnkit
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```

Good first issues are labelled `good first issue`. The [roadmap](README.md#roadmap)
lists the bigger pieces.

## Adding an estimator or transformer

1. Put it in the module that matches scikit-learn (`linear_model`, `preprocessing`, …).
2. Implement `Params` (every hyper-parameter readable and settable by name) and
   `Estimator` or `Transformer`; derive `Clone` and `Debug`.
3. Match scikit-learn's defaults and document any difference.
4. Validate input with the helpers in `src/validation.rs`; return `LearnError`,
   never panic on bad data.
5. Add unit tests, and a parity test in `tests/sklearn_parity.rs` with reference
   values from scikit-learn. Put the Python snippet that produced them in a comment.
6. Add a doc example and update the table in `README.md`.

## Pull requests

- Keep PRs focused; one feature or fix per PR.
- CI must pass (tests, clippy, rustfmt, docs).
- Add a line to `CHANGELOG.md` under "Unreleased".

By contributing you agree that your work is dual licensed under MIT OR Apache-2.0.
