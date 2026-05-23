# Using ML for Surge and Overpressure Surrogate Modeling for Real Time Pipeline Transient Analysis

Published: 2025-10-30
Medium: [https://medium.com/@kyle-t-jones/using-ml-for-surge-and-overpressure-surrogate-modeling-for-real-time-pipeline-transient-analysis-3ba2419dfd19](https://medium.com/@kyle-t-jones/using-ml-for-surge-and-overpressure-surrogate-modeling-for-real-time-pipeline-transient-analysis-3ba2419dfd19)

## Business context

This article explores using a surrogate model to predicts peak overpressure in oil pipelines in milliseconds, enabling operators to answer "what-if" questions instantly: *"If I close this valve in 5 seconds instead of 2, what will the peak pressure be?"*

Let's start by considering what causes pressure surges in pipelines. Pressure surges (water hammer, surge) occur when fluid velocity changes rapidly:

Where: `ΔP` = Pressure rise (Pa) `ρ` = Fluid density (kg/m³) `a` = Acoustic wave speed (m/s) `Δv` = Change in velocity (m/s)

## About

Place the code for this article in this repository.
The original article export is saved as `article.md`.

## Files

Add your `.ipynb`, `.py`, `.yaml`, `.js`, `.ts`, or other project files here.

## Rust performance port

Side-by-side **Python vs Rust** implementation of the numeric hot loop — batch peak overpressure from surge scenarios. Reference PyO3 benchmark: **~2×** on a release build (local machine; run `benchmark_rust.py` to reproduce).

| Path | Role |
|------|------|
| `src/compute_kernel.py` | Python/numpy reference kernel |
| `rust/core/` | Pure Rust library |
| `rust/py/` | PyO3 bindings |
| `rust/bench/` | Standalone CLI benchmark |
| `benchmark_rust.py` | Python vs Rust timing + correctness check |

```bash
# Rust-only CLI benchmark
cd rust && cargo run --release -p using_ml_for_surge_and_overpressure_surrogate_modeling_for_real_time_pipeline_transient_analysis_bench

# Python vs Rust (PyO3)
pip install maturin numpy
maturin develop --release -m rust/py/Cargo.toml
python benchmark_rust.py
```

Python ML training, solvers, and orchestration stay in Python; Rust targets the numeric hot loops. Stochastic generators validate output shapes; deterministic kernels match at tight floating-point tolerance.


## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Use at your own risk. Verify results independently before any production or operational use.

## License

MIT — see [LICENSE](LICENSE).