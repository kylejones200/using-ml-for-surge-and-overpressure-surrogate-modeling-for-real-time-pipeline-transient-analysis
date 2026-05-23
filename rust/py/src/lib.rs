use using_ml_for_surge_and_overpressure_surrogate_modeling_for_real_time_pipeline_transient_analysis_core::{generate_surge_scenarios, peak_overpressure_batch};
use numpy::{PyArray1, IntoPyArray};
use pyo3::prelude::*;

#[pyfunction]
#[pyo3(signature = (linepack, closure_time_s, pump_trip, velocity_ms, elevation_drop_m, temperature_c, seed=42))]
fn peak_overpressure_batch_py<'py>(
    py: Python<'py>,
    linepack: numpy::PyReadonlyArray1<f64>, closure_time_s: numpy::PyReadonlyArray1<f64>,
    pump_trip: numpy::PyReadonlyArray1<f64>, velocity_ms: numpy::PyReadonlyArray1<f64>,
    elevation_drop_m: numpy::PyReadonlyArray1<f64>, temperature_c: numpy::PyReadonlyArray1<f64>,
    seed: u64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(peak_overpressure_batch(
        linepack.as_slice()?,
        closure_time_s.as_slice()?,
        pump_trip.as_slice()?,
        velocity_ms.as_slice()?,
        elevation_drop_m.as_slice()?,
        temperature_c.as_slice()?,
        seed,
    )
    .into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (n=5000, seed=42, iterations=200))]
fn bench_kernel_py(n: usize, seed: u64, iterations: usize) -> PyResult<f64> {
    let start = std::time::Instant::now();
    for _ in 0..iterations {
        let (lp, ct, pt, vel, elev, temp) = generate_surge_scenarios(n, seed);
        let _ = peak_overpressure_batch(&lp, &ct, &pt, &vel, &elev, &temp, seed);
    }
    Ok(start.elapsed().as_secs_f64())
}

#[pymodule]
fn using_ml_for_surge_and_overpressure_surrogate_modeling_for_real_time_pipeline_transient_analysis_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(peak_overpressure_batch_py, m)?)?;
    m.add_function(wrap_pyfunction!(bench_kernel_py, m)?)?;
    Ok(())
}
