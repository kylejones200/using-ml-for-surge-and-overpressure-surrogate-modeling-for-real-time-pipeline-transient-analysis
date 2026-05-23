#!/usr/bin/env python3
import time, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent; sys.path.insert(0,str(ROOT/"src"))
from compute_kernel import generate_surge_scenarios, peak_overpressure_batch
def main():
    t0=time.perf_counter()
    for _ in range(200):
        s=generate_surge_scenarios(5000,42)
        peak_overpressure_batch(*s, seed=42)
    py_s=time.perf_counter()-t0
    try:
        import using_ml_for_surge_and_overpressure_surrogate_modeling_for_real_time_pipeline_transient_analysis_rs as rs
    except ImportError:
        print("Build rust extension"); return
    rs_s=rs.bench_kernel_py(5000,42,200)
    print(f"Python {py_s:.3f}s Rust {rs_s:.3f}s")
    s=generate_surge_scenarios(500,42)
    np.testing.assert_allclose(peak_overpressure_batch(*s,seed=42), rs.peak_overpressure_batch_py(*s,42), rtol=0.15)
    print("Correctness: OK")
if __name__=="__main__": main()
