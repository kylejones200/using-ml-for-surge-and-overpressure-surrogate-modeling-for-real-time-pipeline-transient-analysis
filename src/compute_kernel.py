import numpy as np

def generate_surge_scenarios(n=5000, seed=42):
    rng = np.random.default_rng(seed)
    return (
        rng.uniform(0.6, 1.4, n), rng.uniform(0.2, 10, n), rng.integers(0, 2, n).astype(float),
        rng.uniform(0.5, 3, n), rng.uniform(-80, 120, n), rng.uniform(0, 35, n),
    )

def peak_overpressure_batch(linepack, closure_time_s, pump_trip, velocity_ms, elevation_drop_m, temperature_c, seed=42):
    rng = np.random.default_rng(seed)
    base = 35 * velocity_ms / (1 + closure_time_s / 2)
    head = 0.433 * (elevation_drop_m / 10)
    trip = pump_trip * (12 + 6 * np.tanh(3 * (1.5 - velocity_ms)))
    pack = 8 * (linepack - 1)
    noise = rng.normal(0, 2, len(linepack))
    return 200 + base + head + trip + pack + 0.2 * temperature_c + noise
