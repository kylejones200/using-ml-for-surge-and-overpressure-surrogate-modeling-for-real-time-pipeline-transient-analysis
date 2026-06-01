//! Batch peak overpressure surrogate formula (prepare_base style).

struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 33) as f64 / (1u64 << 31) as f64
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + self.next_f64() * (hi - lo)
    }
}

fn tanh(x: f64) -> f64 {
    x.tanh()
}

/// Scenario arrays must have equal length `n`.
pub fn peak_overpressure_batch(
    linepack: &[f64],
    closure_time_s: &[f64],
    pump_trip: &[f64],
    velocity_ms: &[f64],
    elevation_drop_m: &[f64],
    temperature_c: &[f64],
    seed: u64,
) -> Vec<f64> {
    let n = linepack.len();
    assert_eq!(n, closure_time_s.len());
    assert_eq!(n, pump_trip.len());
    assert_eq!(n, velocity_ms.len());
    assert_eq!(n, elevation_drop_m.len());
    assert_eq!(n, temperature_c.len());

    let mut rng = Lcg::new(seed);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let base = 35.0 * velocity_ms[i] / (1.0 + closure_time_s[i] / 2.0);
        let head = 0.433 * (elevation_drop_m[i] / 10.0);
        let trip = pump_trip[i] * (12.0 + 6.0 * tanh(3.0 * (1.5 - velocity_ms[i])));
        let pack = 8.0 * (linepack[i] - 1.0);
        let noise = rng.normal() * 2.0;
        out.push(200.0 + base + head + trip + pack + 0.2 * temperature_c[i] + noise);
    }
    out
}

/// Generate random scenario inputs (deterministic LCG).
pub fn generate_surge_scenarios(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut rng = Lcg::new(seed);
    let mut linepack = Vec::with_capacity(n);
    let mut closure_time_s = Vec::with_capacity(n);
    let mut pump_trip = Vec::with_capacity(n);
    let mut velocity_ms = Vec::with_capacity(n);
    let mut elevation_drop_m = Vec::with_capacity(n);
    let mut temperature_c = Vec::with_capacity(n);

    for _ in 0..n {
        linepack.push(rng.uniform(0.6, 1.4));
        closure_time_s.push(rng.uniform(0.2, 10.0));
        pump_trip.push(if rng.next_f64() > 0.5 { 1.0 } else { 0.0 });
        velocity_ms.push(rng.uniform(0.5, 3.0));
        elevation_drop_m.push(rng.uniform(-80.0, 120.0));
        temperature_c.push(rng.uniform(0.0, 35.0));
    }

    (
        linepack,
        closure_time_s,
        pump_trip,
        velocity_ms,
        elevation_drop_m,
        temperature_c,
    )
}
