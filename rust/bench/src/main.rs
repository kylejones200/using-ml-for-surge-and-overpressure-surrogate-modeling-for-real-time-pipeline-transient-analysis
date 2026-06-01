use using_ml_for_surge_and_overpressure_surrogate_modeling_for_real_time_pipeline_transient_analysis_core::{generate_surge_scenarios, peak_overpressure_batch};
fn main() { for _ in 0..200 { let (lp,ct,pt,vel,elev,temp)=generate_surge_scenarios(5000,42); let _=peak_overpressure_batch(&lp,&ct,&pt,&vel,&elev,&temp,42); } }
