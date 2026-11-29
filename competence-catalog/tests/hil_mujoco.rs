//! Closed-loop MuJoCo 4.0.1 + internal twin Hardware-in-the-Loop (`HiL`) falsifier test.

use std::path::Path;

use competence_catalog::hil_mujoco::synthesize_and_certify_actuator_cell;

#[test]
fn jepa_synthesizes_and_certifies_actuator_controller_in_mujoco_and_twin() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mjcf = manifest_dir.join("assets/mujoco/rce_actuator_cell/model.xml");
    assert!(mjcf.exists(), "MJCF actuator cell asset must exist");

    let runner = manifest_dir.join("scripts/mujoco_hil_verify.py");
    let bundle = synthesize_and_certify_actuator_cell(&mjcf, Some(&runner))
        .expect("closed-loop synthesis + MuJoCo/twin certification must succeed");

    println!(
        "MUJOCO_HIL_RECEIPT: version={} passed={}/{} max_force={:.2}N max_pressure={:.1}Pa id_dt={:?} sha={}",
        bundle.mujoco_version,
        bundle.episodes_passed,
        bundle.episodes_run,
        bundle.max_force_n,
        bundle.max_pressure_pa,
        bundle.identified_plant_dt,
        &bundle.trace_sha256[..16]
    );

    assert_eq!(bundle.episodes_passed, bundle.episodes_run);
    assert!(
        bundle.iso_ts_15066_ok,
        "must satisfy ISO/TS 15066 force/pressure limits"
    );
    assert_eq!(bundle.twin_hil_passed, 4);
    assert!(bundle.eu_module_a_bytes > 100);
    assert_eq!(bundle.trace_sha256.len(), 64);
}
