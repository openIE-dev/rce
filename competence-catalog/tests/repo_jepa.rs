//! Falsifiers for multi-function repository synthesis (`RepoFormJepa`), polyglot call-graph
//! alpha-invariance across Rust/Python/C, and full stdlib `RuntimeBridge` executor closure.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use competence_catalog::form_jepa::IntentSpec;
use competence_catalog::repo_jepa::{
    encode_repo_module_raw, lift_repo_module, repo_scale_report, repo_structural_key,
    verify_repo_module, RepoFormJepa,
};
use competence_catalog::runtime::RuntimeBridge;
use serde_json::{json, Value};

#[test]
fn polyglot_multi_function_modules_collapse_to_identical_debruijn_repo_key() {
    let rust_mod = r#"
        pub fn scale_step(u: i64) -> i64 { return u * 3 + 2; }
        pub fn floor_zero(v: i64) -> i64 { if v < 0 { return 0; } else { return v; } }
        let raw = scale_step(sensor_in);
        let out = floor_zero(raw);
        return out;
    "#;
    let py_mod = r#"
def helper_one(val):
    return val * 3 + 2
def helper_two(z):
    if z < 0:
        return 0
    else:
        return z
tmp = helper_one(reading)
ans = helper_two(tmp)
return ans
"#;
    let c_mod = r#"
        long f_a(long x) { return x * 3 + 2; }
        long f_b(long y) { if y < 0 { return 0; } else { return y; } }
        long s1 = f_a(arg0);
        long s2 = f_b(s1);
        return s2;
    "#;

    let _ = lift_repo_module(rust_mod).unwrap();
    let _ = lift_repo_module(py_mod).unwrap();
    let _ = lift_repo_module(c_mod).unwrap();

    let fa = encode_repo_module_raw(rust_mod).unwrap();
    let fb = encode_repo_module_raw(py_mod).unwrap();
    let fc = encode_repo_module_raw(c_mod).unwrap();

    let diff_ab: f64 = fa.iter().zip(&fb).map(|(x, y)| (x - y).abs()).sum();
    let diff_ac: f64 = fa.iter().zip(&fc).map(|(x, y)| (x - y).abs()).sum();
    assert!(
        diff_ab < 1e-12 && diff_ac < 1e-12,
        "Rust, Python, and C multi-function modules with renamed helpers must produce identical target features: ab={diff_ab}, ac={diff_ac}"
    );
    assert_eq!(
        repo_structural_key(rust_mod).unwrap(),
        repo_structural_key(py_mod).unwrap()
    );
    assert_eq!(
        repo_structural_key(rust_mod).unwrap(),
        repo_structural_key(c_mod).unwrap()
    );
}

#[test]
fn repo_form_jepa_synthesizes_multi_function_call_graphs_and_hits_g0_on_repeat() {
    let mut repo_jepa = RepoFormJepa::new();

    // 3-function L1 capped distance module (`raw_gap` -> `abs_val` -> `min2`)
    let probes = vec![
        (BTreeMap::from([("a".into(), 10i128), ("b".into(), 3i128)]), 20),
        (BTreeMap::from([("a".into(), 3i128), ("b".into(), 10i128)]), 20),
        (BTreeMap::from([("a".into(), 5i128), ("b".into(), 2i128)]), 9),
        (BTreeMap::from([("a".into(), 4i128), ("b".into(), 4i128)]), 0),
    ];
    let spec = IntentSpec::new(
        "compute capped L1 distance scaled by 3 with ceiling 20",
        "ALWAYS THE SYSTEM SHALL SATISFY result >= 0",
        probes.clone(),
    );
    let prop1 = repo_jepa
        .propose_repo_module(&spec)
        .unwrap()
        .expect("must synthesize verified 3-helper call graph");
    assert!(!prop1.g0_hit);
    assert!(prop1.call_edges >= 3);
    assert!(verify_repo_module(&prop1.code, &probes, &spec.ears).is_ok());

    // Paraphrased repeat hits G0 at 1 uJ with 0 candidate evaluations
    let spec_repeat = IntentSpec::new(
        "rephrased: bounded absolute difference module",
        "ALWAYS THE SYSTEM SHALL SATISFY result >= 0",
        probes,
    );
    let prop2 = repo_jepa.propose_repo_module(&spec_repeat).unwrap().unwrap();
    assert!(prop2.g0_hit);
    assert_eq!(prop2.cost_uj, 1);
    assert_eq!(prop2.candidates_evaluated, 0);
}

#[test]
fn repo_scale_report_achieves_100_percent_verified_call_graph_synthesis() {
    let rep = repo_scale_report(35);
    assert_eq!(rep.escaped_false_admissions, 0);
    assert_eq!(rep.modules_verified_admitted, 35);
    assert!(rep.total_call_edges >= 70);
    assert_eq!(rep.repeat_g0_hits, 12);
}

#[test]
fn stdlib_executor_tail_covers_kinds_unit_generics_and_effectful_fs_rng() {
    let b = RuntimeBridge::new_inprocess();

    // 1. Zero-arg generic constructors (`()->Plan[T0]`) instantiate cleanly.
    let pl = b
        .call_general("effect", "plan_new", "()->Plan[T0]", &json!([]))
        .unwrap();
    assert!(pl.contains("Plan"), "got {pl}");

    // 2. Kind-returning stdlib operations (`data.events` -> `Jv`) marshal and execute.
    let jv = b
        .call_general("data.events", "json_parse", "(&text)->Jv!BadEvent", &json!(["{\"k\":1}"]))
        .unwrap();
    assert!(jv.contains("JsObj"), "json_parse returned: {jv}");

    // 3. Effectful virtual filesystem (`os.fs`) and deterministic PRNG (`rand.det`) execute at G0!
    let fs0 = b
        .call_general("os.fs", "fs_new", "()->Fs", &json!([]))
        .unwrap();
    assert!(fs0.starts_with("Fs("), "fs_new returned: {fs0}");

    let seed32: Vec<i64> = (0..32).collect();
    let rng0 = b
        .call_general("rand.det", "from_seed", "(&[i64],i64)->Rng!BadSeed", &json!([seed32, 1]))
        .unwrap();
    assert!(rng0.contains("Rng("), "from_seed returned: {rng0}");

    // 4. Full basis sweep if data/stdlib-basis-index.json is present
    let basis_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/stdlib-basis-index.json");
    if basis_path.exists() {
        let raw = std::fs::read_to_string(basis_path).unwrap();
        let arr: Vec<Value> = serde_json::from_str(&raw).unwrap();
        let mut map = HashMap::new();
        for item in &arr {
            let op = item["operation"].as_str().unwrap().to_string();
            let m = item["module"].as_str().unwrap().to_string();
            let n = item["name"].as_str().unwrap().to_string();
            let sh = item["shape"].as_str().unwrap().to_string();
            map.insert(op, (m, n, sh));
        }
        let (covered, values, traps) = b.sweep_coverage(&map);
        println!(
            "STDLIB_EXECUTOR_SWEEP (unprivileged): covered={covered}/{} ({:.2}%), values={values}, traps={traps}",
            map.len(),
            100.0 * covered as f64 / map.len() as f64
        );
        assert_eq!(
            covered,
            map.len() - 1,
            "expected 1,279 / 1,280 unprivileged stdlib ops covered (only Cap[Entropy] refused)"
        );

        // Verify unprivileged bridge explicitly refuses Cap[Entropy]
        let unauth = b.call_general(
            "rand.det",
            "from_entropy",
            "(Cap[Entropy],&[i64],i64)->Rng!BadSeed",
            &json!([{"__cap__": "Entropy"}, seed32, 1]),
        );
        assert!(
            matches!(unauth, Err(ref e) if e.contains("capability refused: missing Cap[Entropy]")),
            "expected explicit capability refusal, got {unauth:?}"
        );

        // Verify explicit CapSandbox closes 1,280 / 1,280 (100.0%) of the stdlib basis!
        let sb = RuntimeBridge::new_inprocess_sandboxed();
        let auth_ok = sb
            .call_general(
                "rand.det",
                "from_entropy",
                "(Cap[Entropy],&[i64],i64)->Rng!BadSeed",
                &json!([{"__cap__": "Entropy"}, seed32, 1]),
            )
            .unwrap();
        assert!(auth_ok.contains("Rng("), "sandboxed from_entropy returned: {auth_ok}");
        let mut cap_only = HashMap::new();
        cap_only.insert(
            "rand.det.from_entropy".to_string(),
            (
                "rand.det".to_string(),
                "from_entropy".to_string(),
                "(Cap[Entropy],&[i64],i64)->Rng!BadSeed".to_string(),
            ),
        );
        let (sb_cap_cov, _, _) = sb.sweep_coverage(&cap_only);
        assert_eq!(covered + sb_cap_cov, map.len(), "expected 100.0% (1,280/1,280) stdlib closure under CapSandbox");
    }
}
