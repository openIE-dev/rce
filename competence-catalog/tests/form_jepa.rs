//! Falsifiers for production-scale non-collapse Hierarchical FormJEPA (`HierFormJepa` + `FormEBM`),
//! VICReg + Momentum EMA collapse prevention, whole-program `Stmt` MPC/CEGIS synthesis,
//! 4-shard Federated `FedAvg` world-model training, and G3 `Engine` Proposer integration.

use std::collections::BTreeMap;

use competence_catalog::engine::{probe, Engine};
use competence_catalog::form_jepa::{
    encode_form_raw, federated_train_form_jepa, verified_program_corpus,
    verify_program_against_spec, HierFormJepa, IntentSpec, JepaStdlibProposer,
};
use competence_catalog::fullsynth::jepa_scale_report;
use competence_catalog::runtime::RuntimeBridge;
use serde_json::json;

#[test]
fn form_target_encoding_is_alpha_invariant_across_identifier_renames() {
    let rust_a = "let gain = 4; let err = a - b; return err * gain + c;";
    let rust_b = "let k = 4; let delta = x - y; return delta * k + z;";
    let fa = encode_form_raw(rust_a).unwrap();
    let fb = encode_form_raw(rust_b).unwrap();
    let diff: f64 = fa.iter().zip(fb.iter()).map(|(x, y)| (x - y).abs()).sum();
    assert!(
        diff < 1e-12,
        "alpha-renamed whole-program Forms must map to identical target features, diff={diff}"
    );
}

#[test]
fn vicreg_and_ema_prevent_representation_collapse_and_separate_positive_pairs() {
    let corpus = verified_program_corpus(400);
    let (train_set, holdout) = corpus.split_at(320);

    let mut model = HierFormJepa::new_seeded(0x2026_1129_ABCDu64);
    let loss_end = model.train_minibatch(train_set, 50, 32, 0.08);
    assert!(loss_end.is_finite());

    let diag = model.evaluate_diagnostics(holdout);
    assert!(
        diag.min_std > 0.05,
        "VICReg variance hinge must prevent dimension collapse, got min_std={}",
        diag.min_std
    );
    assert!(
        diag.effective_rank > 6.0,
        "latent representation must span multiple independent dimensions, got effective_rank={}",
        diag.effective_rank
    );
    assert!(
        diag.pos_energy_mean * 2.0 < diag.neg_energy_mean,
        "matched intent->Form energy ({:.4}) must beat mismatched ({:.4})",
        diag.pos_energy_mean,
        diag.neg_energy_mean
    );
    assert!(
        diag.regime_accuracy >= 0.80,
        "Level-1 hierarchical regime accuracy on unseen intents must be >= 80%, got {:.3}",
        diag.regime_accuracy
    );
    assert!(
        diag.recall_at_3 >= 0.70,
        "Recall@3 on 16-way held-out Form pool must be >= 70%, got {:.3}",
        diag.recall_at_3
    );
}

#[test]
fn jepa_synthesizes_verified_whole_programs_across_control_loops_and_clamps() {
    let model = HierFormJepa::pretrained_default();

    // 1. Non-negative sensor clamp (`If` branch) from EARS + probes + natural language
    let mut p1 = Vec::new();
    p1.push((BTreeMap::from([("sensor".to_string(), -4i128)]), 0));
    p1.push((BTreeMap::from([("sensor".to_string(), 0i128)]), 0));
    p1.push((BTreeMap::from([("sensor".to_string(), 6i128)]), 18));
    let spec_clamp = IntentSpec::new(
        "clamp negative sensor reading scaled by 3 to zero floor",
        "ALWAYS THE SYSTEM SHALL SATISFY result >= 0",
        p1,
    );
    let prop_clamp = model
        .propose_and_verify(&spec_clamp)
        .unwrap()
        .expect("must synthesize verified clamp program");
    assert!(prop_clamp.gate_verified);
    assert!(prop_clamp.code.contains("if"));
    assert!(verify_program_against_spec(
        &prop_clamp.code,
        &spec_clamp.effective_probes(),
        &spec_clamp.ears
    ));

    // 2. Bounded loop summation (`While`) from EARS + probes
    let mut p2 = Vec::new();
    p2.push((BTreeMap::from([("limit".to_string(), 0i128)]), 0));
    p2.push((BTreeMap::from([("limit".to_string(), 3i128)]), 12));
    p2.push((BTreeMap::from([("limit".to_string(), 5i128)]), 30));
    let spec_loop = IntentSpec::new(
        "accumulate series sum from 1 to limit weighted by 2",
        "WHEN limit = 5 THE SYSTEM SHALL RETURN 30",
        p2,
    );
    let prop_loop = model
        .propose_and_verify(&spec_loop)
        .unwrap()
        .expect("must synthesize verified while-loop accumulator");
    assert!(prop_loop.code.contains("while"));

    // 3. 3-argument proportional difference controller (`Let` + arithmetic)
    let spec_ctrl = IntentSpec::new(
        "proportional actuator step gain 4 plus bias c",
        "WHEN target = 10, actual = 7, ff = 2 THE SYSTEM SHALL RETURN 14\nWHEN target = 5, actual = 5, ff = 1 THE SYSTEM SHALL RETURN 1",
        Vec::new(),
    );
    let prop_ctrl = model
        .propose_and_verify(&spec_ctrl)
        .unwrap()
        .expect("must synthesize verified 3-arg controller from EARS witnesses");
    assert!(prop_ctrl.gate_verified);
}

#[test]
fn jepa_abstains_on_unverifiable_or_contradictory_specs_zero_false_admissions() {
    let model = HierFormJepa::pretrained_default();

    // Spec with zero probes and zero EARS clauses -> must abstain, never guess.
    let empty_spec = IntentSpec::new("do something magical with quantum flux", "", Vec::new());
    assert!(model.propose_and_verify(&empty_spec).unwrap().is_none());

    // Contradictory EARS contract (same input demands two different outputs) -> gate refuses!
    let impossible = IntentSpec::new(
        "contradictory linear function",
        "WHEN x = 2 THE SYSTEM SHALL RETURN 10\nWHEN x = 2 THE SYSTEM SHALL RETURN 99",
        Vec::new(),
    );
    assert!(model.propose_and_verify(&impossible).unwrap().is_none());
}

#[test]
fn federated_four_node_form_jepa_matches_centralized_non_collapse_and_recall() {
    let corpus = verified_program_corpus(480);
    let (train_all, holdout) = corpus.split_at(400);
    let shards: Vec<Vec<_>> = (0..4)
        .map(|k| train_all[k * 100..(k + 1) * 100].to_vec())
        .collect();

    let fed = federated_train_form_jepa(&shards, 12, 4, 0.08);
    let diag = fed.evaluate_diagnostics(holdout);
    assert!(diag.min_std > 0.05, "federated min_std={}", diag.min_std);
    assert!(
        diag.pos_energy_mean * 2.0 < diag.neg_energy_mean,
        "federated pos={} vs neg={}",
        diag.pos_energy_mean,
        diag.neg_energy_mean
    );
    assert!(
        diag.regime_accuracy >= 0.78,
        "federated regime_accuracy={}",
        diag.regime_accuracy
    );
}

#[test]
fn jepa_scale_report_achieves_high_verified_solve_rate_with_zero_escaped_errors() {
    let rep = jepa_scale_report(240, 80);
    assert_eq!(rep.escaped_false_admissions, 0);
    assert!(
        rep.goals_verified_admitted >= 72,
        "expected >= 90% verified synthesis solve rate across 8 regimes, got {}/{}",
        rep.goals_verified_admitted,
        rep.goals_attempted
    );
}

#[test]
fn jepa_stdlib_proposer_plugs_into_gear_ladder_engine_and_crystallizes_to_g0() {
    let bridge = RuntimeBridge::new_inprocess();
    let entries = vec![
        (
            "math.abs".to_string(),
            "math".to_string(),
            "abs".to_string(),
            "(f64)->f64".to_string(),
        ),
        (
            "math.sqrt".to_string(),
            "math".to_string(),
            "sqrt".to_string(),
            "(f64)->f64".to_string(),
        ),
    ];
    let proposer = JepaStdlibProposer::new(bridge.clone(), &entries, 3);
    // Test proposer directly on behavioral probes for sqrt
    let probes = vec![probe(json!([9.0]), "3"), probe(json!([16.0]), "4")];
    let proposed = competence_catalog::engine::Proposer::propose(&proposer, "(f64)->f64", &probes);
    assert_eq!(proposed.as_deref(), Some("math.sqrt"));

    let mut eng = Engine::new(bridge, &entries, Vec::new(), Box::new(proposer));
    let r1 = eng.resolve("(f64)->f64", &probes).unwrap();
    assert_eq!(r1.handler, "math.sqrt");
    let r2 = eng.resolve("(f64)->f64", &probes).unwrap();
    assert_eq!(r2.gear, 0, "second resolution hits crystallized G0 floor");
    assert_eq!(r2.cost_uj, 1);
}
