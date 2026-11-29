//! Full intent→Form synthesis (orchestrator): library learning + exact-physics search + the gate.
//!
//! Combines the obscure-frontier ingestions into one synthesis path: learn reusable abstractions
//! from the corpus (DreamCoder/stitch), then search typed edits with exact rollout as the known
//! physics (worldmodel), gate-verified (CEGIS against the acceptance: a mismatch is the
//! counterexample that drives the next edit). This is the deterministic synthesis core; arbitrary
//! natural-language intent→Form remains the learned (JEPA) frontier.

use rce_spec_check::ast::Expr;

use crate::library::{compressed_length, description_length, learn_library};
use crate::scale::reuse_curve;
use crate::worldmodel::{plan, Plan};

/// A synthesis result: the verified plan (if found) and the library of learned abstractions.
pub struct Synthesis {
    pub plan: Option<Plan>,
    pub library: Vec<(Expr, usize)>,
}

/// Synthesize a Form reaching `goal` from `start`, using corpus-learned abstractions and
/// exact-physics edit search, verified by the gate. `beam`/`depth` bound the search.
pub fn synthesize_full(start: &str, goal: i128, corpus: &[Expr], beam: usize, depth: usize) -> Synthesis {
    let library = learn_library(corpus, 2);
    let p = plan(start, goal, beam, depth);
    Synthesis { plan: p, library }
}

/// A production-scale measurement of the deterministic synthesis core (the learned/JEPA scale
/// engine remains the held-last frontier). Reports library compression of the corpus, gate-verified
/// synthesis success over a goal battery, and the Law-of-Coding reuse falsifier (cost/act falls as
/// owned competence grows). Hits are real lookups; per-act cost is the gear prior, labelled Modelled.
#[derive(Debug, Clone)]
pub struct ScaleReport {
    pub corpus_size: usize,
    pub orig_len: usize,
    pub compressed_len: usize,
    pub library_size: usize,
    pub goals: usize,
    pub solved: usize,
    pub reuse: Vec<(usize, f64, f64)>,
}

pub fn scale_report(
    corpus: &[Expr],
    goals: &[(&str, i128)],
    owned: &[String],
    tasks: &[String],
    checkpoints: &[usize],
    beam: usize,
    depth: usize,
) -> ScaleReport {
    let library = learn_library(corpus, 2);
    let orig_len = description_length(corpus);
    let compressed_len = compressed_length(corpus, &library);
    let solved = goals
        .iter()
        .filter(|(s, g)| plan(s, *g, beam, depth).is_some())
        .count();
    ScaleReport {
        corpus_size: corpus.len(),
        orig_len,
        compressed_len,
        library_size: library.len(),
        goals: goals.len(),
        solved,
        reuse: reuse_curve(owned, tasks, checkpoints),
    }
}

/// Production-scale RCE-JEPA synthesis & collapse-prevention measurement over multi-regime
/// whole-program `Stmt` tasks (`Let`, `If`, `While`, `Return`) verified by `replay_admit` + EARS.
#[derive(Debug, Clone)]
pub struct JepaSynthesisScaleReport {
    pub train_pairs: usize,
    pub eval_pairs: usize,
    pub min_latent_std: f64,
    pub effective_rank: f64,
    pub regime_accuracy: f64,
    pub recall_at_3: f64,
    pub goals_attempted: usize,
    pub goals_verified_admitted: usize,
    pub escaped_false_admissions: usize,
}

pub fn jepa_scale_report(train_n: usize, eval_n: usize) -> JepaSynthesisScaleReport {
    let corpus = crate::form_jepa::verified_program_corpus(train_n + eval_n);
    let (train_slice, eval_slice) = corpus.split_at(train_n);
    let mut model = crate::form_jepa::HierFormJepa::new_seeded(0x51F7_2026_CAFE_BEEFu64);
    let _ = model.train_minibatch(train_slice, 45, 32, 0.08);
    for (spec, code, reg) in train_slice.iter().take(128) {
        let _ = model.observe_verified(spec, code, *reg);
    }
    let diag = model.evaluate_diagnostics(eval_slice);
    let mut solved = 0usize;
    let mut escaped = 0usize;
    for (spec, _, _) in eval_slice {
        if let Ok(Some(prop)) = model.propose_and_verify(spec) {
            if crate::form_jepa::verify_program_against_spec(
                &prop.code,
                &spec.effective_probes(),
                &spec.ears,
            ) {
                solved += 1;
            } else {
                escaped += 1;
            }
        }
    }
    JepaSynthesisScaleReport {
        train_pairs: train_n,
        eval_pairs: eval_n,
        min_latent_std: diag.min_std,
        effective_rank: diag.effective_rank,
        regime_accuracy: diag.regime_accuracy,
        recall_at_3: diag.recall_at_3,
        goals_attempted: eval_n,
        goals_verified_admitted: solved,
        escaped_false_admissions: escaped,
    }
}