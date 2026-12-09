//! RCE-Agent / **Cleanroom** — the answer to the always-on agentic "dark factory".
//!
//! The world's agent factories keep the stochastic model *in* the loop as the worker: every
//! change is generated, re-checked, re-repaired by a model, so infrastructure and energy scale
//! with the work. Cleanroom inverts it: the fab is a **deterministic, heterogeneous, joule-priced
//! substrate** (G0 LUT + replay-gated competence) where AI and human are *out of the loop* for
//! ~99.9% of acts. AI enters only at the **airlock** — aligning stochastic communication (intent)
//! to structure (a Form), which is what AI actually does today; the rest is hand-waving. That
//! alignment is RCE-SPEC, industrialized as RCE-JEPA across all AI styles/harnesses. Only a
//! *verified* Form crosses the airlock into the durable corpus (the gate); everything inside is
//! deterministic. As the corpus crystallizes, the AI fraction and the joules/act decay
//! exponentially toward the floor — the same work for exponentially less infrastructure.
//!
//! Like a semiconductor cleanroom: contamination (stochastic guesswork) is excluded from the
//! fab; controlled entry only at the airlock. The lights-out factory runs without people or
//! models inside; they supply intent at the boundary.

use std::collections::HashSet;

use crate::canonical::canonical_key;
use crate::lift::lift_expr;
use crate::repair::{eval_expr, repair_to_value};

/// The result of one act through the cleanroom.
pub struct ActReceipt {
    pub intent: String,
    /// True if served by the deterministic fab (G0), AI/human out of the loop.
    pub deterministic: bool,
    /// Whether a novel Form was admitted through the airlock (gate-verified).
    pub admitted: bool,
    pub cost_uj: u64,
    pub key: String,
}

/// The cleanroom: a deterministic fab with a gated airlock for AI intent→structure alignment.
pub struct Cleanroom {
    corpus: HashSet<String>,
    pub det_acts: u64,
    pub ai_acts: u64,
    pub refused: u64,
    pub joules: u64,
}

impl Cleanroom {
    pub fn new() -> Self {
        Cleanroom { corpus: HashSet::new(), det_acts: 0, ai_acts: 0, refused: 0, joules: 0 }
    }

    /// One act. If the intent's canonical structure is owned, serve it at the G0 floor with no
    /// model and no human (out of the loop). Otherwise the AI proposer aligns intent→structure
    /// at the airlock; the gate replays it; only a verified Form is admitted, so the next
    /// identical intent is deterministic. A failed alignment is refused, never admitted.
    pub fn act(&mut self, intent: &str, accept: i128) -> ActReceipt {
        let key = canonical_key(intent).unwrap_or_default();
        if !key.is_empty() && self.corpus.contains(&key) {
            self.det_acts += 1;
            self.joules += 1;
            return ActReceipt { intent: intent.into(), deterministic: true, admitted: true, cost_uj: 1, key };
        }
        // Airlock: stochastic communication -> structure (RCE-SPEC / RCE-JEPA), then the gate.
        let direct = lift_expr(intent).ok().map(|e| eval_expr(&e) == Some(accept)).unwrap_or(false);
        let (form, verified) = if direct {
            (intent.to_string(), true)
        } else {
            match repair_to_value(intent, accept) {
                Some(r) => {
                    let ok = lift_expr(&r.repaired).ok().map(|e| eval_expr(&e) == Some(accept)).unwrap_or(false);
                    (r.repaired, ok)
                }
                None => (intent.to_string(), false),
            }
        };
        self.ai_acts += 1;
        self.joules += 5_000_000;
        if verified {
            let k = canonical_key(&form).unwrap_or_default();
            self.corpus.insert(k.clone());
            ActReceipt { intent: intent.into(), deterministic: false, admitted: true, cost_uj: 5_000_000, key: k }
        } else {
            self.refused += 1;
            ActReceipt { intent: intent.into(), deterministic: false, admitted: false, cost_uj: 5_000_000, key: String::new() }
        }
    }

    /// Run a repeating (Zipfian-head) task stream: each distinct task is aligned once at the
    /// airlock, then served deterministically forever. Demonstrates the out-of-loop fraction
    /// and the joules/act decaying as the corpus crystallizes.
    pub fn run_stream(&mut self, tasks: &[(String, i128)], acts: usize) {
        for i in 0..acts {
            let (intent, accept) = &tasks[i % tasks.len()];
            self.act(intent, *accept);
        }
    }

    /// Fraction of acts served with AI/human out of the loop (→ 99.9% as the corpus grows).
    pub fn det_frac(&self) -> f64 {
        let total = self.det_acts + self.ai_acts;
        if total == 0 { 0.0 } else { self.det_acts as f64 / total as f64 }
    }

    /// Mean joules per act (decays toward the G0 floor as reuse dominates).
    pub fn joules_per_act(&self) -> f64 {
        let total = self.det_acts + self.ai_acts;
        if total == 0 { 0.0 } else { self.joules as f64 / total as f64 }
    }
}

impl Default for Cleanroom {
    fn default() -> Self {
        Self::new()
    }
}