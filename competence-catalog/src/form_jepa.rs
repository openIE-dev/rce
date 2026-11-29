//! Production-scale non-collapse Hierarchical FormJEPA (`HierFormJepa` + `FormEBM`) and
//! exact-physics whole-program MPC/CEGIS proposer.
//!
//! Combines four mechanisms into RCE's learned airlock proposer:
//! 1. **Dual-Modality Joint Embedding (LeCun 2022 JEPA)**:
//!    - Context encoder $f_\theta(x)$ maps multi-modal `IntentSpec` (natural-language intent
//!      CountSketch + EARS invariants + type shape + differential probe geometry) to $z_x \in \mathbb{R}^d$.
//!    - Momentum target encoder $f_{\bar{\theta}}(y)$ maps $\alpha$-erased canonical `Stmt`
//!      programs + canonical De Bruijn execution traces to $z_y \in \mathbb{R}^d$, updated via EMA
//!      ($\bar{\theta} \leftarrow \tau \bar{\theta} + (1-\tau)\theta_y$).
//! 2. **VICReg Collapse Prevention (Bardes, Ponce & LeCun, ICLR 2022)**:
//!    - Explicit invariance MSE + per-dimension variance hinge ($\sigma_j \ge \gamma$) +
//!      off-diagonal covariance decorrelation keeps the latent representation full-rank without
//!      requiring negative-pair contrast or token generation.
//! 3. **Two-Level Hierarchical Predictor ($g^{(1)}_\phi, g^{(2)}_\phi$)**:
//!    - Level 1 predicts the 8-regime 6-Band structural summary $\hat{s} \in \mathbb{R}^8$.
//!    - Level 2 predicts the fine target Form embedding $\hat{z}_y \in \mathbb{R}^d$.
//! 4. **Exact-Physics Whole-Program MPC/CEGIS & Strict Replay Gate**:
//!    - Ranks indexed `Stmt` skeletons and algebraic candidate families by latent energy
//!      $E(x, y) = \frac{1}{d}\|\hat{z}_y - z_y\|_2^2$, adapts constants/operators from probe
//!      residuals, and verifies every candidate through `program::replay_admit` + EARS clauses.
//!    - `HierFormJepa` proposes in representation space; the deterministic gate alone admits.

use std::collections::{BTreeMap, BTreeSet};

use rce_spec_check::ast::Expr;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::engine::Proposer;
use crate::lut_emit::Stmt;
use crate::program::{eval_program, lift_program, program_key, replay_admit, Env, FnTable};
use crate::runtime::RuntimeBridge;
use crate::semantic::Probe;

pub const INTENT_DIM: usize = 48;
pub const FORM_DIM: usize = 48;
pub const HIDDEN_DIM: usize = 32;
pub const REGIME_DIM: usize = 8;
pub const LATENT_DIM: usize = 24;

/// Eight structural program regimes predicted at Level 1 of `HierFormJepa`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProgramRegime {
    AffineLinear = 0,
    DifferenceControl = 1,
    ClampFloor = 2,
    AbsDistance = 3,
    PiecewiseOrder = 4,
    BoundedLoopSum = 5,
    QuadraticPoly = 6,
    ModularDiv = 7,
}

impl ProgramRegime {
    pub const ALL: [ProgramRegime; REGIME_DIM] = [
        Self::AffineLinear,
        Self::DifferenceControl,
        Self::ClampFloor,
        Self::AbsDistance,
        Self::PiecewiseOrder,
        Self::BoundedLoopSum,
        Self::QuadraticPoly,
        Self::ModularDiv,
    ];

    pub fn from_idx(idx: usize) -> Self {
        Self::ALL[idx.min(REGIME_DIM - 1)]
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::AffineLinear => "affine_linear",
            Self::DifferenceControl => "difference_control",
            Self::ClampFloor => "clamp_floor",
            Self::AbsDistance => "abs_distance",
            Self::PiecewiseOrder => "piecewise_order",
            Self::BoundedLoopSum => "bounded_loop_sum",
            Self::QuadraticPoly => "quadratic_poly",
            Self::ModularDiv => "modular_div",
        }
    }
}

/// Multi-modal intent specification entering the RCE-JEPA replay airlock.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IntentSpec {
    pub description: String,
    pub ears: String,
    pub shape: String,
    pub probes: Vec<(Env, i128)>,
}

impl IntentSpec {
    pub fn new(
        description: impl Into<String>,
        ears: impl Into<String>,
        probes: Vec<(Env, i128)>,
    ) -> Self {
        Self {
            description: description.into(),
            ears: ears.into(),
            shape: String::new(),
            probes,
        }
    }

    /// Merge explicit `probes` with any `WHEN k=v ... THE SYSTEM SHALL RETURN r` witnesses in `ears`.
    pub fn effective_probes(&self) -> Vec<(Env, i128)> {
        let mut out = self.probes.clone();
        for (env, expected) in extract_ears_return_probes(&self.ears) {
            if !out.iter().any(|(e, r)| e == &env && *r == expected) {
                out.push((env, expected));
            }
        }
        out
    }

    /// Infer ordered parameter names from probes and EARS preconditions.
    pub fn inferred_vars(&self) -> Vec<String> {
        let mut set = BTreeSet::new();
        for (env, _) in self.effective_probes() {
            for k in env.keys() {
                set.insert(k.clone());
            }
        }
        for tok in parse_ears_idents(&self.ears) {
            set.insert(tok);
        }
        if set.is_empty() {
            vec!["x".to_string()]
        } else {
            set.into_iter().collect()
        }
    }
}

/// Gate-verified synthesis receipt emitted by `HierFormJepa::propose_and_verify`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifiedProposal {
    pub code: String,
    pub program_key: String,
    pub predicted_regime: ProgramRegime,
    pub latent_energy: f64,
    pub novelty: f64,
    pub candidates_evaluated: usize,
    pub gate_verified: bool,
}

/// Non-collapse & representation quality diagnostics over a held-out evaluation batch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CollapseMetrics {
    pub samples: usize,
    pub min_std: f64,
    pub mean_std: f64,
    pub off_diag_cov_norm: f64,
    pub effective_rank: f64,
    pub pos_energy_mean: f64,
    pub neg_energy_mean: f64,
    pub regime_accuracy: f64,
    pub recall_at_1: f64,
    pub recall_at_3: f64,
}

/// Dense row-major linear layer ($y = W x + b$, `w` has length `out_dim * in_dim`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinearLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    pub w: Vec<f64>,
    pub b: Vec<f64>,
}

impl LinearLayer {
    pub fn seeded(in_dim: usize, out_dim: usize, seed: &mut u64) -> Self {
        let scale = (2.0 / (in_dim + out_dim).max(1) as f64).sqrt();
        let mut w = Vec::with_capacity(out_dim * in_dim);
        for _ in 0..(out_dim * in_dim) {
            let u = next_unit_f64(seed);
            w.push(u * scale);
        }
        Self {
            in_dim,
            out_dim,
            w,
            b: vec![0.0; out_dim],
        }
    }

    pub fn zero(in_dim: usize, out_dim: usize) -> Self {
        Self {
            in_dim,
            out_dim,
            w: vec![0.0; out_dim * in_dim],
            b: vec![0.0; out_dim],
        }
    }

    pub fn forward(&self, x: &[f64]) -> Vec<f64> {
        let mut out = self.b.clone();
        for r in 0..self.out_dim {
            let row = &self.w[r * self.in_dim..(r + 1) * self.in_dim];
            let mut sum = out[r];
            for (wj, xj) in row.iter().zip(x.iter()) {
                sum += wj * xj;
            }
            out[r] = sum;
        }
        out
    }

    pub fn backward_accum(
        &self,
        x: &[f64],
        grad_out: &[f64],
        grad_w: &mut [f64],
        grad_b: &mut [f64],
    ) -> Vec<f64> {
        let mut grad_x = vec![0.0; self.in_dim];
        for r in 0..self.out_dim {
            let go = grad_out[r];
            grad_b[r] += go;
            let base = r * self.in_dim;
            for c in 0..self.in_dim {
                grad_w[base + c] += go * x[c];
                grad_x[c] += self.w[base + c] * go;
            }
        }
        grad_x
    }

    pub fn apply_sgd(&mut self, grad_w: &[f64], grad_b: &[f64], lr: f64, weight_decay: f64) {
        for (wi, &gw) in self.w.iter_mut().zip(grad_w.iter()) {
            let g_clipped = gw.clamp(-4.0, 4.0);
            *wi -= lr * (g_clipped + weight_decay * (*wi));
        }
        for (bi, &gb) in self.b.iter_mut().zip(grad_b.iter()) {
            *bi -= lr * gb.clamp(-4.0, 4.0);
        }
    }

    pub fn ema_from(&mut self, online: &Self, tau: f64) {
        let one_minus = 1.0 - tau;
        for (ti, &oi) in self.w.iter_mut().zip(online.w.iter()) {
            *ti = tau * (*ti) + one_minus * oi;
        }
        for (tb, &ob) in self.b.iter_mut().zip(online.b.iter()) {
            *tb = tau * (*tb) + one_minus * ob;
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FormAtlasEntry {
    pub code: String,
    pub regime: ProgramRegime,
    pub target_latent: Vec<f64>,
    pub context_latent: Vec<f64>,
}

/// Serializable fleet shard checkpoint for distributed multi-node `FedAvg` training.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JepaShardCheckpoint {
    pub shard_idx: usize,
    pub samples: usize,
    pub epochs: usize,
    pub final_loss: f64,
    pub collapse: CollapseMetrics,
    pub model: HierFormJepa,
}

/// Non-collapse Hierarchical FormJEPA world-model proposer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HierFormJepa {
    pub ctx_l1: LinearLayer,
    pub ctx_l2: LinearLayer,
    pub online_tgt_l1: LinearLayer,
    pub online_tgt_l2: LinearLayer,
    pub ema_tgt_l1: LinearLayer,
    pub ema_tgt_l2: LinearLayer,
    pub pred_regime: LinearLayer,
    pub pred_target: LinearLayer,
    pub ema_tau: f64,
    pub abstain_energy: f64,
    pub abstain_novelty: f64,
    pub atlas: Vec<FormAtlasEntry>,
}

impl Default for HierFormJepa {
    fn default() -> Self {
        Self::new_seeded(0x51F7_2026_CAFE_BEEFu64)
    }
}

impl HierFormJepa {
    pub fn new_seeded(mut seed: u64) -> Self {
        let ctx_l1 = LinearLayer::seeded(INTENT_DIM, HIDDEN_DIM, &mut seed);
        let ctx_l2 = LinearLayer::seeded(HIDDEN_DIM, LATENT_DIM, &mut seed);
        let online_tgt_l1 = LinearLayer::seeded(FORM_DIM, HIDDEN_DIM, &mut seed);
        let online_tgt_l2 = LinearLayer::seeded(HIDDEN_DIM, LATENT_DIM, &mut seed);
        let ema_tgt_l1 = online_tgt_l1.clone();
        let ema_tgt_l2 = online_tgt_l2.clone();
        let pred_regime = LinearLayer::seeded(LATENT_DIM, REGIME_DIM, &mut seed);
        let pred_target = LinearLayer::seeded(LATENT_DIM + REGIME_DIM, LATENT_DIM, &mut seed);
        Self {
            ctx_l1,
            ctx_l2,
            online_tgt_l1,
            online_tgt_l2,
            ema_tgt_l1,
            ema_tgt_l2,
            pred_regime,
            pred_target,
            ema_tau: 0.96,
            abstain_energy: 2.5,
            abstain_novelty: 3.5,
            atlas: Vec::new(),
        }
    }

    /// Pre-trained ready-to-use `HierFormJepa` fitted on a verified multi-regime corpus.
    pub fn pretrained_default() -> Self {
        let corpus = verified_program_corpus(320);
        let mut model = Self::new_seeded(0x51F7_2026_CAFE_BEEFu64);
        let _ = model.train_minibatch(&corpus[..256], 45, 32, 0.08);
        model.calibrate_conformal(&corpus[256..], 0.98);
        for (spec, code, regime) in &corpus[..128] {
            let _ = model.observe_verified(spec, code, *regime);
        }
        model
    }

    /// Context encoder $z_x = f_\theta(x) \in \mathbb{R}^{24}$.
    pub fn encode_context(&self, spec: &IntentSpec) -> Vec<f64> {
        let x = encode_intent_raw(spec);
        let h: Vec<f64> = self.ctx_l1.forward(&x).into_iter().map(f64::tanh).collect();
        self.ctx_l2.forward(&h)
    }

    /// Momentum EMA target encoder $z_y = f_{\bar{\theta}}(y) \in \mathbb{R}^{24}$.
    pub fn encode_target(&self, form_src: &str) -> Result<Vec<f64>, String> {
        let y = encode_form_raw(form_src)?;
        let h: Vec<f64> = self
            .ema_tgt_l1
            .forward(&y)
            .into_iter()
            .map(f64::tanh)
            .collect();
        Ok(self.ema_tgt_l2.forward(&h))
    }

    /// Hierarchical prediction: `(regime_logits, predicted_target_latent)`.
    pub fn predict_latent(&self, spec: &IntentSpec) -> (Vec<f64>, Vec<f64>) {
        let zx = self.encode_context(spec);
        let s_hat: Vec<f64> = self
            .pred_regime
            .forward(&zx)
            .into_iter()
            .map(f64::tanh)
            .collect();
        let mut joint = Vec::with_capacity(LATENT_DIM + REGIME_DIM);
        joint.extend_from_slice(&zx);
        joint.extend_from_slice(&s_hat);
        let zy_hat = self.pred_target.forward(&joint);
        (s_hat, zy_hat)
    }

    /// Predict the coarse structural regime (Level 1).
    pub fn predict_regime(&self, spec: &IntentSpec) -> ProgramRegime {
        let (s_hat, _) = self.predict_latent(spec);
        let mut best_i = 0usize;
        let mut best_v = f64::NEG_INFINITY;
        for (i, &v) in s_hat.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        ProgramRegime::from_idx(best_i)
    }

    /// Mean-squared latent energy $E(x, y) = \frac{1}{d}\|\hat{z}_y - f_{\bar{\theta}}(y)\|_2^2$.
    pub fn energy(&self, spec: &IntentSpec, form_src: &str) -> Result<f64, String> {
        let (_, zy_hat) = self.predict_latent(spec);
        let zy = self.encode_target(form_src)?;
        Ok(mse(&zy_hat, &zy))
    }

    /// Index a gate-verified `(IntentSpec, form_src)` pair into the latent retrieval atlas.
    pub fn observe_verified(
        &mut self,
        spec: &IntentSpec,
        form_src: &str,
        regime: ProgramRegime,
    ) -> Result<(), String> {
        let target_latent = self.encode_target(form_src)?;
        let context_latent = self.encode_context(spec);
        self.atlas.push(FormAtlasEntry {
            code: form_src.to_string(),
            regime,
            target_latent,
            context_latent,
        });
        Ok(())
    }

    /// Calibrate conformal abstention thresholds from held-out verified pairs at quantile `q`.
    pub fn calibrate_conformal(
        &mut self,
        cal_pairs: &[(IntentSpec, String, ProgramRegime)],
        q: f64,
    ) {
        if cal_pairs.is_empty() {
            return;
        }
        let mut energies: Vec<f64> = cal_pairs
            .iter()
            .filter_map(|(spec, code, _)| self.energy(spec, code).ok())
            .collect();
        energies.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        if !energies.is_empty() {
            let idx = ((energies.len() as f64 - 1.0) * q.clamp(0.5, 0.999)).round() as usize;
            self.abstain_energy = (energies[idx] * 1.35).max(0.25);
        }
    }

    /// Mini-batch analytical training with VICReg (Invariance + Variance Hinge + Covariance
    /// Decorrelation) and Momentum EMA target updates. Returns final epoch loss.
    pub fn train_minibatch(
        &mut self,
        samples: &[(IntentSpec, String, ProgramRegime)],
        epochs: usize,
        batch_size: usize,
        lr: f64,
    ) -> f64 {
        let preencoded: Vec<(Vec<f64>, Vec<f64>, [f64; REGIME_DIM])> = samples
            .iter()
            .filter_map(|(spec, code, reg)| {
                let x = encode_intent_raw(spec);
                let y = encode_form_raw(code).ok()?;
                let mut r_target = [-0.5f64; REGIME_DIM];
                r_target[*reg as usize] = 1.0;
                Some((x, y, r_target))
            })
            .collect();
        if preencoded.is_empty() {
            return 0.0;
        }

        let bsz = batch_size.max(4).min(preencoded.len());
        let gamma = 0.30;
        let w_inv = 12.0;
        let w_var = 6.0;
        let w_cov = 0.8;
        let w_reg = 4.0;
        let mut last_loss = 0.0;

        for ep in 0..epochs {
            let mut epoch_loss = 0.0;
            let mut batches = 0usize;
            let shift = (ep * 7) % preencoded.len();

            for start in (0..preencoded.len()).step_by(bsz) {
                let end = (start + bsz).min(preencoded.len());
                let cur_b = end - start;
                if cur_b < 2 {
                    continue;
                }

                let mut xs = Vec::with_capacity(cur_b);
                let mut ys = Vec::with_capacity(cur_b);
                let mut hx_pre = Vec::with_capacity(cur_b);
                let mut hx_act = Vec::with_capacity(cur_b);
                let mut zx_batch = Vec::with_capacity(cur_b);

                let mut hy_pre = Vec::with_capacity(cur_b);
                let mut hy_act = Vec::with_capacity(cur_b);
                let mut zy_online = Vec::with_capacity(cur_b);
                let mut zy_ema = Vec::with_capacity(cur_b);

                let mut s_pre = Vec::with_capacity(cur_b);
                let mut s_act = Vec::with_capacity(cur_b);
                let mut s_true = Vec::with_capacity(cur_b);
                let mut joint_in = Vec::with_capacity(cur_b);
                let mut zy_hat = Vec::with_capacity(cur_b);

                for idx in start..end {
                    let (x, y, r_tgt) = &preencoded[(idx + shift) % preencoded.len()];
                    let p_x = self.ctx_l1.forward(x);
                    let a_x: Vec<f64> = p_x.iter().map(|v| v.tanh()).collect();
                    let z_x = self.ctx_l2.forward(&a_x);

                    let p_y = self.online_tgt_l1.forward(y);
                    let a_y: Vec<f64> = p_y.iter().map(|v| v.tanh()).collect();
                    let z_yo = self.online_tgt_l2.forward(&a_y);

                    let a_ye: Vec<f64> = self
                        .ema_tgt_l1
                        .forward(y)
                        .into_iter()
                        .map(f64::tanh)
                        .collect();
                    let z_ye = self.ema_tgt_l2.forward(&a_ye);

                    let p_s = self.pred_regime.forward(&z_x);
                    let a_s: Vec<f64> = p_s.iter().map(|v| v.tanh()).collect();

                    let mut j_in = Vec::with_capacity(LATENT_DIM + REGIME_DIM);
                    j_in.extend_from_slice(&z_x);
                    j_in.extend_from_slice(&a_s);
                    let z_h = self.pred_target.forward(&j_in);

                    xs.push(x.as_slice());
                    ys.push(y.as_slice());
                    hx_pre.push(p_x);
                    hx_act.push(a_x);
                    zx_batch.push(z_x);
                    hy_pre.push(p_y);
                    hy_act.push(a_y);
                    zy_online.push(z_yo);
                    zy_ema.push(z_ye);
                    s_pre.push(p_s);
                    s_act.push(a_s);
                    s_true.push(*r_tgt);
                    joint_in.push(j_in);
                    zy_hat.push(z_h);
                }

                let inv_scale = 2.0 * w_inv / (cur_b as f64 * LATENT_DIM as f64);
                let reg_scale = 2.0 * w_reg / (cur_b as f64 * REGIME_DIM as f64);

                let (var_loss_x, mut grad_zx) = vicreg_var_cov_grad(&zx_batch, gamma, w_var, w_cov);
                let (var_loss_y, mut grad_zyo) =
                    vicreg_var_cov_grad(&zy_online, gamma, w_var, w_cov);

                let mut gw_pred_t = vec![0.0; self.pred_target.w.len()];
                let mut gb_pred_t = vec![0.0; self.pred_target.b.len()];
                let mut gw_pred_r = vec![0.0; self.pred_regime.w.len()];
                let mut gb_pred_r = vec![0.0; self.pred_regime.b.len()];
                let mut gw_ctx1 = vec![0.0; self.ctx_l1.w.len()];
                let mut gb_ctx1 = vec![0.0; self.ctx_l1.b.len()];
                let mut gw_ctx2 = vec![0.0; self.ctx_l2.w.len()];
                let mut gb_ctx2 = vec![0.0; self.ctx_l2.b.len()];
                let mut gw_tgt1 = vec![0.0; self.online_tgt_l1.w.len()];
                let mut gb_tgt1 = vec![0.0; self.online_tgt_l1.b.len()];
                let mut gw_tgt2 = vec![0.0; self.online_tgt_l2.w.len()];
                let mut gb_tgt2 = vec![0.0; self.online_tgt_l2.b.len()];

                let mut batch_inv = 0.0;
                for b in 0..cur_b {
                    // Prediction -> EMA target + Symmetric online target alignment
                    let mut g_zh = vec![0.0; LATENT_DIM];
                    for d in 0..LATENT_DIM {
                        let diff_ema = zy_hat[b][d] - zy_ema[b][d];
                        let diff_on = zy_online[b][d] - zy_hat[b][d];
                        batch_inv += (diff_ema * diff_ema + 0.5 * diff_on * diff_on)
                            / (cur_b as f64 * LATENT_DIM as f64);
                        g_zh[d] = inv_scale * diff_ema;
                        grad_zyo[b][d] += 0.5 * inv_scale * diff_on;
                    }

                    let g_joint = self.pred_target.backward_accum(
                        &joint_in[b],
                        &g_zh,
                        &mut gw_pred_t,
                        &mut gb_pred_t,
                    );
                    for d in 0..LATENT_DIM {
                        grad_zx[b][d] += g_joint[d];
                    }

                    let mut g_sp = vec![0.0; REGIME_DIM];
                    for r in 0..REGIME_DIM {
                        let diff_r = s_act[b][r] - s_true[b][r];
                        batch_inv +=
                            (diff_r * diff_r) * w_reg / (cur_b as f64 * REGIME_DIM as f64);
                        let g_sa = g_joint[LATENT_DIM + r] + reg_scale * diff_r;
                        let dtanh = 1.0 - s_act[b][r] * s_act[b][r];
                        g_sp[r] = g_sa * dtanh;
                    }
                    let g_zx_from_r = self.pred_regime.backward_accum(
                        &zx_batch[b],
                        &g_sp,
                        &mut gw_pred_r,
                        &mut gb_pred_r,
                    );
                    for d in 0..LATENT_DIM {
                        grad_zx[b][d] += g_zx_from_r[d];
                    }

                    // Context encoder backprop
                    let g_hx_act = self.ctx_l2.backward_accum(
                        &hx_act[b],
                        &grad_zx[b],
                        &mut gw_ctx2,
                        &mut gb_ctx2,
                    );
                    let g_hx_pre: Vec<f64> = g_hx_act
                        .iter()
                        .enumerate()
                        .map(|(i, &g)| {
                            let th = hx_pre[b][i].tanh();
                            g * (1.0 - th * th)
                        })
                        .collect();
                    let _ = self
                        .ctx_l1
                        .backward_accum(xs[b], &g_hx_pre, &mut gw_ctx1, &mut gb_ctx1);

                    // Online target encoder backprop
                    let g_hy_act = self.online_tgt_l2.backward_accum(
                        &hy_act[b],
                        &grad_zyo[b],
                        &mut gw_tgt2,
                        &mut gb_tgt2,
                    );
                    let g_hy_pre: Vec<f64> = g_hy_act
                        .iter()
                        .enumerate()
                        .map(|(i, &g)| {
                            let th = hy_pre[b][i].tanh();
                            g * (1.0 - th * th)
                        })
                        .collect();
                    let _ = self
                        .online_tgt_l1
                        .backward_accum(ys[b], &g_hy_pre, &mut gw_tgt1, &mut gb_tgt1);
                }

                let step_lr = lr / (1.0 + 0.01 * ep as f64);
                self.pred_target.apply_sgd(&gw_pred_t, &gb_pred_t, step_lr, 1e-4);
                self.pred_regime.apply_sgd(&gw_pred_r, &gb_pred_r, step_lr, 1e-4);
                self.ctx_l2.apply_sgd(&gw_ctx2, &gb_ctx2, step_lr, 1e-4);
                self.ctx_l1.apply_sgd(&gw_ctx1, &gb_ctx1, step_lr, 1e-4);
                self.online_tgt_l2
                    .apply_sgd(&gw_tgt2, &gb_tgt2, step_lr, 1e-4);
                self.online_tgt_l1
                    .apply_sgd(&gw_tgt1, &gb_tgt1, step_lr, 1e-4);

                // Momentum EMA target encoder update (prevents collapse & target chasing)
                self.ema_tgt_l1.ema_from(&self.online_tgt_l1, self.ema_tau);
                self.ema_tgt_l2.ema_from(&self.online_tgt_l2, self.ema_tau);

                epoch_loss += batch_inv * w_inv + var_loss_x + var_loss_y;
                batches += 1;
            }
            if batches > 0 {
                last_loss = epoch_loss / batches as f64;
            }
        }
        last_loss
    }

    /// Evaluate collapse-prevention diagnostics, energy separation, regime accuracy, and Recall@k.
    pub fn evaluate_diagnostics(
        &self,
        eval_pairs: &[(IntentSpec, String, ProgramRegime)],
    ) -> CollapseMetrics {
        let n = eval_pairs.len();
        if n == 0 {
            return CollapseMetrics {
                samples: 0,
                min_std: 0.0,
                mean_std: 0.0,
                off_diag_cov_norm: 0.0,
                effective_rank: 0.0,
                pos_energy_mean: 0.0,
                neg_energy_mean: 0.0,
                regime_accuracy: 0.0,
                recall_at_1: 0.0,
                recall_at_3: 0.0,
            };
        }

        let mut z_preds = Vec::with_capacity(n);
        let mut z_tgts = Vec::with_capacity(n);
        let mut regime_ok = 0usize;

        for (spec, code, reg) in eval_pairs {
            let (_, zp) = self.predict_latent(spec);
            let zt = self
                .encode_target(code)
                .unwrap_or_else(|_| vec![0.0; LATENT_DIM]);
            if self.predict_regime(spec) == *reg {
                regime_ok += 1;
            }
            z_preds.push(zp);
            z_tgts.push(zt);
        }

        let (min_std, mean_std, off_cov, eff_rank) = latent_spectrum_stats(&z_tgts);

        let mut pos_sum = 0.0;
        let mut neg_sum = 0.0;
        let mut r1_hits = 0usize;
        let mut r3_hits = 0usize;

        // Evaluate retrieval within 16-candidate pools (distinct regimes/instances)
        let pool_sz = n.min(16);
        for i in 0..n {
            let e_pos = mse(&z_preds[i], &z_tgts[i]);
            pos_sum += e_pos;
            let neg_idx = (i + 7) % n;
            neg_sum += mse(&z_preds[i], &z_tgts[neg_idx]);

            let true_reg = eval_pairs[i].2;
            let mut scored: Vec<(f64, ProgramRegime)> = Vec::with_capacity(pool_sz);
            scored.push((e_pos, true_reg));
            for step in 1..pool_sz {
                let j = (i + step * 5) % n;
                scored.push((mse(&z_preds[i], &z_tgts[j]), eval_pairs[j].2));
            }
            scored.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            if scored.first().map(|x| x.1) == Some(true_reg) {
                r1_hits += 1;
            }
            if scored.iter().take(3).any(|x| x.1 == true_reg) {
                r3_hits += 1;
            }
        }

        CollapseMetrics {
            samples: n,
            min_std,
            mean_std,
            off_diag_cov_norm: off_cov,
            effective_rank: eff_rank,
            pos_energy_mean: pos_sum / n as f64,
            neg_energy_mean: neg_sum / n as f64,
            regime_accuracy: regime_ok as f64 / n as f64,
            recall_at_1: r1_hits as f64 / n as f64,
            recall_at_3: r3_hits as f64 / n as f64,
        }
    }

    /// JEPA-guided whole-program MPC/CEGIS synthesis with strict replay + EARS disposal.
    /// Returns `Ok(None)` on abstention or if no candidate passes the deterministic gate.
    pub fn propose_and_verify(
        &self,
        spec: &IntentSpec,
    ) -> Result<Option<VerifiedProposal>, String> {
        let probes = spec.effective_probes();
        let has_ears = !spec.ears.trim().is_empty();
        if probes.is_empty() && !has_ears {
            // Without behavioral probes or an EARS contract, a candidate cannot be replay-verified:
            // abstain rather than hallucinate unverified code.
            return Ok(None);
        }

        let zx = self.encode_context(spec);
        let (_, zy_hat) = self.predict_latent(spec);
        let predicted_regime = self.predict_regime(spec);

        let novelty = self
            .atlas
            .iter()
            .map(|e| l2_dist(&zx, &e.context_latent))
            .fold(f64::INFINITY, f64::min);
        if !self.atlas.is_empty() && novelty > self.abstain_novelty && probes.is_empty() {
            return Ok(None);
        }

        let vars = spec.inferred_vars();
        let mut candidates = generate_algebraic_candidates(spec, &probes, &vars, predicted_regime);

        // Add variable-renamed atlas candidates ranked by latent energy E(x, y)
        let mut atlas_ranked: Vec<(f64, &FormAtlasEntry)> = self
            .atlas
            .iter()
            .map(|e| (mse(&zy_hat, &e.target_latent), e))
            .collect();
        atlas_ranked.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        for (_, entry) in atlas_ranked.iter().take(12) {
            let adapted = remap_template_vars(&entry.code, &vars);
            if !candidates.contains(&adapted) {
                candidates.push(adapted);
            }
        }

        // Rank all generated candidates by HierFormJepa latent energy + probe residual
        let mut scored_cands: Vec<(f64, String)> = Vec::with_capacity(candidates.len());
        for cand in candidates {
            let e_lat = self.energy(spec, &cand).unwrap_or(10.0);
            let res = probe_residual(&cand, &probes);
            scored_cands.push((res * 100.0 + e_lat, cand));
        }
        scored_cands.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut checked = 0usize;
        for (_, cand) in &scored_cands {
            checked += 1;
            if verify_program_against_spec(cand, &probes, &spec.ears) {
                let stmt = lift_program(cand)?;
                let pkey = program_key(&stmt)?;
                let e_lat = self.energy(spec, cand).unwrap_or(0.0);
                return Ok(Some(VerifiedProposal {
                    code: cand.clone(),
                    program_key: pkey,
                    predicted_regime,
                    latent_energy: e_lat,
                    novelty: if novelty.is_finite() { novelty } else { 0.0 },
                    candidates_evaluated: checked,
                    gate_verified: true,
                }));
            }
        }

        // Bounded MPC mutation beam around the closest candidate if exact algebraic solve missed
        if let Some((_, best_seed)) = scored_cands.first() {
            for mutated in stmt_constant_mutations(best_seed) {
                checked += 1;
                if verify_program_against_spec(&mutated, &probes, &spec.ears) {
                    let stmt = lift_program(&mutated)?;
                    let pkey = program_key(&stmt)?;
                    let e_lat = self.energy(spec, &mutated).unwrap_or(0.0);
                    return Ok(Some(VerifiedProposal {
                        code: mutated,
                        program_key: pkey,
                        predicted_regime,
                        latent_energy: e_lat,
                        novelty: if novelty.is_finite() { novelty } else { 0.0 },
                        candidates_evaluated: checked,
                        gate_verified: true,
                    }));
                }
            }
        }

        Ok(None)
    }
}

/// Train one fleet node's local shard and emit a serializable `JepaShardCheckpoint`.
pub fn train_fleet_shard(
    base: &HierFormJepa,
    shard_idx: usize,
    shard_pairs: &[(IntentSpec, String, ProgramRegime)],
    epochs: usize,
    lr: f64,
) -> JepaShardCheckpoint {
    let mut local = base.clone();
    let final_loss = local.train_minibatch(shard_pairs, epochs, 24, lr);
    let collapse = local.evaluate_diagnostics(shard_pairs);
    JepaShardCheckpoint {
        shard_idx,
        samples: shard_pairs.len(),
        epochs,
        final_loss,
        collapse,
        model: local,
    }
}

/// Sample-weighted `FedAvg` aggregation of distributed fleet `JepaShardCheckpoint`s.
pub fn aggregate_fleet_shards(shards: &[JepaShardCheckpoint]) -> Option<HierFormJepa> {
    let first = shards.first()?;
    let total_samples: usize = shards.iter().map(|s| s.samples).sum();
    if total_samples == 0 {
        return Some(first.model.clone());
    }
    let mut out = HierFormJepa {
        ctx_l1: LinearLayer::zero(INTENT_DIM, HIDDEN_DIM),
        ctx_l2: LinearLayer::zero(HIDDEN_DIM, LATENT_DIM),
        online_tgt_l1: LinearLayer::zero(FORM_DIM, HIDDEN_DIM),
        online_tgt_l2: LinearLayer::zero(HIDDEN_DIM, LATENT_DIM),
        ema_tgt_l1: LinearLayer::zero(FORM_DIM, HIDDEN_DIM),
        ema_tgt_l2: LinearLayer::zero(HIDDEN_DIM, LATENT_DIM),
        pred_regime: LinearLayer::zero(LATENT_DIM, REGIME_DIM),
        pred_target: LinearLayer::zero(LATENT_DIM + REGIME_DIM, LATENT_DIM),
        ema_tau: first.model.ema_tau,
        abstain_energy: first.model.abstain_energy,
        abstain_novelty: first.model.abstain_novelty,
        atlas: Vec::new(),
    };
    for sh in shards {
        let weight = sh.samples as f64 / total_samples as f64;
        blend_layer(&mut out.ctx_l1, &sh.model.ctx_l1, weight);
        blend_layer(&mut out.ctx_l2, &sh.model.ctx_l2, weight);
        blend_layer(&mut out.online_tgt_l1, &sh.model.online_tgt_l1, weight);
        blend_layer(&mut out.online_tgt_l2, &sh.model.online_tgt_l2, weight);
        blend_layer(&mut out.ema_tgt_l1, &sh.model.ema_tgt_l1, weight);
        blend_layer(&mut out.ema_tgt_l2, &sh.model.ema_tgt_l2, weight);
        blend_layer(&mut out.pred_regime, &sh.model.pred_regime, weight);
        blend_layer(&mut out.pred_target, &sh.model.pred_target, weight);
    }
    Some(out)
}

/// Multi-round federated training across $K$ fleet shards (`FedAvg` per communication round).
pub fn federated_train_form_jepa(
    shards: &[Vec<(IntentSpec, String, ProgramRegime)>],
    rounds: usize,
    local_epochs: usize,
    lr: f64,
) -> HierFormJepa {
    let mut global = HierFormJepa::new_seeded(0x51F7_2026_CAFE_BEEFu64);
    for r in 0..rounds {
        let round_lr = lr / (1.0 + 0.08 * r as f64);
        let ckpts: Vec<JepaShardCheckpoint> = shards
            .iter()
            .enumerate()
            .map(|(i, sh)| train_fleet_shard(&global, i, sh, local_epochs, round_lr))
            .collect();
        if let Some(merged) = aggregate_fleet_shards(&ckpts) {
            global = merged;
        }
    }
    global
}

/// Bridge `HierFormJepa` onto the `engine::Engine` G3 Proposer slot over stdlib signatures.
pub struct JepaStdlibProposer {
    bridge: RuntimeBridge,
    entries: Vec<(String, String, String, String)>,
    op_latents: BTreeMap<String, Vec<f64>>,
    gear_slot: u8,
}

impl JepaStdlibProposer {
    pub fn new(
        bridge: RuntimeBridge,
        entries: &[(String, String, String, String)],
        gear_slot: u8,
    ) -> Self {
        let mut op_latents = BTreeMap::new();
        for (op, m, n, sh) in entries {
            let feat = stdlib_probe_signature(&bridge, m, n, sh);
            op_latents.insert(op.clone(), feat);
        }
        Self {
            bridge,
            entries: entries.to_vec(),
            op_latents,
            gear_slot: gear_slot.clamp(3, 5),
        }
    }
}

impl Proposer for JepaStdlibProposer {
    fn propose(&self, shape: &str, probes: &[Probe]) -> Option<String> {
        let query = caller_probe_signature(shape, probes);
        let mut ranked: Vec<(f64, &String, &(String, String, String, String))> = self
            .entries
            .iter()
            .filter(|(_, _, _, sh)| sh == shape)
            .map(|entry| {
                let dist = self
                    .op_latents
                    .get(&entry.0)
                    .map(|v| l2_dist(&query, v))
                    .unwrap_or(1e6);
                (dist, &entry.0, entry)
            })
            .collect();
        ranked.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        for (_, op_name, (_, m, n, sh)) in ranked {
            let covers = probes.iter().all(|p| {
                self.bridge
                    .call_general(m, n, sh, &p.args)
                    .map(|got| got == p.expected)
                    .unwrap_or(false)
            });
            if covers {
                return Some(op_name.clone());
            }
        }
        None
    }

    fn gear(&self) -> u8 {
        self.gear_slot
    }
}

/// Generate a deterministic, executor-verified multi-regime corpus of `(IntentSpec, StmtCode, ProgramRegime)`.
pub fn verified_program_corpus(n: usize) -> Vec<(IntentSpec, String, ProgramRegime)> {
    let mut seed = 0x7E9A_2026_1129u64;
    let mut out = Vec::with_capacity(n);

    for idx in 0..n {
        let regime = ProgramRegime::from_idx(idx % REGIME_DIM);
        let r1 = ((next_u64(&mut seed) % 6) + 2) as i128; // 2..=7
        let r2 = ((next_u64(&mut seed) % 7) as i128) - 2; // -2..=4
        let phr = (next_u64(&mut seed) % 3) as usize;

        let (desc, ears, code, inputs): (String, String, String, Vec<Env>) = match regime {
            ProgramRegime::AffineLinear => {
                let d = match phr {
                    0 => format!("linear tariff scaling x by {r1} with offset {r2}"),
                    1 => format!("affine schedule multiply input x by {r1} plus {r2}"),
                    _ => format!("compute rate {r1} times x and add base {r2}"),
                };
                let c = format!("let scaled = x * {r1}; return scaled + {r2};");
                let y10 = 10 * r1 + r2;
                let e = format!("WHEN x = 10 THE SYSTEM SHALL RETURN {y10}");
                (d, e, c, unary_envs("x", &[-3, 0, 1, 4, 10]))
            }
            ProgramRegime::DifferenceControl => {
                let d = match phr {
                    0 => format!("proportional actuator error step gain {r1} bias {r2}"),
                    1 => format!("subtract b from a multiply difference by {r1} add {r2}"),
                    _ => format!("control delta between a and b scaled by {r1}"),
                };
                let c = format!("let err = a - b; return err * {r1} + {r2};");
                let y_demo = 3 * r1 + r2;
                let e = format!("WHEN a = 10, b = 7 THE SYSTEM SHALL RETURN {y_demo}");
                (
                    d,
                    e,
                    c,
                    binary_envs("a", "b", &[(10, 7), (5, 5), (2, 6), (8, 3)]),
                )
            }
            ProgramRegime::ClampFloor => {
                let gain = r1;
                let d = match phr {
                    0 => format!("clamp negative scaled sensor reading by {gain} to zero floor"),
                    1 => format!("non-negative relu gate after multiplying x by {gain}"),
                    _ => format!("saturate below zero when x times {gain} is negative"),
                };
                let c = format!(
                    "let reading = x * {gain}; if reading < 0 {{ return 0; }} else {{ return reading; }}"
                );
                let e = "ALWAYS THE SYSTEM SHALL SATISFY result >= 0".to_string();
                (d, e, c, unary_envs("x", &[-5, -1, 0, 3, 7]))
            }
            ProgramRegime::AbsDistance => {
                let weight = r1;
                let d = match phr {
                    0 => format!("weighted absolute magnitude distance between a and b factor {weight}"),
                    1 => format!("symmetric l1 absolute difference of a and b times {weight}"),
                    _ => format!("non-negative absolute gap between a and b scaled by {weight}"),
                };
                let c = format!(
                    "let diff = a - b; if diff < 0 {{ return (0 - diff) * {weight}; }} else {{ return diff * {weight}; }}"
                );
                let e = "ALWAYS THE SYSTEM SHALL SATISFY result >= 0".to_string();
                (
                    d,
                    e,
                    c,
                    binary_envs("a", "b", &[(2, 7), (7, 2), (4, 4), (-3, 2)]),
                )
            }
            ProgramRegime::PiecewiseOrder => {
                let is_max = (idx / REGIME_DIM) % 2 == 0;
                if is_max {
                    let d = match phr {
                        0 => "select maximum larger value of a and b".into(),
                        1 => "upper bound piecewise max between a and b".into(),
                        _ => "return whichever of a or b is greater".into(),
                    };
                    let c = "if a >= b { return a; } else { return b; }".to_string();
                    let e = "WHEN a = 9, b = 4 THE SYSTEM SHALL RETURN 9".into();
                    (
                        d,
                        e,
                        c,
                        binary_envs("a", "b", &[(9, 4), (3, 8), (-2, -5), (6, 6)]),
                    )
                } else {
                    let d = match phr {
                        0 => "select minimum smaller value of a and b".into(),
                        1 => "lower cap piecewise min between a and b".into(),
                        _ => "return whichever of a or b is smaller".into(),
                    };
                    let c = "if a <= b { return a; } else { return b; }".to_string();
                    let e = "WHEN a = 9, b = 4 THE SYSTEM SHALL RETURN 4".into();
                    (
                        d,
                        e,
                        c,
                        binary_envs("a", "b", &[(9, 4), (3, 8), (-2, -5), (6, 6)]),
                    )
                }
            }
            ProgramRegime::BoundedLoopSum => {
                let mult = (r1 % 3) + 1; // 1..=3
                let d = match phr {
                    0 => format!("accumulate bounded series sum 1..n weighted by {mult}"),
                    1 => format!("loop total from 1 to n adding {mult} times index"),
                    _ => format!("iterative triangular summation up to n factor {mult}"),
                };
                let c = format!(
                    "let acc = 0; let i = 1; while i <= n {{ acc = acc + i * {mult}; i = i + 1; }} return acc;"
                );
                let y5 = 15 * mult;
                let e = format!("WHEN n = 5 THE SYSTEM SHALL RETURN {y5}");
                (d, e, c, unary_envs("n", &[0, 1, 3, 5, 7]))
            }
            ProgramRegime::QuadraticPoly => {
                let a2 = (r1 % 3) + 1;
                let b1 = r2;
                let d = match phr {
                    0 => format!("quadratic kinetic polynomial {a2} * x^2 plus {b1} * x"),
                    1 => format!("square x multiply by {a2} and add linear term {b1} * x"),
                    _ => format!("second-order parabolic curve {a2} x squared + {b1} x"),
                };
                let c = format!("let sq = x * x; return sq * {a2} + x * {b1};");
                let y4 = 16 * a2 + 4 * b1;
                let e = format!("WHEN x = 4 THE SYSTEM SHALL RETURN {y4}");
                (d, e, c, unary_envs("x", &[-2, -1, 0, 2, 4]))
            }
            ProgramRegime::ModularDiv => {
                let modulus = (r1 % 5) + 3; // 3..=7
                let shift = r2.abs();
                let d = match phr {
                    0 => format!("cyclic ring slot wrap (x + {shift}) modulo {modulus}"),
                    1 => format!("remainder bucket of x plus {shift} mod {modulus}"),
                    _ => format!("periodic index wraparound with modulus {modulus}"),
                };
                let c = format!("let shifted = x + {shift}; return shifted % {modulus};");
                let y8 = (8 + shift) % modulus;
                let e = format!("WHEN x = 8 THE SYSTEM SHALL RETURN {y8}");
                (d, e, c, unary_envs("x", &[0, 1, 4, 8, 13]))
            }
        };

        if let Ok(stmt) = lift_program(&code) {
            let mut probes = Vec::new();
            for env in inputs {
                let mut e_run = env.clone();
                if let Ok(Some(val)) = eval_program(&stmt, &mut e_run, &mut FnTable::new()) {
                    probes.push((env, val));
                }
            }
            if !probes.is_empty() && replay_admit(&stmt, &probes) {
                let spec = IntentSpec {
                    description: desc,
                    ears,
                    shape: if probes[0].0.len() >= 2 {
                        "(i64, i64) -> i64".into()
                    } else {
                        "(i64) -> i64".into()
                    },
                    probes,
                };
                out.push((spec, code, regime));
            }
        }
    }
    out
}

/// Encode `IntentSpec` into a normalized `INTENT_DIM` (`48`-D) representation vector.
pub fn encode_intent_raw(spec: &IntentSpec) -> Vec<f64> {
    let mut v = vec![0.0; INTENT_DIM];
    let text = format!(
        "{} {}",
        canonicalize_intent_synonyms(&spec.description),
        canonicalize_intent_synonyms(&spec.ears)
    );
    let toks: Vec<&str> = text
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|s| s.len() >= 2)
        .collect();

    // Slots 0..24: signed CountSketch over semantic unigrams + bigrams
    for (i, &tok) in toks.iter().enumerate() {
        let h = hash64(tok.as_bytes(), 0x1001);
        let slot = (h as usize) % 24;
        let sign = if (h >> 40) & 1 == 0 { 1.0 } else { -1.0 };
        v[slot] += sign;
        if i + 1 < toks.len() {
            let bg = format!("{tok}_{}", toks[i + 1]);
            let hb = hash64(bg.as_bytes(), 0x2002);
            let bslot = (hb as usize) % 24;
            let bsign = if (hb >> 40) & 1 == 0 { 1.0 } else { -1.0 };
            v[bslot] += 0.7 * bsign;
        }
    }

    // Slots 24..48: name-free probe differential & algebraic geometry + EARS invariants
    let probes = spec.effective_probes();
    fill_probe_geometry(&probes, &spec.ears, &mut v[24..48]);
    l2_normalize(&mut v);
    v
}

/// Encode a whole-program `Stmt` (`form_src`) into a normalized `FORM_DIM` (`48`-D) vector.
/// $\alpha$-erased and execution-trace grounded: variable renames produce `0.0` change!
pub fn encode_form_raw(form_src: &str) -> Result<Vec<f64>, String> {
    let stmt = lift_program(form_src)?;
    let mut v = vec![0.0; FORM_DIM];

    // Slots 0..18: alpha-erased AST construct & operator topology
    let mut dummy_vars = BTreeSet::new();
    let mut max_depth = 0usize;
    walk_stmt_features(&stmt, 0, &mut max_depth, &mut dummy_vars, &mut v[0..18]);
    v[17] = (max_depth as f64 / 8.0).min(2.0);

    // Slots 18..48: canonical De Bruijn execution trace over first-appearance FREE variables
    let mut bound = BTreeSet::new();
    let mut debruijn_free = Vec::new();
    collect_debruijn_free_vars_stmt(&stmt, &mut bound, &mut debruijn_free);
    let mut trace_probes = Vec::new();
    let canonical_seeds: &[(i128, i128, i128)] = &[
        (-5, 2, 1),
        (-2, -4, 0),
        (-1, 3, 1),
        (0, 0, 0),
        (1, 1, 1),
        (2, 6, 1),
        (4, 2, 2),
        (6, 6, 0),
        (8, 3, 1),
    ];
    for &(s0, s1, s2) in canonical_seeds {
        let mut env = Env::new();
        if let Some(k0) = debruijn_free.first() {
            env.insert(k0.clone(), s0.max(if v[3] > 0.0 { 0 } else { -5 }));
        }
        if let Some(k1) = debruijn_free.get(1) {
            env.insert(k1.clone(), s1);
        }
        if let Some(k2) = debruijn_free.get(2) {
            env.insert(k2.clone(), s2);
        }
        let mut run_env = env.clone();
        if let Ok(Some(out)) = eval_program(&stmt, &mut run_env, &mut FnTable::new()) {
            // Canonicalize trace env keys to in0, in1, in2 so fill_probe_geometry is 100% alpha-invariant!
            let mut canon_env = Env::new();
            if debruijn_free.first().is_some() {
                canon_env.insert("in0".into(), s0.max(if v[3] > 0.0 { 0 } else { -5 }));
            }
            if debruijn_free.get(1).is_some() {
                canon_env.insert("in1".into(), s1);
            }
            if debruijn_free.get(2).is_some() {
                canon_env.insert("in2".into(), s2);
            }
            trace_probes.push((canon_env, out));
        }
    }

    for (idx, (_, out)) in trace_probes.iter().take(6).enumerate() {
        v[18 + idx] = (*out as f64 / 32.0).tanh();
    }
    fill_probe_geometry(&trace_probes, "", &mut v[24..48]);
    l2_normalize(&mut v);
    Ok(v)
}

/// Replay-and-EARS admission check for a candidate `Stmt` source string.
pub fn verify_program_against_spec(code: &str, probes: &[(Env, i128)], ears: &str) -> bool {
    let Ok(stmt) = lift_program(code) else {
        return false;
    };
    if !probes.is_empty() && !replay_admit(&stmt, probes) {
        return false;
    }
    if !ears.trim().is_empty() && !verify_ears_clauses(&stmt, ears) {
        return false;
    }
    !probes.is_empty() || !ears.trim().is_empty()
}

fn verify_ears_clauses(stmt: &Stmt, ears: &str) -> bool {
    let mut checked = 0usize;
    for raw in ears.split(['\n', ';']) {
        let line = raw.trim().trim_end_matches('.');
        if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
            continue;
        }
        let up = line.to_ascii_uppercase();
        let Some(idx) = up.find("THE SYSTEM SHALL") else {
            return false;
        };
        let prefix = line[..idx].trim();
        let action = line[idx + "THE SYSTEM SHALL".len()..].trim();
        let mut seed_env = Env::new();
        if let Some(cond) = prefix
            .strip_prefix("WHEN ")
            .or_else(|| prefix.strip_prefix("when "))
        {
            for part in cond.split([',', '&']) {
                if let Some((k, v)) = part.split_once('=') {
                    let Ok(val) = v.trim().parse::<i128>() else {
                        return false;
                    };
                    seed_env.insert(k.trim().to_string(), val);
                }
            }
        }
        let act_up = action.to_ascii_uppercase();
        if let Some(ret_s) = act_up.strip_prefix("RETURN ") {
            let Ok(expected) = ret_s.trim().parse::<i128>() else {
                return false;
            };
            let mut env = seed_env;
            let Ok(Some(got)) = eval_program(stmt, &mut env, &mut FnTable::new()) else {
                return false;
            };
            if got != expected {
                return false;
            }
            checked += 1;
        } else if act_up.starts_with("SATISFY ") {
            let pred = action[8..].trim();
            let mut stmt_bound = BTreeSet::new();
            let mut stmt_free = Vec::new();
            collect_debruijn_free_vars_stmt(stmt, &mut stmt_bound, &mut stmt_free);
            let mut matched_op = false;
            for (sym, kind) in [
                (">=", 0),
                ("<=", 1),
                ("!=", 2),
                ("==", 3),
                (">", 4),
                ("<", 5),
            ] {
                if let Some((_, rhs_s)) = pred.split_once(sym) {
                    matched_op = true;
                    let test_vals: &[i128] = if seed_env.is_empty() {
                        &[-7, -2, -1, 0, 1, 4, 9]
                    } else {
                        &[0]
                    };
                    for &tv in test_vals {
                        let mut env = seed_env.clone();
                        if seed_env.is_empty() {
                            for (vi, fv) in stmt_free.iter().enumerate() {
                                let sv = if vi % 2 == 0 { tv } else { 3 - tv };
                                env.insert(fv.clone(), sv);
                            }
                            env.entry("x".into()).or_insert(tv);
                            env.entry("a".into()).or_insert(tv);
                            env.entry("b".into()).or_insert(3 - tv);
                            env.entry("n".into()).or_insert(tv.max(0));
                        }
                        let Ok(Some(got)) = eval_program(stmt, &mut env, &mut FnTable::new()) else {
                            return false;
                        };
                        let rhs = rhs_s
                            .trim()
                            .parse::<i128>()
                            .unwrap_or_else(|_| *env.get(rhs_s.trim()).unwrap_or(&0));
                        let ok = match kind {
                            0 => got >= rhs,
                            1 => got <= rhs,
                            2 => got != rhs,
                            3 => got == rhs,
                            4 => got > rhs,
                            _ => got < rhs,
                        };
                        if !ok {
                            return false;
                        }
                        checked += 1;
                    }
                    break;
                }
            }
            if !matched_op {
                return false;
            }
        }
    }
    checked > 0
}

fn generate_algebraic_candidates(
    _spec: &IntentSpec,
    probes: &[(Env, i128)],
    vars: &[String],
    predicted_regime: ProgramRegime,
) -> Vec<String> {
    let mut out = Vec::new();
    let v0 = vars.first().map(String::as_str).unwrap_or("x");
    let v1 = vars.get(1).map(String::as_str).unwrap_or("b");
    let v2 = vars.get(2).map(String::as_str).unwrap_or("c");

    // 1. Unary algebraic solvers when arity == 1
    if vars.len() == 1 {
        let pts: Vec<(i128, i128)> = probes
            .iter()
            .filter_map(|(e, y)| e.get(v0).map(|&x| (x, *y)))
            .collect();

        // 1a. Exact affine solve: y = m * x + b
        if pts.len() >= 2 {
            let (x1, y1) = pts[0];
            for &(x2, y2) in &pts[1..] {
                if x2 != x1 && (y2 - y1) % (x2 - x1) == 0 {
                    let m = (y2 - y1) / (x2 - x1);
                    let b = y1 - m * x1;
                    out.push(format!("let scaled = {v0} * {m}; return scaled + {b};"));
                    if b == 0 {
                        out.push(format!("return {v0} * {m};"));
                    }
                    break;
                }
            }
        }

        // 1b. Non-negative Clamp / ReLU solve: max(0, m * x + b)
        let pos_pts: Vec<(i128, i128)> = pts.iter().copied().filter(|(_, y)| *y > 0).collect();
        if let Some(&(xp, yp)) = pos_pts.first() {
            if xp != 0 && yp % xp == 0 {
                let m = yp / xp;
                out.push(format!(
                    "let reading = {v0} * {m}; if reading < 0 {{ return 0; }} else {{ return reading; }}"
                ));
            }
            if pos_pts.len() >= 2 {
                let (xa, ya) = pos_pts[0];
                let (xb, yb) = pos_pts[1];
                if xb != xa && (yb - ya) % (xb - xa) == 0 {
                    let m = (yb - ya) / (xb - xa);
                    let b = ya - m * xa;
                    out.push(format!(
                        "let reading = {v0} * {m} + {b}; if reading < 0 {{ return 0; }} else {{ return reading; }}"
                    ));
                }
            }
        }
        for gain in [1i128, 2, 3, 4, 5] {
            out.push(format!(
                "let reading = {v0} * {gain}; if reading < 0 {{ return 0; }} else {{ return reading; }}"
            ));
        }
        out.push(format!(
            "if {v0} < 0 {{ return 0 - {v0}; }} else {{ return {v0}; }}"
        ));

        // 1c. Bounded loop triangular sum: acc += i * mult
        for &(xn, yn) in &pts {
            if xn >= 2 {
                let tri = xn * (xn + 1) / 2;
                if tri > 0 && yn % tri == 0 {
                    let mult = yn / tri;
                    if (1..=10).contains(&mult) {
                        out.push(format!(
                            "let acc = 0; let i = 1; while i <= {v0} {{ acc = acc + i * {mult}; i = i + 1; }} return acc;"
                        ));
                    }
                }
            }
        }

        // 1d. Quadratic polynomial: y = a * x^2 + b * x + c
        let c0 = pts
            .iter()
            .find(|(x, _)| *x == 0)
            .map(|(_, y)| *y)
            .unwrap_or(0);
        for a2 in 1..=5 {
            for &(xp, yp) in &pts {
                if xp != 0 {
                    let rem = yp - a2 * xp * xp - c0;
                    if rem % xp == 0 {
                        let b1 = rem / xp;
                        if (-10..=10).contains(&b1) {
                            out.push(format!(
                                "let sq = {v0} * {v0}; return sq * {a2} + {v0} * {b1} + {c0};"
                            ));
                        }
                    }
                }
            }
        }

        // 1e. Modular arithmetic: (x + shift) % modulus
        for modulus in 2..=12 {
            for shift in 0..modulus {
                if !pts.is_empty()
                    && pts
                        .iter()
                        .all(|(x, y)| *x + shift >= 0 && (*x + shift) % modulus == *y)
                {
                    out.push(format!(
                        "let shifted = {v0} + {shift}; return shifted % {modulus};"
                    ));
                }
            }
        }
    }

    // 2. Binary / Ternary solvers (Difference controller, Max/Min, Abs gap, Bilinear)
    if vars.len() >= 2 {
        out.push(format!(
            "if {v0} >= {v1} {{ return {v0}; }} else {{ return {v1}; }}"
        ));
        out.push(format!(
            "if {v0} <= {v1} {{ return {v0}; }} else {{ return {v1}; }}"
        ));
        for w in 1..=6 {
            out.push(format!(
                "let diff = {v0} - {v1}; if diff < 0 {{ return (0 - diff) * {w}; }} else {{ return diff * {w}; }}"
            ));
        }

        if vars.len() == 2 {
            // Solve y = (va - vb) * gain + bias OR y = (va + vb) * gain + bias across variable orderings
            for &(ia, ib) in &[(0usize, 1usize), (1usize, 0usize)] {
                let va = &vars[ia];
                let vb = &vars[ib];
                let pts2: Vec<(i128, i128, i128)> = probes
                    .iter()
                    .filter_map(|(e, y)| Some((*e.get(va)?, *e.get(vb)?, *y)))
                    .collect();
                for gain in -6..=10 {
                    if gain == 0 {
                        continue;
                    }
                    if let Some(&(a0, b0, y0)) = pts2.first() {
                        let bias = y0 - (a0 - b0) * gain;
                        if pts2.iter().all(|&(a, b, y)| (a - b) * gain + bias == y) {
                            out.push(format!(
                                "let err = {va} - {vb}; return err * {gain} + {bias};"
                            ));
                        }
                        let sum_bias = y0 - (a0 + b0) * gain;
                        if pts2.iter().all(|&(a, b, y)| (a + b) * gain + sum_bias == y) {
                            out.push(format!(
                                "let tot = {va} + {vb}; return tot * {gain} + {sum_bias};"
                            ));
                        }
                    }
                }
            }
        } else {
            // 3-variable actuator controller across all 6 (va, vb, vc) permutations: (va - vb) * gain + vc
            let perms = [
                (0usize, 1usize, 2usize),
                (0, 2, 1),
                (1, 0, 2),
                (1, 2, 0),
                (2, 0, 1),
                (2, 1, 0),
            ];
            for (ia, ib, ic) in perms {
                let va = &vars[ia];
                let vb = &vars[ib];
                let vc = &vars[ic];
                let pts3: Vec<(i128, i128, i128, i128)> = probes
                    .iter()
                    .filter_map(|(e, y)| Some((*e.get(va)?, *e.get(vb)?, *e.get(vc)?, *y)))
                    .collect();
                if pts3.is_empty() {
                    continue;
                }
                for gain in -6..=12 {
                    if pts3
                        .iter()
                        .all(|&(a, b, c, y)| (a - b) * gain + c == y)
                    {
                        out.push(format!(
                            "let gain = {gain}; let err = {va} - {vb}; return err * gain + {vc};"
                        ));
                    }
                }
            }
            let _ = v2;
        }
    }

    // 3. Zero-arg closed constant / EARS-only fallback
    if probes.len() == 1 && probes[0].0.is_empty() {
        out.push(format!("return {};", probes[0].1));
    }
    if predicted_regime == ProgramRegime::ClampFloor && out.is_empty() {
        out.push(format!(
            "if {v0} < 0 {{ return 0; }} else {{ return {v0}; }}"
        ));
    }
    out
}

fn remap_template_vars(code: &str, caller_vars: &[String]) -> String {
    let Ok(stmt) = lift_program(code) else {
        return code.to_string();
    };
    let mut bound = BTreeSet::new();
    let mut src_vars = Vec::new();
    collect_debruijn_free_vars_stmt(&stmt, &mut bound, &mut src_vars);
    if src_vars.is_empty() || caller_vars.is_empty() {
        return code.to_string();
    }
    let mut out = code.to_string();
    for (idx, sv) in src_vars.iter().enumerate() {
        if let Some(cv) = caller_vars.get(idx) {
            if sv != cv {
                out = replace_ident(&out, sv, cv);
            }
        }
    }
    out
}

fn stmt_constant_mutations(seed_code: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = seed_code.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if (bytes[i] as char).is_ascii_digit() {
            let start = i;
            while i < bytes.len() && (bytes[i] as char).is_ascii_digit() {
                i += 1;
            }
            if let Ok(n) = seed_code[start..i].parse::<i128>() {
                for delta in [-2i128, -1, 1, 2] {
                    let cand = format!("{}{}{}", &seed_code[..start], n + delta, &seed_code[i..]);
                    out.push(cand);
                }
            }
        } else {
            i += 1;
        }
    }
    out
}

fn probe_residual(code: &str, probes: &[(Env, i128)]) -> f64 {
    if probes.is_empty() {
        return 0.0;
    }
    let Ok(stmt) = lift_program(code) else {
        return 1e6;
    };
    let mut err_sum = 0.0;
    for (env, expected) in probes {
        let mut e = env.clone();
        match eval_program(&stmt, &mut e, &mut FnTable::new()) {
            Ok(Some(got)) => {
                err_sum += ((got - *expected).abs() as f64).min(1e4);
            }
            _ => return 1e6,
        }
    }
    err_sum / probes.len() as f64
}

fn vicreg_var_cov_grad(
    z_batch: &[Vec<f64>],
    gamma: f64,
    w_var: f64,
    w_cov: f64,
) -> (f64, Vec<Vec<f64>>) {
    let bsz = z_batch.len();
    let dim = z_batch.first().map(|v| v.len()).unwrap_or(0);
    let mut grads = vec![vec![0.0; dim]; bsz];
    if bsz < 2 || dim == 0 {
        return (0.0, grads);
    }

    let mut mean = vec![0.0; dim];
    for z in z_batch {
        for (j, &val) in z.iter().enumerate() {
            mean[j] += val / bsz as f64;
        }
    }

    let mut var = vec![0.0; dim];
    for z in z_batch {
        for j in 0..dim {
            let d = z[j] - mean[j];
            var[j] += (d * d) / (bsz - 1) as f64;
        }
    }

    // 1. Variance hinge loss & exact gradient
    let mut var_loss = 0.0;
    for j in 0..dim {
        let std_j = (var[j] + 1e-4).sqrt();
        if std_j < gamma {
            var_loss += (gamma - std_j) / dim as f64;
            let coeff = -w_var / (dim as f64 * (bsz - 1) as f64 * std_j);
            for b in 0..bsz {
                grads[b][j] += coeff * (z_batch[b][j] - mean[j]);
            }
        }
    }

    // 2. Off-diagonal covariance decorrelation loss & exact gradient
    let denom = (bsz - 1) as f64;
    let mut cov_off = vec![vec![0.0; dim]; dim];
    let mut cov_loss = 0.0;
    for i in 0..dim {
        for j in 0..dim {
            if i == j {
                continue;
            }
            let mut s = 0.0;
            for z in z_batch {
                s += (z[i] - mean[i]) * (z[j] - mean[j]);
            }
            let cij = s / denom;
            cov_off[i][j] = cij;
            cov_loss += (cij * cij) / dim as f64;
        }
    }

    let cov_scale = 4.0 * w_cov / (dim as f64 * denom);
    for b in 0..bsz {
        for i in 0..dim {
            let mut acc = 0.0;
            for j in 0..dim {
                if i != j {
                    acc += (z_batch[b][j] - mean[j]) * cov_off[j][i];
                }
            }
            grads[b][i] += cov_scale * acc;
        }
    }

    (w_var * var_loss + w_cov * cov_loss, grads)
}

fn latent_spectrum_stats(zs: &[Vec<f64>]) -> (f64, f64, f64, f64) {
    let n = zs.len();
    let d = zs.first().map(|v| v.len()).unwrap_or(0);
    if n < 2 || d == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mut mean = vec![0.0; d];
    for z in zs {
        for j in 0..d {
            mean[j] += z[j] / n as f64;
        }
    }
    let mut vars = vec![0.0; d];
    for z in zs {
        for j in 0..d {
            let diff = z[j] - mean[j];
            vars[j] += diff * diff / (n - 1) as f64;
        }
    }
    let stds: Vec<f64> = vars.iter().map(|v| v.sqrt()).collect();
    let min_std = stds.iter().copied().fold(f64::INFINITY, f64::min);
    let mean_std = stds.iter().sum::<f64>() / d as f64;

    let mut off_sq = 0.0;
    for i in 0..d {
        for j in (i + 1)..d {
            let mut cov = 0.0;
            for z in zs {
                cov += (z[i] - mean[i]) * (z[j] - mean[j]);
            }
            let cij = cov / (n - 1) as f64;
            off_sq += 2.0 * cij * cij;
        }
    }

    // Participation / Shannon effective rank over variance spectrum
    let total_var: f64 = vars.iter().sum::<f64>();
    let eff_rank = if total_var > 1e-12 {
        let mut ent = 0.0;
        for &v in &vars {
            let p = v / total_var;
            if p > 1e-12 {
                ent -= p * p.ln();
            }
        }
        ent.exp()
    } else {
        1.0
    };

    (min_std, mean_std, off_sq.sqrt(), eff_rank)
}

fn fill_probe_geometry(probes: &[(Env, i128)], ears: &str, dst: &mut [f64]) {
    if dst.len() < 24 {
        return;
    }
    let mut all_vars = BTreeSet::new();
    for (e, _) in probes {
        for k in e.keys() {
            all_vars.insert(k.as_str());
        }
    }
    let arity = all_vars.len();
    dst[0] = (arity as f64) / 3.0;
    dst[1] = (!probes.is_empty()) as u8 as f64;

    if !probes.is_empty() {
        let all_non_neg = probes.iter().all(|(_, y)| *y >= 0);
        let has_neg_in = probes.iter().any(|(e, _)| e.values().any(|&v| v < 0));
        let has_zero_on_neg = probes
            .iter()
            .any(|(e, y)| *y == 0 && e.values().any(|&v| v < 0));
        let has_pos_on_neg = probes
            .iter()
            .any(|(e, y)| *y > 0 && e.values().any(|&v| v < 0));
        dst[2] = if all_non_neg { 1.0 } else { -1.0 };
        dst[3] = if all_non_neg && has_neg_in && has_zero_on_neg {
            1.5
        } else {
            0.0
        };
        dst[4] = if all_non_neg && has_neg_in && has_pos_on_neg {
            1.5
        } else {
            0.0
        };

        if let Some((_, y0)) = probes.iter().find(|(e, _)| e.values().all(|&v| v == 0)) {
            dst[5] = if *y0 == 0 { 1.0 } else { 0.0 };
            dst[6] = (*y0 as f64 / 16.0).tanh();
        }

        // Unary slope & curvature analysis
        if arity == 1 {
            let mut pts: Vec<(i128, i128)> = probes
                .iter()
                .filter_map(|(e, y)| e.values().next().map(|&x| (x, *y)))
                .collect();
            pts.sort_by_key(|p| p.0);
            pts.dedup_by_key(|p| p.0);
            let mut slopes = Vec::new();
            for w in pts.windows(2) {
                let dx = (w[1].0 - w[0].0) as f64;
                if dx.abs() > 0.0 {
                    slopes.push((w[1].1 - w[0].1) as f64 / dx);
                }
            }
            if !slopes.is_empty() {
                let mean_s = slopes.iter().sum::<f64>() / slopes.len() as f64;
                let var_s = slopes
                    .iter()
                    .map(|s| (s - mean_s) * (s - mean_s))
                    .sum::<f64>()
                    / slopes.len() as f64;
                dst[7] = (mean_s / 8.0).tanh();
                dst[8] = if var_s < 1e-6 { 1.5 } else { -0.5 }; // Constant slope -> affine!
                dst[9] = (var_s.sqrt() / 8.0).tanh();
            }
            let bounded_small = pts.iter().all(|(x, y)| *x >= 0 && *y >= 0 && *y < 12) && pts.len() >= 3;
            let non_monotone = slopes.iter().any(|&s| s < 0.0) && slopes.iter().any(|&s| s > 0.0);
            dst[10] = if bounded_small && non_monotone { 1.5 } else { 0.0 }; // Modulo wraparound signature!
        }

        // Binary symmetry / antisymmetry / max / min signatures
        if arity >= 2 {
            let vlist: Vec<&str> = all_vars.into_iter().collect();
            let (ka, kb) = (vlist[0], vlist[1]);
            let mut sym_hits = 0usize;
            let mut anti_hits = 0usize;
            let mut max_hits = 0usize;
            let mut min_hits = 0usize;
            let mut bin_count = 0usize;
            for (e, y) in probes {
                if let (Some(&a), Some(&b)) = (e.get(ka), e.get(kb)) {
                    bin_count += 1;
                    if *y == a.max(b) {
                        max_hits += 1;
                    }
                    if *y == a.min(b) {
                        min_hits += 1;
                    }
                    if let Some((_, y_swap)) = probes
                        .iter()
                        .find(|(e2, _)| e2.get(ka) == Some(&b) && e2.get(kb) == Some(&a))
                    {
                        if y == y_swap {
                            sym_hits += 1;
                        }
                        if *y == -(*y_swap) {
                            anti_hits += 1;
                        }
                    }
                }
            }
            if bin_count > 0 {
                dst[11] = if max_hits == bin_count { 1.5 } else { 0.0 };
                dst[12] = if min_hits == bin_count { 1.5 } else { 0.0 };
                dst[13] = if sym_hits > 0 { 1.2 } else { 0.0 };
                dst[14] = if anti_hits > 0 { 1.2 } else { 0.0 };
            }
        }
    }

    let up = ears.to_ascii_uppercase();
    dst[15] = if up.contains("ALWAYS") { 1.0 } else { 0.0 };
    dst[16] = if up.contains("WHEN") { 1.0 } else { 0.0 };
    dst[17] = if up.contains(">= 0") { 1.2 } else { 0.0 };
}

fn walk_stmt_features(
    s: &Stmt,
    depth: usize,
    max_depth: &mut usize,
    vars: &mut BTreeSet<String>,
    feat: &mut [f64],
) {
    *max_depth = (*max_depth).max(depth);
    match s {
        Stmt::Let(_, e) => {
            feat[0] += 1.0;
            walk_expr_features(e, depth + 1, max_depth, vars, feat);
        }
        Stmt::Assign(_, e) => {
            feat[1] += 1.0;
            walk_expr_features(e, depth + 1, max_depth, vars, feat);
        }
        Stmt::If(c, t, f) => {
            feat[2] += 1.5;
            walk_expr_features(c, depth + 1, max_depth, vars, feat);
            walk_stmt_features(t, depth + 1, max_depth, vars, feat);
            walk_stmt_features(f, depth + 1, max_depth, vars, feat);
        }
        Stmt::While(c, b) => {
            feat[3] += 2.0;
            walk_expr_features(c, depth + 1, max_depth, vars, feat);
            walk_stmt_features(b, depth + 1, max_depth, vars, feat);
        }
        Stmt::For(_, lo, hi, b) => {
            feat[3] += 2.0;
            walk_expr_features(lo, depth + 1, max_depth, vars, feat);
            walk_expr_features(hi, depth + 1, max_depth, vars, feat);
            walk_stmt_features(b, depth + 1, max_depth, vars, feat);
        }
        Stmt::Return(e) => {
            feat[4] += 1.0;
            walk_expr_features(e, depth + 1, max_depth, vars, feat);
        }
        Stmt::Seq(ss) => {
            for item in ss {
                walk_stmt_features(item, depth, max_depth, vars, feat);
            }
        }
        Stmt::Match(scrut, arms) => {
            feat[2] += 1.5;
            walk_expr_features(scrut, depth + 1, max_depth, vars, feat);
            for (_, body) in arms {
                walk_stmt_features(body, depth + 1, max_depth, vars, feat);
            }
        }
        _ => {}
    }
}

fn walk_expr_features(
    e: &Expr,
    depth: usize,
    max_depth: &mut usize,
    vars: &mut BTreeSet<String>,
    feat: &mut [f64],
) {
    *max_depth = (*max_depth).max(depth);
    match e {
        Expr::Int(n, _) => {
            feat[5] += 0.5;
            if *n == 0 {
                feat[6] += 0.5;
            }
        }
        Expr::Name(name, _) => {
            feat[7] += 0.5;
            vars.insert(name.clone());
        }
        Expr::Neg(a, _) => {
            feat[8] += 1.0;
            walk_expr_features(a, depth + 1, max_depth, vars, feat);
        }
        Expr::Bin(op, a, b, _) => {
            match op.as_str() {
                "+" => feat[9] += 1.0,
                "-" => feat[10] += 1.2,
                "*" => {
                    feat[11] += 1.2;
                    if matches!((a.as_ref(), b.as_ref()), (Expr::Name(na, _), Expr::Name(nb, _)) if na == nb) {
                        feat[12] += 2.0; // Self-product x * x!
                    }
                }
                "/" => feat[13] += 1.5,
                "%" => feat[14] += 2.0,
                "<" | "<=" | ">" | ">=" | "==" | "!=" => feat[15] += 1.2,
                _ => feat[16] += 0.5,
            }
            walk_expr_features(a, depth + 1, max_depth, vars, feat);
            walk_expr_features(b, depth + 1, max_depth, vars, feat);
        }
        _ => {}
    }
}

fn collect_debruijn_free_vars_stmt(
    s: &Stmt,
    bound: &mut BTreeSet<String>,
    free: &mut Vec<String>,
) {
    match s {
        Stmt::Let(n, e) => {
            collect_debruijn_free_vars_expr(e, bound, free);
            bound.insert(n.clone());
        }
        Stmt::Assign(n, e) => {
            collect_debruijn_free_vars_expr(e, bound, free);
            if !bound.contains(n) && !free.contains(n) {
                free.push(n.clone());
            }
        }
        Stmt::Return(e) => collect_debruijn_free_vars_expr(e, bound, free),
        Stmt::If(c, t, f) => {
            collect_debruijn_free_vars_expr(c, bound, free);
            let mut bt = bound.clone();
            let mut bf = bound.clone();
            collect_debruijn_free_vars_stmt(t, &mut bt, free);
            collect_debruijn_free_vars_stmt(f, &mut bf, free);
        }
        Stmt::While(c, b) => {
            collect_debruijn_free_vars_expr(c, bound, free);
            let mut bb = bound.clone();
            collect_debruijn_free_vars_stmt(b, &mut bb, free);
        }
        Stmt::Seq(ss) => {
            for item in ss {
                collect_debruijn_free_vars_stmt(item, bound, free);
            }
        }
        _ => {}
    }
}

fn collect_debruijn_free_vars_expr(
    e: &Expr,
    bound: &BTreeSet<String>,
    free: &mut Vec<String>,
) {
    match e {
        Expr::Name(n, _) => {
            if !bound.contains(n) && !free.contains(n) {
                free.push(n.clone());
            }
        }
        Expr::Neg(a, _) => collect_debruijn_free_vars_expr(a, bound, free),
        Expr::Bin(_, a, b, _) => {
            collect_debruijn_free_vars_expr(a, bound, free);
            collect_debruijn_free_vars_expr(b, bound, free);
        }
        _ => {}
    }
}

fn canonicalize_intent_synonyms(raw: &str) -> String {
    let lower = raw.to_ascii_lowercase();
    let mut mapped = Vec::new();
    for w in lower.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        if w.is_empty() {
            continue;
        }
        let canon = match w {
            "clamp" | "relu" | "saturate" | "nonnegative" | "floor" => "sem_clamp",
            "linear" | "affine" | "tariff" | "rate" | "schedule" => "sem_affine",
            "difference" | "error" | "delta" | "subtract" | "actuator" | "proportional" => {
                "sem_diff"
            }
            "absolute" | "abs" | "magnitude" | "distance" | "l1" | "gap" => "sem_abs",
            "maximum" | "max" | "larger" | "greater" | "upper" => "sem_max",
            "minimum" | "min" | "smaller" | "lower" | "cap" => "sem_min",
            "accumulate" | "sum" | "summation" | "series" | "triangular" | "loop" | "while" => {
                "sem_loopsum"
            }
            "quadratic" | "square" | "squared" | "parabolic" | "polynomial" => "sem_quad",
            "modulo" | "mod" | "modulus" | "remainder" | "wrap" | "wraparound" | "cyclic"
            | "periodic" => "sem_mod",
            other => other,
        };
        mapped.push(canon);
    }
    mapped.join(" ")
}

fn extract_ears_return_probes(ears: &str) -> Vec<(Env, i128)> {
    let mut out = Vec::new();
    for raw in ears.split(['\n', ';']) {
        let line = raw.trim().trim_end_matches('.');
        let up = line.to_ascii_uppercase();
        let Some(idx) = up.find("THE SYSTEM SHALL") else {
            continue;
        };
        let prefix = line[..idx].trim();
        let action = up[idx + "THE SYSTEM SHALL".len()..].trim();
        let Some(ret_s) = action.strip_prefix("RETURN ") else {
            continue;
        };
        let Ok(expected) = ret_s.trim().parse::<i128>() else {
            continue;
        };
        let mut env = Env::new();
        if let Some(cond) = prefix
            .strip_prefix("WHEN ")
            .or_else(|| prefix.strip_prefix("when "))
        {
            for part in cond.split([',', '&']) {
                if let Some((k, v)) = part.split_once('=') {
                    if let Ok(val) = v.trim().parse::<i128>() {
                        env.insert(k.trim().to_string(), val);
                    }
                }
            }
        }
        out.push((env, expected));
    }
    out
}

fn parse_ears_idents(ears: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in ears.lines() {
        let up = raw.to_ascii_uppercase();
        if let Some(idx) = up.find("THE SYSTEM SHALL") {
            let prefix = raw[..idx].trim();
            if let Some(cond) = prefix
                .strip_prefix("WHEN ")
                .or_else(|| prefix.strip_prefix("when "))
            {
                for part in cond.split([',', '&']) {
                    if let Some((k, _)) = part.split_once('=') {
                        let id = k.trim();
                        if !id.is_empty() {
                            out.push(id.to_string());
                        }
                    }
                }
            }
        }
    }
    out
}

fn stdlib_probe_signature(
    bridge: &RuntimeBridge,
    module: &str,
    name: &str,
    shape: &str,
) -> Vec<f64> {
    let mut feat = vec![0.0; 8];
    let samples = crate::semantic::canonical_inputs(shape);
    for (i, args) in samples.into_iter().take(8).enumerate() {
        let val = bridge
            .call_general(module, name, shape, &Value::Array(args))
            .ok()
            .and_then(|s| s.trim().parse::<f64>().ok())
            .unwrap_or(0.0);
        feat[i] = (val / 16.0).tanh();
    }
    feat
}

fn caller_probe_signature(shape: &str, probes: &[Probe]) -> Vec<f64> {
    let mut feat = vec![0.0; 8];
    let samples = crate::semantic::canonical_inputs(shape);
    for (i, sample_args) in samples.into_iter().take(8).enumerate() {
        let sample_val = Value::Array(sample_args);
        if let Some(p) = probes.iter().find(|p| p.args == sample_val) {
            if let Ok(v) = p.expected.trim().parse::<f64>() {
                feat[i] = (v / 16.0).tanh();
            }
        }
    }
    feat
}

fn replace_ident(src: &str, from: &str, to: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_ascii_alphabetic() || chars[i] == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            if word == from {
                out.push_str(to);
            } else {
                out.push_str(&word);
            }
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn unary_envs(var: &str, xs: &[i128]) -> Vec<Env> {
    xs.iter()
        .map(|&x| {
            let mut e = Env::new();
            e.insert(var.to_string(), x);
            e
        })
        .collect()
}

fn binary_envs(va: &str, vb: &str, pairs: &[(i128, i128)]) -> Vec<Env> {
    pairs
        .iter()
        .map(|&(a, b)| {
            let mut e = Env::new();
            e.insert(va.to_string(), a);
            e.insert(vb.to_string(), b);
            e
        })
        .collect()
}

fn blend_layer(dst: &mut LinearLayer, src: &LinearLayer, weight: f64) {
    for (d, &s) in dst.w.iter_mut().zip(src.w.iter()) {
        *d += weight * s;
    }
    for (d, &s) in dst.b.iter_mut().zip(src.b.iter()) {
        *d += weight * s;
    }
}

fn mse(a: &[f64], b: &[f64]) -> f64 {
    if a.is_empty() {
        return 0.0;
    }
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        / a.len() as f64
}

fn l2_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

fn l2_normalize(v: &mut [f64]) {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm > 1e-12 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

fn hash64(bytes: &[u8], seed: u64) -> u64 {
    let mut h = seed ^ 0x9E37_79B9_7F4A_7C15;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
    }
    h
}

fn next_u64(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn next_unit_f64(seed: &mut u64) -> f64 {
    let bits = next_u64(seed) >> 11;
    let u01 = (bits as f64) / ((1u64 << 53) as f64);
    u01 * 2.0 - 1.0
}
