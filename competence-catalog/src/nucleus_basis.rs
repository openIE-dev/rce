//! Bridge between RCE `Form` / `Stmt` (`competence-catalog`) and the 64-Element Minimum Basis
//! Nucleus (`N64`, `openIE-dev/universal-coding-basis` `v0.8.0`).
//!
//! Every checked RCE `Form` projects deterministically onto:
//! 1. An exact `64`-bit `NucleusFootprint` (`8` settled CS strata x `8` irreducible basis elements).
//! 2. Single-cycle `VC3` commutation (`effect_axes_disjoint` across `S0..S7`, `T0..T7`, `E0..E7`).
//! 3. Deterministic `10,240`-bit (`160 x u64`) JouleDB Amorphic VSA hologram.
//! 4. Dual generative (`6`-language projections + `3-ISA` `ucb-omni`) and diagnostic (`UCB-DEF-*`
//!    unprompted `SWE-sweep` defect obligations + `512/512` `Spec != Impl` mutant-kill crucible).

use rce_spec_check::ast::Expr;
use serde::{Deserialize, Serialize};
use ucb_core::{
    canonical_molecules, canonical_nucleus_atoms, lift_source_to_nucleus, molecules_union_footprint,
    LiftedBasisReport, NucleusAtom, NucleusFootprint, NucleusStratum,
};
use ucb_crucible::{run_full_crucible, CrucibleSummaryReport};
use ucb_kepler::{run_kepler_benchmark, KeplerBenchmarkScorecard};
use ucb_omni::{run_omni_compiler_benchmark, OmniBenchmarkScorecard};
use ucb_sweep::{sweep_repository_unprompted, RepoFile, RepoSweepReport};

use crate::lut_emit::Stmt;

fn expr_bits(e: &Expr) -> NucleusFootprint {
    let mut fp = NucleusFootprint::empty();
    match e {
        Expr::Int(_, _) => {
            fp = fp.union(NucleusFootprint::from_bit(3)); // V3 BoundedScalar
        }
        Expr::Name(_, _) => {
            fp = fp.union(NucleusFootprint::from_bit(6)); // V6 PositionalBinding (De Bruijn)
        }
        Expr::Neg(inner, _) => {
            fp = fp
                .union(NucleusFootprint::from_bit(3))
                .union(expr_bits(inner));
        }
        Expr::Bin(op, lhs, rhs, _) => {
            fp = fp.union(expr_bits(lhs)).union(expr_bits(rhs));
            match op.as_str() {
                "&&" | "||" => {
                    fp = fp.union(NucleusFootprint::from_bit(12)); // C4 ShortCircuitGuard
                }
                "/" | "%" => {
                    fp = fp
                        .union(NucleusFootprint::from_bit(5)) // V5 RefinedPredicate (non-zero divisor)
                        .union(NucleusFootprint::from_bit(56)); // G0 SpecImplIsolation
                }
                "==" | "!=" | "<" | ">" | "<=" | ">=" => {
                    fp = fp.union(NucleusFootprint::from_bit(5)); // V5 RefinedPredicate
                }
                _ => {
                    fp = fp.union(NucleusFootprint::from_bit(3)); // V3 BoundedScalar
                }
            }
        }
        _ => {
            fp = fp.union(NucleusFootprint::from_bit(0)); // V0 UnitVoidBottom
        }
    }
    fp
}

/// Deterministically map any canonical RCE `Stmt` onto its `64`-bit `N64` `NucleusFootprint`.
pub fn stmt_to_n64_footprint(stmt: &Stmt) -> NucleusFootprint {
    let mut fp = NucleusFootprint::from_bit(56) // G0 SpecImplIsolation
        .union(NucleusFootprint::from_bit(62)); // G6 ReplayDeterminism
    walk_stmt_bits(stmt, &mut fp);
    fp
}

fn walk_stmt_bits(stmt: &Stmt, fp: &mut NucleusFootprint) {
    match stmt {
        Stmt::Let(_, e) => {
            *fp = fp
                .union(NucleusFootprint::from_bit(6)) // V6 PositionalBinding
                .union(NucleusFootprint::from_bit(16)) // S0 PureValueSnapshot
                .union(expr_bits(e));
        }
        Stmt::Assign(_, e) => {
            *fp = fp
                .union(NucleusFootprint::from_bit(17)) // S1 ExclusiveMutBorrow
                .union(NucleusFootprint::from_bit(23)) // S7 TransactionalTransition
                .union(expr_bits(e));
        }
        Stmt::Return(e) => {
            *fp = fp
                .union(NucleusFootprint::from_bit(48)) // M0 PrePostContract
                .union(expr_bits(e));
        }
        Stmt::If(cond, then_b, else_b) => {
            *fp = fp
                .union(NucleusFootprint::from_bit(9)) // C1 TotalBranch
                .union(expr_bits(cond));
            walk_stmt_bits(then_b, fp);
            walk_stmt_bits(else_b, fp);
        }
        Stmt::While(cond, body) => {
            *fp = fp
                .union(NucleusFootprint::from_bit(11)) // C3 MeasuredLoop
                .union(NucleusFootprint::from_bit(44)) // E4 ResourceQuotaFuel
                .union(expr_bits(cond));
            walk_stmt_bits(body, fp);
        }
        Stmt::For(_, lo, hi, body) => {
            *fp = fp
                .union(NucleusFootprint::from_bit(10)) // C2 BoundedFold
                .union(NucleusFootprint::from_bit(19)) // S3 IndexedSliceBounds
                .union(expr_bits(lo))
                .union(expr_bits(hi));
            walk_stmt_bits(body, fp);
        }
        Stmt::Import(_) => {
            *fp = fp
                .union(NucleusFootprint::from_bit(40)) // E0 ExplicitCapability
                .union(NucleusFootprint::from_bit(52)); // M4 DependencyInversion
        }
        Stmt::TypeDef(_) | Stmt::GenericType(_, _) => {
            *fp = fp
                .union(NucleusFootprint::from_bit(1)) // V1 ProductRecord
                .union(NucleusFootprint::from_bit(5)); // V5 RefinedPredicate
        }
        Stmt::Match(scrut, arms) => {
            *fp = fp
                .union(NucleusFootprint::from_bit(2)) // V2 SumVariant
                .union(NucleusFootprint::from_bit(15)) // C7 DispatchTable
                .union(expr_bits(scrut));
            for (_, arm_stmt) in arms {
                walk_stmt_bits(arm_stmt, fp);
            }
        }
        Stmt::LetFn(_, _, body) | Stmt::GenericFn(_, _, _, body) => {
            *fp = fp
                .union(NucleusFootprint::from_bit(51)) // M3 ApiSurfaceMinimality
                .union(NucleusFootprint::from_bit(48)); // M0 PrePostContract
            walk_stmt_bits(body, fp);
        }
        Stmt::Call(_, args) | Stmt::LetCall(_, _, args) => {
            *fp = fp.union(NucleusFootprint::from_bit(51)); // M3 ApiSurfaceMinimality
            for a in args {
                *fp = fp.union(expr_bits(a));
            }
        }
        Stmt::AsyncFn(_, _, body) => {
            *fp = fp
                .union(NucleusFootprint::from_bit(33)) // T1 BoundedChannel
                .union(NucleusFootprint::from_bit(38)); // T6 CancellationDeadline
            walk_stmt_bits(body, fp);
        }
        Stmt::Await(inner) => {
            *fp = fp
                .union(NucleusFootprint::from_bit(36)) // T4 LogicalCausality
                .union(NucleusFootprint::from_bit(38)); // T6 CancellationDeadline
            walk_stmt_bits(inner, fp);
        }
        Stmt::AwaitEvent(_) => {
            *fp = fp
                .union(NucleusFootprint::from_bit(33)) // T1 BoundedChannel
                .union(NucleusFootprint::from_bit(54)); // M6 ObservabilityReceipt
        }
        Stmt::Attribute(_) => {
            *fp = fp.union(NucleusFootprint::from_bit(54)); // M6 ObservabilityReceipt
        }
        Stmt::Macro(_, args) => {
            *fp = fp.union(NucleusFootprint::from_bit(30)); // R6 TreeStructuralRewrite
            for a in args {
                *fp = fp.union(expr_bits(a));
            }
        }
        Stmt::Seq(items) => {
            *fp = fp.union(NucleusFootprint::from_bit(8)); // C0 SeqCompose
            for s in items {
                walk_stmt_bits(s, fp);
            }
        }
    }
}

/// Complete RCE + `N64` basis synthesis report for a source file or module.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RceNucleusBridgeReport {
    pub footprint_hex: String,
    pub basis_rank: u32,
    pub active_symbols: Vec<String>,
    pub active_strata: Vec<String>,
    pub matching_molecules: Vec<String>,
    pub hologram_digest_hex16: String,
    pub lifted_basis: LiftedBasisReport,
    pub sweep_report: RepoSweepReport,
}

/// Decompose source text through `ucb-core` (`N64`) + `ucb-sweep` (`SWE-sweep`), returning its
/// canonical `u64` coordinate, active CS strata, matched canonical molecules, and defect obligations.
pub fn decompose_source_with_rce_and_n64(
    rel_path: &str,
    source: &str,
    lang_hint: Option<&str>,
) -> RceNucleusBridgeReport {
    let lifted = lift_source_to_nucleus(source, lang_hint);
    let fp = NucleusFootprint(lifted.footprint_u64);
    let holo = fp.to_jouledb_hologram_10k();
    let holo_xor = holo.iter().fold(0u64, |acc, &w| acc ^ w.rotate_left(7));

    let mut active_strata = Vec::new();
    for st in NucleusStratum::ALL {
        let base = st.index() * 8;
        let has_any = (0..8).any(|off| fp.contains(base + off));
        if has_any {
            active_strata.push(st.title().to_string());
        }
    }

    let matching_molecules: Vec<String> = canonical_molecules()
        .into_iter()
        .filter(|m| NucleusFootprint(m.footprint_u64).intersect(fp).basis_rank() >= 2)
        .map(|m| format!("{} ({})", m.id, m.title))
        .collect();

    let sweep = sweep_repository_unprompted(&[RepoFile {
        path: rel_path.to_string(),
        content: source.to_string(),
    }]);

    RceNucleusBridgeReport {
        footprint_hex: fp.to_hex16(),
        basis_rank: fp.basis_rank(),
        active_symbols: fp.active_symbols().into_iter().map(String::from).collect(),
        active_strata,
        matching_molecules,
        hologram_digest_hex16: format!("0x{holo_xor:016x}"),
        lifted_basis: lifted,
        sweep_report: sweep,
    }
}

/// Run the core `N64` verification suite inside `competence-catalog` (`ucb-core` + `ucb-crucible`
/// + `ucb-kepler` + `ucb-omni`).
pub fn verify_rce_n64_substrate() -> (
    Vec<NucleusAtom>,
    CrucibleSummaryReport,
    KeplerBenchmarkScorecard,
    OmniBenchmarkScorecard,
    bool,
) {
    let atoms = canonical_nucleus_atoms();
    let (_, crucible) = run_full_crucible();
    let kepler = run_kepler_benchmark();
    let omni = run_omni_compiler_benchmark();
    let union = molecules_union_footprint();
    let ok = atoms.len() == 64
        && union.0 == u64::MAX
        && crucible.total_mutants_survived == 0
        && kepler.secded_silent_corruptions == 0
        && omni.native_3isa_divergences == 0;
    (atoms, crucible, kepler, omni, ok)
}

#[cfg(test)]
mod tests {
    use rce_spec_check::ast::Expr;

    use super::*;

    #[test]
    fn rce_stmt_maps_onto_orthogonal_n64_bits_and_commutation() {
        let pure_branch = Stmt::If(
            Expr::Bin(
                "<".into(),
                Box::new(Expr::Name("x".into(), 0)),
                Box::new(Expr::Int(0, 0)),
                0,
            ),
            Box::new(Stmt::Return(Expr::Int(0, 0))),
            Box::new(Stmt::Return(Expr::Name("x".into(), 0))),
        );
        let fp_pure = stmt_to_n64_footprint(&pure_branch);
        assert!(fp_pure.contains(9)); // C1 TotalBranch
        assert!(fp_pure.contains(48)); // M0 PrePostContract
        assert!(fp_pure.contains(56)); // G0 SpecImplIsolation
        assert!(fp_pure.effect_axes_disjoint(fp_pure));

        let mutating = Stmt::Assign("counter".into(), Expr::Int(1, 0));
        let fp_mut = stmt_to_n64_footprint(&mutating);
        assert!(fp_mut.contains(17)); // S1 ExclusiveMutBorrow
        assert!(!fp_mut.effect_axes_disjoint(fp_mut));
    }

    #[test]
    fn rce_n64_substrate_and_source_decomposition_pass() {
        let (atoms, crucible, kepler, omni, ok) = verify_rce_n64_substrate();
        assert!(ok);
        assert_eq!(atoms.len(), 64);
        assert_eq!(crucible.total_mutants_killed, 512);
        assert_eq!(kepler.lut6_bank_exact_bytes, 4096);
        assert_eq!(omni.native_3isa_executions_tested, 240);

        let rep = decompose_source_with_rce_and_n64(
            "src/ledger.rs",
            "pub fn settle(units: i64) -> Result<i64, &'static str> { if units < 0 { return Err(\"neg\"); } Ok(units * 12) }",
            Some("rust"),
        );
        assert!(rep.basis_rank >= 2);
        assert!(!rep.active_symbols.is_empty());
    }
}
