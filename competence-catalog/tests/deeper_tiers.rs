use competence_catalog::compiler::{Arch, Target};
use competence_catalog::kernel::compile_expr_stats;
use competence_catalog::lift::lift_expr;
use competence_catalog::program::{eval_expr_env, Env};
use competence_catalog::symbolic::symbolically_equivalent;

fn arm() -> Target { Target { arch: Arch::Arm64, has_fma: true } }

fn probe() -> Env {
    let mut e = Env::new();
    e.insert("a".into(), 2);
    e.insert("b".into(), 3);
    e.insert("c".into(), 4);
    e
}

#[test]
fn rational_fragment_unbounded_equivalence() {
    // Division identities decided for ALL inputs (where defined), no testing.
    assert_eq!(symbolically_equivalent("(a+b)/c", "a/c+b/c"), Some(true));
    assert_eq!(symbolically_equivalent("a/b", "(a*c)/(b*c)"), Some(true));
    assert_eq!(symbolically_equivalent("(a*a-b*b)/(a-b)", "a+b"), Some(true));
    assert_eq!(symbolically_equivalent("a/b", "b/a"), Some(false));
    // Polynomial fragment still decided.
    assert_eq!(symbolically_equivalent("(a+b)*(a-b)", "a*a-b*b"), Some(true));
    // Outside the rational fragment -> None (bounded fallback).
    assert_eq!(symbolically_equivalent("sin(a+b)", "sin(a+b)"), None);
}

const EXPRS: &[&str] = &[
    "a+(b+(c+(a+(b+c))))",
    "a*(b*(c*(a*(b*c))))",
    "(a+b)*(c+(a+b))",
    "a+(b*c)+(c+(a*b))",
];

#[test]
fn sethi_ullman_reduces_register_pressure() {
    let mut strict = 0;
    for s in EXPRS {
        let e = lift_expr(s).unwrap();
        let base = compile_expr_stats(&e, &arm(), false).unwrap();
        let su = compile_expr_stats(&e, &arm(), true).unwrap();
        assert!(su.1 <= base.1, "pressure must not grow: {s}");
        if su.1 < base.1 { strict += 1; }
    }
    assert!(strict > 0, "Sethi-Ullman should strictly reduce pressure on a right-heavy tree");
}

#[test]
fn dag_global_regalloc_beats_tree_bound() {
    use competence_catalog::opt::{dag_peak, linear_scan_spills, tree_pressure};
    let e = lift_expr("((a+b)+(a+b))*((a+b)+(a+b))").unwrap();
    let tp = tree_pressure(&e);
    let dp = dag_peak(&e);
    assert!(dp < tp, "DAG sharing must beat the tree bound: {dp} < {tp}");
    assert_eq!(linear_scan_spills(&e, dp), 0, "budget = peak live -> no spills");
    assert!(linear_scan_spills(&e, dp - 1) > 0, "tighter budget spills");
}

#[test]
fn graph_coloring_allocation_and_list_schedule() {
    use competence_catalog::opt::{chromatic, dag_peak, dag_size, graph_color_spills, list_schedule};
    let e = lift_expr("((a+b)+(a+b))*((a+b)+(a+b))").unwrap();
    // Interval live-range graphs are perfect: chromatic number = peak live.
    assert_eq!(chromatic(&e), dag_peak(&e));
    assert_eq!(graph_color_spills(&e, dag_peak(&e)), 0, "K = chromatic -> no spills");
    assert!(graph_color_spills(&e, dag_peak(&e) - 1) > 0, "tighter budget spills");
    // List schedule is a valid topological permutation of the DAG nodes.
    let order = list_schedule(&e);
    assert_eq!(order.len(), dag_size(&e));
    let mut sorted = order.clone();
    sorted.sort();
    assert_eq!(sorted, (0..dag_size(&e)).collect::<Vec<_>>());
}

#[test]
fn undecidable_general_case_handled_by_bounded_fallback() {
    use competence_catalog::symbolic::{equivalent, fragment_of};
    // Decidable fragments route to symbolic (all-inputs).
    assert_eq!(fragment_of("a+b"), Some("polynomial"));
    assert_eq!(fragment_of("a/b"), Some("rational"));
    assert_eq!(fragment_of("exp(a+b)"), Some("explog"));
    assert_eq!(fragment_of("sin(a)*sin(a)+cos(a)*cos(a)"), Some("trig"));
    // General transcendental (nested exp(sin)) is outside every decidable fragment (Richardson).
    assert_eq!(fragment_of("exp(sin(a))"), None);
    // Handled by bounded sampling (finite, labelled), not claimed as all-inputs.
    assert_eq!(equivalent("exp(sin(a))", "exp(sin(a))"), Some((true, "bounded")));
    assert_eq!(equivalent("exp(sin(a))", "exp(cos(a))"), Some((false, "bounded")));
    // Symbolic still wins where a decidable fragment applies.
    assert_eq!(equivalent("sin(a)*sin(a)+cos(a)*cos(a)", "1"), Some((true, "symbolic")));
}

#[test]
fn latency_scheduler_and_modulo_bound() {
    use competence_catalog::opt::{dag_size, latency_schedule, list_schedule, modulo_mii, schedule_makespan};
    let e = lift_expr("a*(b*(c*(a*(b*c))))").unwrap();
    let lat = latency_schedule(&e);
    let naive: Vec<usize> = (0..dag_size(&e)).collect();
    // Calibrated latency-aware scheduling must not be worse than naive or height-only order.
    assert!(schedule_makespan(&e, &lat) <= schedule_makespan(&e, &naive));
    assert!(schedule_makespan(&e, &lat) <= schedule_makespan(&e, &list_schedule(&e)));
    // Modulo MII = max(resource bound, recurrence bound).
    assert_eq!(modulo_mii(10, 2, 1), 5);
    assert_eq!(modulo_mii(3, 2, 4), 4);
}

#[test]
fn trig_tan_half_angle_fragment() {
    // sin^2+cos^2 = 1 and the tan half-angle identity, decided for all inputs (where defined).
    assert_eq!(symbolically_equivalent("sin(a)*sin(a)+cos(a)*cos(a)", "1"), Some(true));
    assert_eq!(symbolically_equivalent("(1-cos(a))/sin(a)", "sin(a)/(1+cos(a))"), Some(true));
    assert_eq!(symbolically_equivalent("sin(a)", "cos(a)"), Some(false));
}

#[test]
fn transcendental_fragment_unbounded_equivalence() {
    // exp-homomorphism + exp/log cancellation, decided for all inputs (where defined).
    assert_eq!(symbolically_equivalent("exp(a+b)", "exp(a)*exp(b)"), Some(true));
    assert_eq!(symbolically_equivalent("exp(a)*exp(b)", "exp(a+b)"), Some(true));
    assert_eq!(symbolically_equivalent("log(exp(a))", "a"), Some(true));
    assert_eq!(symbolically_equivalent("exp(a)*exp(b)", "exp(a*b)"), Some(false));
    // Outside the fragment -> None (bounded fallback).
    assert_eq!(symbolically_equivalent("sin(a+b)", "sin(a+b)"), None);
}

#[cfg(target_arch = "aarch64")]
#[test]
fn sethi_ullman_meaning_on_silicon() {
    use competence_catalog::assembler::assemble;
    let dir = std::env::temp_dir();
    let mut ran = 0;
    for (i, s) in EXPRS.iter().enumerate() {
        let e = lift_expr(s).unwrap();
        let want = eval_expr_env(&e, &probe()).unwrap();
        let (asm, _) = compile_expr_stats(&e, &arm(), true).unwrap();
        let bytes = assemble(&asm).unwrap();
        assert!(!bytes.is_empty());
        let sf = dir.join(format!("rce_su_{i}.s"));
        let cf = dir.join(format!("rce_su_{i}.c"));
        let bin = dir.join(format!("rce_su_{i}"));
        std::fs::write(&sf, format!(".globl _rce\n_rce:\n{asm}\n")).unwrap();
        std::fs::write(&cf, "#include <stdio.h>\nextern long rce(long,long,long);\nint main(){printf(\"%ld\\n\", rce(2,3,4));return 0;}\n").unwrap();
        let ok = std::process::Command::new("clang")
            .args([sf.to_str().unwrap(), cf.to_str().unwrap(), "-o", bin.to_str().unwrap()])
            .output().map(|o| o.status.success()).unwrap_or(false);
        if !ok { continue; }
        let out = std::process::Command::new(&bin).output().unwrap();
        let got: i128 = String::from_utf8_lossy(&out.stdout).trim().parse().unwrap_or(-999);
        assert_eq!(got, want, "su silicon: {s}");
        ran += 1;
    }
    assert!(ran > 0, "expected clang on the dev host");
}