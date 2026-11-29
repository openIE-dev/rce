use competence_catalog::fullsynth::scale_report;
use competence_catalog::lift::lift_expr;

#[test]
fn synthesis_scale_compresses_and_reuses() {
    // A corpus with repeated closed substructure (2+3): library learning must compress it.
    let srcs = [
        "(2+3)*(2+3)", "(2+3)+(2+3)", "(2+3)*4", "5+(2+3)", "(2+3)-1", "(2+3)*(2+3)+0",
    ];
    let corpus: Vec<_> = srcs.iter().map(|s| lift_expr(s).unwrap()).collect();

    let goals = [("25", 25), ("(2+3)*5", 25), ("0", 1), ("7", 7)];
    let owned: Vec<String> = (0..100).map(|i| format!("t{i}")).collect();
    let tasks: Vec<String> = (0..60).map(|i| format!("t{i}")).collect();
    let checkpoints = [10, 40, 80, 100];

    let r = scale_report(&corpus, &goals, &owned, &tasks, &checkpoints, 8, 3);

    assert!(r.library_size > 0, "library should learn the repeated abstraction");
    assert!(r.compressed_len < r.orig_len, "library must shrink description length");
    assert!(r.solved > 0 && r.solved <= r.goals, "gate-verified synthesis succeeds on some goals");

    // Law-of-Coding falsifier: as owned competence grows, hit-rate rises and cost/act falls.
    let first = r.reuse.first().unwrap();
    let last = r.reuse.last().unwrap();
    assert!(last.1 >= first.1, "hit-rate non-decreasing");
    assert!(last.2 < first.2, "cost/act must fall with reuse");
}