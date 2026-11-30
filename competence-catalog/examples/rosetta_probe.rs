//! Print the measured external-corpus (Rosetta Code + 24-snippet Polyglot) lift coverage and holdout hit-rate.

use competence_catalog::rosetta;

fn main() {
    println!("real-corpus lift coverage (Rosetta Code, verbatim):");
    for (task, variant, src) in rosetta::CORPUS {
        println!("  {:10} {:18} lift_ok={}", task, variant, rosetta::lift_ok(src));
    }
    let (l, t) = rosetta::lift_coverage();
    println!("lift_coverage = {l}/{t}");
    let (h, n) = rosetta::external_holdout();
    println!("external_holdout (admitted gcd+factorial+parity+modpow; requests all 8 real snippets) = {h}/{n}");
    let (pl, pt) = rosetta::polyglot_lift_coverage();
    let (ph, pn) = rosetta::polyglot_cross_language_holdout();
    println!("polyglot_lift_coverage (Python + Rust + C, 12 algorithms) = {pl}/{pt}");
    println!("polyglot_cross_language_holdout (10 admitted tasks, 2 novel held-out) = {ph}/{pn}");
}
