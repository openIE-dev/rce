use competence_catalog::mercury::{
    classify_unify, det_monad, floor_div, floor_mod, inst_ownership, mine_measure,
    parse_hlds_modes, Det, Monad, Ownership, Unify,
};

// Real stage-055 HLDS mode lines from the sibling's t20_multimode dump (compiler-as-oracle).
const FIXTURE: &str = "\
:- mode main(di, uo) is cc_multi.
:- mode app(in, in, in, out) is det.
:- mode app(in, out, out, in) is multi.
:- mode app(in, in, in, in) is semidet.
";

#[test]
fn hlds_oracle_lift_gives_per_mode_procedures() {
    let decls = parse_hlds_modes(FIXTURE);
    assert_eq!(decls.len(), 4);
    let app: Vec<_> = decls.iter().filter(|d| d.name == "app").collect();
    assert_eq!(app.len(), 3, "one clause, three mode procedures");
    assert_eq!(app[0].det, Det::Det);
    assert_eq!(app[1].det, Det::Multi);
    assert_eq!(app[2].det, Det::Semidet);
    assert_eq!(app[0].modes, vec!["in", "in", "in", "out"]);

    // Against the real dump when present (the sibling's measured oracle).
    let p = "/Users/dcharlot/mercury/mercury-translate/work/t20_multimode/hlds/t20_multimode.hlds_dump.055-unique_modes";
    if let Ok(text) = std::fs::read_to_string(p) {
        let real = parse_hlds_modes(&text);
        let rapp: Vec<_> = real.iter().filter(|d| d.name == "app").collect();
        assert_eq!(rapp.len(), 3);
        assert!(rapp.iter().any(|d| d.det == Det::Det));
        assert!(rapp.iter().any(|d| d.det == Det::Multi));
        assert!(rapp.iter().any(|d| d.det == Det::Semidet));
    }
}

#[test]
fn determinism_selects_result_monad() {
    assert_eq!(det_monad(Det::Det), Monad::Value);
    assert_eq!(det_monad(Det::Semidet), Monad::Option);
    assert_eq!(det_monad(Det::Multi), Monad::List);
    assert_eq!(det_monad(Det::Nondet), Monad::List);
    assert_eq!(det_monad(Det::CcMulti), Monad::First);
    assert_eq!(det_monad(Det::CcNondet), Monad::First);
}

#[test]
fn unification_kinds_from_hlds() {
    assert_eq!(classify_unify("% V_1 <= list.[|]/2 (V_2, V_3)"), Some(Unify::Construct));
    assert_eq!(classify_unify("% V_1 => list.[|]/2"), Some(Unify::DeconstructNoFail));
    assert_eq!(classify_unify("% V_1 ?= list.[|]/2"), Some(Unify::DeconstructFail));
    assert_eq!(classify_unify("X := Y"), Some(Unify::Assign));
    assert_eq!(classify_unify("X == Y"), Some(Unify::Test));
}

#[test]
fn unique_modes_map_to_ownership() {
    assert_eq!(inst_ownership("di", false), Ownership::Move);
    assert_eq!(inst_ownership("di", true), Ownership::MutBorrow);
    assert_eq!(inst_ownership("uo", false), Ownership::Move);
    assert_eq!(inst_ownership("ui", false), Ownership::Shared);
    assert_eq!(inst_ownership("in", false), Ownership::Shared);
}

#[test]
fn mercury_div_mod_are_floor_not_truncate() {
    assert_eq!(floor_div(-7, 2), -4);
    assert_eq!(floor_mod(-7, 2), 1);
    // Rust/C truncate: -7/2 = -3, -7%2 = -1 — Mercury diverges there.
    assert_eq!(-7 / 2, -3);
    assert_eq!(-7 % 2, -1);
    assert_eq!(floor_div(7, -2), -4);
    assert_eq!(floor_mod(7, -2), -1);
}

#[test]
fn measure_mining_finds_decreasing_counter() {
    let body = "count_down(N) :- N > 0, io.write(N), count_down(N - 1).";
    assert_eq!(mine_measure(body).as_deref(), Some("N"));
    assert_eq!(mine_measure("loop(X) :- X = 1.").as_deref(), None);
}