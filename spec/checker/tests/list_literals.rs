//! A list literal (spec 5.4) whose elements are list literals of different lengths is a list of lists: two lengths
//! share no array type, so each element is a `List`.

fn verdict(src: &str) -> Result<(), String> {
    let d = rce_spec_check::check_program(&[("t.rce".into(), src.to_string())], false);
    d[0].1.clone()
}

#[test]
fn literals_of_different_lengths_are_lists() {
    for (ty, made) in [
        ("List[List[i64]]", "[[0], [], [2, 3]]"),
        ("List[List[f64]]", "[[], [2.5]]"),
        ("List[List[i64?]]", "[[none], [some(1), none]]"),
        ("List[List[List[i64]]]", "[[[1], [2, 3]], [], [[]]]"),
        ("Map[text, List[text]]", r#"{"a": [], "b": ["x", "y"]}"#),
    ] {
        assert_eq!(verdict(&format!("fn made() -> {ty} = {made}\n\nfn main()\n    let x = {made}\n    emit x == made()\n")), Ok(()), "{made}");
    }
}

#[test]
fn elements_of_different_types_still_require_change() {
    for made in ["[[1], [\"a\", \"b\"]]", "[[1], 2]", "[2, [1]]", "[[1], [[2], [3]]]"] {
        let e = verdict(&format!("fn main()\n    emit {made}.len()\n")).expect_err(made);
        assert!(e.contains("W-TY"), "{made}: {e}");
    }
}
