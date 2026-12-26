//! Ownership kinds (spec 5.5): a struct or kind is Copy when all its parts are
//! and its size is fixed. A type that holds itself has no fixed size, so it is
//! Move, whatever its other parts are.

fn verdict(src: &str) -> Result<(), String> {
    let d = rce_spec_check::check_program(&[("t.rce".into(), src.to_string())], false);
    d[0].1.clone()
}

/// A program that uses the value `made` of type `ty` twice.
fn twice(types: &str, ty: &str, made: &str) -> String {
    format!("{types}\nfn eat(_x: {ty}) -> i64 = 1\n\nfn main()\n    let a: {ty} = {made}\n    emit eat(a) + eat(a)\n")
}

fn copies(types: &str, ty: &str, made: &str) {
    assert_eq!(verdict(&twice(types, ty, made)), Ok(()));
}

fn moves(types: &str, ty: &str, made: &str) {
    let e = verdict(&twice(types, ty, made)).expect_err("the second use requires change");
    assert!(e.contains("W-OWN-1"), "{e}");
}

#[test]
fn numbers_all_the_way_down_copy() {
    copies("struct P\n    x: i64\n    y: f64\n", "P", "P(x: 1, y: 2.0)");
    copies("struct P\n    x: f32\n", "P", "P(x: 1.5 as f32)");
    copies("struct P\n    x: i64\n\nstruct Q\n    a: P\n    b: P\n", "Q", "Q(a: P(x: 1), b: P(x: 2))");
    copies("kind K\n    One(v: i64)\n    Two\n", "K", "One(3)");
}

#[test]
fn a_kind_that_holds_itself_moves() {
    moves("kind Tree\n    Leaf(v: i64)\n    Fork(left: Tree, right: Tree)\n", "Tree", "Fork(Leaf(1), Leaf(2))");
    moves("kind Chain\n    End\n    Link(v: i64, next: Chain)\n", "Chain", "Link(1, End)");
    moves("kind Tree\n    Leaf(v: text)\n    Fork(left: Tree, right: Tree)\n", "Tree", "Leaf(\"a\")");
}

#[test]
fn kinds_that_hold_each_other_move() {
    moves("kind A\n    Stop\n    Go(b: B)\n\nkind B\n    Back(a: A)\n", "A", "Go(Back(Stop))");
    moves("kind A\n    Stop\n    Go(p: (i64, A))\n", "A", "Go((1, Stop))");
    moves("struct Pair\n    a: Tree\n\nkind Tree\n    Leaf(v: i64)\n    Fork(t: Pair)\n", "Pair", "Pair(a: Leaf(1))");
}

#[test]
fn an_alias_that_leads_back_to_itself_requires_change() {
    for types in ["type A = A\n", "type A = List[A]\n", "type A = (i64, A)\n", "type A = fn(A) -> i64\n", "type A = B\n\ntype B = A\n", "type A = B\n\ntype B = C\n\ntype C = List[B]\n"] {
        for src in [format!("{types}\nfn main()\n    emit 1\n"), twice(types, "A", "[]")] {
            let e = verdict(&src).expect_err("requires change");
            assert!(e.contains("W-TY-1") && e.contains("leads back to itself"), "{types}: {e}");
        }
    }
}

#[test]
fn an_alias_of_a_type_that_holds_itself_complies() {
    let types = "type T = Tree\n\nkind Tree\n    Leaf(v: i64)\n    Fork(all: List[T])\n";
    moves(types, "T", "Leaf(1)");
}

#[test]
fn structs_that_hold_only_themselves_do_not_stop_the_checker() {
    for types in ["struct A\n    a: A\n", "struct A\n    a: B\n\nstruct B\n    a: A\n"] {
        assert_eq!(verdict(&format!("{types}\nfn same(x: &A) -> bool = x == x\n")), Ok(()));
    }
}
