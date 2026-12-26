//! A type alias is the type it names (5.1): a parameter whose type is an
//! alias of a channel type makes its function a task function (5.2), so it
//! may send and be spawned; the same function with a non-channel alias is
//! pure and `spawn` of it is W-SPAWN-1.

fn verdict(src: &str) -> Result<(), String> {
    let d = rce_spec_check::check_program(&[("t.rce".into(), src.to_string())], false);
    d[0].1.clone()
}

const TASK: &str = "type Pipe = chan (u64, text)

fn feed(p: Pipe, n: u64)
    for i in 0..n
        p <- (i, \"job\")
    p.close()

fn main()
    let p: Pipe = chan[(u64, text)](2)
    spawn feed(p, 2)
";

#[test]
fn channel_alias_parameter_is_a_task_function() {
    assert_eq!(verdict(TASK), Ok(()));
    let nested = TASK.replace("type Pipe = chan (u64, text)", "type Inner = chan (u64, text)\ntype Pipe = Inner");
    assert_eq!(verdict(&nested), Ok(()));
}

#[test]
fn non_channel_alias_stays_pure() {
    let src = "type Num = u64

fn f(x: Num) -> u64
    return x

fn main()
    spawn f(1)
";
    let e = verdict(src).unwrap_err();
    assert!(e.contains("W-SPAWN-1"), "{e}");
}

#[test]
fn the_parameters_of_an_alias_are_substituted() {
    let src = "type Pair[T] = (T, T)
type Row[T] = List[Pair[T]]
type Swap[A, B] = (B, A)

fn first(p: Pair[i64]) -> i64
    return p.0

fn count(r: Row[text]) -> i64
    return r.len() as i64

fn swap[A, B](p: (A, B)) -> Swap[A, B]
    let (a, b) = p
    return (b, a)

check first((4, 5)) == 4
check count([(\"a\", \"b\")]) == 1
check swap((1, true)) == (true, 1)
";
    assert_eq!(verdict(src), Ok(()));
    let e = verdict(&src.replace("first((4, 5)) == 4", "first((\"a\", \"b\")) == 4")).unwrap_err();
    assert!(e.contains("W-TY-1"), "{e}");
}

#[test]
fn the_width_an_alias_is_given_is_the_width_that_traps() {
    let src = "type Same[T] = T

fn next(x: Same[u8]) -> Same[u8]
    return x + 1

check next(254) == 255
";
    assert_eq!(verdict(src), Ok(()));
    assert!(verdict(&src.replace("next(254) == 255", "next(255) == 0")).is_err());
}

#[test]
fn a_type_takes_as_many_arguments_as_it_has_parameters() {
    for (decl, used) in [
        ("type Num = i64", "Num[text]"),
        ("type Pair[T] = (T, T)", "Pair"),
        ("type Pair[T] = (T, T)", "Pair[i64, i64]"),
        ("struct S[T]\n    x: T", "S[i64, i64]"),
        ("struct S[T]\n    x: T", "S"),
        ("struct S\n    x: i64", "S[i64]"),
        ("kind K[T]\n    One(x: T)\n    No", "K[i64, text]"),
    ] {
        let e = verdict(&format!("{decl}\n\nfn f(_s: {used}) -> i64\n    return 1\n")).expect_err(used);
        assert!(e.contains("W-TY-1") && e.contains("type arguments"), "{used}: {e}");
    }
}

#[test]
fn an_alias_of_an_unknown_type_requires_change_where_it_is_declared() {
    for t in ["Nope", "List[Nope]", "List[T]"] {
        let e = verdict(&format!("type A = {t}\n\nfn f() -> i64\n    return 1\n")).unwrap_err();
        assert!(e.contains("line 1: W-NAME-1"), "{e}");
    }
}
