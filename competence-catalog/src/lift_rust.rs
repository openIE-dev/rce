//! Real-language lift (Rust subset): source statements -> Form (Stmt), deterministic, no model.
//! Covers let / assign / return / if-else / fn / call with a Pratt expression parser. This is the
//! lift-table seed for a real surface; emission (LUT) is the inverse, so lift+emit round-trips and
//! the replay gate verifies the lifted Form. Scales to other surfaces the same way emission does.

use rce_spec_check::ast::Expr;

use crate::lut_emit::Stmt;

#[derive(Clone, Debug, PartialEq)]
enum T {
    Int(i128),
    Str(String),
    Id(String),
    Op(String),
    LP,
    RP,
    LB,
    RB,
    LBrack,
    RBrack,
    Comma,
    Semi,
    Eq,
}

fn lex(s: &str) -> Result<Vec<T>, String> {
    let ch: Vec<char> = s.chars().collect();
    let mut t = Vec::new();
    let mut i = 0;
    while i < ch.len() {
        let c = ch[i];
        match c {
            ' ' | '\t' | '\n' | '\r' => i += 1,
            '(' => { t.push(T::LP); i += 1; }
            ')' => { t.push(T::RP); i += 1; }
            '{' => { t.push(T::LB); i += 1; }
            '}' => { t.push(T::RB); i += 1; }
            '[' => { t.push(T::LBrack); i += 1; }
            ']' => { t.push(T::RBrack); i += 1; }
            ',' => { t.push(T::Comma); i += 1; }
            ';' => { t.push(T::Semi); i += 1; }
            '"' => {
                i += 1;
                let mut s = String::new();
                while i < ch.len() && ch[i] != '"' {
                    if ch[i] == '\\' && i + 1 < ch.len() {
                        i += 1;
                        s.push(match ch[i] { 'n' => '\n', 't' => '\t', 'r' => '\r', '\\' => '\\', '"' => '"', o => o });
                    } else { s.push(ch[i]); }
                    i += 1;
                }
                if i >= ch.len() { return Err("unterminated string".into()); }
                i += 1;
                t.push(T::Str(s));
            }
            '0'..='9' => {
                let mut n = String::new();
                while i < ch.len() && ch[i].is_ascii_digit() { n.push(ch[i]); i += 1; }
                t.push(T::Int(n.parse().map_err(|_| "bad int".to_string())?));
            }
            'a'..='z' | 'A'..='Z' | '_' => {
                let mut id = String::new();
                while i < ch.len() && (ch[i].is_alphanumeric() || ch[i] == '_') { id.push(ch[i]); i += 1; }
                t.push(T::Id(id));
            }
            '=' | '!' | '<' | '>' | '&' | '|' => {
                let two: String = ch[i..(i + 2).min(ch.len())].iter().collect();
                if matches!(two.as_str(), "==" | "!=" | "<=" | ">=" | "&&" | "||") { t.push(T::Op(two)); i += 2; }
                else if c == '=' { t.push(T::Eq); i += 1; }
                else if c == '<' || c == '>' { t.push(T::Op(c.to_string())); i += 1; }
                else { return Err(format!("unexpected {c}")); }
            }
            '+' | '*' | '/' | '%' | ':' => { t.push(T::Op(c.to_string())); i += 1; }
            '-' => {
                if i + 1 < ch.len() && ch[i + 1] == '>' {
                    t.push(T::Op("->".into()));
                    i += 2;
                } else {
                    t.push(T::Op("-".into()));
                    i += 1;
                }
            }
            _ => return Err(format!("unexpected char {c}")),
        }
    }
    Ok(t)
}

const TYPES: &[&str] = &["int", "float", "double", "char", "void", "long", "short", "unsigned",
    "signed", "const", "static", "auto", "register", "bool", "i32", "i64", "i128", "u32", "u64", "usize", "isize", "f32", "f64"];

fn prec(op: &str) -> u8 {
    match op {
        "||" => 1, "&&" => 2,
        "==" | "!=" | "<" | ">" | "<=" | ">=" => 3,
        "+" | "-" => 4, "*" | "/" | "%" => 5,
        _ => 0,
    }
}

struct P { t: Vec<T>, i: usize }

impl P {
    fn peek(&self) -> Option<&T> { self.t.get(self.i) }
    fn next(&mut self) -> Option<T> { let x = self.t.get(self.i).cloned(); self.i += 1; x }
    fn eat(&mut self, w: &T) -> bool { if self.peek() == Some(w) { self.i += 1; true } else { false } }
    fn expect(&mut self, w: &T) -> Result<(), String> { if self.eat(w) { Ok(()) } else { Err(format!("expected {w:?}")) } }
    fn skip_types(&mut self) -> bool {
        let mut any = false;
        while let Some(T::Id(w)) = self.peek().cloned() {
            if TYPES.contains(&w.as_str()) { self.next(); any = true; } else { break; }
        }
        any
    }

    fn expr(&mut self, min: u8) -> Result<Expr, String> {
        let mut lhs = self.primary()?;
        // postfix indexing: a[i]
        while matches!(self.peek(), Some(T::LBrack)) {
            self.next();
            let idx = self.expr(1)?;
            self.expect(&T::RBrack)?;
            lhs = Expr::Index(Box::new(lhs), vec![idx], 0);
        }
        while let Some(T::Op(o)) = self.peek().cloned() {
            let p = prec(&o);
            if p < min || p == 0 { break; }
            self.next();
            let rhs = self.expr(p + 1)?;
            lhs = Expr::Bin(o, Box::new(lhs), Box::new(rhs), 0);
        }
        Ok(lhs)
    }

    fn primary(&mut self) -> Result<Expr, String> {
        match self.next() {
            Some(T::Int(n)) => Ok(Expr::Int(n, 0)),
            Some(T::Str(s)) => Ok(Expr::Str(s, 0)),
            Some(T::LBrack) => {
                let mut v = Vec::new();
                if !matches!(self.peek(), Some(T::RBrack)) {
                    loop { v.push(self.expr(1)?); if !self.eat(&T::Comma) { break; } }
                }
                self.expect(&T::RBrack)?;
                Ok(Expr::List(v, 0))
            }
            Some(T::Op(o)) if o == "-" => Ok(Expr::Neg(Box::new(self.expr(6)?), 0)),
            Some(T::Id(id)) => {
                if id == "true" { return Ok(Expr::Bool(true, 0)); }
                if id == "false" { return Ok(Expr::Bool(false, 0)); }
                if self.eat(&T::LP) {
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(T::RP)) {
                        loop {
                            args.push(self.expr(1)?);
                            if !self.eat(&T::Comma) { break; }
                        }
                    }
                    self.expect(&T::RP)?;
                    // A call in expression position is represented as a named read of its result;
                    // statement-level calls are handled in stmt(). Keep as Name for expression use.
                    let _ = args;
                    return Ok(Expr::Name(id, 0));
                }
                Ok(Expr::Name(id, 0))
            }
            Some(T::LP) => { let e = self.expr(1)?; self.expect(&T::RP)?; Ok(e) }
            _ => Err("expected primary".into()),
        }
    }

    fn block(&mut self) -> Result<Stmt, String> {
        self.expect(&T::LB)?;
        let mut v = Vec::new();
        while !matches!(self.peek(), Some(T::RB)) {
            v.push(self.stmt()?);
        }
        self.expect(&T::RB)?;
        Ok(if v.len() == 1 { v.pop().unwrap() } else { Stmt::Seq(v) })
    }

    fn stmt(&mut self) -> Result<Stmt, String> {
        if matches!(self.peek(), Some(T::Id(w)) if w == "pub") {
            self.next();
        }
        let decl = self.skip_types();
        match self.peek().cloned() {
            Some(T::Id(w)) if w == "let" => {
                self.next();
                if matches!(self.peek(), Some(T::Id(m)) if m == "mut") {
                    self.next();
                }
                let n = match self.next() { Some(T::Id(n)) => n, _ => return Err("let name".into()) };
                if self.eat(&T::Op(":".into())) {
                    let _ = self.skip_types();
                }
                self.expect(&T::Eq)?;
                // let n = f(args);  ->  LetCall (keeps the call's value)
                if let (Some(T::Id(f)), Some(T::LP)) = (self.peek().cloned(), self.t.get(self.i + 1).cloned()) {
                    self.next(); self.next();
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(T::RP)) {
                        loop { args.push(self.expr(1)?); if !self.eat(&T::Comma) { break; } }
                    }
                    self.expect(&T::RP)?;
                    self.expect(&T::Semi)?;
                    return Ok(Stmt::LetCall(n, f, args));
                }
                let e = self.expr(1)?;
                self.expect(&T::Semi)?;
                Ok(Stmt::Let(n, e))
            }
            Some(T::Id(w)) if w == "return" => {
                self.next();
                let e = self.expr(1)?;
                self.expect(&T::Semi)?;
                Ok(Stmt::Return(e))
            }
            Some(T::Id(w)) if w == "while" => {
                self.next();
                let c = self.expr(1)?;
                let b = self.block()?;
                Ok(Stmt::While(c, Box::new(b)))
            }
            Some(T::Id(w)) if w == "if" => {
                self.next();
                let c = self.expr(1)?;
                let t = self.block()?;
                let e = if self.peek() == Some(&T::Id("else".into())) { self.next(); self.block()? } else { Stmt::Seq(vec![]) };
                Ok(Stmt::If(c, Box::new(t), Box::new(e)))
            }
            Some(T::Id(w)) if w == "fn" => {
                self.next();
                let n = match self.next() { Some(T::Id(n)) => n, _ => return Err("fn name".into()) };
                self.expect(&T::LP)?;
                let mut params = Vec::new();
                if !matches!(self.peek(), Some(T::RP)) {
                    loop {
                        match self.next() { Some(T::Id(p)) => params.push(p), _ => return Err("param".into()) }
                        if self.eat(&T::Op(":".into())) {
                            let _ = self.skip_types();
                        }
                        if !self.eat(&T::Comma) { break; }
                    }
                }
                self.expect(&T::RP)?;
                if self.eat(&T::Op("->".into())) {
                    let _ = self.skip_types();
                }
                let b = self.block()?;
                Ok(Stmt::LetFn(n, params, Box::new(b)))
            }
            Some(T::Id(n)) => {
                self.next();
                if self.eat(&T::Eq) {
                    // n = f(args);  ->  LetCall (keeps the call's value), for Rust assign & C decl
                    if let (Some(T::Id(f)), Some(T::LP)) = (self.peek().cloned(), self.t.get(self.i + 1).cloned()) {
                        self.next(); self.next();
                        let mut args = Vec::new();
                        if !matches!(self.peek(), Some(T::RP)) {
                            loop { args.push(self.expr(1)?); if !self.eat(&T::Comma) { break; } }
                        }
                        self.expect(&T::RP)?;
                        self.expect(&T::Semi)?;
                        return Ok(Stmt::LetCall(n, f, args));
                    }
                    let e = self.expr(1)?;
                    self.expect(&T::Semi)?;
                    return Ok(if decl { Stmt::Let(n, e) } else { Stmt::Assign(n, e) });
                }
                if self.eat(&T::LP) {
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(T::RP)) {
                        loop { self.skip_types(); args.push(self.expr(1)?); if !self.eat(&T::Comma) { break; } }
                    }
                    self.expect(&T::RP)?;
                    // C-style definition: name(params) { ... }  ->  LetFn
                    if matches!(self.peek(), Some(T::LB)) {
                        let params: Vec<String> = args.iter().filter_map(|e| match e { Expr::Name(p, _) => Some(p.clone()), _ => None }).collect();
                        let b = self.block()?;
                        return Ok(Stmt::LetFn(n, params, Box::new(b)));
                    }
                    self.expect(&T::Semi)?;
                    return Ok(Stmt::Call(n, args));
                }
                Err(format!("unexpected statement after {n}"))
            }
            _ => Err("expected statement".into()),
        }
    }
}

/// Lift a Rust-subset program (let/assign/return/if/fn/call) into the Form IR.
pub fn lift_rust(src: &str) -> Result<Stmt, String> {
    let t = lex(src)?;
    let mut p = P { t, i: 0 };
    let mut v = Vec::new();
    while p.peek().is_some() { v.push(p.stmt()?); }
    Ok(if v.len() == 1 { v.pop().unwrap() } else { Stmt::Seq(v) })
}

/// Lift a C-subset program (type decls, fn definitions, if/while/return/call) into the same Form IR.
/// One grammar-table lifter for both surfaces; emission (LUT) is the per-language inverse.
pub fn lift_c(src: &str) -> Result<Stmt, String> {
    lift_rust(src)
}

/// Normalize Python indentation to braces so the same grammar-table lifter applies.
fn py_to_braces(src: &str) -> String {
    let mut out = String::new();
    let mut stack: Vec<usize> = vec![0];
    for line in src.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') { continue; }
        let indent = line.len() - line.trim_start().len();
        while indent < *stack.last().unwrap() { out.push_str("}\n"); stack.pop(); }
        let opener = t.starts_with("def ") || t.starts_with("if ") || t.starts_with("while ")
            || t.starts_with("else");
        let mut s = t.to_string();
        if opener {
            if s.ends_with(':') { s.pop(); }
            if s.starts_with("def ") { s = format!("fn {}", &s[4..]); }
            out.push_str(&s);
            out.push_str(" {\n");
            stack.push(indent + 1);
        } else {
            // Python assignment is a declaration/rebind: name = expr  ->  let name = expr
            if let Some(pos) = s.find(" = ") {
                let lhs = s[..pos].trim();
                if !lhs.is_empty() && lhs.chars().all(|c| c.is_alphanumeric() || c == '_') {
                    s = format!("let {s}");
                }
            }
            if !s.ends_with(';') { s.push(';'); }
            out.push_str(&s);
            out.push('\n');
        }
    }
    while stack.len() > 1 { out.push_str("}\n"); stack.pop(); }
    out
}

/// Lift a Python-subset program (def/if/while/else/return/assign) into the same Form IR.
pub fn lift_python(src: &str) -> Result<Stmt, String> {
    lift_rust(&py_to_braces(src))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifts_string_literal() {
        let s = lift_rust("let s = \"hi\";").unwrap();
        assert!(matches!(s, Stmt::Let(n, Expr::Str(v, _)) if n == "s" && v == "hi"));
    }

    #[test]
    fn lifts_list_literal() {
        let s = lift_rust("let xs = [1,2,3];").unwrap();
        match s { Stmt::Let(n, Expr::List(v, _)) => { assert_eq!(n, "xs"); assert_eq!(v.len(), 3); } _ => panic!("expected list") }
    }

    #[test]
    fn lifts_index() {
        let s = lift_rust("let a = xs[0];").unwrap();
        assert!(matches!(s, Stmt::Let(n, Expr::Index(_, idx, _)) if n == "a" && idx.len() == 1));
    }

    #[test]
    fn lifts_io_call_and_read() {
        let p = lift_rust("print(s);").unwrap();
        assert!(matches!(p, Stmt::Call(n, a) if n == "print" && a.len() == 1));
        let r = lift_rust("let n = read();").unwrap();
        assert!(matches!(r, Stmt::LetCall(n, f, a) if n == "n" && f == "read" && a.is_empty()));
    }

    #[test]
    fn python_and_c_strings_lists_io() {
        let py = lift_python("s = \"hi\"\nxs = [1,2]\nprint(s)\n").unwrap();
        assert!(matches!(py, Stmt::Seq(_)));
        let c = lift_c("int a = xs[0];").unwrap();
        assert!(matches!(c, Stmt::Let(_, Expr::Index(..))));
    }

    #[test]
    fn string_escape_roundtrip() {
        let s = lift_rust("let s = \"a\\nb\";").unwrap();
        assert!(matches!(s, Stmt::Let(_, Expr::Str(v, _)) if v == "a\nb"));
    }
}
