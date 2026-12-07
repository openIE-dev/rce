//! Full-kernel seed — Stmt-level lowering to ARM64, x86-64 and RV64IM with real stack frames,
//! local functions and calls (recursion included). Internal calling convention: six register
//! args (AAPCS64 w0..w5 / System V edi,esi,edx,ecx,r8d,r9d / RISC-V a0..a5), further args
//! stack-passed per ABI; result in w0 / eax / a0. `for` desugars to let+while+assign. Closures
//! are lambda-lifted (free names become leading params, threaded through every caller); `match`
//! lowers to compare/branch chains; async fn / await lower as the cooperative seed
//! (run-to-completion). Expressions go through the shared code generator in `compiler`.
//!
//! Register discipline:
//! - **Entry.** Parameters are stored from their argument registers to their frame slots before
//!   any instruction writes a register, so later code never reads a clobbered argument register.
//! - **Calls.** Captures and arguments are evaluated left to right. A register-passed value
//!   stays in whatever register its evaluation produced (the target argument register when that
//!   was free), so the argument registers may hold one another's values in any permutation;
//!   they are put in place by one parallel move resolved with the cycle-breaking algorithm in
//!   `parmove` (`f(b, a)` is a swap, not two clobbering copies). Values spilled while later
//!   arguments were evaluated are reloaded straight into their argument registers afterwards.
//!   Stack-passed arguments are written to the outgoing area, which is reserved before
//!   evaluation starts.
//! - **Returns.** The value moves to the result register by a parallel move as the last write
//!   before the epilogue.
//! - **Spills.** When temporaries run out, held values spill to frame slots after the named
//!   slots; the frame is sized from what the code actually used (a second emission pass).

use std::collections::BTreeMap;

use rce_spec_check::ast::Expr;

use crate::compiler::{Arch, Cg, Held, Target};
use crate::lut_emit::{Pattern, Stmt};
use crate::program::{free_vars, lift_program};

struct FnDef {
    label: String,
    params: Vec<String>,
    /// Free names of the body (lambda-lifting): leading params supplied by every caller.
    captures: Vec<String>,
    body: Stmt,
}

/// Collect stack slots for lets/fors/match-binds (does not descend into fn bodies — they own
/// their frames).
fn collect(s: &Stmt, slots: &mut BTreeMap<String, u32>) {
    match s {
        Stmt::Let(n, _) | Stmt::LetCall(n, ..) | Stmt::For(n, ..) => {
            if !slots.contains_key(n) {
                let next = slots.len() as u32;
                slots.insert(n.clone(), next);
            }
        }
        Stmt::If(_, t, e) => { collect(t, slots); collect(e, slots); }
        Stmt::While(_, b) | Stmt::Await(b) => collect(b, slots),
        Stmt::Match(_, arms) => {
            for (p, b) in arms {
                if let Pattern::Bind(n) = p {
                    if !slots.contains_key(n) {
                        let next = slots.len() as u32;
                        slots.insert(n.clone(), next);
                    }
                }
                collect(b, slots);
            }
        }
        Stmt::Seq(v) => { for x in v { collect(x, slots); } }
        _ => {}
    }
}

/// Names of functions called directly in this statement (not descending into nested fn bodies).
fn call_names(s: &Stmt, out: &mut Vec<String>) {
    match s {
        Stmt::Call(f, _) | Stmt::LetCall(_, f, _) => out.push(f.clone()),
        Stmt::If(_, t, e) => { call_names(t, out); call_names(e, out); }
        Stmt::While(_, b) | Stmt::For(_, _, _, b) | Stmt::Await(b) => call_names(b, out),
        Stmt::Match(_, arms) => { for (_, b) in arms { call_names(b, out); } }
        Stmt::Seq(v) => { for x in v { call_names(x, out); } }
        _ => {}
    }
}

/// Hoist every fn/async-fn definition (top-level or nested) into labeled frames.
fn hoist_fns(s: &Stmt, fns: &mut BTreeMap<String, FnDef>) {
    match s {
        Stmt::LetFn(n, params, body) | Stmt::AsyncFn(n, params, body) => {
            let captures: Vec<String> = free_vars(body)
                .into_iter()
                .filter(|r| !params.contains(r))
                .collect();
            fns.insert(n.clone(), FnDef {
                label: format!("fn_{n}"),
                params: params.clone(),
                captures,
                body: (**body).clone(),
            });
            hoist_fns(body, fns);
        }
        Stmt::If(_, t, e) => { hoist_fns(t, fns); hoist_fns(e, fns); }
        Stmt::While(_, b) | Stmt::For(_, _, _, b) | Stmt::Await(b) => hoist_fns(b, fns),
        Stmt::Match(_, arms) => { for (_, b) in arms { hoist_fns(b, fns); } }
        Stmt::Seq(v) => { for x in v { hoist_fns(x, fns); } }
        _ => {}
    }
}

/// Lambda-lifting fixpoint: a fn must also receive the captures of every fn it calls, so the
/// captured environment threads through the whole call chain (transitive closure).
fn lift_captures(fns: &mut BTreeMap<String, FnDef>) {
    loop {
        let snapshot: BTreeMap<String, Vec<String>> =
            fns.iter().map(|(k, v)| (k.clone(), v.captures.clone())).collect();
        let mut updates = Vec::new();
        for (name, fd) in fns.iter() {
            let mut need: Vec<String> = free_vars(&fd.body)
                .into_iter()
                .filter(|r| !fd.params.contains(r))
                .collect();
            let mut called = Vec::new();
            call_names(&fd.body, &mut called);
            for g in called {
                if g == *name { continue; }
                if let Some(caps) = snapshot.get(&g) {
                    for c in caps {
                        if !need.contains(c) { need.push(c.clone()); }
                    }
                }
            }
            if need != fd.captures { updates.push((name.clone(), need)); }
        }
        if updates.is_empty() { break; }
        for (n, c) in updates { fns.get_mut(&n).unwrap().captures = c; }
    }
}

/// ARM64 `BL` clobbers x30 and RISC-V `JAL` clobbers ra, so every frame saves the link register
/// in its last slot. x86 CALL pushes the return address on the stack — nothing to save.
fn lr_save(cg: &mut Cg, frame: u32) -> Result<(), String> {
    match cg.arch {
        Arch::Arm64 => {
            if frame - 8 > 255 {
                return Err("kernel seed: frame exceeds the STUR/LDUR imm9 range".into());
            }
            cg.emit(&format!("stur x30, [sp, #{}]", frame - 8));
        }
        Arch::RiscV => cg.emit(&format!("sd ra, {}(sp)", frame - 8)),
        Arch::X86 => {}
    }
    Ok(())
}

fn epilogue(cg: &mut Cg, frame: u32) -> Result<(), String> {
    match cg.arch {
        Arch::Arm64 => cg.emit(&format!("ldur x30, [sp, #{}]", frame - 8)),
        Arch::RiscV => cg.emit(&format!("ld ra, {}(sp)", frame - 8)),
        Arch::X86 => {}
    }
    cg.emit_frame(frame, false)?;
    cg.emit("ret");
    Ok(())
}

fn lower(s: &Stmt, cg: &mut Cg, frame: u32, fns: &BTreeMap<String, FnDef>) -> Result<(), String> {
    match s {
        Stmt::Let(n, e) | Stmt::Assign(n, e) => {
            let slot = cg.var_slot(n)?;
            let v = cg.gen(e, None)?;
            cg.store_slot(v.reg, slot)?;
            cg.release(v);
        }
        Stmt::Return(e) => {
            let result = cg.arch.regs().result;
            let v = cg.gen(e, Some(result))?;
            cg.parallel_move(&[(result, v.reg)])?;
            cg.release(v);
            epilogue(cg, frame)?;
        }
        Stmt::If(c, th, el) => {
            let lelse = cg.new_label();
            let lend = cg.new_label();
            let v = cg.gen(c, None)?;
            cg.branch_if_zero(v, &lelse);
            cg.release(v);
            lower(th, cg, frame, fns)?;
            cg.jump(&lend);
            cg.label(&lelse);
            lower(el, cg, frame, fns)?;
            cg.label(&lend);
        }
        Stmt::While(c, body) => {
            let ltop = cg.new_label();
            let lend = cg.new_label();
            cg.label(&ltop);
            let v = cg.gen(c, None)?;
            cg.branch_if_zero(v, &lend);
            cg.release(v);
            lower(body, cg, frame, fns)?;
            cg.jump(&ltop);
            cg.label(&lend);
        }
        Stmt::For(n, lo, hi, body) => {
            lower(&Stmt::Let(n.clone(), lo.clone()), cg, frame, fns)?;
            let cond = Expr::Bin("<".into(), Box::new(Expr::Name(n.clone(), 0)), Box::new(hi.clone()), 0);
            let inc = Stmt::Assign(
                n.clone(),
                Expr::Bin("+".into(), Box::new(Expr::Name(n.clone(), 0)), Box::new(Expr::Int(1, 0)), 0),
            );
            let mut seq = match body.as_ref() { Stmt::Seq(v) => v.clone(), other => vec![other.clone()] };
            seq.push(inc);
            lower(&Stmt::While(cond, Box::new(Stmt::Seq(seq))), cg, frame, fns)?;
        }
        Stmt::Match(scrut, arms) => {
            // First matching arm wins. The scrutinee is re-evaluated per arm (the expression
            // fragment is side-effect-free); a bind stores it once into its slot.
            let lend = cg.new_label();
            for (pat, body) in arms {
                match pat {
                    Pattern::Lit(v) => {
                        let lnext = cg.new_label();
                        let eq = Expr::Bin("==".into(), Box::new(scrut.clone()), Box::new(Expr::Int(*v, 0)), 0);
                        let t = cg.gen(&eq, None)?;
                        cg.branch_if_zero(t, &lnext);
                        cg.release(t);
                        lower(body, cg, frame, fns)?;
                        cg.jump(&lend);
                        cg.label(&lnext);
                    }
                    Pattern::Wild => {
                        lower(body, cg, frame, fns)?;
                        cg.jump(&lend);
                    }
                    Pattern::Bind(n) => {
                        let slot = cg.var_slot(n)?;
                        let v = cg.gen(scrut, None)?;
                        cg.store_slot(v.reg, slot)?;
                        cg.release(v);
                        lower(body, cg, frame, fns)?;
                        cg.jump(&lend);
                    }
                }
            }
            cg.label(&lend);
        }
        Stmt::Call(f, args) => lower_call(f, args, cg, fns)?,
        Stmt::LetCall(n, f, args) => {
            lower_call(f, args, cg, fns)?;
            let slot = cg.var_slot(n)?;
            let result = cg.arch.regs().result;
            cg.store_slot(result, slot)?;
        }
        Stmt::Await(inner) => lower(inner, cg, frame, fns)?,
        Stmt::Seq(v) => {
            for x in v {
                lower(x, cg, frame, fns)?;
            }
        }
        Stmt::LetFn(..) | Stmt::AsyncFn(..) => {} // hoisted: emitted as separate labeled frames
        Stmt::Import(_) | Stmt::TypeDef(_) | Stmt::Attribute(_) | Stmt::GenericType(..) => {}
        _ => return Err("construct outside the kernel seed (macro/generic next)".into()),
    }
    Ok(())
}

/// Call lowering (see the module docs): outgoing stack area first, then captures + args left to
/// right, then one parallel move into the argument registers, reloads of spilled arguments, the
/// call, and the outgoing area released. Result in w0 / eax / a0.
fn lower_call(f: &str, args: &[Expr], cg: &mut Cg, fns: &BTreeMap<String, FnDef>) -> Result<(), String> {
    let fd = fns.get(f).ok_or_else(|| format!("unknown function {f}"))?;
    if args.len() != fd.params.len() {
        return Err(format!("arity mismatch calling {f}"));
    }
    let rf = cg.arch.regs();
    let ncap = fd.captures.len();
    let total = ncap + args.len();
    let out = if total > 6 { ((total - 6) * 8).div_ceil(16) as u32 * 16 } else { 0 };
    if out > 0 {
        cg.emit_frame(out, true)?;
        cg.sp_bias += out as i32;
    }
    for k in 0..total {
        let capture;
        let e = if k < ncap {
            capture = Expr::Name(fd.captures[k].clone(), 0);
            &capture
        } else {
            &args[k - ncap]
        };
        if k < 6 {
            let v = cg.gen(e, Some(rf.args[k]))?;
            cg.hold(v);
        } else {
            let v = cg.gen(e, None)?;
            cg.store_sp(v.reg, ((k - 6) * 8) as i32)?;
            cg.release(v);
        }
    }
    let held = cg.take_held();
    let mut moves: Vec<(u8, u8)> = Vec::with_capacity(held.len());
    for (k, h) in held.iter().enumerate() {
        if let Held::Reg(r) | Held::Fixed(r) = *h {
            moves.push((rf.args[k], r));
        }
    }
    cg.parallel_move(&moves)?;
    for (k, h) in held.iter().enumerate() {
        match *h {
            Held::Slot(s) => {
                cg.load_spill(rf.args[k], s)?;
                cg.free_spill(s);
            }
            Held::Reg(r) => cg.release_reg(r),
            Held::Fixed(_) => {}
        }
    }
    cg.call(&fd.label);
    if out > 0 {
        cg.emit_frame(out, false)?;
        cg.sp_bias -= out as i32;
    }
    Ok(())
}

/// Which prologue a frame gets.
enum Entry<'a> {
    /// The exported entry: a, b, c arrive in the first three argument registers.
    Main,
    /// A local function: captures then params, six in registers, the rest on the stack.
    Fn(&'a FnDef),
}

/// Emit one function with `spill` spill slots reserved; returns (asm, spill slots used,
/// next label number).
fn emit_function(
    t: &Target,
    fns: &BTreeMap<String, FnDef>,
    entry: &Entry,
    slots: &BTreeMap<String, u32>,
    body: &Stmt,
    lbl: u32,
    spill: u32,
) -> Result<(String, u32, u32), String> {
    let rf = t.arch.regs();
    let n = slots.len() as u32;
    let frame = ((n + spill + 1) * 8).div_ceil(16) * 16;
    let mut cg = Cg::frame(t.arch, t.has_fma, slots.clone(), n, lbl);
    match entry {
        Entry::Main => {
            cg.emit_frame(frame, true)?;
            lr_save(&mut cg, frame)?;
            for (k, &r) in rf.args.iter().enumerate().take(3) {
                cg.store_slot(r, k as u32)?;
            }
        }
        Entry::Fn(fd) => {
            cg.label(&fd.label);
            cg.emit_frame(frame, true)?;
            lr_save(&mut cg, frame)?;
            let nparams = fd.captures.len() + fd.params.len();
            for (k, &r) in rf.args.iter().enumerate().take(nparams) {
                cg.store_slot(r, k as u32)?;
            }
            // Stack-passed params (k >= 6) sit in the caller's outgoing area, just above this
            // frame (above the return address on x86-64).
            let ra = if t.arch == Arch::X86 { 8 } else { 0 };
            for k in 6..nparams {
                let off = frame as usize + (k - 6) * 8 + ra;
                cg.load_sp(rf.scratch, off as i32)?;
                cg.store_slot(rf.scratch, k as u32)?;
            }
        }
    }
    lower(body, &mut cg, frame, fns)?;
    // Fall-through (no return on this path): result 0.
    cg.load_imm(rf.result, 0)?;
    epilogue(&mut cg, frame)?;
    Ok((cg.out, cg.spill_high, cg.lbl))
}

/// Emit a function, sizing its frame from the spill slots the code turned out to need.
fn lower_function(
    t: &Target,
    fns: &BTreeMap<String, FnDef>,
    entry: &Entry,
    slots: &BTreeMap<String, u32>,
    body: &Stmt,
    lbl: u32,
) -> Result<(String, u32), String> {
    let mut spill = 0u32;
    for _ in 0..3 {
        let (asm, used, next) = emit_function(t, fns, entry, slots, body, lbl, spill)?;
        if used <= spill {
            return Ok((asm, next));
        }
        spill = used;
    }
    Err("kernel seed: spill-slot sizing did not converge".into())
}

/// Lower a whole program (Stmt) to target assembly with stack frames for main and each local fn.
pub fn compile_stmt(s: &Stmt, t: &Target) -> Result<String, String> {
    let items = match s { Stmt::Seq(v) => v.clone(), other => vec![other.clone()] };
    let mut fns: BTreeMap<String, FnDef> = BTreeMap::new();
    let mut main = Vec::new();
    for st in &items {
        hoist_fns(st, &mut fns);
        match st {
            Stmt::LetFn(..) | Stmt::AsyncFn(..) => {}
            _ => main.push(st.clone()),
        }
    }
    lift_captures(&mut fns);

    let mut slots = BTreeMap::new();
    slots.insert("a".to_string(), 0u32);
    slots.insert("b".to_string(), 1);
    slots.insert("c".to_string(), 2);
    let main_seq = Stmt::Seq(main);
    collect(&main_seq, &mut slots);
    let (mut out, mut next_lbl) = lower_function(t, &fns, &Entry::Main, &slots, &main_seq, 0)?;

    for fd in fns.values() {
        let mut fslots = BTreeMap::new();
        for (i, n) in fd.captures.iter().chain(fd.params.iter()).enumerate() {
            fslots.insert(n.clone(), i as u32);
        }
        collect(&fd.body, &mut fslots);
        let (asm, next) = lower_function(t, &fns, &Entry::Fn(fd), &fslots, &fd.body, next_lbl)?;
        next_lbl = next;
        out.push_str(&asm);
    }
    Ok(out)
}

/// Lower program source (let/assign/if/while/for/fn/calls/return/match/await) to target assembly.
pub fn compile_program(src: &str, t: &Target) -> Result<String, String> {
    compile_stmt(&lift_program(src)?, t)
}

/// Optimizing tiers: constant-fold / identity (tier 1) then local CSE (tier 2), then lower.
pub fn compile_stmt_opt(s: &Stmt, t: &Target) -> Result<String, String> {
    compile_stmt(&crate::opt::cse_stmt(&crate::opt::fold_stmt(s)), t)
}

/// Optimizing-tier entry from source.
pub fn compile_program_opt(src: &str, t: &Target) -> Result<String, String> {
    compile_stmt_opt(&lift_program(src)?, t)
}

/// Register-allocation / scheduling receipt for a pure expression: params spilled to a frame
/// (memory-backed names), lowered either left-first (su=false) or Sethi-Ullman heavier-first
/// (su=true). Returns (assembly, peak register index + 1).
pub fn compile_expr_stats(e: &Expr, t: &Target, su: bool) -> Result<(String, u32), String> {
    let rf = t.arch.regs();
    let mut slots = BTreeMap::new();
    slots.insert("a".to_string(), 0u32);
    slots.insert("b".to_string(), 1);
    slots.insert("c".to_string(), 2);
    let mut spill = 0u32;
    for _ in 0..3 {
        let frame = ((3 + spill + 1) * 8).div_ceil(16) * 16;
        let mut cg = Cg::frame(t.arch, t.has_fma, slots.clone(), 3, 0);
        cg.emit_frame(frame, true)?;
        lr_save(&mut cg, frame)?;
        for (k, &r) in rf.args.iter().enumerate().take(3) {
            cg.store_slot(r, k as u32)?;
        }
        let v = if su { cg.gen_su(e, Some(rf.result))? } else { cg.gen(e, Some(rf.result))? };
        cg.parallel_move(&[(rf.result, v.reg)])?;
        cg.release(v);
        epilogue(&mut cg, frame)?;
        if cg.spill_high <= spill {
            return Ok((cg.out, cg.max));
        }
        spill = cg.spill_high;
    }
    Err("kernel seed: spill-slot sizing did not converge".into())
}
