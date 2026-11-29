//! Full-kernel seed — Stmt-level lowering to ARM64 and x86-64 with real stack frames, local
//! functions and calls (recursion included). Params and lets are spilled to fixed slots (no
//! register-aliasing class of bugs); call args go through frame scratch slots so parallel-move
//! clobbering cannot happen; `for` desugars to let+while+assign. Internal calling convention:
//! six register args (AAPCS w0..w5 / System V rdi,rsi,rdx,rcx,r8,r9), further args stack-passed
//! per ABI; result in w0 / eax. Closures are lambda-lifted (free names become leading params,
//! threaded through every caller); `match` lowers to compare/branch chains; async fn / await
//! lower as the cooperative seed (run-to-completion). The expression fragment (arithmetic,
//! comparisons, logicals, conditional select, capability-derived FMA) is reused verbatim via the
//! shared codegen. Optimizing tiers beyond constant folding and more arches are the next breadth.

use std::collections::BTreeMap;

use rce_spec_check::ast::Expr;

use crate::compiler::{Arch, Cg, Target};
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

/// Largest total argument count (captures + explicit args) of any call lowered in this frame.
fn max_arity(s: &Stmt, fns: &BTreeMap<String, FnDef>) -> usize {
    match s {
        Stmt::Call(f, a) | Stmt::LetCall(_, f, a) => {
            fns.get(f).map(|fd| fd.captures.len()).unwrap_or(0) + a.len()
        }
        Stmt::If(_, t, e) => max_arity(t, fns).max(max_arity(e, fns)),
        Stmt::While(_, b) | Stmt::For(_, _, _, b) => max_arity(b, fns),
        Stmt::Match(_, arms) => arms.iter().map(|(_, b)| max_arity(b, fns)).max().unwrap_or(0),
        Stmt::Await(b) => max_arity(b, fns),
        Stmt::Seq(v) => v.iter().map(|x| max_arity(x, fns)).max().unwrap_or(0),
        _ => 0,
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

fn slot_of(slots: &BTreeMap<String, u32>, n: &str) -> Result<u32, String> {
    slots.get(n).copied().ok_or_else(|| format!("unbound name {n}"))
}

fn arg_reg(arch: Arch, k: usize) -> &'static str {
    match arch {
        // ARM64 AAPCS: w0..w7; x86-64 System V: rdi,rsi,rdx,rcx,r8,r9. Six register args here;
        // args beyond 6 are stack-passed by lower_call / the fn prologue.
        Arch::Arm64 => ["w0", "w1", "w2", "w3", "w4", "w5"][k],
        Arch::X86 => ["edi", "esi", "edx", "ecx", "r8d", "r9d"][k],
        Arch::RiscV => ["a0", "a1", "a2", "a3", "a4", "a5"][k],
    }
}

fn result_reg(arch: Arch) -> &'static str {
    match arch {
        Arch::Arm64 => "w0",
        Arch::X86 => "eax",
        Arch::RiscV => "a0",
    }
}

/// A caller-saved temp outside the six arg regs, used to shuttle stack-passed args.
fn shuttle_reg(arch: Arch) -> &'static str {
    match arch {
        Arch::Arm64 => "w6",
        Arch::X86 => "r10d",
        Arch::RiscV => "a6",
    }
}

fn emit_store(cg: &mut Cg, regname: &str, off: i32) {
    match cg.arch {
        Arch::Arm64 => cg.emit(&format!("stur {}, [sp, #{}]", regname, off)),
        Arch::X86 => {
            if off < 0 { cg.emit(&format!("mov [rsp-{}], {}", -off, regname)); }
            else { cg.emit(&format!("mov [rsp+{}], {}", off, regname)); }
        }
        Arch::RiscV => cg.emit(&format!("sw {}, {}(sp)", regname, off)),
    }
}

fn emit_load(cg: &mut Cg, regname: &str, off: i32) {
    match cg.arch {
        Arch::Arm64 => cg.emit(&format!("ldur {}, [sp, #{}]", regname, off)),
        Arch::X86 => {
            if off < 0 { cg.emit(&format!("mov {}, [rsp-{}]", regname, -off)); }
            else { cg.emit(&format!("mov {}, [rsp+{}]", regname, off)); }
        }
        Arch::RiscV => cg.emit(&format!("lw {}, {}(sp)", regname, off)),
    }
}

fn emit_frame(cg: &mut Cg, frame: u16, setup: bool) {
    match cg.arch {
        Arch::Arm64 => cg.emit(&format!("{} sp, sp, #{}", if setup { "sub" } else { "add" }, frame)),
        Arch::X86 => cg.emit(&format!("{} rsp, {}", if setup { "sub" } else { "add" }, frame)),
        Arch::RiscV => cg.emit(&format!("addi sp, sp, {}{}", if setup { "-" } else { "" }, frame)),
    }
}

/// ARM64: BL clobbers x30, so any function that may call must save/restore the link register
/// in its frame (last slot). x86 CALL pushes the return address on the stack — nothing to save.
fn emit_lr_save(cg: &mut Cg, frame: u16) {
    match cg.arch {
        Arch::Arm64 => cg.emit(&format!("stur x30, [sp, #{}]", frame - 8)),
        Arch::RiscV => cg.emit(&format!("sd ra, {}(sp)", frame - 8)),
        Arch::X86 => {}
    }
}

fn emit_lr_restore(cg: &mut Cg, frame: u16) {
    match cg.arch {
        Arch::Arm64 => cg.emit(&format!("ldur x30, [sp, #{}]", frame - 8)),
        Arch::RiscV => cg.emit(&format!("ld ra, {}(sp)", frame - 8)),
        Arch::X86 => {}
    }
}

/// Branch on the last test. ARM64/x86 use flags; RISC-V tests the register recorded by gen_test.
fn emit_branch(cg: &mut Cg, cond_eq: bool, lbl: &str) {
    match cg.arch {
        Arch::Arm64 => cg.emit(&format!("{} {}", if cond_eq { "b.eq" } else { "b" }, lbl)),
        Arch::X86 => cg.emit(&format!("{} {}", if cond_eq { "je" } else { "jmp" }, lbl)),
        Arch::RiscV => {
            if cond_eq {
                let r = crate::compiler::reg(cg.arch, cg.last_test);
                cg.emit(&format!("beqz {}, {}", r, lbl));
            } else {
                cg.emit(&format!("j {}", lbl));
            }
        }
    }
}

fn lower(
    s: &Stmt,
    cg: &mut Cg,
    slots: &BTreeMap<String, u32>,
    frame: u16,
    fns: &BTreeMap<String, FnDef>,
) -> Result<(), String> {
    match s {
        Stmt::Let(n, e) | Stmt::Assign(n, e) => {
            let slot = slot_of(slots, n)?;
            cg.gen(e, 0)?;
            emit_store(cg, result_reg(cg.arch), (slot * 8) as i32);
        }
        Stmt::Return(e) => {
            cg.gen(e, 0)?;
            emit_lr_restore(cg, frame);
            emit_frame(cg, frame, false);
            cg.emit("ret");
        }
        Stmt::If(c, th, el) => {
            let cd = cg.alloc();
            cg.gen(c, cd)?;
            let z = cg.gen_test(cd)?;
            let lelse = cg.new_label();
            let lend = cg.new_label();
            emit_branch(cg, true, &lelse);
            cg.release(z);
            cg.release(cd);
            lower(th, cg, slots, frame, fns)?;
            emit_branch(cg, false, &lend);
            cg.label(&lelse);
            lower(el, cg, slots, frame, fns)?;
            cg.label(&lend);
        }
        Stmt::While(c, body) => {
            let ltop = cg.new_label();
            let lend = cg.new_label();
            cg.label(&ltop);
            let cd = cg.alloc();
            cg.gen(c, cd)?;
            let z = cg.gen_test(cd)?;
            emit_branch(cg, true, &lend);
            cg.release(z);
            cg.release(cd);
            lower(body, cg, slots, frame, fns)?;
            emit_branch(cg, false, &ltop);
            cg.label(&lend);
        }
        Stmt::For(n, lo, hi, body) => {
            lower(&Stmt::Let(n.clone(), lo.clone()), cg, slots, frame, fns)?;
            let cond = Expr::Bin("<".into(), Box::new(Expr::Name(n.clone(), 0)), Box::new(hi.clone()), 0);
            let inc = Stmt::Assign(
                n.clone(),
                Expr::Bin("+".into(), Box::new(Expr::Name(n.clone(), 0)), Box::new(Expr::Int(1, 0)), 0),
            );
            let mut seq = match body.as_ref() { Stmt::Seq(v) => v.clone(), other => vec![other.clone()] };
            seq.push(inc);
            lower(&Stmt::While(cond, Box::new(Stmt::Seq(seq))), cg, slots, frame, fns)?;
        }
        Stmt::Match(scrut, arms) => {
            // First matching arm wins. The scrutinee is re-evaluated per arm (the expression
            // fragment is side-effect-free); a bind stores it once into its slot.
            let lend = cg.new_label();
            for (pat, body) in arms {
                match pat {
                    Pattern::Lit(v) => {
                        let lnext = cg.new_label();
                        let cd = cg.alloc();
                        let eq = Expr::Bin("==".into(), Box::new(scrut.clone()), Box::new(Expr::Int(*v, 0)), 0);
                        cg.gen(&eq, cd)?;
                        let z = cg.gen_test(cd)?;
                        emit_branch(cg, true, &lnext);
                        cg.release(z);
                        cg.release(cd);
                        lower(body, cg, slots, frame, fns)?;
                        emit_branch(cg, false, &lend);
                        cg.label(&lnext);
                    }
                    Pattern::Wild => {
                        lower(body, cg, slots, frame, fns)?;
                        emit_branch(cg, false, &lend);
                    }
                    Pattern::Bind(n) => {
                        let slot = slot_of(slots, n)?;
                        cg.gen(scrut, 0)?;
                        emit_store(cg, result_reg(cg.arch), (slot * 8) as i32);
                        lower(body, cg, slots, frame, fns)?;
                        emit_branch(cg, false, &lend);
                    }
                }
            }
            cg.label(&lend);
        }
        Stmt::Call(f, args) => { lower_call(f, args, cg, slots, fns)?; }
        Stmt::LetCall(n, f, args) => {
            lower_call(f, args, cg, slots, fns)?;
            let slot = slot_of(slots, n)?;
            emit_store(cg, result_reg(cg.arch), (slot * 8) as i32);
        }
        Stmt::Await(inner) => lower(inner, cg, slots, frame, fns)?,
        Stmt::Seq(v) => { for x in v { lower(x, cg, slots, frame, fns)?; } }
        Stmt::LetFn(..) | Stmt::AsyncFn(..) => {} // hoisted: emitted as separate labeled frames
        Stmt::Import(_) | Stmt::TypeDef(_) | Stmt::Attribute(_) | Stmt::GenericType(..) => {}
        _ => return Err("construct outside the kernel seed (macro/generic next)".into()),
    }
    Ok(())
}

/// Call lowering: captures + args evaluated left-to-right into frame scratch slots (memory, so
/// no parallel-move clobbering), the first six loaded into arg registers, the rest stack-passed
/// per ABI (caller reserves an outgoing area, callee reads it at entry). Result in w0/eax.
fn lower_call(
    f: &str,
    args: &[Expr],
    cg: &mut Cg,
    slots: &BTreeMap<String, u32>,
    fns: &BTreeMap<String, FnDef>,
) -> Result<(), String> {
    let fd = fns.get(f).ok_or_else(|| format!("unknown function {f}"))?;
    if args.len() != fd.params.len() { return Err(format!("arity mismatch calling {f}")); }
    let total = fd.captures.len() + args.len();
    let scratch = slots.len() as u32;
    for (k, name) in fd.captures.iter().enumerate() {
        let slot = slot_of(slots, name)?;
        let r0 = crate::compiler::reg(cg.arch, 0);
        emit_load(cg, &r0, (slot * 8) as i32);
        emit_store(cg, &r0, ((scratch + k as u32) * 8) as i32);
    }
    for (k, a) in args.iter().enumerate() {
        let tt = cg.alloc();
        cg.gen(a, tt)?;
        let name = crate::compiler::reg(cg.arch, tt);
        emit_store(cg, &name, ((scratch + fd.captures.len() as u32 + k as u32) * 8) as i32);
        cg.release(tt);
    }
    for k in 0..total.min(6) {
        emit_load(cg, arg_reg(cg.arch, k), ((scratch + k as u32) * 8) as i32);
    }
    let out = if total > 6 { (((total - 6) * 8 + 15) / 16 * 16) as u16 } else { 0 };
    if out > 0 {
        emit_frame(cg, out, true);
        for k in 6..total {
            let off = ((scratch + k as u32) * 8) as i32 + out as i32;
            if cg.arch == Arch::Arm64 && off > 255 {
                return Err("kernel seed: call scratch exceeds the STUR/LDUR imm9 range".into());
            }
            let tmp = shuttle_reg(cg.arch);
            emit_load(cg, tmp, off);
            emit_store(cg, tmp, ((k - 6) * 8) as i32);
        }
    }
    match cg.arch {
        Arch::Arm64 => cg.emit(&format!("bl {}", fd.label)),
        Arch::X86 => cg.emit(&format!("call {}", fd.label)),
        Arch::RiscV => cg.emit(&format!("jal ra, {}", fd.label)),
    }
    if out > 0 { emit_frame(cg, out, false); }
    Ok(())
}

fn new_cg(arch: Arch, has_fma: bool, slots: BTreeMap<String, u32>, lbl: u32) -> Cg {
    Cg { out: String::new(), tmp: 3, free: Vec::new(), max: 3, arch, has_fma, lbl, last_test: 0, slots: Some(slots) }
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
    // Scratch slots for the widest call (>=6), +1 for the ARM64 link register; STUR/LDUR imm9
    // caps at 255B.
    let reserve = max_arity(&main_seq, &fns).max(6);
    if t.arch == Arch::Arm64 && (slots.len() + reserve + 1) * 8 > 255 {
        return Err("kernel seed: frame exceeds the STUR/LDUR imm9 range".into());
    }
    let frame = (((slots.len() + reserve + 1) * 8 + 15) / 16 * 16) as u16;

    let mut cg = new_cg(t.arch, t.has_fma, slots.clone(), 0);
    emit_frame(&mut cg, frame, true);
    emit_lr_save(&mut cg, frame);
    for k in 0..3 {
        emit_store(&mut cg, arg_reg(t.arch, k), (k * 8) as i32);
    }
    lower(&main_seq, &mut cg, &slots, frame, &fns)?;
    // Fall-through (no return on this path): result 0.
    match t.arch {
        Arch::Arm64 => cg.emit("mov w0, #0"),
        Arch::X86 => cg.emit("mov eax, 0"),
        Arch::RiscV => cg.emit("li a0, 0"),
    }
    emit_lr_restore(&mut cg, frame);
    emit_frame(&mut cg, frame, false);
    cg.emit("ret");
    let mut next_lbl = cg.lbl;

    for fd in fns.values() {
        let mut fslots = BTreeMap::new();
        for (i, n) in fd.captures.iter().chain(fd.params.iter()).enumerate() {
            fslots.insert(n.clone(), i as u32);
        }
        collect(&fd.body, &mut fslots);
        let freserve = max_arity(&fd.body, &fns).max(6);
        if t.arch == Arch::Arm64 && (fslots.len() + freserve + 1) * 8 > 255 {
            return Err("kernel seed: fn frame exceeds the STUR/LDUR imm9 range".into());
        }
        let fframe = (((fslots.len() + freserve + 1) * 8 + 15) / 16 * 16) as u16;
        let mut fcg = new_cg(t.arch, t.has_fma, fslots.clone(), next_lbl);
        fcg.label(&fd.label);
        // Stack-passed params (k>=6) sit at the incoming sp; relocate them to their future slot
        // offsets (negative, pre-frame-move) before the frame is allocated. ARM64 has no return
        // address on the stack; x86 CALL pushes one (8 bytes).
        let ra = if t.arch == Arch::X86 { 8 } else { 0 };
        let nparams = fd.captures.len() + fd.params.len();
        for k in 6..nparams {
            let tmp = shuttle_reg(t.arch);
            emit_load(&mut fcg, tmp, ((k - 6) * 8 + ra) as i32);
            emit_store(&mut fcg, tmp, (k * 8) as i32 - fframe as i32);
        }
        emit_frame(&mut fcg, fframe, true);
        emit_lr_save(&mut fcg, fframe);
        for k in 0..nparams.min(6) {
            emit_store(&mut fcg, arg_reg(t.arch, k), (k * 8) as i32);
        }
        lower(&fd.body, &mut fcg, &fslots, fframe, &fns)?;
        match t.arch {
            Arch::Arm64 => fcg.emit("mov w0, #0"),
            Arch::X86 => fcg.emit("mov eax, 0"),
            Arch::RiscV => fcg.emit("li a0, 0"),
        }
        emit_lr_restore(&mut fcg, fframe);
        emit_frame(&mut fcg, fframe, false);
        fcg.emit("ret");
        next_lbl = fcg.lbl;
        cg.out.push_str(&fcg.out);
    }
    Ok(cg.out)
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
/// (memory-backed names, no param-register aliasing), lowered either left-first (su=false) or
/// Sethi-Ullman heavier-first (su=true). Returns (assembly, peak register pressure).
pub fn compile_expr_stats(e: &Expr, t: &Target, su: bool) -> Result<(String, u32), String> {
    let mut slots = BTreeMap::new();
    slots.insert("a".to_string(), 0u32);
    slots.insert("b".to_string(), 1);
    slots.insert("c".to_string(), 2);
    let frame = 32u16;
    let mut cg = new_cg(t.arch, t.has_fma, slots, 0);
    emit_frame(&mut cg, frame, true);
    emit_lr_save(&mut cg, frame);
    for k in 0..3 {
        emit_store(&mut cg, arg_reg(t.arch, k), (k * 8) as i32);
    }
    if su { cg.gen_su(e, 0)?; } else { cg.gen(e, 0)?; }
    emit_lr_restore(&mut cg, frame);
    emit_frame(&mut cg, frame, false);
    cg.emit("ret");
    Ok((cg.out, cg.max))
}