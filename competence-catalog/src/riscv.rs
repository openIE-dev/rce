//! Own RV64IM assembler + a bounded RV64IM model core. The assembler encodes the subset the
//! sovereign compiler emits (known-vector tested); the model core executes the emitted bytes so
//! meaning can be checked against the replay gate on hosts without a RISC-V toolchain. This is a
//! MODEL core, not silicon — labelled as such wherever used.

use std::collections::BTreeMap;

fn regnum(s: &str) -> Result<u32, String> {
    let s = s.trim();
    let n = match s {
        "zero" | "x0" => 0,
        "ra" | "x1" => 1,
        "sp" | "x2" => 2,
        "t0" | "x5" => 5,
        "t1" | "x6" => 6,
        "t2" | "x7" => 7,
        "a0" | "x10" => 10,
        "a1" | "x11" => 11,
        "a2" | "x12" => 12,
        "a3" | "x13" => 13,
        "a4" | "x14" => 14,
        "a5" | "x15" => 15,
        "a6" | "x16" => 16,
        "a7" | "x17" => 17,
        "t3" | "x28" => 28,
        "t4" | "x29" => 29,
        "t5" | "x30" => 30,
        "t6" | "x31" => 31,
        _ => {
            if let Some(r) = s.strip_prefix('x') { r.parse::<u32>().map_err(|e| e.to_string())? }
            else { return Err(format!("not a RV register: {s}")); }
        }
    };
    Ok(n)
}

#[derive(Clone)]
enum R {
    Rtype { f7: u32, f3: u32, rd: u32, rs1: u32, rs2: u32 },
    Itype { op: u32, f3: u32, rd: u32, rs1: u32, imm: i32 },
    Stype { f3: u32, rs1: u32, rs2: u32, imm: i32 },
    Btype { f3: u32, rs1: u32, rs2: u32, lbl: String },
    Jtype { rd: u32, lbl: String },
    Lui { rd: u32, imm: u32 },
}

fn memref(s: &str) -> Result<(u32, i32), String> {
    let s = s.trim();
    let open = s.find('(').ok_or_else(|| format!("bad memref {s}"))?;
    let close = s.find(')').ok_or_else(|| format!("bad memref {s}"))?;
    let off: i32 = s[..open].trim().parse().map_err(|e| format!("bad offset {s}: {e}"))?;
    let base = regnum(&s[open + 1..close])?;
    Ok((base, off))
}

fn parse_line(line: &str) -> Result<Vec<R>, String> {
    let line = line.trim();
    if line == "ret" {
        return Ok(vec![R::Itype { op: 0x67, f3: 0, rd: 0, rs1: 1, imm: 0 }]);
    }
    let (op, rest) = line.split_once(' ').ok_or_else(|| format!("bad line {line}"))?;
    let a: Vec<&str> = rest.split(',').map(|s| s.trim()).collect();
    let r = |i: usize| regnum(a[i]);
    let imm = |i: usize| a[i].parse::<i32>().map_err(|e| e.to_string());
    Ok(match op {
        "li" => {
            let v = imm(1)?;
            if (-2048..2048).contains(&v) {
                vec![R::Itype { op: 0x13, f3: 0, rd: r(0)?, rs1: 0, imm: v }]
            } else {
                let hi = ((v as i64 + 0x800) >> 12) as u32;
                let lo = v - ((hi as i32) << 12);
                vec![R::Lui { rd: r(0)?, imm: hi }, R::Itype { op: 0x13, f3: 0, rd: r(0)?, rs1: r(0)?, imm: lo }]
            }
        }
        "mv" => vec![R::Itype { op: 0x13, f3: 0, rd: r(0)?, rs1: r(1)?, imm: 0 }],
        "addi" => vec![R::Itype { op: 0x13, f3: 0, rd: r(0)?, rs1: r(1)?, imm: imm(2)? }],
        "xori" => vec![R::Itype { op: 0x13, f3: 4, rd: r(0)?, rs1: r(1)?, imm: imm(2)? }],
        "seqz" => vec![R::Itype { op: 0x13, f3: 3, rd: r(0)?, rs1: r(1)?, imm: 1 }],
        "snez" => vec![R::Rtype { f7: 0, f3: 3, rd: r(0)?, rs1: 0, rs2: r(1)? }],
        "slt" => vec![R::Rtype { f7: 0, f3: 2, rd: r(0)?, rs1: r(1)?, rs2: r(2)? }],
        "sltu" => vec![R::Rtype { f7: 0, f3: 3, rd: r(0)?, rs1: r(1)?, rs2: r(2)? }],
        "add" => vec![R::Rtype { f7: 0, f3: 0, rd: r(0)?, rs1: r(1)?, rs2: r(2)? }],
        "sub" => vec![R::Rtype { f7: 0x20, f3: 0, rd: r(0)?, rs1: r(1)?, rs2: r(2)? }],
        "and" => vec![R::Rtype { f7: 0, f3: 7, rd: r(0)?, rs1: r(1)?, rs2: r(2)? }],
        "or" => vec![R::Rtype { f7: 0, f3: 6, rd: r(0)?, rs1: r(1)?, rs2: r(2)? }],
        "mul" => vec![R::Rtype { f7: 1, f3: 0, rd: r(0)?, rs1: r(1)?, rs2: r(2)? }],
        "div" => vec![R::Rtype { f7: 1, f3: 4, rd: r(0)?, rs1: r(1)?, rs2: r(2)? }],
        "rem" => vec![R::Rtype { f7: 1, f3: 6, rd: r(0)?, rs1: r(1)?, rs2: r(2)? }],
        "lw" => { let (b, o) = memref(a[1])?; vec![R::Itype { op: 0x03, f3: 2, rd: r(0)?, rs1: b, imm: o }] }
        "ld" => { let (b, o) = memref(a[1])?; vec![R::Itype { op: 0x03, f3: 3, rd: r(0)?, rs1: b, imm: o }] }
        "sw" => { let (b, o) = memref(a[1])?; vec![R::Stype { f3: 2, rs1: b, rs2: r(0)?, imm: o }] }
        "sd" => { let (b, o) = memref(a[1])?; vec![R::Stype { f3: 3, rs1: b, rs2: r(0)?, imm: o }] }
        "beq" => vec![R::Btype { f3: 0, rs1: r(0)?, rs2: r(1)?, lbl: a[2].into() }],
        "bne" => vec![R::Btype { f3: 1, rs1: r(0)?, rs2: r(1)?, lbl: a[2].into() }],
        "beqz" => vec![R::Btype { f3: 0, rs1: r(0)?, rs2: 0, lbl: a[1].into() }],
        "bnez" => vec![R::Btype { f3: 1, rs1: r(0)?, rs2: 0, lbl: a[1].into() }],
        "j" => vec![R::Jtype { rd: 0, lbl: a[0].into() }],
        "jal" => vec![R::Jtype { rd: r(0)?, lbl: a[1].into() }],
        "jalr" => vec![R::Itype { op: 0x67, f3: 0, rd: r(0)?, rs1: r(1)?, imm: imm(2)? }],
        _ => return Err(format!("unknown riscv op {op}")),
    })
}

fn enc_r(f7: u32, f3: u32, rd: u32, rs1: u32, rs2: u32) -> u32 {
    (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | 0x33
}
fn enc_i(op: u32, f3: u32, rd: u32, rs1: u32, imm: i32) -> u32 {
    (((imm as u32) & 0xfff) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op
}
fn enc_s(f3: u32, rs1: u32, rs2: u32, imm: i32) -> u32 {
    let i = imm as u32;
    (((i >> 5) & 0x7f) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | ((i & 0x1f) << 7) | 0x23
}
fn enc_b(f3: u32, rs1: u32, rs2: u32, imm: i32) -> u32 {
    let i = imm as u32;
    (((i >> 12) & 1) << 31) | (((i >> 5) & 0x3f) << 25) | (rs2 << 20) | (rs1 << 15)
        | (f3 << 12) | (((i >> 1) & 0xf) << 8) | (((i >> 11) & 1) << 7) | 0x63
}
fn enc_j(rd: u32, imm: i32) -> u32 {
    let i = imm as u32;
    (((i >> 20) & 1) << 31) | (((i >> 1) & 0x3ff) << 21) | (((i >> 11) & 1) << 20)
        | (((i >> 12) & 0xff) << 12) | (rd << 7) | 0x6f
}

/// Assemble RISC-V text to little-endian machine code (two-pass label resolution).
pub fn assemble_riscv(asm: &str) -> Result<Vec<u8>, String> {
    let mut prog: Vec<R> = Vec::new();
    let mut labels: BTreeMap<String, usize> = BTreeMap::new();
    for line in asm.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('.') { continue; }
        if let Some(name) = t.strip_suffix(':') {
            labels.insert(name.trim().to_string(), prog.len());
            continue;
        }
        prog.extend(parse_line(t)?);
    }
    let mut out = Vec::new();
    for (i, ins) in prog.iter().enumerate() {
        let w = match ins {
            R::Rtype { f7, f3, rd, rs1, rs2 } => enc_r(*f7, *f3, *rd, *rs1, *rs2),
            R::Itype { op, f3, rd, rs1, imm } => enc_i(*op, *f3, *rd, *rs1, *imm),
            R::Stype { f3, rs1, rs2, imm } => enc_s(*f3, *rs1, *rs2, *imm),
            R::Lui { rd, imm } => (imm << 12) | (rd << 7) | 0x37,
            R::Btype { f3, rs1, rs2, lbl } => {
                let t = *labels.get(lbl).ok_or_else(|| format!("undefined label {lbl}"))?;
                enc_b(*f3, *rs1, *rs2, (t as i64 - i as i64) as i32 * 4)
            }
            R::Jtype { rd, lbl } => {
                let t = *labels.get(lbl).ok_or_else(|| format!("undefined label {lbl}"))?;
                enc_j(*rd, (t as i64 - i as i64) as i32 * 4)
            }
        };
        out.extend_from_slice(&w.to_le_bytes());
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Bounded RV64IM model core (verification only; not silicon).
// ---------------------------------------------------------------------------

fn rd_mem(mem: &BTreeMap<u64, u8>, addr: u64, n: usize) -> u64 {
    let mut v = 0u64;
    for k in 0..n { v |= (*mem.get(&(addr + k as u64)).unwrap_or(&0) as u64) << (8 * k); }
    v
}
fn wr_mem(mem: &mut BTreeMap<u64, u8>, addr: u64, n: usize, v: u64) {
    for k in 0..n { mem.insert(addr + k as u64, ((v >> (8 * k)) & 0xff) as u8); }
}
fn sx(v: u64, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((v << shift) as i64) >> shift
}

/// Execute emitted RV64IM bytes with a0..a2 = args; returns a0 at the outermost ret.
pub fn run(code: &[u8], args: [i64; 3]) -> Result<i64, String> {
    let mut reg = [0i64; 32];
    let mut mem: BTreeMap<u64, u8> = BTreeMap::new();
    reg[2] = 0x80000; // sp
    reg[10] = args[0]; reg[11] = args[1]; reg[12] = args[2];
    reg[1] = 0; // ra sentinel: outermost ret halts
    let mut pc: u64 = 0;
    for _ in 0..1_000_000 {
        if pc as usize + 4 > code.len() { return Err("pc out of range".into()); }
        let w = u32::from_le_bytes([code[pc as usize], code[pc as usize + 1], code[pc as usize + 2], code[pc as usize + 3]]);
        let op = w & 0x7f;
        let rd = ((w >> 7) & 31) as usize;
        let f3 = (w >> 12) & 7;
        let rs1 = ((w >> 15) & 31) as usize;
        let rs2 = ((w >> 20) & 31) as usize;
        let f7 = w >> 25;
        let imm_i = sx((w >> 20) as u64, 12);
        let imm_s = sx((((w >> 25) << 5) | ((w >> 7) & 31)) as u64, 12);
        let imm_b = sx(((((w >> 31) & 1) << 12) | (((w >> 7) & 1) << 11) | (((w >> 25) & 0x3f) << 5) | (((w >> 8) & 0xf) << 1)) as u64, 13);
        let imm_j = sx(((((w >> 31) & 1) << 20) | (((w >> 12) & 0xff) << 12) | (((w >> 20) & 1) << 11) | (((w >> 21) & 0x3ff) << 1)) as u64, 21);
        let mut next = pc + 4;
        let mut wv: Option<i64> = None;
        match op {
            0x37 => wv = Some((w as i64 >> 12) << 12), // lui
            0x13 => wv = Some(match f3 {
                0 => reg[rs1].wrapping_add(imm_i),
                3 => ((reg[rs1] as u64) < (imm_i as u64)) as i64,
                4 => reg[rs1] ^ imm_i,
                _ => return Err(format!("bad I f3 {f3}")),
            }),
            0x03 => {
                let addr = (reg[rs1].wrapping_add(imm_i)) as u64;
                let n = if f3 == 3 { 8 } else { 4 };
                let v = rd_mem(&mem, addr, n);
                wv = Some(if f3 == 3 { v as i64 } else { sx(v, 32) });
            }
            0x23 => {
                let addr = (reg[rs1].wrapping_add(imm_s)) as u64;
                let n = if f3 == 3 { 8 } else { 4 };
                wr_mem(&mut mem, addr, n, reg[rs2] as u64);
            }
            0x33 => {
                let (a, b) = (reg[rs1], reg[rs2]);
                wv = Some(match (f7, f3) {
                    (0, 0) => a.wrapping_add(b),
                    (0x20, 0) => a.wrapping_sub(b),
                    (0, 7) => a & b,
                    (0, 6) => a | b,
                    (0, 2) => (a < b) as i64,
                    (0, 3) => ((a as u64) < (b as u64)) as i64,
                    (1, 0) => a.wrapping_mul(b),
                    (1, 4) => if b == 0 { -1 } else { a.wrapping_div(b) },
                    (1, 6) => if b == 0 { a } else { a.wrapping_rem(b) },
                    _ => return Err(format!("bad R f7 {f7} f3 {f3}")),
                });
            }
            0x63 => {
                let (a, b) = (reg[rs1], reg[rs2]);
                let take = match f3 { 0 => a == b, 1 => a != b, 4 => a < b, 5 => a >= b, _ => return Err("bad B".into()) };
                if take { next = (pc as i64 + imm_b) as u64; }
            }
            0x6f => { if rd != 0 { reg[rd] = (pc + 4) as i64; } next = (pc as i64 + imm_j) as u64; }
            0x67 => {
                let t = (reg[rs1].wrapping_add(imm_i)) as u64 & !1;
                if rd != 0 { reg[rd] = (pc + 4) as i64; }
                if t == 0 { return Ok(reg[10]); }
                next = t;
            }
            _ => return Err(format!("bad opcode {op:#x}")),
        }
        if let Some(v) = wv { if rd != 0 { reg[rd] = v; } }
        reg[0] = 0;
        pc = next;
    }
    Err("fuel exhausted".into())
}