//! Emit all 18 kernel programs + negative/zero cases as standalone static RISC-V RV64IM ELF64
//! executables into a directory and write a manifest JSON for real `qemu-riscv64` verification.

use competence_catalog::compiler::{Arch, Target};
use competence_catalog::kernel::compile_program;
use competence_catalog::riscv::{emit_elf64_linux, run_elf64};
use serde_json::json;

const CASES: &[(&str, [i64; 3], i128)] = &[
    ("let s = 0; let i = 0; while i < 5 { s = s + i; i = i + 1; } return s;", [2, 3, 4], 10),
    ("let s = 0; for i in 0..5 { s = s + i; } return s;", [2, 3, 4], 10),
    ("let x = a; if x < b { x = c; } else { x = 0; } return x;", [2, 3, 4], 4),
    ("return a + b * c;", [2, 3, 4], 14),
    ("let x = a; while x < c { x = x + 1; } return x;", [2, 3, 4], 4),
    ("fn add(x, y) { return x + y; } let r = add(a, b); return r * c;", [2, 3, 4], 20),
    ("fn fib(n) { if n < 2 { return n; } let x = fib(n - 1); let y = fib(n - 2); return x + y; } return fib(a + 3);", [2, 3, 4], 5),
    ("fn noop(x) { return x; } noop(a); return b;", [2, 3, 4], 3),
    ("fn f4(p,q,r,s) { return p+q+r+s; } return f4(a,b,c,a);", [2, 3, 4], 11),
    ("fn f5(p,q,r,s,t) { return p+q+r+s+t; } return f5(a,b,c,a,b);", [2, 3, 4], 14),
    ("fn f6(p,q,r,s,t,u) { return p+q+r+s+t+u; } return f6(a,b,c,a,b,c);", [2, 3, 4], 18),
    ("match a { 2 => return b; 3 => return c; _ => return 0; }", [2, 3, 4], 3),
    ("match c { 2 => return a; y => return y + b; }", [2, 3, 4], 7),
    ("match a + b { 5 => return c; _ => return 0; }", [2, 3, 4], 4),
    ("fn f8(p,q,r,s,t,u,v,w) { return p+q+r+s+t+u+v+w; } return f8(a,b,c,a,b,c,a,b);", [2, 3, 4], 23),
    ("fn f10(p,q,r,s,t,u,v,w,x,y) { return p+q+r+s+t+u+v+w+x+y; } return f10(a,b,c,a,b,c,a,b,c,a);", [2, 3, 4], 29),
    ("fn g8(p,q,r,s,t,u,v,w) { match p { 2 => return q+r+s+t+u+v+w; _ => return 0; } } return g8(a,b,c,a,b,c,a,b);", [2, 3, 4], 21),
    ("let k = 5; fn addk(x) { return x + k; } fn twice(y) { let p = addk(y); let q = addk(y); return p + q; } return twice(a);", [2, 3, 4], 14),
    ("async fn work(x) { return x * c; } let r = await work(a); return r;", [2, 3, 4], 8),
    ("return 0 - (a * 100 + b * 10 + c);", [2, 3, 4], -234),
];

fn main() {
    let out_dir = std::env::args()
        .nth(1)
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("rce-rv64-elf-suite"));
    std::fs::create_dir_all(&out_dir).unwrap();
    let t = Target { arch: Arch::RiscV, has_fma: false };
    let mut manifest = Vec::new();
    for (idx, (src, args, want)) in CASES.iter().enumerate() {
        let asm = compile_program(src, &t).unwrap();
        let elf = emit_elf64_linux(&asm, *args).unwrap();
        let (model_out, rc) = run_elf64(&elf).unwrap();
        assert_eq!(rc, 0);
        assert_eq!(model_out.trim().parse::<i128>().unwrap(), *want);
        let fname = format!("rv64_case_{idx:02}");
        std::fs::write(out_dir.join(&fname), &elf).unwrap();
        manifest.push(json!({
            "idx": idx,
            "bin": fname,
            "bytes": elf.len(),
            "expected": want.to_string(),
            "src": src,
        }));
    }
    std::fs::write(
        out_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
    println!("emitted {} RV64IM ELF64 binaries -> {}", manifest.len(), out_dir.display());
}
