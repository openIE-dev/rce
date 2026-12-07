#![no_main]
//! Code-generator fuzzing. Any input decodes (through `irgen`) to a rich expression and a kernel
//! program with local functions, permuted and stack-passed arguments, captures and loops; see
//! `competence_catalog::irgen::check_codegen` for the properties. Inputs that once failed live in
//! `tests/fuzz_regressions/` and are replayed by `cargo test --test fuzz_regressions`.

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Err(violation) = competence_catalog::irgen::check_codegen(data) {
        panic!("{violation}");
    }
});
