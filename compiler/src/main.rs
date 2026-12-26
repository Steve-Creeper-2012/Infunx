//! CLI: infunx-compiler [--gpu] <input.infx> [output.rs]
//! Reads Infunx source, writes Rust source (CPU passthrough + submit wrappers).
//! With --gpu, also writes per-shader WGSL / SPIR-V 1.6 / MSL when lowering is supported.

use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = env::args().collect();
    let gpu = args.iter().any(|a| a == "--gpu");
    let positional: Vec<&String> = args.iter().skip(1).filter(|a| *a != "--gpu").collect();
    if positional.is_empty() {
        eprintln!("usage: infunx-compiler [--gpu] <input.infx> [output.rs]");
        std::process::exit(2);
    }
    let input = positional[0].clone();
    let output = positional.get(1).map(|s| (*s).clone()).unwrap_or_else(|| "out.rs".to_string());

    let src = match fs::read_to_string(&input) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("cannot read {}: {}", input, e);
            std::process::exit(1);
        }
    };

    // CPU backend
    let code = match infunx_compiler::transpile(&src) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("transpile error: {}", e);
            std::process::exit(1);
        }
    };
    if let Err(e) = fs::write(&output, code) {
        eprintln!("cannot write {}: {}", output, e);
        std::process::exit(1);
    }
    println!("[cpu] {} -> {}", input, output);

    // GPU backend (verification): lower each shader to WGSL -> SPIR-V 1.6 / MSL.
    // Stages without a WGSL lowering (mesh / ray tracing) are reported honestly.
    if gpu {
        let (kernels, _) = match infunx_compiler::parse_kernels(&src) {
            Ok(k) => k,
            Err(e) => { eprintln!("parse error: {}", e); std::process::exit(1); }
        };
        let base = PathBuf::from(&output);
        let stem = base.file_stem().and_then(|s| s.to_str()).unwrap_or("out");
        let dir = base.parent().unwrap_or_else(|| std::path::Path::new("."));
        for k in &kernels {
            let (wgsl, spv) = match infunx_compiler::gpu::compile_kernel(k) {
                Ok(r) => r,
                Err(e) => { println!("[gpu] {} ({}): {}", k.name, k.stage.keyword(), e); continue; }
            };
            let msl = match infunx_compiler::gpu::compile_kernel_msl(k) {
                Ok(m) => m,
                Err(e) => { println!("[gpu/MSL] {} ({}): {}", k.name, k.stage.keyword(), e); continue; }
            };
            let wgsl_path = dir.join(format!("{}_{}.wgsl", stem, k.name));
            let spv_path = dir.join(format!("{}_{}.spv", stem, k.name));
            let msl_path = dir.join(format!("{}_{}.metal", stem, k.name));
            fs::write(&wgsl_path, &wgsl).ok();
            fs::write(&msl_path, &msl).ok();
            let bytes: Vec<u8> = spv.iter().flat_map(|w| w.to_le_bytes()).collect();
            fs::write(&spv_path, &bytes).ok();
            println!("[gpu] {} ({}) -> {} ({} words / {} bytes), MSL -> {}",
                k.name, k.stage.keyword(), spv_path.display(), spv.len(), bytes.len(), msl_path.display());
        }
    }
}
