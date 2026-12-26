//! CLI: infunx-compiler [--mode=full|infxir] [options] <input.infx> [output]
//!
//! Mode=full (default): compile CPU (Rust) + GPU (precompiled metallib) into a
//!   single Mach-O executable. Requires --metalc (offline MSL->metallib tool).
//! Mode=infxir: compile CPU side only; package CPU native binary + vooda source
//!   into an .infxir container for target-machine compilation.
//!
//! Also: --dump-ir writes WGSL / SPIR-V 1.6 / MSL per shader (verification).

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn usage() -> ! {
    eprintln!("usage: infunx-compiler [--mode=full|infxir] [--metalc <path>] [--dump-ir] [--cpu-bin <path>] <input.infx> [output]");
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut mode = "full".to_string();
    let mut metalc: Option<String> = None;
    let mut dump_ir = false;
    let mut cpu_bin: Option<String> = None;
    let mut positional: Vec<String> = Vec::new();

    let mut i = 1usize;
    while i < args.len() {
        let a = &args[i];
        if let Some(eq) = a.find('=') {
            let k = &a[..eq];
            let v = a[eq + 1..].to_string();
            match k {
                "--mode" => mode = v,
                "--metalc" => metalc = Some(v),
                "--cpu-bin" => cpu_bin = Some(v),
                _ => usage(),
            }
            i += 1;
            continue;
        }
        match a.as_str() {
            "--mode" => { mode = args.get(i + 1).cloned().unwrap_or_else(|| usage()); i += 2; }
            "--metalc" => { metalc = Some(args.get(i + 1).cloned().unwrap_or_else(|| usage())); i += 2; }
            "--cpu-bin" => { cpu_bin = Some(args.get(i + 1).cloned().unwrap_or_else(|| usage())); i += 2; }
            "--dump-ir" | "--gpu" => { dump_ir = true; i += 1; }
            s if s.starts_with("--") => usage(),
            s => { positional.push(s.to_string()); i += 1; }
        }
    }
    if positional.is_empty() { usage(); }
    let input = positional[0].clone();
    let output = positional.get(1).cloned().unwrap_or_else(|| match mode.as_str() {
        "infxir" => "out.infxir".to_string(),
        _ => "out".to_string(),
    });

    let src = match fs::read_to_string(&input) {
        Ok(s) => s,
        Err(e) => { eprintln!("cannot read {}: {}", input, e); std::process::exit(1); }
    };
    let (kernels, _) = match infunx_compiler::parse_kernels(&src) {
        Ok(k) => k,
        Err(e) => { eprintln!("parse error: {}", e); std::process::exit(1); }
    };

    let out_path = PathBuf::from(&output);
    let dir = out_path.parent().filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let stem = out_path.file_stem().and_then(|s| s.to_str()).unwrap_or("out");

    if dump_ir {
        for k in &kernels {
            match infunx_compiler::gpu::compile_kernel(k) {
                Ok((wgsl, spv)) => {
                    let w = dir.join(format!("{}_{}.wgsl", stem, k.name));
                    let s = dir.join(format!("{}_{}.spv", stem, k.name));
                    fs::write(&w, &wgsl).ok();
                    let bytes: Vec<u8> = spv.iter().flat_map(|x| x.to_le_bytes()).collect();
                    fs::write(&s, &bytes).ok();
                    println!("[ir] {} ({}) -> {} ({} words)", k.name, k.stage.keyword(), s.display(), spv.len());
                }
                Err(e) => println!("[ir] {} ({}): {}", k.name, k.stage.keyword(), e),
            }
            match infunx_compiler::gpu::compile_kernel_msl(k) {
                Ok(msl) => { fs::write(dir.join(format!("{}_{}.metal", stem, k.name)), &msl).ok(); }
                Err(_) => {}
            }
        }
    }

    match mode.as_str() {
        "full" => {
            // Compile each compute shader's MSL -> metallib offline, then embed in Rust.
            let mut libs: BTreeMap<String, String> = BTreeMap::new();
            if let Some(ref metalc_path) = metalc {
                for k in &kernels {
                    if k.stage != infunx_compiler::Stage::Compute { continue; }
                    let msl = match infunx_compiler::gpu::compile_kernel_msl(k) {
                        Ok(m) => m,
                        Err(e) => { eprintln!("[full] MSL {}: {}", k.name, e); std::process::exit(1); }
                    };
                    let msl_path = dir.join(format!("{}_{}.metal", stem, k.name));
                    let lib_path = dir.join(format!("{}_{}.metallib", stem, k.name));
                    fs::write(&msl_path, &msl).ok();
                    let r = Command::new(metalc_path).arg(&msl_path).arg(&lib_path).output()
                        .unwrap_or_else(|e| { eprintln!("[full] metalc: {}", e); std::process::exit(1); });
                    if !r.status.success() {
                        eprintln!("[full] metalc failed: {}", String::from_utf8_lossy(&r.stderr));
                        std::process::exit(1);
                    }
                    // include_bytes! resolves relative to the generated .rs directory.
                    libs.insert(k.name.clone(), lib_path.file_name().unwrap().to_string_lossy().to_string());
                    println!("[full] {} -> {} ({} bytes)", k.name, lib_path.display(), fs::metadata(&lib_path).map(|m| m.len()).unwrap_or(0));
                }
            }
            let rs = match infunx_compiler::transpile_with_libs(&src, &libs) {
                Ok(r) => r,
                Err(e) => { eprintln!("transpile: {}", e); std::process::exit(1); }
            };
            let rs_path = dir.join(format!("{}.rs", stem));
            fs::write(&rs_path, &rs).ok();
            println!("[full] {} -> {}", input, rs_path.display());
            println!("[full] link: rustc {} -L native=<runtime_dir> -o {}", rs_path.display(), output);
        }
        "infxir" => {
            // CPU native binary + vooda source segments -> .infxir container.
            let cpu = match cpu_bin {
                Some(ref p) => fs::read(p).unwrap_or_else(|e| { eprintln!("read cpu-bin: {}", e); std::process::exit(1); }),
                None => Vec::new(), // placeholder; can be filled by caller / --cpu-bin
            };
            let shaders = infunx_compiler::infxir::shaders_from_kernels(&kernels);
            let mut meta = BTreeMap::new();
            meta.insert("os".into(), "macos".into());
            meta.insert("arch".into(), std::env::consts::ARCH.into());
            meta.insert("format".into(), "infxir".into());
            meta.insert("version".into(), "1".into());
            let blob = infunx_compiler::infxir::pack(&cpu, &shaders, &meta);
            fs::write(&out_path, &blob).unwrap_or_else(|e| { eprintln!("write infxir: {}", e); std::process::exit(1); });
            println!("[infxir] {} -> {} ({} bytes, {} vooda shaders, cpu_bin={} bytes)",
                input, out_path.display(), blob.len(), shaders.len(), cpu.len());
        }
        other => { eprintln!("unknown mode: {}", other); usage(); }
    }
}
