//! CLI: infunx-compiler <input.infx> [output.rs]
//! Reads Infunx source, writes Rust source (CPU backend).

use std::env;
use std::fs;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: infunx-compiler <input.infx> [output.rs]");
        std::process::exit(2);
    }
    let input = &args[1];
    let output = args.get(2).cloned().unwrap_or_else(|| "out.rs".to_string());

    let src = match fs::read_to_string(input) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("cannot read {}: {}", input, e);
            std::process::exit(1);
        }
    };
    match infunx_compiler::transpile(&src) {
        Ok(code) => {
            if let Err(e) = fs::write(&output, code) {
                eprintln!("cannot write {}: {}", output, e);
                std::process::exit(1);
            }
            println!("transpiled {} -> {}", input, output);
        }
        Err(e) => {
            eprintln!("transpile error: {}", e);
            std::process::exit(1);
        }
    }
}
