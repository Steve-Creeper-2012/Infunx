//! End-to-end: Infunx source -> transpile -> rustc -> run -> check output.

use std::fs;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn rustc() -> String {
    "rustc".to_string()
}

#[test]
fn full_pipeline_runs() {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("infunx_e2e_{}", n));
    fs::create_dir_all(&dir).unwrap();

    // Infunx source: gpu fn mutates a slice, built-in sum reduces it.
    let infx = r#"
gpu fn brighten(pixels: &mut [f32], amount: f32) -> () {
    for p in pixels {
        *p = *p + amount;
    }
}

fn main() {
    let mut data = vec![1.0f32, 2.0, 3.0, 4.0];
    brighten(&mut data, 0.5);
    let total = sum(&data);
    println!("TOTAL={}", total);
}
"#;

    let infx_path = dir.join("test.infx");
    let rs_path = dir.join("test.rs");
    let bin_path = dir.join("test_bin");
    fs::write(&infx_path, infx).unwrap();

    // 1. transpile via CLI
    let compiler_bin = env!("CARGO_BIN_EXE_infunx-compiler");
    let t = Command::new(compiler_bin)
        .arg(&infx_path)
        .arg(&rs_path)
        .output()
        .unwrap();
    assert!(t.status.success(), "transpile failed: {}", String::from_utf8_lossy(&t.stderr));

    let generated = fs::read_to_string(&rs_path).unwrap();
    assert!(generated.contains("fn brighten"), "gpu fn not stripped");
    assert!(generated.contains("for p in pixels.iter_mut()"), "for not converted");

    // 2. rustc compile
    let c = Command::new(rustc()).arg(&rs_path).arg("-o").arg(&bin_path).output().unwrap();
    assert!(c.status.success(), "rustc failed: {}", String::from_utf8_lossy(&c.stderr));

    // 3. run
    let r = Command::new(&bin_path).output().unwrap();
    assert!(r.status.success(), "run failed: {}", String::from_utf8_lossy(&r.stderr));
    let stdout = String::from_utf8_lossy(&r.stdout);
    // 1.5+2.5+3.5+4.5 = 12
    assert!(stdout.contains("TOTAL=12"), "unexpected output: {}", stdout);
}
