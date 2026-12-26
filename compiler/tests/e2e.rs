//! End-to-end for pseudo single-source heterogeneous:
//!   - CPU: Rust passthrough + submit wrappers compile and run.
//!   - GPU: gpu fn -> WGSL -> SPIR-V 1.6 + MSL, and real Metal execution.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn tmpdir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("infx_{}_{}", tag, n));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn runtime_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("runtime")
}

fn sample(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests").join(name)
}

#[test]
fn cpu_passthrough_and_submit_wrappers_compile() {
    let dir = tmpdir("cpu");
    let infx = r#"
gpu fn matmul(a: &[f32], b: &[f32], c: &mut [f32], n: usize) {
    let i = block_idx() * block_dim() + thread_idx();
    let row = i / n;
    let col = i % n;
    let mut acc = 0.0f32;
    for k in 0..n {
        acc = acc + a[row * n + k] * b[k * n + col];
    }
    c[i] = acc;
}

fn main() {
    let n = 2usize;
    let a = vec![1.0f32, 2.0, 3.0, 4.0];
    let b = vec![5.0f32, 6.0, 7.0, 8.0];
    let mut c = vec![0.0f32; n * n];
    matmul(&a, &b, &mut c, n);
    println!("RUST_PASSTHROUGH_OK");
}
"#;
    let infx_path = dir.join("matmul.infx");
    let rs_path = dir.join("matmul.rs");
    let bin_path = dir.join("matmul_bin");
    fs::write(&infx_path, infx).unwrap();

    let compiler_bin = env!("CARGO_BIN_EXE_infunx-compiler");
    let t = Command::new(compiler_bin).arg(&infx_path).arg(&rs_path).output().unwrap();
    assert!(t.status.success(), "transpile failed: {}", String::from_utf8_lossy(&t.stderr));

    let generated = fs::read_to_string(&rs_path).unwrap();
    assert!(generated.contains("RUST_PASSTHROUGH_OK"), "Rust not passed through");
    assert!(generated.contains("infunx_rt::launch"), "Metal submit missing");
    assert!(generated.contains("[[buffer("), "MSL not embedded in wrapper");
    assert!(!generated.contains("__tid"), "software grid simulation should be gone");

    let c = Command::new("rustc")
        .arg(&rs_path)
        .arg("-L").arg(format!("native={}", runtime_dir().display()))
        .arg("-o").arg(&bin_path).output().unwrap();
    assert!(c.status.success(), "rustc failed: {}", String::from_utf8_lossy(&c.stderr));
}

#[test]
fn gpu_backend_writes_spirv_and_msl() {
    let dir = tmpdir("gpu");
    let infx = fs::read_to_string(
        sample("matmul.infx")
    ).unwrap();
    let infx_path = dir.join("matmul.infx");
    let rs_path = dir.join("matmul.rs");
    fs::write(&infx_path, &infx).unwrap();

    let compiler_bin = env!("CARGO_BIN_EXE_infunx-compiler");
    let t = Command::new(compiler_bin)
        .arg("--gpu").arg(&infx_path).arg(&rs_path).output().unwrap();
    assert!(t.status.success(), "transpile --gpu failed: {}", String::from_utf8_lossy(&t.stderr));

    let bytes = fs::read(dir.join("matmul_matmul.spv")).expect("spv file missing");
    assert!(bytes.len() > 100);
    let words: Vec<u32> = bytes.chunks(4).map(|c| u32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect();
    assert_eq!(words[0], 0x07230203, "bad SPIR-V magic");
    assert_eq!(((words[1] >> 16) & 0xff, (words[1] >> 8) & 0xff), (1, 6), "not SPIR-V 1.6");

    let msl = fs::read_to_string(dir.join("matmul_matmul.metal")).unwrap();
    assert!(msl.contains("kernel void matmul"), "no MSL kernel");
    assert!(!msl.contains("user(fake0)"), "invalid MSL binding");
}

#[cfg(target_os = "macos")]
#[test]
fn real_metal_execution_matmul() {
    let dir = tmpdir("metal");
    let infx = fs::read_to_string(
        sample("matmul.infx")
    ).unwrap();
    let infx_path = dir.join("matmul.infx");
    let rs_path = dir.join("matmul.rs");
    let bin_path = dir.join("matmul_bin");
    fs::write(&infx_path, &infx).unwrap();

    let compiler_bin = env!("CARGO_BIN_EXE_infunx-compiler");
    let t = Command::new(compiler_bin)
        .arg("--gpu").arg(&infx_path).arg(&rs_path).output().unwrap();
    assert!(t.status.success(), "transpile failed: {}", String::from_utf8_lossy(&t.stderr));

    let c = Command::new("rustc")
        .arg(&rs_path)
        .arg("-L").arg(format!("native={}", runtime_dir().display()))
        .arg("-o").arg(&bin_path).output().unwrap();
    assert!(c.status.success(), "rustc failed: {}", String::from_utf8_lossy(&c.stderr));

    let r = Command::new(&bin_path).output().unwrap();
    let stdout = String::from_utf8_lossy(&r.stdout);
    let stderr = String::from_utf8_lossy(&r.stderr);
    assert!(r.status.success(), "run failed: {} {}", stdout, stderr);
    assert!(stdout.contains("C=[19.0, 22.0, 43.0, 50.0]"), "GPU result wrong: {} {}", stdout, stderr);
    assert!(stdout.contains("METAL MATMUL OK"), "no OK marker: {}", stdout);
}

/// Compile an .infx string with --gpu, rustc-link with Metal runtime, and run.
fn compile_and_run(infx: &str, tag: &str) -> (String, String) {
    let dir = tmpdir(tag);
    let infx_path = dir.join("t.infx");
    let rs_path = dir.join("t.rs");
    let bin_path = dir.join("t_bin");
    fs::write(&infx_path, infx).unwrap();
    let compiler_bin = env!("CARGO_BIN_EXE_infunx-compiler");
    let t = Command::new(compiler_bin)
        .arg("--gpu").arg(&infx_path).arg(&rs_path).output().unwrap();
    assert!(t.status.success(), "transpile: {}", String::from_utf8_lossy(&t.stderr));
    let c = Command::new("rustc")
        .arg(&rs_path)
        .arg("-L").arg(format!("native={}", runtime_dir().display()))
        .arg("-o").arg(&bin_path).output().unwrap();
    assert!(c.status.success(), "rustc: {}", String::from_utf8_lossy(&c.stderr));
    let r = Command::new(&bin_path).output().unwrap();
    (String::from_utf8_lossy(&r.stdout).to_string(), String::from_utf8_lossy(&r.stderr).to_string())
}

#[test]
fn render_stages_sample_compiles_and_runs() {
    let infx = fs::read_to_string(sample("render_stages.infx")).unwrap();
    let (stdout, stderr) = compile_and_run(&infx, "render");
    assert!(stdout.contains("Vertex pipeline 'vs'"), "{} {}", stdout, stderr);
    assert!(stdout.contains("Fragment pipeline 'fs'"), "{} {}", stdout, stderr);
    assert!(stdout.contains("render stages parsed"), "{} {}", stdout, stderr);
}

#[test]
fn render_stages_gpu_ir_generated() {
    let dir = tmpdir("render_ir");
    let infx = fs::read_to_string(sample("render_stages.infx")).unwrap();
    let infx_path = dir.join("render.infx");
    let rs_path = dir.join("render.rs");
    fs::write(&infx_path, &infx).unwrap();
    let compiler_bin = env!("CARGO_BIN_EXE_infunx-compiler");
    let t = Command::new(compiler_bin)
        .arg("--gpu").arg(&infx_path).arg(&rs_path).output().unwrap();
    let out = String::from_utf8_lossy(&t.stdout).to_string();
    assert!(out.contains("(vertex fn)"));
    assert!(out.contains("(fragment fn)"));
    assert!(out.contains("no direct SPIR-V lowering"), "raygen/hit/miss must be honestly reported: {}", out);
    let spv = fs::read(dir.join("render_vs.spv")).unwrap();
    let words: Vec<u32> = spv.chunks(4).map(|c| u32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect();
    assert_eq!(words[0], 0x07230203);
    let msl = fs::read_to_string(dir.join("render_fs.metal")).unwrap();
    assert!(msl.contains("fragment"));
}

#[test]
fn all_shader_stages_parse_without_rust_leak() {
    let src = r#"
mesh fn m() {}
hit fn h() {}
miss fn s() {}
fn main() { m(); h(); s(); println!("OK"); }
"#;
    let (stdout, _) = compile_and_run(src, "stages");
    assert!(stdout.contains("OK"));
    assert!(stdout.contains("Mesh pipeline"), "{}", stdout);
}

#[test]
fn compute_with_vec3_types_compiles_and_runs() {
    let src = r#"
gpu fn copy3(a: &[f32], o: &mut [f32]) {
    let i = block_idx() * block_dim() + thread_idx();
    o[i] = a[i] * 2.0;
}
fn main() {
    let a = vec![1.0f32, 2.0, 3.0, 4.0];
    let mut o = vec![0.0f32; 4];
    let p = vec3(1.0, 2.0, 3.0);
    copy3(&a, &mut o);
    println!("p={:?} o={:?}", p, o);
    assert_eq!(o, vec![2.0f32, 4.0, 6.0, 8.0]);
}
"#;
    let (stdout, stderr) = compile_and_run(src, "vec3");
    assert!(stdout.contains("o=[2.0, 4.0, 6.0, 8.0]"), "{} {}", stdout, stderr);
}

#[cfg(target_os = "macos")]
#[test]
fn real_metal_multiple_sizes() {
    // Several sizes of vector scale to exercise grid > 1 workgroup (64 threads).
    for n in [4usize, 64, 100, 257] {
        let src = r#"
gpu fn scale(a: &[f32], o: &mut [f32], n: usize) {
    let i = block_idx() * block_dim() + thread_idx();
    if i < n { o[i] = a[i] * 3.0; }
}
fn main() {
    let n = NVALusize;
    let a: Vec<f32> = (0..n).map(|x| x as f32).collect();
    let mut o = vec![0.0f32; n];
    scale(&a, &mut o, n);
    let ok = o.iter().enumerate().all(|(i, &v)| v == (i as f32) * 3.0);
    println!("SIZE_OK={}", ok);
    assert!(ok);
}
"#.replace("NVAL", &n.to_string());
        let (stdout, stderr) = compile_and_run(&src, "metal_sizes");
        assert!(stdout.contains("SIZE_OK=true"), "n={} {} {}", n, stdout, stderr);
    }
}

#[cfg(target_os = "macos")]
#[test]
fn mode_full_single_file_metallib_embedded() {
    let dir = tmpdir("mode_full");
    let infx = fs::read_to_string(sample("matmul.infx")).unwrap();
    let infx_path = dir.join("matmul.infx");
    fs::write(&infx_path, &infx).unwrap();
    let compiler_bin = env!("CARGO_BIN_EXE_infunx-compiler");
    let metalc = runtime_dir().join("metalc");
    let t = Command::new(compiler_bin)
        .arg("--mode=full").arg("--metalc").arg(&metalc)
        .arg(&infx_path).arg(dir.join("app")).output().unwrap();
    assert!(t.status.success(), "mode=full: {}", String::from_utf8_lossy(&t.stderr));
    let rs = fs::read_to_string(dir.join("app.rs")).unwrap();
    assert!(rs.contains("include_bytes!"), "metallib not embedded");
    assert!(rs.contains("launch_lib"), "should use launch_lib path");
    let c = Command::new("rustc")
        .arg(dir.join("app.rs"))
        .arg("-L").arg(format!("native={}", runtime_dir().display()))
        .arg("-o").arg(dir.join("app_bin")).output().unwrap();
    assert!(c.status.success(), "rustc: {}", String::from_utf8_lossy(&c.stderr));
    // Delete metallib source to prove the executable is self-contained.
    fs::remove_file(dir.join("app_matmul.metallib")).ok();
    let r = Command::new(dir.join("app_bin")).output().unwrap();
    let stdout = String::from_utf8_lossy(&r.stdout);
    assert!(stdout.contains("C=[19.0, 22.0, 43.0, 50.0]"), "{}", stdout);
}

#[test]
fn mode_infxir_packs_cpu_and_vooda_source() {
    let dir = tmpdir("mode_infxir");
    let infx = fs::read_to_string(sample("matmul.infx")).unwrap();
    let infx_path = dir.join("matmul.infx");
    fs::write(&infx_path, &infx).unwrap();
    let fake_cpu = b"\xcf\xfa\xed\xfeFAKE_MACH_O";
    let cpu_path = dir.join("cpu.bin");
    fs::write(&cpu_path, fake_cpu).unwrap();
    let ir_path = dir.join("matmul.infxir");
    let compiler_bin = env!("CARGO_BIN_EXE_infunx-compiler");
    let t = Command::new(compiler_bin)
        .arg("--mode=infxir").arg("--cpu-bin").arg(&cpu_path)
        .arg(&infx_path).arg(&ir_path).output().unwrap();
    assert!(t.status.success(), "mode=infxir: {}", String::from_utf8_lossy(&t.stderr));
    let bytes = fs::read(&ir_path).unwrap();
    let ir = infunx_compiler::infxir::unpack(&bytes).unwrap();
    assert_eq!(ir.cpu_bin, fake_cpu);
    assert_eq!(ir.shaders.len(), 1);
    assert_eq!(ir.shaders[0].name, "matmul");
    assert_eq!(ir.shaders[0].stage, infunx_compiler::Stage::Compute);
    assert!(ir.shaders[0].source.contains("gpu fn matmul"));
    assert_eq!(ir.meta.get("format").unwrap(), "infxir");
}

#[cfg(target_os = "macos")]
#[test]
fn vooda02_raster_triangle_real_gpu() {
    let dir = tmpdir("raster");
    let infx = fs::read_to_string(sample("triangle.infx")).unwrap();
    let infx_path = dir.join("triangle.infx");
    let rs_path = dir.join("triangle.rs");
    let bin_path = dir.join("triangle_bin");
    fs::write(&infx_path, &infx).unwrap();
    let compiler_bin = env!("CARGO_BIN_EXE_infunx-compiler");
    let t = Command::new(compiler_bin)
        .arg("--dump-ir").arg(&infx_path).arg(&rs_path).output().unwrap();
    assert!(t.status.success(), "transpile: {}", String::from_utf8_lossy(&t.stderr));
    // Vertex & fragment must both lower to SPIR-V 1.6 (authoritative IR).
    for name in ["vs", "fs"] {
        let spv = fs::read(dir.join(format!("triangle_{}.spv", name))).unwrap();
        assert_eq!(&spv[0..4], &0x07230203u32.to_le_bytes());
    }
    let c = Command::new("rustc")
        .arg(&rs_path)
        .arg("-L").arg(format!("native={}", runtime_dir().display()))
        .arg("-o").arg(&bin_path).output().unwrap();
    assert!(c.status.success(), "rustc: {}", String::from_utf8_lossy(&c.stderr));
    let r = Command::new(&bin_path).output().unwrap();
    let stdout = String::from_utf8_lossy(&r.stdout);
    assert!(stdout.contains("CENTER=[0, 0, 255, 255]"), "{}", stdout);
    assert!(stdout.contains("RASTER TRIANGLE OK"), "{}", stdout);
}

#[cfg(target_os = "macos")]
#[test]
fn vooda02_geometry_builtins_real_gpu() {
    let src = r#"
gpu fn geom(a: &[f32], o: &mut [f32], n: usize) {
    let i = block_idx() * block_dim() + thread_idx();
    if i < n {
        let v = vec3(a[i * 3], a[i * 3 + 1], a[i * 3 + 2]);
        let u = vec3(1.0, 0.0, 0.0);
        o[i] = dot(v, u) + length(v) - distance(v, u);
    }
}
fn main() {
    let a = vec![3.0f32, 4.0, 0.0];
    let mut o = vec![0.0f32; 1];
    geom(&a, &mut o, 1);
    let expect = 3.0 + 5.0 - 20.0f32.sqrt();
    println!("GEOM={}", o[0]);
    assert!((o[0] - expect).abs() < 0.001);
}
"#;
    let (stdout, stderr) = compile_and_run(src, "geom");
    assert!(stdout.contains("GEOM=3.527864"), "{} {}", stdout, stderr);
}

/// Compile an .infx sample file from tests/ and run it on the GPU.
fn run_sample(name: &str) -> String {
    let infx = fs::read_to_string(sample(name)).unwrap();
    let (stdout, stderr) = compile_and_run(&infx, name);
    assert!(stdout.contains("OK"), "{} failed:\n{}\n{}", name, stdout, stderr);
    stdout
}

#[cfg(target_os = "macos")]
#[test]
fn vooda02_transform_matrix_and_color_varying() {
    let out = run_sample("xform.infx");
    assert!(out.contains("XFORM TRIANGLE OK"), "{}", out);
}

#[cfg(target_os = "macos")]
#[test]
fn vooda02_depth_test_occlusion() {
    let out = run_sample("depth.infx");
    assert!(out.contains("DEPTH TEST OK"), "{}", out);
}

#[cfg(target_os = "macos")]
#[test]
fn vooda02_raygen_software_raytracing() {
    let out = run_sample("raygen.infx");
    assert!(out.contains("RAYGEN SOFTWARE RT OK"), "{}", out);
}
