//! Infunx compiler v0.1+render — pseudo single-source heterogeneous.
//!
//! Model (steve 2026-12-20 / 12-26):
//!   - CPU side = Rust segments pass through verbatim; a same-named submit wrapper
//!     is generated for each GPU shader so call sites stay unchanged.
//!   - GPU side = shader compiled DIRECTLY to GPU IR (WGSL -> SPIR-V 1.6 / MSL).
//!     No Rust downgrade, no software grid simulation.
//!   - One execution flow spans CPU and GPU: CPU calls wrapper -> submit shader ->
//!     CPU suspends -> GPU runs -> CPU resumes.
//!
//! Shader stages: gpu fn (compute), vertex/fragment/mesh (rasterization),
//! raygen/hit/miss (ray tracing). See spec/README.md.

pub mod gpu;
pub mod caps;
pub mod spv;
pub mod infxir;

/// Submit runtime injected into generated CPU source.
/// Calls the Metal dylib (compiler/runtime/libinfunx_metal.dylib) via FFI.
const RT: &str = r#"
// ---- infunx CPU-side geometry type placeholders (real compute is on GPU) ----
#[allow(non_camel_case_types, non_snake_case, dead_code)]
mod vooda_types {
    pub type vec2 = [f32; 2];
    pub type vec3 = [f32; 3];
    pub type vec4 = [f32; 4];
    pub type ivec2 = [i32; 2];
    pub type ivec3 = [i32; 3];
    pub type ivec4 = [i32; 4];
    pub type uvec2 = [u32; 2];
    pub type uvec3 = [u32; 3];
    pub type uvec4 = [u32; 4];
    pub type mat3 = [[f32; 3]; 3];
    pub type mat4 = [[f32; 4]; 4];
    pub type quat = [f32; 4];
    pub type triangle = [vec3; 3];
    pub type ray = (vec3, vec3);
    pub type aabb = (vec3, vec3);
    pub type hit = (f32, vec3);
    pub fn vec2(x: f32, y: f32) -> vec2 { [x, y] }
    pub fn vec3(x: f32, y: f32, z: f32) -> vec3 { [x, y, z] }
    pub fn vec4(x: f32, y: f32, z: f32, w: f32) -> vec4 { [x, y, z, w] }
    // Column-major 4x4 matrices (m[col*4 + row]) matching GPU `transform`.
    pub fn mat4_mul(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
        let mut out = [0.0f32; 16];
        for c in 0..4 {
            for r in 0..4 {
                out[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
            }
        }
        out
    }
    /// Perspective projection (depth 0..1, matches Metal / Vulkan).
    pub fn mat4_perspective(fovy_rad: f32, aspect: f32, z_near: f32, z_far: f32) -> [f32; 16] {
        let f = 1.0f32 / (fovy_rad * 0.5).tan();
        let mut m = [0.0f32; 16];
        m[0] = f / aspect;
        m[5] = f;
        m[10] = z_far / (z_near - z_far);
        m[11] = -1.0;
        m[14] = (z_near * z_far) / (z_near - z_far);
        m
    }
    /// Look-at view matrix (right-handed, camera looks along -Z).
    pub fn mat4_look_at(eye: [f32; 3], center: [f32; 3], up: [f32; 3]) -> [f32; 16] {
        let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let cross = |a: [f32; 3], b: [f32; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let norm = |v: [f32; 3]| { let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt(); [v[0] / l, v[1] / l, v[2] / l] };
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let f = norm(sub(center, eye));
        let s = norm(cross(f, up));
        let u = cross(s, f);
        let mut m = [0.0f32; 16];
        m[0] = s[0]; m[4] = s[1]; m[8] = s[2]; m[12] = -dot(s, eye);
        m[1] = u[0]; m[5] = u[1]; m[9] = u[2]; m[13] = -dot(u, eye);
        m[2] = -f[0]; m[6] = -f[1]; m[10] = -f[2]; m[14] = dot(f, eye);
        m[15] = 1.0;
        m
    }
    pub fn mat4_translation(x: f32, y: f32, z: f32) -> [f32; 16] {
        let mut m = [0.0f32; 16];
        m[0] = 1.0; m[5] = 1.0; m[10] = 1.0; m[15] = 1.0;
        m[12] = x; m[13] = y; m[14] = z;
        m
    }
}
use vooda_types::*;
// ---- end geometry placeholders ----

// ---- infunx submit runtime (Metal backend) ----
#[allow(dead_code)]
mod infunx_rt {
    #[link(name = "infunx_metal", kind = "dylib")]
    extern "C" {
        fn infunx_metal_launch(
            msl: *const std::ffi::c_char,
            kernel_name: *const std::ffi::c_char,
            bufs: *const *mut u8,
            lens: *const usize,
            is_output: *const u8,
            n_bufs: i32,
            scalar_bytes: *const u8,
            scalar_len: usize,
            grid: u32,
            wg_size: u32,
        );
        fn infunx_metal_launch_lib(
            lib_bytes: *const u8,
            lib_len: usize,
            kernel_name: *const std::ffi::c_char,
            bufs: *const *mut u8,
            lens: *const usize,
            is_output: *const u8,
            n_bufs: i32,
            scalar_bytes: *const u8,
            scalar_len: usize,
            grid: u32,
            wg_size: u32,
        );
    }
    /// Launch from MSL source (dev / infxir mode).
    pub fn launch(
        msl: &str,
        kernel_name: &str,
        bufs: &mut [*mut u8],
        lens: &[usize],
        is_output: &[u8],
        scalar_bytes: &[u8],
        grid: usize,
        wg_size: u32,
    ) {
        let msl_c = std::ffi::CString::new(msl).unwrap();
        let name_c = std::ffi::CString::new(kernel_name).unwrap();
        unsafe {
            infunx_metal_launch(
                msl_c.as_ptr(), name_c.as_ptr(),
                bufs.as_ptr(), lens.as_ptr(), is_output.as_ptr(),
                bufs.len() as i32,
                scalar_bytes.as_ptr(), scalar_bytes.len(),
                grid as u32, wg_size,
            );
        }
    }
    /// Launch from precompiled metallib bytes (mode=full single-file artifact).
    pub fn launch_lib(
        lib_bytes: &[u8],
        kernel_name: &str,
        bufs: &mut [*mut u8],
        lens: &[usize],
        is_output: &[u8],
        scalar_bytes: &[u8],
        grid: usize,
        wg_size: u32,
    ) {
        let name_c = std::ffi::CString::new(kernel_name).unwrap();
        unsafe {
            infunx_metal_launch_lib(
                lib_bytes.as_ptr(), lib_bytes.len(), name_c.as_ptr(),
                bufs.as_ptr(), lens.as_ptr(), is_output.as_ptr(),
                bufs.len() as i32,
                scalar_bytes.as_ptr(), scalar_bytes.len(),
                grid as u32, wg_size,
            );
        }
    }
    #[link(name = "infunx_metal", kind = "dylib")]
    extern "C" {
        fn infunx_metal_render(
            vs_msl: *const std::ffi::c_char,
            fs_msl: *const std::ffi::c_char,
            verts: *const u8,
            vert_bytes: usize,
            mvp: *const u8,
            mvp_bytes: usize,
            out_pixels: *mut u8,
            width: i32,
            height: i32,
            vertex_count: i32,
            depth_enabled: i32,
            prim_type: i32,
            cull_mode: i32,
        );
    }
    /// Offscreen rasterization with pipeline options.
    pub fn render(
        vs_msl: &str, fs_msl: &str,
        verts: &[f32], out_pixels: &mut [u8],
        mvp: Option<&[f32]>, width: i32, height: i32, vertex_count: i32,
        depth: bool, prim: i32, cull: i32,
    ) {
        let vs = std::ffi::CString::new(vs_msl).unwrap();
        let fs = std::ffi::CString::new(fs_msl).unwrap();
        let (mp, mb) = match mvp {
            Some(m) => (m.as_ptr() as *const u8, m.len() * std::mem::size_of::<f32>()),
            None => (std::ptr::null(), 0),
        };
        unsafe {
            infunx_metal_render(
                vs.as_ptr(), fs.as_ptr(),
                verts.as_ptr() as *const u8, verts.len() * std::mem::size_of::<f32>(),
                mp, mb,
                out_pixels.as_mut_ptr(), width, height, vertex_count,
                if depth { 1 } else { 0 }, prim, cull,
            );
        }
    }
    /// Non-compute pipeline (mesh / ray tracing) submission placeholder.
    pub fn submit_pipeline(stage: &str, name: &str) {
        println!("[infunx] {} pipeline '{}' submission: not implemented on this host", stage, name);
    }
}
// ---- end submit runtime ----
"#;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Compute,   // gpu fn
    Vertex,    // vertex fn
    Fragment,  // fragment fn
    Mesh,      // mesh fn
    RayGen,    // raygen fn
    Hit,       // hit fn
    Miss,      // miss fn
}

impl Stage {
    pub fn from_keyword(kw: &str) -> Option<Stage> {
        match kw {
            "gpu" => Some(Stage::Compute),
            "vertex" => Some(Stage::Vertex),
            "fragment" => Some(Stage::Fragment),
            "mesh" => Some(Stage::Mesh),
            "raygen" => Some(Stage::RayGen),
            "hit" => Some(Stage::Hit),
            "miss" => Some(Stage::Miss),
            _ => None,
        }
    }
    pub fn keyword(&self) -> &'static str {
        match self {
            Stage::Compute => "gpu fn",
            Stage::Vertex => "vertex fn",
            Stage::Fragment => "fragment fn",
            Stage::Mesh => "mesh fn",
            Stage::RayGen => "raygen fn",
            Stage::Hit => "hit fn",
            Stage::Miss => "miss fn",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Param {
    pub name: String,
    pub ty: String,
    pub is_slice: bool,
    pub is_output: bool,
}

#[derive(Debug, Clone)]
pub struct Kernel {
    pub name: String,
    pub stage: Stage,
    pub params: Vec<Param>,
    pub ret: String,
    pub body: Vec<String>,
    /// Original vooda source text of this shader (for infxir packaging).
    pub raw_source: String,
}

fn brace_delta(s: &str) -> i32 {
    s.chars().fold(0, |a, c| match c { '{' => a + 1, '}' => a - 1, _ => a })
}

/// Try to parse a shader declaration header like `gpu fn name(...) -> ret {`.
fn parse_header(line: &str) -> Option<(Stage, String, Vec<Param>, String)> {
    let t = line.trim();
    let mut parts = t.splitn(2, " fn ");
    let kw = parts.next()?;
    let stage = Stage::from_keyword(kw)?;
    let rest = parts.next()?;
    let paren = rest.find('(')?;
    let name = rest[..paren].trim().to_string();
    let after = &rest[paren + 1..];
    let close = after.find(')')?;
    let params_str = &after[..close];
    let tail = &after[close + 1..];
    let ret = match tail.find("->") {
        Some(p) => {
            let r = &tail[p + 2..];
            let end = r.find('{').unwrap_or(r.len());
            r[..end].trim().to_string()
        }
        None => "()".to_string(),
    };
    let mut params = Vec::new();
    for raw in params_str.split(',') {
        let raw = raw.trim();
        if raw.is_empty() { continue; }
        let colon = raw.find(':')?;
        params.push(Param {
            name: raw[..colon].trim().to_string(),
            ty: raw[colon + 1..].trim().to_string(),
            is_slice: raw.contains('['),
            is_output: raw.contains("&mut"),
        });
    }
    Some((stage, name, params, ret))
}

/// Parse GPU shader declarations out of the source. Rust segments pass through unchanged.
pub fn parse_kernels(src: &str) -> Result<(Vec<Kernel>, String), String> {
    let lines: Vec<&str> = src.lines().collect();
    let mut kernels = Vec::new();
    let mut rust_lines: Vec<String> = Vec::new();
    let mut i = 0usize;

    while i < lines.len() {
        if let Some((stage, name, params, ret)) = parse_header(lines[i]) {
            let header_line = lines[i].to_string();
            let mut depth = brace_delta(&header_line);
            let mut body = Vec::new();
            i += 1;
            while i < lines.len() && depth > 0 {
                body.push(lines[i].to_string());
                depth += brace_delta(lines[i]);
                i += 1;
            }
            if depth != 0 { return Err(format!("{} {}: unterminated body", stage.keyword(), name)); }
            // Full vooda source (signature + body), kept verbatim in infxir.
            let mut src_lines = vec![header_line];
            src_lines.extend(body.iter().cloned());
            let raw_source = src_lines.join("\n");
            kernels.push(Kernel { name, stage, params, ret, body, raw_source });
        } else {
            rust_lines.push(lines[i].to_string());
            i += 1;
        }
    }
    Ok((kernels, rust_lines.join("\n")))
}

/// Generate a CPU-side submit wrapper: same name/signature as the GPU shader,
/// but its body submits the real GPU kernel (call site stays passthrough).
fn gen_submit_wrapper(k: &Kernel, metallib: Option<&str>) -> Result<String, String> {
    let params: Vec<String> = k.params.iter().map(|p| format!("{}: {}", p.name, p.ty)).collect();
    let ret_suffix = if k.ret == "()" { String::new() } else { format!(" -> {}", k.ret) };
    let mut s = String::new();
    s.push_str("#[allow(unused_variables)]\n");
    s.push_str(&format!("fn {}({}){} {{\n", k.name, params.join(", "), ret_suffix));

    match k.stage {
        Stage::Compute | Stage::RayGen => {
            let out = k.params.iter().find(|p| p.is_output)
                .ok_or_else(|| format!("{} {}: need an &mut slice output", k.stage.keyword(), k.name))?;
            if let Some(lib_path) = metallib {
                // Mode=full: embed precompiled metallib bytes into the Mach-O.
                s.push_str(&format!("    let __lib: &[u8] = include_bytes!(\"{}\");\n", lib_path));
            } else {
                let msl = gpu::compile_kernel_msl(k)?;
                s.push_str(&format!("    let __msl = r#\"{}\"#;\n", msl));
            }
            s.push_str("    let mut __bufs: Vec<*mut u8> = Vec::new();\n");
            s.push_str("    let mut __lens: Vec<usize> = Vec::new();\n");
            s.push_str("    let mut __is_out: Vec<u8> = Vec::new();\n");
            for p in &k.params {
                if p.is_slice {
                    let ptr = if p.is_output {
                        format!("{}.as_mut_ptr() as *mut u8", p.name)
                    } else {
                        format!("{}.as_ptr() as *mut u8", p.name)
                    };
                    s.push_str(&format!("    __bufs.push({});\n", ptr));
                    s.push_str(&format!("    __lens.push({}.len() * std::mem::size_of::<f32>());\n", p.name));
                    s.push_str(&format!("    __is_out.push({});\n", if p.is_output { 1 } else { 0 }));
                }
            }
            s.push_str("    let mut __scalar: Vec<u8> = Vec::new();\n");
            for p in &k.params {
                if !p.is_slice {
                    if p.ty.contains("f32") || p.ty.contains("f64") {
                        s.push_str(&format!("    __scalar.extend_from_slice(&({} as f32).to_le_bytes());\n", p.name));
                    } else {
                        s.push_str(&format!("    __scalar.extend_from_slice(&({} as u32).to_le_bytes());\n", p.name));
                    }
                }
            }
            if metallib.is_some() {
                s.push_str(&format!(
                    "    infunx_rt::launch_lib(__lib, \"{}\", &mut __bufs, &__lens, &__is_out, &__scalar, {}.len(), {});\n",
                    k.name, out.name, gpu::WG
                ));
            } else {
                s.push_str(&format!(
                    "    infunx_rt::launch(__msl, \"{}\", &mut __bufs, &__lens, &__is_out, &__scalar, {}.len(), {});\n",
                    k.name, out.name, gpu::WG
                ));
            }
        }
        other => {
            s.push_str(&format!("    infunx_rt::submit_pipeline(\"{:?}\", \"{}\");\n", other, k.name));
            // Return a placeholder zero value so generated Rust compiles and runs;
            // real return values need pipeline execution (documented, not implemented).
            if k.ret != "()" {
                s.push_str("    Default::default()\n");
            }
        }
    }
    s.push_str("}\n\n");
    Ok(s)
}

/// Transpile Infunx source into Rust source: Rust passthrough + submit wrappers
/// using MSL source (dev / infxir mode).
pub fn transpile(src: &str) -> Result<String, String> {
    transpile_with_libs(src, &std::collections::BTreeMap::new())
}

/// Expand a `render(verts, out_pixels, w, h, count);` call into the real
/// offscreen rasterization submission, embedding vertex/fragment MSL produced
/// via the SPIR-V hub from the source's `vertex fn` / `fragment fn`.
fn expand_render_calls(rust: &str, kernels: &[Kernel]) -> Result<String, String> {
    if !rust.contains("render(") && !rust.contains("render_xform(") { return Ok(rust.to_string()); }
    let vs = kernels.iter().find(|k| k.stage == Stage::Vertex)
        .ok_or("render(): no vertex fn defined")?;
    let fs = kernels.iter().find(|k| k.stage == Stage::Fragment)
        .ok_or("render(): no fragment fn defined")?;
    let vs_msl = gpu::compile_kernel_msl(vs)?;
    let fs_msl = gpu::compile_kernel_msl(fs)?;

    // Also add fullscreen-quad / depth-enabled variant when only render_xform is used.
    let mut out = String::new();
    for line in rust.lines() {
        let trimmed = line.trim();
        let kind = if trimmed.starts_with("render_xform(") { Some(2) }
                   else if trimmed.starts_with("render(") { Some(1) } else { None };
        if let Some(k) = kind {
            if !trimmed.ends_with(';') { return Err("render call must end with ';'".into()); }
            let indent = &line[..line.len() - trimmed.len()];
            let prefix = if k == 2 { "render_xform(" } else { "render(" };
            let inner = &trimmed[prefix.len()..trimmed.len() - 2]; // strip trailing ");"
            let args: Vec<&str> = inner.split(',').map(|s| s.trim()).collect();
            let expected = if k == 2 { 6 } else { 5 };
            if args.len() != expected {
                return Err(format!("{} expects {} args, got {}", prefix.trim_end_matches('('), expected, args.len()));
            }
            out.push_str(&format!("{}let __vs_msl = r#\"{}\"#;\n", indent, vs_msl));
            out.push_str(&format!("{}let __fs_msl = r#\"{}\"#;\n", indent, fs_msl));
            if k == 2 {
                out.push_str(&format!(
                    "{}infunx_rt::render(__vs_msl, __fs_msl, {}, {}, Some({}), {}, {}, {}, true, 0, 0);\n",
                    indent, args[0], args[1], args[5], args[2], args[3], args[4]
                ));
            } else {
                out.push_str(&format!(
                    "{}infunx_rt::render(__vs_msl, __fs_msl, {}, {}, None, {}, {}, {}, false, 0, 0);\n",
                    indent, args[0], args[1], args[2], args[3], args[4]
                ));
            }
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    Ok(out)
}

/// Transpile with per-shader precompiled metallib paths (mode=full).
/// Keys are shader names; values are paths to .metallib files embedded via include_bytes!.
pub fn transpile_with_libs(src: &str, libs: &std::collections::BTreeMap<String, String>) -> Result<String, String> {
    let (kernels, rust) = parse_kernels(src)?;
    let mut out = String::new();
    out.push_str(RT);
    out.push('\n');
    for k in &kernels {
        out.push_str(&gen_submit_wrapper(k, libs.get(&k.name).map(|s| s.as_str()))?);
    }
    let rust = if kernels.iter().any(|k| k.stage == Stage::Vertex || k.stage == Stage::Fragment) {
        expand_render_calls(&rust, &kernels)?
    } else { rust };
    out.push_str(&rust);
    out.push('\n');
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rust_segment_passes_through_verbatim() {
        let src = "fn main() {\n    let x = 1 + 2;\n    println!(\"{}\", x);\n}\n";
        let out = transpile(src).unwrap();
        assert!(out.contains("let x = 1 + 2;"));
        assert!(out.contains("println!(\"{}\", x);"));
    }

    #[test]
    fn gpu_fn_becomes_submit_wrapper_not_rust_body() {
        let src = "gpu fn f(a: &[f32], o: &mut [f32]) {\nlet i = block_idx()*block_dim()+thread_idx();\no[i] = a[i];\n}\n";
        let out = transpile(src).unwrap();
        assert!(out.contains("fn f(a: &[f32], o: &mut [f32])"));
        assert!(out.contains("infunx_rt::launch"));
        assert!(out.contains("__is_out.push(1)"));
        assert!(!out.contains("__tid"));
        assert!(!out.contains("o[i] = a[i]"));
    }

    #[test]
    fn kernel_declaration_removed_from_cpu_output() {
        let src = "gpu fn f(o: &mut [f32]) {\no[0]=1.0;\n}\nfn main(){}\n";
        let out = transpile(src).unwrap();
        assert!(!out.contains("gpu fn"));
    }

    #[test]
    fn rejects_kernel_without_output() {
        let src = "gpu fn f(a: &[f32]) {\nlet x = a[0];\n}\n";
        assert!(transpile(src).is_err());
    }

    #[test]
    fn parses_all_shader_stages() {
        let src = r#"
gpu fn c(o: &mut [f32]) { o[0] = 1.0; }
vertex fn v(vertex_id: u32) -> vec4 { return vec4(0.0, 0.0, 0.0, 1.0); }
fragment fn f(color: vec4) -> vec4 { return color; }
mesh fn m() {}
raygen fn r(o: &mut [f32]) { o[0]=1.0; }
hit fn h() {}
miss fn s() {}
fn main() {}
"#;
        let (ks, _) = parse_kernels(src).unwrap();
        assert_eq!(ks.len(), 7);
        assert_eq!(ks[0].stage, Stage::Compute);
        assert_eq!(ks[1].stage, Stage::Vertex);
        assert_eq!(ks[2].stage, Stage::Fragment);
        assert_eq!(ks[3].stage, Stage::Mesh);
        assert_eq!(ks[4].stage, Stage::RayGen);
        assert_eq!(ks[5].stage, Stage::Hit);
        assert_eq!(ks[6].stage, Stage::Miss);
        let out = transpile(src).unwrap();
        assert!(out.contains("submit_pipeline"));
        assert!(!out.contains("vertex fn"));
        assert!(!out.contains("raygen fn"));
    }
}
