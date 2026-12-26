//! GPU backend entry points.
//!
//! vooda is compiled DIRECTLY to SPIR-V 1.6 by `crate::spv::compile` (no WGSL
//! intermediate). Windows/Vulkan consumes that SPIR-V directly; macOS/Metal
//! converts the same SPIR-V to MSL via naga (`spirv_to_msl`).
//!
//! WGSL is no longer part of the compilation pipeline.

use crate::{Kernel, Stage};

/// Workgroup size used for compute shaders.
pub const WG: u32 = 64;

/// Compile one shader: vooda -> SPIR-V 1.6 (authoritative IR).
/// Returns (human note, spv words). The note is a comment line, not code.
pub fn compile_kernel(k: &Kernel) -> Result<(String, Vec<u32>), String> {
    let spv = crate::spv::compile(k)?;
    Ok((format!("// direct SPIR-V ({} words)", spv.len()), spv))
}

/// SPIR-V 1.6 words -> Metal Shading Language (macOS backend).
pub fn spirv_to_msl(spv_words: &[u32], entry: &str, slice_bindings: &[(u32, bool)], scalar_binding: Option<u32>, has_rt_array: bool) -> Result<String, String> {
    let bytes: Vec<u8> = spv_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let module = naga::front::spv::parse_u8_slice(&bytes, &naga::front::spv::Options::default())
        .map_err(|e| format!("SPIR-V parse failed: {:?}", e))?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    let info = validator.validate(&module).map_err(|e| format!("IR validation failed: {}", e))?;

    use naga::back::msl::{BindTarget, EntryPointResources, Options, PipelineOptions};
    use std::collections::BTreeMap;
    let mut resources = BTreeMap::new();
    for &(binding, mutable) in slice_bindings {
        resources.insert(
            naga::ResourceBinding { group: 0, binding },
            BindTarget { buffer: Some(binding as u8), mutable, ..Default::default() },
        );
    }
    if let Some(binding) = scalar_binding {
        resources.insert(
            naga::ResourceBinding { group: 0, binding },
            BindTarget { buffer: Some(binding as u8), mutable: false, ..Default::default() },
        );
    }
    let next_slot = slice_bindings.iter().map(|(b, _)| *b).max().unwrap_or(0)
        .max(scalar_binding.unwrap_or(0)) + 1;
    let sizes_buffer = if has_rt_array { Some(next_slot as u8) } else { None };
    let mut per_ep = BTreeMap::new();
    per_ep.insert(entry.to_string(), EntryPointResources {
        resources,
        immediates_buffer: None,
        sizes_buffer,
    });
    let mut options = Options { per_entry_point_map: per_ep, ..Default::default() };
    options.bounds_check_policies.index = naga::proc::BoundsCheckPolicy::Unchecked;
    options.bounds_check_policies.buffer = naga::proc::BoundsCheckPolicy::Unchecked;
    options.emit_int_div_checks = false;
    let pipe_options = PipelineOptions::default();
    let (msl, _) = naga::back::msl::write_string(&module, &info, &options, &pipe_options)
        .map_err(|e| format!("MSL generation failed: {:?}", e))?;
    Ok(msl)
}

/// SPIR-V 1.6 (authoritative) -> MSL for the macOS/Metal backend.
pub fn compile_kernel_msl(k: &Kernel) -> Result<String, String> {
    let (_, spv) = compile_kernel(k)?;
    let mut slice_bindings = Vec::new();
    let mut binding = 0u32;
    for p in &k.params {
        if p.is_slice {
            slice_bindings.push((binding, p.is_output));
            binding += 1;
        }
    }
    let scalar_binding = if matches!(k.stage, Stage::Compute | Stage::RayGen) && k.params.iter().any(|p| !p.is_slice) {
        Some(binding)
    } else { None };
    // Any stage with a storage buffer uses a runtime-sized array -> needs sizes buffer.
    let has_rt_array = k.params.iter().any(|p| p.is_slice);
    spirv_to_msl(&spv, &k.name, &slice_bindings, scalar_binding, has_rt_array)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse_kernels;

    #[test]
    fn matmul_kernel_to_valid_spirv() {
        let src = r#"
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
"#;
        let (ks, _) = parse_kernels(src).unwrap();
        let (text, spv) = compile_kernel(&ks[0]).unwrap();
        assert!(text.contains("direct SPIR-V"));
        assert_eq!(spv[0], 0x07230203);
        assert_eq!((spv[1] >> 16) & 0xff, 1);
        assert_eq!((spv[1] >> 8) & 0xff, 6);
        assert!(spv.len() > 100);
    }

    #[test]
    fn vertex_and_fragment_to_valid_spirv() {
        let src = r#"
vertex fn vs(vertex_id: u32, position: vec3) -> vec4 {
    return vec4(position.x, position.y, position.z, 1.0);
}
fragment fn fs(color: vec4) -> vec4 {
    return color;
}
"#;
        let (ks, _) = parse_kernels(src).unwrap();
        assert_eq!(ks.len(), 2);
        let (text_v, spv_v) = compile_kernel(&ks[0]).unwrap();
        assert!(text_v.contains("direct SPIR-V"));
        assert_eq!(spv_v[0], 0x07230203);
        let (text_f, spv_f) = compile_kernel(&ks[1]).unwrap();
        assert!(text_f.contains("direct SPIR-V"));
        assert_eq!(spv_f[0], 0x07230203);
    }

    #[test]
    fn mesh_reports_no_direct_spirv_lowering() {
        let src = "mesh fn m() {}\n";
        let (ks, _) = parse_kernels(src).unwrap();
        assert!(compile_kernel(&ks[0]).is_err());
    }
}
