//! DeviceCaps — platform-neutral capability description.
//!
//! The platform adaptation layer fills this struct (Metal on macOS, Vulkan on
//! Windows); the core compiler reads it to decide which SPIR-V capabilities /
//! extensions to emit and whether ray tracing lowers to hardware or software.
//! Nothing else in the core is platform-specific.

#[derive(Debug, Clone)]
pub struct DeviceCaps {
    pub hardware_ray_tracing: bool,
    pub float64: bool,
    pub subgroup_size: u32,
    pub max_workgroup_size: u32,
    pub spirv_extensions: Vec<String>,
}

impl Default for DeviceCaps {
    fn default() -> Self {
        // Conservative baseline: no hardware RT, 32-wide subgroup, 256 threads/workgroup.
        DeviceCaps {
            hardware_ray_tracing: false,
            float64: false,
            subgroup_size: 32,
            max_workgroup_size: 256,
            spirv_extensions: Vec::new(),
        }
    }
}

impl DeviceCaps {
    /// macOS / Metal baseline (HD530 / UHD617, Metal 3, no hardware RT).
    pub fn metal_baseline() -> Self {
        DeviceCaps {
            hardware_ray_tracing: false,
            subgroup_size: 32,
            max_workgroup_size: 256,
            ..Default::default()
        }
    }

    /// Windows / Vulkan with hardware ray tracing (e.g. RTX).
    pub fn vulkan_rt() -> Self {
        DeviceCaps {
            hardware_ray_tracing: true,
            subgroup_size: 32,
            max_workgroup_size: 1024,
            spirv_extensions: vec![
                "SPV_KHR_ray_tracing".into(),
                "SPV_KHR_acceleration_structure".into(),
            ],
            ..Default::default()
        }
    }

    /// Lowering choice for `trace_ray`, driven purely by capability.
    pub fn ray_tracing_mode(&self) -> RayTracingMode {
        if self.hardware_ray_tracing { RayTracingMode::Hardware } else { RayTracingMode::Software }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RayTracingMode {
    Hardware, // emit SPV_KHR_ray_tracing
    Software, // lower to compute BVH traversal
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn baseline_is_software_rt() {
        assert_eq!(DeviceCaps::metal_baseline().ray_tracing_mode(), RayTracingMode::Software);
        assert_eq!(DeviceCaps::vulkan_rt().ray_tracing_mode(), RayTracingMode::Hardware);
    }
}
