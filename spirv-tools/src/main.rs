//! SPIR-V toolchain probe: build a WGSL compute module -> SPIR-V bytes -> parse back.
//! Proves naga can generate and validate SPIR-V on this host without Vulkan SDK.

fn main() {
    // A minimal compute shader: out[i] = in[i] + 1.0
    let wgsl = r#"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    output[i] = input[i] + 1.0;
}
"#;

    // 1. Parse WGSL into naga IR
    let module = naga::front::wgsl::parse_str(wgsl).expect("WGSL parse failed");

    // 2. Validate the IR
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    let info = validator.validate(&module).expect("IR validation failed");

    // 3. Generate SPIR-V 1.6
    let mut options = naga::back::spv::Options::default();
    options.lang_version = (1, 6); // SPIR-V 1.6
    let words = naga::back::spv::write_vec(&module, &info, &options, None)
        .expect("SPIR-V generation failed");

    println!("SPIR-V generated: {} words ({} bytes)", words.len(), words.len() * 4);
    println!("header: version=0x{:08x} generator=0x{:08x}", words[0], words[2]);

    // 4. Parse SPIR-V back to verify round-trip (naga 31 takes bytes)
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let options_in = naga::front::spv::Options::default();
    let reparsed = naga::front::spv::parse_u8_slice(&bytes, &options_in)
        .expect("SPIR-V parse-back failed");
    println!("round-trip ok: {} functions", reparsed.functions.len());
}
