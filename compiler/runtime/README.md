# Infunx Metal runtime

Runs a compiled vooda kernel on the real Metal GPU, exposing a C ABI that the
generated Rust program calls via FFI. One execution flow spans CPU -> GPU -> CPU
(pseudo single-source heterogeneous).

## Build

```bash
./build.sh    # produces libinfunx_metal.dylib (absolute install_name) + metalc
```

## Components

| File | Role |
|---|---|
| `metal_rt.swift` -> `libinfunx_metal.dylib` | C ABI: `infunx_metal_launch` (MSL source), `infunx_metal_launch_lib` (precompiled metallib bytes), `infunx_metal_compile` |
| `metalc.swift` -> `metalc` | Offline MSL -> metallib compiler (uses `serializeToURL:error:`, no `xcrun metal` needed) |

## Modes

- **full** (`--mode=full --metalc runtime/metalc`): `metalc` precompiles MSL to
  metallib, embedded in the binary via `include_bytes!`; runtime `makeLibrary(data:)`
  loads it with zero on-device MSL compilation. Single self-contained file.
- **dev / infxir** (default transpile): MSL source embedded, compiled at launch
  via `makeLibrary(source:)`.

## Buffer layout (matches naga MSL output)

- `[[buffer(0..S-1)]]`: storage buffers, in slice-param declaration order
- `[[buffer(S)]]`: uniform struct of scalar params (u32/f32, declaration order)
- `[[buffer(S+1)]]`: `_mslBufferSizes` placeholder (unused under Unchecked bounds policy)

## Current limitations

- Compute pipeline state is rebuilt every submit (metallib avoids MSL recompile,
  but pipeline state caching is still a future optimization).
- All buffers allocated per submit with `.storageModeShared`; output copied back via memcpy.
- Metal only; no graphics / ray tracing pipeline submission yet.
