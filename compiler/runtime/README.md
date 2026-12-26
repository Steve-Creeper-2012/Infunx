# Infunx Metal runtime

Runs a compiled vooda kernel (MSL) on the real Metal GPU, exposing a C ABI
that the generated Rust program calls via FFI. One execution flow spans
CPU -> GPU -> CPU (pseudo single-source heterogeneous).

## Build

```bash
./build.sh    # produces libinfunx_metal.dylib with absolute install_name
```

## Compile & run a generated Infunx program

```bash
cd ../compiler && cargo build
./target/debug/infunx-compiler --gpu ../examples/matmul.infx /tmp/matmul.rs
rustc /tmp/matmul.rs -L native="$(pwd)/../runtime" -o /tmp/matmul
/tmp/matmul
```

## Buffer layout (matches naga MSL output)

- `[[buffer(0..S-1)]]`: storage buffers, in slice-param declaration order
- `[[buffer(S)]]`: uniform struct of scalar params (u32/f32, declaration order)
- `[[buffer(S+1)]]`: `_mslBufferSizes` placeholder (unused under Unchecked bounds policy)

## Current limitations

- Pipeline (device + MSL compile + compute pipeline state) is rebuilt every submit;
  caching it is the next optimization (kernel launch latency).
- All buffers allocated per submit with `.storageModeShared`; output copied back via memcpy.
