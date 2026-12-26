# Infunx 开发者使用说明

> 面向开发者，讲「怎么写、怎么编译、怎么跑、当前能验证到哪一步」。
> 语法规范见 `spec/README.md`；术语定义见 `README.md`。

---

## 1. 一句话

Infunx = Rust（CPU 侧）+ vooda（GPU 侧），一份 `.infx` 源码混写。Rust 段原样透传在 CPU 执行；GPU 函数直接编译成 GPU 管线；调用 GPU 函数 = 提交 kernel，一条执行流跨越 CPU 与 GPU（伪单一源异构）。

---

## 2. 心智模型

- **CPU 少数强核心**：复杂逻辑、调度、主力。
- **GPU 大量弱核心**：把同一简单动作同时做几千份（数据并行）。
- **三级组织**：`grid`（整批任务）→ `block`（小组，组内共享快速内存）→ `thread`（单个工人，靠编号 `block_idx()*block_dim()+thread_idx()` 知道自己算哪份数据）。
- **CPU 主导，GPU 待命**：CPU 提交 → 挂起（不忙等）→ GPU 算 → 唤醒 CPU。开发者写顺序代码，**没有 async/await**。
- **编译器代劳**：memcpy、存储类、地址边界检查、doorbell、挂起唤醒、管线状态，开发者都不写。

---

## 3. 快速开始（本机已验证）

以 `tests/matmul.infx` 为例，一份源码含 `gpu fn` + Rust `main`：

```rust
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
    matmul(&a, &b, &mut c, n);   // 提交 GPU kernel，GPU 写回 c
    assert_eq!(c, vec![19.0f32, 22.0, 43.0, 50.0]);
}
```

### 编译与运行（macOS）

```bash
# 1. 构建本机 Metal 后端（首次 / 修改 swift 后）
cd compiler/runtime && ./build.sh && cd ..

# 2. 构建编译器
cargo build --release

# 3. 编译 .infx（--gpu 产出 SPIR-V 1.6 / MSL）
./target/release/infunx-compiler --gpu ../tests/matmul.infx /tmp/matmul.rs

# 4. 链接本机 Metal runtime 并运行（真 GPU 执行）
rustc /tmp/matmul.rs -L native="$(pwd)/runtime" -o /tmp/matmul
/tmp/matmul
```

产物：
- `/tmp/matmul.rs`：CPU 侧 Rust（Rust 段透传 + 每个 GPU 函数的同名提交 wrapper，内嵌 MSL）。
- `/tmp/matmul_matmul.spv`：GPU IR（直接生成的 SPIR-V 1.6，parse-back 闭环）。
- `/tmp/matmul_matmul.metal`：MSL（naga 直出，供 Metal 后端）。

---

## 4. 写渲染代码（语法已定义，见 §6 实现状态）

### 4.1 向量 / 矩阵 / 几何
```rust
let p = vec3(1.0, 2.0, 3.0);
let n = normalize(cross(a, b));
let d = dot(n, p);
let clip = transform(mvp, vec4(p.x, p.y, p.z, 1.0));
```

### 4.2 光栅化着色器
```rust
vertex fn vs(vertex_id: u32, position: vec3) -> vec4 {
    transform(mvp, vec4(position.x, position.y, position.z, 1.0))
}

fragment fn fs(color: vec4) -> vec4 {
    color
}
```

### 4.3 软件光追原型（`raygen fn` + `trace_sphere`）——【已验证，但光追方向已暂停】

> **注意**：光追方向自 2026-12-26 起暂停，0.2 聚焦光栅化渲染。下面的原型代码保留可用，可作为写 compute 风格代码的参考，但不会再扩展（无 `trace_ray`、无 BVH）。
HD530 无硬件光追，`raygen fn` 自动降级为 **compute 软件光追**（直接 SPIR-V，跑在真 GPU 上）：

```rust
raygen fn rg(out: &mut [f32], w: usize, h: usize) {
    let idx = block_idx() * block_dim() + thread_idx();
    if idx < w * h {
        let px = idx % w;
        let py = idx / w;
        let ux = (px as f32 + 0.5) / (w as f32) * 2.0 - 1.0;
        let uy = 1.0 - (py as f32 + 0.5) / (h as f32) * 2.0;
        let ro = vec3(0.0, 0.0, 3.0);
        let rd = normalize(vec3(ux * 0.5, uy * 0.5, -1.0));
        let t = trace_sphere(ro, rd, 0.0, 0.0, 0.0, 1.0); // 返回距离 t，未命中 -1
        if t > 0.0 {
            let n = normalize(ro + rd * t);
            out[idx] = n.y * 0.5 + 0.5;
        } else { out[idx] = 0.0; }
    }
}
```

### 4.4 光栅化实战：变换矩阵 + 顶点颜色 + 深度测试

```rust
vertex fn vs(vertex_id: u32, verts: &[f32], mvp: &[f32]) -> (vec4, vec4) {
    let i = vertex_id * 6;
    let p = vec4(verts[i], verts[i + 1], verts[i + 2], 1.0);
    return (transform(mvp, p), vec4(verts[i + 3], verts[i + 4], verts[i + 5], 1.0));
}
fragment fn fs(color: vec4) -> vec4 { return color; }

fn main() {
    // 顶点布局 x,y,z,r,g,b
    let verts = vec![-0.5f32, -0.5, -2.0, 1.0, 0.0, 0.0, 0.5, -0.5, -2.0, 0.0, 1.0, 0.0, 0.0, 0.5, -2.0, 0.0, 0.0, 1.0];
    let proj = mat4_perspective(1.0472, 1.0, 0.1, 100.0);
    let view = mat4_look_at(vec3(0.0, 0.0, 0.0), vec3(0.0, 0.0, -1.0), vec3(0.0, 1.0, 0.0));
    let mvp = mat4_mul(&proj, &view);
    let mut pixels = vec![0u8; 64 * 64 * 4];
    render_xform(&verts, &mut pixels, 64, 64, 3, &mvp);
}
```

- `transform(mvp, p)`：在 GPU 上做 4×4 矩阵乘向量（矩阵为列主序 16 个 f32 的 storage buffer）。
- `render_xform(...)`：带矩阵变换 + 深度测试的离屏渲染（像素为 BGRA）。
- `render(&verts, &mut pixels, w, h, count)`：无矩阵变换的简版（不启用深度测试）。

> 完整语法规范见 `spec/README.md` §10；真机测试样例在 `tests/`（`triangle.infx` / `xform.infx` / `depth.infx` / `raygen.infx`）。

---

## 4.5 两种编译模式

```bash
# 模式一：全编译进单文件（CPU 原生码 + GPU metallib 内嵌，零现场编译）
./target/release/infunx-compiler --mode=full --metalc runtime/metalc ../tests/matmul.infx /tmp/app
rustc /tmp/app.rs -L native="$(pwd)/runtime" -o /tmp/app
/tmp/app        # 单个可执行文件，删掉 .metallib 后仍可运行

# 模式二：只编 CPU 侧，GPU 保留 vooda 源码，打包成 infxir
rustc /tmp/app.rs -L native="$(pwd)/runtime" -o /tmp/app   # 先得到 CPU 原生码
./target/release/infunx-compiler --mode=infxir --cpu-bin /tmp/app ../tests/matmul.infx /tmp/app.infxir
# /tmp/app.infxir = manifest + CPU Mach-O + vooda 源码段，交给目标机按硬件编译

# 额外：导出 SPIR-V 1.6 / MSL 供验证
./target/release/infunx-compiler --dump-ir ../tests/matmul.infx /tmp/out.rs
```

infxir 容器格式见 `README.md` §2；打包/解包实现在 `compiler/src/infxir.rs`。

## 5. CPU 提交 wrapper 如何工作

编译器为每个 GPU 函数生成一个同名的 Rust 函数（签名不变，调用点原样透传）：
- 内嵌该 kernel 的 MSL；
- 打包 slice 参数（指针 + 字节长度 + 是否输出）与标量参数（u32/f32 顺序打包）；
- 通过 `infunx_rt::launch` → FFI 调 `compiler/runtime/libinfunx_metal.dylib` 的 `infunx_metal_launch`；
- Swift 运行时：编译 MSL → 建 shared buffer → `dispatchThreads` → 等待 → 写回输出 buffer。

buffer 布局（对齐 naga MSL 输出）：`[[buffer(0..S-1)]]` 为 slice 参数（声明顺序），`[[buffer(S)]]` 为标量 uniform struct，`[[buffer(S+1)]]` 为 `_mslBufferSizes` 占位。

---

## 6. 测试环境限制（诚实说明）

**本机环境**：Intel Mac（x86_64），HD530（Metal 报 Intel UHD Graphics 617，Metal 3），只有 CommandLineTools，无 `xcrun metal` 命令行工具（用 `MTLDevice.makeLibrary(source:)` 运行时编译 MSL）。

| 能力 | 状态 |
|---|---|
| `gpu fn` 计算着色器（含 `thread_idx/block_idx/block_dim`、`for 0..n`、标量参数） | ✅ 本机真 Metal GPU 验证（2×2、8×8 矩阵乘法结果正确） |
| vooda → 直接 SPIR-V 1.6（无 WGSL 中转）+ parse-back 闭环 | ✅ 验证通过 |
| SPIR-V → MSL（naga spv-in + msl-out，合法 `[[buffer(N)]]`） | ✅ 验证通过（无 `user(fake0)`） |
| 向量类型、几何数学内置（dot/cross/normalize 等）、`transform` 矩阵变换 | ✅ 已真机验证 |
| 光栅化（vertex/fragment 直出 SPIR-V、离屏渲染、顶点颜色插值、深度遮挡） | ✅ 已真机验证（`triangle.infx` / `xform.infx` / `depth.infx`） |
| 硬件光线追踪 | ❌ 不做（HD530 无 RT 单元，且光追方向整体暂停） |
| 软件光追原型（`raygen` → compute + `trace_sphere`） | ✅ 原型已真机验证；⚠️ **方向已暂停，不再扩展**（BVH 遍历未实现） |
| `tile` / `sync()` / `atomic_add` 的编译器转译 | ⚠️ 语法已定，编译器尚未实现转译 |
| 模式一单文件（metallib 内嵌） | ✅ 已实现并真机验证（2×2 matmul，删掉 metallib 源文件后仍正确） |
| infxir 打包/解包（CPU Mach-O + vooda 源码） | ✅ 已实现并测试（容器格式 roundtrip）；目标机侧 vooda 编译器按硬件编译 GPU 段为后续工作 |
| Earth 定制的 L1 dylib/inline 绑定 | ⚠️ 属 Earth 定制层，非通用语言；当前 runtime 用固定 dylib 路径，正式分发由开发者决定 |

**性能备注**：当前 runtime 每次提交都重建 device + 编译 MSL + 建 pipeline，首次调用约 229ms 冷启动，非纯 kernel 时间。缓存 pipeline 是后续优化项。

---

## 7. 测试

```bash
cd compiler && cargo test
```
涵盖单元测试与端到端测试（含真 Metal 执行）。测试用 `.infx` 源码在 `tests/`。

---

## 8. 执行模型与调度取向

一份源码 → 多段二进制：CPU 主导调度，GPU 待命，doorbell + 挂起唤醒。CPU/GPU 延迟相同时优先卸载到 GPU，让 CPU 留守主力调度。GPU 不是外部设备，不走 L2，隐式可用；L1/L2/L3 统一为 jmp，L2/L3 jmp 到 entrance 入口完成执行流接管。
