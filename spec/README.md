# Infunx Language Specification

> Status: **vooda 0.2**（3D 渲染完备版）。仅记录已定决策；标 `TODO` 的未定。术语见仓库根 `README.md`。
> 本文是**语法规范**（权威）；开发者怎么用见 `GUIDE.md`。
> 版本沿革：0.1 = 计算（gpu fn）+ 底层原语；**0.2 = 全量 3D 渲染（几何计算 / 光栅化 / 光线追踪）**，CPU 侧 Rust 透传规则不变。

---

## 1. 定位

Infunx = **Rust（CPU 侧）+ vooda（GPU 侧）**，一份 `.infx` 源码混写，编译成多段二进制分工协作 = **伪单一源异构**。

- **CPU 侧**：Rust 语法透传，在 CPU 执行。
- **GPU 侧**：vooda 着色器函数，直接编译成 GPU kernel 管线，不降级成 Rust、不做软件模拟。
- **CPU 提交 kernel**：每个 GPU 函数生成同名提交 wrapper，调用点不变；一条执行流跨越 CPU 与 GPU。

不做 CPU fallback（§2.5 双后端编译已删除）：SPIR-V 是唯一 GPU IR；没有 GPU 就不跑。

---

## 2. 术语与产物层级

见 `README.md`：`.infx 源码` → `infx 字节码`（CPU 原生码 + vooda IR，面向分发）→ `完整机器码`（绑定具体硬件）。当前实现为单机直出 CPU 可执行 + GPU IR，infx 字节码分发格式尚未实现。

---

## 3. 类型系统

### 3.1 标量
`f32` · `i32` · `u32` · `bool`

### 3.2 向量与矩阵（渲染转正，v0.1 计算线原推 v0.2）
| 类型 | 说明 |
|---|---|
| `vec2` / `vec3` / `vec4` | f32 分量短向量 |
| `ivec2` / `ivec3` / `ivec4` | i32 分量 |
| `uvec2` / `uvec3` / `uvec4` | u32 分量 |
| `mat3` / `mat4` | 3×3 / 4×4 f32 矩阵（列主序） |
| `quat` | 四元数（旋转） |

> 决策：向量/矩阵在**渲染线是第一层刚需**（表达力，非性能糖），推翻「v0.1 不做向量类型」——那条仅适用纯计算线。

### 3.3 几何结构
`triangle`（三顶点）· `ray`（origin + dir）· `aabb`（min + max）· `hit`（t + normal + 命中信息）

---

## 4. 着色器函数（GPU 侧）

所有 GPU 函数用关键字前缀声明，混写在 `.infx` 中，开发者不写 `#[...]` 属性。

### 4.1 计算着色器
```rust
gpu fn name(slice_params..., scalar_params...) {
    let i = block_idx() * block_dim() + thread_idx();
    ...
}
```
- 内置线程坐标：`thread_idx()` / `block_idx()` / `block_dim()`（无需 `use`/`crate`）。
- 允许 `gpu fn` 之间互调（编译器内联）。

### 4.2 光栅化着色器（graphics pipeline）
| 函数 | Vulkan 阶段 | 作用 |
|---|---|---|
| `vertex fn` | Vertex Shader | 每个顶点算裁剪空间位置 + 传递属性 |
| `fragment fn` | Fragment Shader | 每个片元算颜色 |
| `mesh fn` | Mesh Shader（可选） | 几何放大，替代 vertex+tess+geometry |

内置语义变量：`vertex_id` · `instance_id` · `position` · `frag_coord` · `color`。
**光栅化 + 深度测试是固定管线**，开发者不写；光栅化阶段由编译器/runtime 注入。

### 4.3 光线追踪着色器（ray tracing pipeline）
| 函数 | Vulkan 阶段 | 作用 |
|---|---|---|
| `raygen fn` | RayGenerationKHR | 入口，每个像素发一条光线 |
| `hit fn` | ClosestHitKHR / AnyHitKHR | 命中几何体时着色 |
| `miss fn` | MissKHR | 未命中时着色 |

内置：`trace_ray(ray, scene)` · `ray_origin()` · `ray_dir()` · `scene`（封装 BLAS/TLAS，开发者不手写加速结构）。
`intersection` / `callable` 阶段 → TODO（高级，暂不做）。

> **硬件约束**：硬件光追需 `SPV_KHR_ray_tracing` + `RayTracingKHR` + `VK_KHR_acceleration_structure` + `VK_KHR_ray_tracing_pipeline`，是可选扩展、与 SPIR-V 版本基本无关。HD530(Metal 3) 不支持 → 同份源码降级为 compute 软件光追（BVH 遍历）；支持硬件 RT 的显卡走硬件路径。

---

## 5. 内存模型

- **共享内存视图**：开发者看到 host 与 GPU 操作同一份数据。
- **memcpy 编译器注入**：启动前 host→device、完成后 device→host；**开发者不写 memcpy**。
- **tile**（`tile::<T,H,W>()`）：逻辑分块，具体落到哪种存储类由编译器决定（与「存储类由编译器决定」不冲突）。
- **sync()**（完整版）：映射到 `OpControlBarrier Workgroup Device AcquireRelease|WorkgroupMemory|CrossWorkgroupMemory` = block 内等齐 + 完整内存栅栏（含 device 可见性）。**不含跨 block 全局等齐**（CUDA grid sync 是另一套机制）。

---

## 6. 内置函数库

### 6.1 几何与数学（渲染基础）
- 向量：`dot` · `cross` · `normalize` · `length` · `distance` · `reflect` · `refract` · `lerp`
- 矩阵：`transform(mat, vec)` · `mul` · `transpose` · `inverse`
- 几何：`intersect_ray_triangle` · `intersect_ray_aabb`（软件光追/求交基础）

### 6.2 计算（CPU 侧 L1 纯计算函数，无权限）
`zip` 类集合操作 · `sha256` 类加密哈希 · `gui_layout`（UI 树→绘制方法/点位/z序/覆盖面积，不算像素）

### 6.3 原子
`atomic_add(&mut x, v)`（并行累加必需）

> 高级自动算子（gaussian blur / sum / conv / FFT / matmul 内置 / 像素渲染）→ v0.2，由 v0.1 原语组合或编译器自动生成。

---

## 7. 绑定与执行流

### 7.1 统一的 jmp 模型
L1 / L2 / L3 全是 jmp，区别只在目标：
| 级别 | jmp 目标 | 发生什么 |
|---|---|---|
| L1 | 函数入口 | 直接执行 |
| L2 | entrance 入口 | 执行流接管：权限检查 + 挂起调用方 |
| L3 | ISC entrance 入口 | 执行流接管：ISC 路由 |

jmp 到 entrance 入口即完成执行流接管。

### 7.2 L1 绑定（当前 macOS）
- 大函数（sha256 / GUI 布局）→ dylib 动态链接；小函数（zip / thread_idx）→ inline。
- PIC 固定地址 jmp → 未来 OS 专属，编译器留开关。
- 频繁 jmp 本身不是瓶颈（直接 jmp 分支预测近乎 100%）；陷阱是为省 jmp 盲目 inline 大函数导致 i-cache 膨胀。

### 7.3 执行模型
CPU 跑 CPU 段 → 遇 GPU 函数：拷指令 + doorbell → CPU 挂起（不忙等） → GPU 执行 → 返回结果唤醒 CPU → CPU 继续。开发者写顺序代码，**无 async/await**。

调度取向：CPU/GPU 延迟相同时优先卸载到 GPU，让 CPU 留守主力调度。

---

## 8. 目标与边界

- **目标硬件**：HD530（当前 Intel Mac，Metal 3，走 compute 管线验证；光栅化待 runtime 扩展）；后续 Windows 独显（GTX960M→RTX4060）开硬件光追。
- **GPU IR**：SPIR-V 1.6（对应 Vulkan 1.3）；Metal 路径经 `SPIRV-Cross → MSL`（或 naga 直出 MSL），不碰图形管线之外的 VM。
- **v0.2 及以后**：高级自动算子、向量/矩阵在纯计算线的自动向量化、cooperative grid sync、Warp 原语的跨平台抽象。

---

## 9. 决策记录

### 既定原则
- infunx = Rust(CPU) + vooda(GPU)，一份源码混写；CPU 透传，gpu fn 直连 GPU；CPU 提交 kernel，伪单一源异构。
- 一份源码多段二进制；CPU 主导，doorbell + 挂起唤醒，无 async/await。
- GPU 不是外部设备，不走 L2，隐式可用；SPIR-V 1.6 目标；无 CPU fallback（§2.5 删除）。
- 目标 HD530；L1/L2/L3 全 jmp，L2/L3 jmp 到 entrance 完成接管；延迟相同时优先 GPU。
- v0.1 语法：sync 完整版、gpu fn 可互调、无 warp 原语；memcpy 编译器注入。
- 渲染语法（12-26 定）：全做光栅化 + 光追；向量/矩阵转正为第一层原语；光追语法预留 + 软件光追（HD530 无硬件 RT）。

### 悬而未决 / TODO
- warp 原语的跨平台宽度抽象。
- intersection / callable 光追阶段。

---

## 10. vooda 0.2 — 3D 渲染完备版（2026-12-26 定）

CPU 侧 Rust 透传规则**不变**；vooda 侧升级到 0.2，全量支持 3D 渲染。

### 10.1 编译枢纽：SPIR-V 1.6（权威 IR，直接生成）
- vooda **直接生成 SPIR-V 1.6**（`compiler/src/spv.rs`），**WGSL 中转已彻底移除**。
- 流程：vooda body → 结构化 AST → SPIR-V SSA 指令（显式基本块/控制流）→ 优化 pass → SPIR-V 词流。
- 编译器拥有优化阶段：常量折叠在 AST 层进行（字面量算术折叠，安全直接，不产生多余指令）；后续可在 IR/词流层扩展 CSE/DCE/peephole。
- 理由：Windows/Vulkan 原生吃 SPIR-V 零转译；可手工插 SPIR-V 指令做算子调优/深度优化；光追是 SPIR-V 原生扩展（`SPV_KHR_ray_tracing`）。
- 已验证闭环：`直接 SPIR-V 1.6 → naga spv-in → msl-out → MSL → metallib → Metal 真机`。
- **平台适配边界**：跨平台只换两件事 ① 探测 `DeviceCaps` ② 打包/落地（MSL/metallib vs 原生 SPIR-V，Mach-O vs PE）；核心编译逻辑一行不改。
- 已直出 SPIR-V 的 stage：compute（`gpu fn`）、vertex、fragment；mesh / raygen / hit / miss 暂无直接 SPIR-V 降级（诚实报错）。

### 10.2 DeviceCaps（能力决策）
平台无关的能力结构，由适配层填充：
- `hardware_ray_tracing: bool`（Vulkan `RayTracingKHR` / Metal `supportsRayTracing`）
- `float64: bool`、`subgroup_size: u32`、`max_workgroup_size: u32`、`spirv_extensions: Vec<String>`
- 编译器据此决定：生成哪些 `OpCapability`/`OpExtension`；光追走硬件还是软件降级。

### 10.3 光追双轨（C 方案）
| 能力 | 路径 | 说明 |
|---|---|---|
| 无 `RayTracingKHR`（HD530） | 软件光追 | `trace_ray` 降级为 compute 里的 BVH 遍历，naga 可处理，本机真机可跑 |
| 有 `RayTracingKHR`（Windows 独显） | 硬件光追 | 手写 `SPV_KHR_ray_tracing` 指令（naga 不支持该 capability，需自写 SPIR-V 词流） |

同一份源码按 `DeviceCaps` 自动切换。

### 10.4 3D 渲染语法（vooda 0.2 现状）
- **几何计算**：`vec2/3/4`；`dot/cross/normalize/length/distance/reflect/refract/lerp`；`transform(mat4_buf, vec4)`（矩阵来自 16-float storage buffer，列主序，展开为标量运算）；`sqrt/abs/min/max`。
- **光栅化**：`vertex fn` / `fragment fn`；语义变量 `vertex_id`；**顶点颜色插值**：vertex 返回 `(position, color)` 元组 → fragment 的 `color` 参数接收插值结果。
- **渲染提交（CPU 侧内置调用，简化表达）**：
  - `render(&verts, &mut pixels, w, h, count)` — 离屏渲染到像素缓冲（无矩阵变换）
  - `render_xform(&verts, &mut pixels, w, h, count, &mvp)` — 带变换矩阵 + 深度测试
  - CPU 侧矩阵 helper：`mat4_perspective(fov, aspect, near, far)` / `mat4_look_at(eye, target, up)` / `mat4_mul(a, b)` / `mat4_translation(x, y, z)`（列主序，深度 0..1 对应 Metal/Vulkan）
- **深度缓冲**：开启深度测试（LessEqual）与深度写入，用于遮挡判定。
- **软件光追**：`raygen fn`（无硬件光追时自动降级为 compute 执行）+ 内置 `trace_sphere(ro, rd, cx, cy, cz, r)`（返回命中距离 t，未命中 -1.0）。

### 10.5 落地顺序（以"能写游戏、流畅渲染"为目标）
1. 几何计算内置 + `DeviceCaps` + 直接 SPIR-V 生成（✅ 已完成，真机验证）
2. 光栅化真机闭环（✅ 已完成）
3. 渲染管线要素：深度缓冲、顶点颜色插值、变换矩阵（✅ 已完成并真机验证）；面剔除/图元类型参数已在 runtime 提供（未单独写断言测试）
4. 软件光追（✅ `raygen fn` → compute 软件光追 + `trace_sphere`，HD530 真机验证）
5. 硬件光追（0.2 明确不做，等 Windows 独显）

### 10.6 平台现状
- **当前仅 macOS**（HD530 / UHD617，Metal 3）。核心层跨平台一致，Windows 适配正在为此预留。
- **测试：27 全过（12 单元 + 15 e2e）**，真机验证：直接 SPIR-V 的 matmul/多规模/几何内置、离屏光栅化、变换矩阵+颜色插值、深度遮挡、`raygen fn` 软件光追。
- **未实现**：mesh/hit/miss 的直接 SPIR-V 降级、纹理采样、alpha 混合参数暴露、BVH 加速（软件光追当前用解析求交原语 `trace_sphere`）。
