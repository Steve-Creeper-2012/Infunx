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
- 已直出 SPIR-V 的 stage：compute（`gpu fn`）、vertex、fragment，以及 `raygen fn`（按 compute 路径降级直出）；mesh / hit / miss 暂无直接 SPIR-V 降级（诚实报错）。

### 10.2 DeviceCaps（能力决策）
平台无关的能力结构，由适配层填充：
- `hardware_ray_tracing: bool`（Vulkan `RayTracingKHR` / Metal `supportsRayTracing`）
- `float64: bool`、`subgroup_size: u32`、`max_workgroup_size: u32`、`spirv_extensions: Vec<String>`
- 编译器据此决定：生成哪些 `OpCapability`/`OpExtension`；光追走硬件还是软件降级。

### 10.3 光追双轨（C 方案）——【已暂停，2026-12-26 起】
> 决策更新：光追方向太复杂，**0.2 起暂停光追投入，专注把光栅化渲染做扎实**。已有的 `raygen fn`（compute 降级）和 `trace_sphere` 代码与测试保留可用、不删除，但不再扩展 BVH / 硬件 RT / `trace_ray` / hit / miss。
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
- **软件光追（已验证，但方向暂停）**：`raygen fn`（按 compute 降级执行）+ 内置 `trace_sphere(ro, rd, cx, cy, cz, r)`（返回命中距离 t，未命中 -1.0）。保留现状，不再扩展。

### 10.5 落地顺序（0.2 收尾状态）
1. 几何计算内置 + `DeviceCaps` + 直接 SPIR-V 生成（✅ 已完成，真机验证）
2. 光栅化真机闭环（✅ 已完成）
3. 渲染管线要素：深度缓冲、顶点颜色插值、变换矩阵（✅ 已完成并真机验证）；面剔除/图元类型参数已在 runtime 提供（未单独写断言测试）
4. 软件光追（⚠️ 已做出 `raygen` + `trace_sphere` 原型并真机通过，但 **0.2 起暂停光追方向**，不作为 0.2 交付目标）
5. 硬件光追（❌ 0.2 明确不做）

### 10.6 平台现状
- **当前仅 macOS**（HD530 / UHD617，Metal 3）。核心层跨平台一致，Windows 适配为此预留。
- **测试：27 全过（12 单元 + 15 e2e）**，真机验证：直接 SPIR-V 的 matmul/多规模/几何内置、离屏光栅化、变换矩阵+颜色插值、深度遮挡（以及保留的光追原型测试）。
- **0.2 明确不做 / 未实现**：光追（硬件与 BVH 均暂停）、mesh/hit/miss 的直接 SPIR-V 降级、纹理采样、alpha 混合参数暴露、`tile`/`sync()`/原子操作转译。

### 10.7 已实现的语法糖与内置函数清单（供整理成 library）

> 核对依据：`compiler/src/spv.rs`（GPU 端 `eval` / 语法解析）与 `compiler/src/lib.rs`（CPU 侧 `vooda_types` / `infunx_rt` / `expand_render_calls` / `gen_submit_wrapper`）。
> 标注说明：✅ = 已在真机测试或端到端用例中间接验证；⚠️ = 代码已实现但未写专项断言测试。

#### A. GPU 端内置函数（vooda 着色器体内直接调用，编译进 SPIR-V）

| 类别 | 函数签名 | 语义与说明 | 验证 |
|---|---|---|---|
| 线程索引 | `thread_idx() -> u32` | 组内线程序号（`gid.x % 64`） | ✅ |
| 线程索引 | `block_idx() -> u32` | 工作组编号（`gid.x / 64`） | ✅ |
| 线程索引 | `block_dim() -> u32` | 工作组大小，固定 `64`（对应 `gpu::WG`） | ✅ |
| 向量构造 | `vec2(x: f32, y: f32) -> vec2` | 构造二维向量（`OpCompositeConstruct`） | ✅ |
| 向量构造 | `vec3(x: f32, y: f32, z: f32) -> vec3` | 构造三维向量 | ✅ |
| 向量构造 | `vec4(x: f32, y: f32, z: f32, w: f32) -> vec4` | 构造四维向量（位置/颜色） | ✅ |
| 标量数学 | `sqrt(x: f32) -> f32` | 平方根（GLSL.std.450 `Sqrt`） | ⚠️（同指令路径内部已用，未单测 builtin 调用） |
| 标量数学 | `abs(x: f32) -> f32` | 浮点绝对值（`FAbs`） | ⚠️ 未单测 |
| 标量数学 | `min(a: f32, b: f32) -> f32` | 最小值（`FMin`） | ⚠️ 未单测 |
| 标量数学 | `max(a: f32, b: f32) -> f32` | 最大值（`FMax`） | ⚠️ 未单测（`trace_sphere` 内部用 `FMax` 已过） |
| 几何向量 | `dot(a, b) -> f32` | 点积（SPIR-V 原生 `OpDot`） | ✅ |
| 几何向量 | `cross(a: vec3, b: vec3) -> vec3` | 叉积（`Cross`） | ⚠️ 未单测 |
| 几何向量 | `normalize(v) -> 同类型` | 单位化（`Normalize`，标量/向量类型随输入） | ✅ |
| 几何向量 | `length(v) -> f32` | 向量长度（`Length`） | ✅ |
| 几何向量 | `distance(a, b) -> f32` | 两点距离（`Distance`） | ✅ |
| 几何向量 | `reflect(i, n) -> 同类型` | 反射向量（`Reflect`） | ⚠️ 未单测 |
| 几何向量 | `refract(i, n, eta: f32) -> 同类型` | 折射向量（`Refract`） | ⚠️ 未单测 |
| 插值 | `mix(a, b, t)` / `lerp(a, b, t)` | 线性插值（`FMix`），**两个名字完全等价（别名）**，library 化时建议统一主推一个 | ⚠️ 未单测 |
| 矩阵变换 | `transform(mat_buf: &[f32], v: vec4) -> vec4` | 4×4 矩阵乘向量；矩阵来自 16 个 f32 的列主序 storage buffer，编译器展开为标量 FMul/FAdd（跨平台不依赖矩阵扩展） | ✅ |
| 求交原语（光追遗留） | `trace_sphere(ro: vec3, rd: vec3, cx: f32, cy: f32, cz: f32, r: f32) -> f32` | 射线与球解析求交，返回最近距离 t，未命中返回 `-1.0`。**方向已暂停**，整理 library 时建议归入独立可选模块或暂不纳入核心库 | ✅ |

#### B. GPU 端语法糖（语言结构级，不是函数调用，但属于“写进编译器语法糖”的部分）

| 语法糖 | 写法与限制 | 验证 |
|---|---|---|
| 语义内置变量 `vertex_id` | `vertex fn` 中名为 `vertex_id` 的参数自动绑定 SPIR-V `BuiltIn VertexIndex` | ✅ |
| 顶点属性 / 片元输入参数 | `vertex fn` / `fragment fn` 的非 slice 参数按声明顺序映射为 `@location(0, 1, ...)` 输入（如 `color: vec4`） | ✅ |
| 元组返回值（顶点插值） | `vertex fn` 写 `-> (vec4, vec4)` 并 `return (pos, color);`：第一个值写入 `BuiltIn Position`，第二个写入 `Location(0)` 供 fragment 插值接收 | ✅ |
| 数组索引读/写 | `buf[i]` 读取、`buf[i] = expr` 写入、`let v = x.y` 分量访问（仅支持单分量 `.x/.y/.z/.w`，**暂不支持 `.xy` 多分量 swizzle**） | ✅ |
| 变量声明 | `let x = ...;` 或 `let mut x = ...;`（左侧写 `: f32` 等类型标注会被忽略，类型由表达式推断） | ✅ |
| 赋值语句 | `x = expr;` 或 `buf[i] = expr;`（**不支持 `+=` / `++` 复合赋值**） | ✅ |
| 循环糖 `for` | 仅支持 `for i in 0..N { ... }`（起始值固定为 0，N 为表达式） | ✅ |
| 条件分支 | `if cond { ... } else if cond { ... } else { ... }`（支持多行或单行写法；支持比较符 `< <= > >= == !=`） | ✅ |
| 类型转换 `as` | `expr as f32` / `expr as u32`（含 `usize` 解析为 u32 底层类型）；整数与浮点字面量混合运算时编译器自动把整数字面量统一为 u32 | ✅ |
| 算术运算符 | `+ - * / %` 与一元负号 `-x`（浮点 `%` 映射 `OpFMod`；向量支持逐分量加减乘；`&&`/`||` 已分词但未接逻辑运算 lowering，建议 library 化前补或文档禁用） | ✅（基础算术） |
| 编译期优化糖 | AST 层常量折叠（`1.0 + 2.0 * 3.0` 等纯字面量运算在编译期算完再发 SPIR-V 常量） | ✅ |

#### C. CPU 侧内置函数与提交语法糖（编译器注入到生成的 Rust 代码中）

| 类别 | 函数签名 | 语义与说明 | 验证 |
|---|---|---|---|
| 向量值构造 | `vec2(x: f32, y: f32)` / `vec3(x, y, z)` / `vec4(x, y, z, w)` | CPU 侧同名 helper，返回 `[f32; N]`，用于给相机/矩阵参数传值（`vooda_types` 内） | ✅ |
| 矩阵相乘 | `mat4_mul(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16]` | 列主序 4×4 矩阵乘法 | ✅ |
| 透视投影 | `mat4_perspective(fovy_rad: f32, aspect: f32, z_near: f32, z_far: f32) -> [f32; 16]` | 列主序透视矩阵，深度范围 **0..1**（匹配 Metal 和 Vulkan，不是 OpenGL 的 -1..1） | ✅ |
| 相机观察 | `mat4_look_at(eye: [f32; 3], center: [f32; 3], up: [f32; 3]) -> [f32; 16]` | 右手系观察矩阵（相机朝 -Z 看） | ✅ |
| 平移矩阵 | `mat4_translation(x: f32, y: f32, z: f32) -> [f32; 16]` | 列主序平移矩阵 | ⚠️（已实现，无独立断言） |
| 简版渲染调用 | `render(&verts, &mut pixels, w, h, count)` | CPU 语法糖：找到源码里的 vertex+fragment，内嵌编译后 MSL，离屏光栅化到 `bgra8Unorm` 像素缓冲（无矩阵、不开深度测试） | ✅ |
| 变换渲染调用 | `render_xform(&verts, &mut pixels, w, h, count, &mvp)` | CPU 语法糖：带 4×4 变换矩阵（自动绑定 buffer(1)）+ 开启深度缓冲与深度测试（LessEqual）离屏渲染 | ✅ |
| GPU 函数同名调用 | 直接写 `my_kernel(&a, &mut b, n)` | 编译器把 `gpu fn` 从 CPU 代码中移除，生成同名提交 wrapper：打包 buffer + 标量 uniform → Metal compute `dispatchThreads`（线程数取第一个 `&mut` 输出 slice 的 `.len()`，workgroup=64）；支持 mode=full 内嵌 metallib 或 infxir/dev 模式内嵌 MSL | ✅ |
| 底层管线入口 | `infunx_rt::render(vs_msl, fs_msl, verts, out_pixels, mvp: Option<&[f32]>, width, height, vertex_count, depth: bool, prim: i32, cull: i32)` | 进阶参数入口：`depth` 深度开关；`prim`（0=三角形, 1=线, 2=点）；`cull`（0=不剔除, 1=背面, 2=正面）。当前 `render`/`render_xform` 固定 `prim=0, cull=0` | ⚠️（prim/cull 未单测） |

#### D. 类型别名（CPU 侧占位 `vooda_types`，供源码写类型标注用）
`vec2/3/4`、`ivec2/3/4`、`uvec2/3/4`、`mat3`、`mat4`（`[[f32;4];4]`，注意与矩阵 helper 的 `[f32;16]` 布局不同，library 化时需统一）、`quat`、`triangle`、`ray`、`aabb`、`hit`。

#### E. 尚未实现、不要写进 library 的（避免误导开发者）
- `spec/README.md` 前文规划但编译器**未实现**的：`trace_ray` / `ray_origin()` / `ray_dir()`、`intersect_ray_triangle` / `intersect_ray_aabb`、`atomic_add`、`tile` / `sync()`、`hit fn` / `miss fn` / `mesh fn` 真执行（非 compute/vertex/fragment stage 目前只生成打印占位字符串的 `submit_pipeline`）。
- 片段/顶点的 `&mut` 输出 slice 写入（fragment 当前只支持返回 `vec4` 颜色）。
