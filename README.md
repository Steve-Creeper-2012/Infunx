# Infunx

**Infunx = Rust（CPU 侧）+ vooda（GPU 侧）**，一份源码编译成多段二进制分工协作的异构编程语言。

> Disclaimer: This is an independent programming language project and is not affiliated with any existing software brand.

## 目录

| 路径 | 内容 |
|---|---|
| `spec/README.md` | **语法文档**：语言规范、类型、着色器、内置函数、术语定义 |
| `GUIDE.md` | **开发者详细使用说明**：怎么写、怎么编译、怎么运行、测试环境限制 |
| `compiler/` | 编译器源码 + 本机 Metal 后端 runtime（`compiler/runtime/`） |
| `tests/` | `.infx` 测试源码与端到端测试 |

## 核心术语（先读这里）

理解 Infunx 的关键是把「源码」「分发格式」「执行产物」三层分开。

### 1. `.infx` 源码文件（infx source file）
开发者写的**单一源文件**，混写两种代码：
- **Rust 段**：普通 Rust 语法，原样透传，在 CPU 上执行。
- **vooda 段**：`gpu fn` / `vertex fn` / `fragment fn` / `raygen fn` / `hit fn` / `miss fn` 等着色器函数，在 GPU 上执行。

它是人类可读、可编辑的输入，不是编译产物。

### 2. infx 字节码（infx bytecode，`.infxbc`）
**面向分发**的中间包，按「什么会变」切分：
- **CPU 侧**：已预编译成宿主原生机器码（同一 OS + CPU 架构的群体内不变，省掉目标机的 rustc）。
- **GPU 侧**：保留**高层语义的 vooda IR**（**不是 SPIR-V**）。必须为高层 IR，因为「有硬件光追走硬件 / 没有降级软件」是结构性分支，SPIR-V 的 capability/extension 已定死、做不到这种降级。

目标机拿到 infx 字节码后，按本机显卡的 capability/extension 把 vooda IR 现场编译成 SPIR-V / MSL，并按 `(硬件ID, 特性集)` 缓存。目标机需带一个轻量 `vooda IR → SPIR-V/MSL` 编译器（JIT 角色）。

> **实现状态**：infx 字节码的分发格式是**既定架构设计，当前尚未实现**。现阶段编译器直接在单机上产出「CPU 原生可执行 + GPU IR」用于本机验证（见 `GUIDE.md` 的测试环境说明）。

### 3. 完整机器码（complete machine code）
可在目标硬件上**直接执行、无需再编译**的最终产物 = CPU 原生机器码 + 针对具体 GPU 编译出的 GPU 机器码（如 SPIR-V 经 Vulkan 驱动编译的 SASS/RDNA 码，或 MSL 经 Metal 编译的 AIR/GPU 码）。

完整机器码与具体 CPU 架构 + 具体 GPU 型号绑定，**不可跨硬件分发**——这正是需要 infx 字节码的原因。

### 4. GPU IR（SPIR-V / MSL / WGSL）
介于 vooda IR 与 GPU 机器码之间的可移植中间表示。SPIR-V 1.6 是本项目选定的 GPU IR 基线；注意 **SPIR-V 版本只是语法基线**，能否运行还取决于 capability / extension / 硬件限制三道门（硬件光追是独立扩展 `SPV_KHR_ray_tracing` + `RayTracingKHR`，与版本基本无关）。

### 关系总览

```
.infx 源码 ──编译器──> infx 字节码 ──目标机按硬件编译──> 完整机器码
                    (CPU原生码 + vooda IR)              (CPU机器码 + GPU机器码)
                         ↑ 面向分发                          ↑ 绑定具体硬件
```

## 许可

GPL-3.0，见 `LICENSE`。
