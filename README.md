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

### 2. infxir（infx 中间表达，`.infxir`）
**面向分发**的混合编译后代码，按「什么会变」切分：
- **CPU 侧**：已预编译成宿主原生机器码（同一 OS + CPU 架构内不变，省掉目标机的 rustc）。
- **GPU 侧**：保留 **vooda 源码**（不是 SPIR-V，也不是 IR）。目标机本就要带 vooda 编译器，保留源码才能按本机显卡做结构性降级（有硬件光追走硬件 / 没有走软件 BVH）；未来可更进一步直接输出 GPU 机器码，跳过多级编译。

容器格式：`magic "INFXIR\0\0" + version + manifest(JSON) + CPU 原生段 + 各 gpu fn 的 vooda 源码段`。目标机按本机 capability/extension 编译 GPU 源码，并按 `(硬件ID, 特性集)` 缓存。

### 编译模式
| 模式 | 产物 | 说明 |
|---|---|---|
| `--mode=full` | 单个 Mach-O 可执行文件 | CPU 编译成原生码 + GPU 经 `metalc` 离线编成 metallib 内嵌；运行时 `makeLibrary(data:)` 直接加载，**零现场编译、单文件自包含** |
| `--mode=infxir` | `.infxir` 容器 | 只编 CPU 侧，GPU 保留 vooda 源码，交给目标机按硬件编译 |

### 动态链接（Earth 定制，非语言层）
「L1 大函数 dylib / 小函数 inline」是 infunx 针对 **Earth 环境**的定制化，**不属于通用语言层**。函数内嵌还是 dylib、dylib 放在哪，由开发者/打包方决定，编译器不强制。当前运行环境仅 macOS（Earth 环境）。

### 3. 完整机器码（complete machine code）
可在目标硬件上**直接执行、无需再编译**的最终产物 = CPU 原生机器码 + 针对具体 GPU 编译出的 GPU 机器码（如 SPIR-V 经 Vulkan 驱动编译的 SASS/RDNA 码，或 MSL 经 Metal 编译的 AIR/GPU 码）。

完整机器码与具体 CPU 架构 + 具体 GPU 型号绑定，**不可跨硬件分发**——这正是需要 infx 字节码的原因。

### 4. GPU IR（SPIR-V / MSL / WGSL）
介于 vooda IR 与 GPU 机器码之间的可移植中间表示。SPIR-V 1.6 是本项目选定的 GPU IR 基线；注意 **SPIR-V 版本只是语法基线**，能否运行还取决于 capability / extension / 硬件限制三道门（硬件光追是独立扩展 `SPV_KHR_ray_tracing` + `RayTracingKHR`，与版本基本无关）。

### 关系总览

```
.infx 源码 ──mode=full ────────────────────────> 单文件完整机器码 (CPU+GPU)
   │                                              (Mach-O + 内嵌 metallib)
   └─mode=infxir─> infxir ──目标机按硬件编译──> 完整机器码
                 (CPU原生码 + vooda 源码)          (CPU机器码 + GPU机器码)
                      ↑ 面向分发                       ↑ 绑定具体硬件
```

## 许可

GPL-3.0，见 `LICENSE`。
