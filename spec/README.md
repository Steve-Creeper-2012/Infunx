# Infunx Language Specification (Draft)

> Status: draft. Only decisions explicitly made by steve are recorded here.
> Open questions are marked **TODO** and are not decided.

---

## 1. What Infunx is

Infunx is **not a standalone compiler**. It is a higher-level source abstraction on top of Rust:

- Developers write Infunx source.
- Infunx transpiles into standard Rust (CPU side) + SPIR-V (GPU side).
- Final compilation is done by `rustc`.

Goal: **single-source heterogeneous computing** — treat the GPU as a CPU-like execution unit that excels at parallelism. "Give work to whoever is good at it."

---

## 2. Source model

An Infunx source file contains two kinds of code, mixed in one file:

| Kind | Language | Compiles to |
|---|---|---|
| CPU | plain Rust, syntax unchanged | Rust → `rustc` |
| GPU | **vooda** syntax | SPIR-V |

### 2.1 vooda

- vooda is a CUDA-like GPU language with **Rust-like high-level syntax**.
- It compiles down to SPIR-V for cross-platform GPU execution.
- Name honors CUDA and Voodoo.
- Approach inspired by early BrookGPU: make all GPUs programmable through a portable IR.

**Mixing syntax (DECIDED 12-17): keyword `gpu`.**
- A GPU function is written as `gpu fn name(...) { ... }` inside a normal Infunx file.
- Since the source is transpiled anyway, the keyword is translated into whatever internal form is needed.
- Developers do not write `#[...]` attributes.

### 2.2 vooda memory model (DECIDED 12-17)

- Developers see **shared memory**: host and GPU appear to work on the same data.
- The **compiler** is responsible for data movement:
  - inserts explicit `memcpy` (host → device before launch, device → host after);
  - applies automatic optimizations (e.g. eliminating unnecessary copies).
- Developers do not manually manage device buffers or copy commands.
- Goal: GPU programming feels like writing normal Rust over shared memory.

### 2.3 Two-layer syntax (DECIDED 12-17)

vooda has **two layers** — low-level primitives exist but are for deep optimization only:

| Layer | Who uses it | Content |
|---|---|---|
| **Built-in functions (high)** | normal developers | call ready-made functions directly as syntax; no thread index / tile / low-level details |
| **Primitives (low)** | optimization only | thread index, tile, shared memory, explicit control |

Normal developers write built-in function calls. They do **not** see or write primitives. This is the whole point of the abstraction.

### 2.4 Built-in function catalog (DECIDED 12-17)

Available as direct syntax (steve's list):

- **Image / rendering**: pixel brighten, refraction / scattering / reflection, 3D rendering
- **Math / signal**: sum (reduction), FFT, convolution, matrix multiply, normalization
- **Crypto**: SHA-256 / SHA-512 (subject to verification — see note)
- **Gaussian family**: Gaussian blur, Gaussian noise, and other Gaussian-based ops

> Note on SHA: hash algorithms are mostly sequential chaining; GPUs accelerate them only in specific modes (e.g. multi-message parallel hashing). Whether to include them depends on the use case — **TODO: verify actual GPU speedup**.

### 2.5 Dual-backend compilation (DECIDED 12-17)

Single-source heterogeneous = compile the **same** vooda code twice:

```
gpu fn / built-in
  ├─ → SPIR-V → GPU backend → GPU execution
  └─ → CPU multithreaded code → CPU execution (simulation/fallback)
```

- Runtime picks backend by device capability; on hosts without a GPU, the CPU backend runs with identical semantics.
- CPU drives the GPU (scheduling, memory via shared memory) so GPUs that cannot manage themselves appear "independent". This is the meaning of **true single-source heterogeneous (even if simulated)**.

**TODO (not decided):**
- Exact syntax of built-in calls and `gpu fn` parameters.
- Which built-ins land in v1.
- Primitive syntax (thread index, tile) — needed eventually, details open.

---

## 3. L1 functions as syntax

- L1 functions are library-level functions that require no device/privilege and no permission check.
- In Infunx, L1 functions are exposed as **built-in syntax**: developers call them directly, **without writing `use` or `crate`**.
- **Binding mechanism (DECIDED 12-17):** L1 functions are resolved at **compile time to a fixed PIC function entry**; the generated code is a **direct `jmp`** to that entry. No runtime address table, no `use`/`crate`.
- This matches the OS-level fixed-address design (§5): L1 addresses are fixed per version, append-only.

**TODO (not decided):**
- Naming convention for L1 built-ins (prefix / namespace / bare name).
- Full L1 built-in list.

---

## 4. Compilation pipeline

```
Infunx source
  ├─ CPU part (plain Rust) ──────────────► Rust source ──rustc──► host binary
  ├─ vooda part ──► SPIR-V ──► GPU backend compiler ──► GPU binary
  └─ vooda part ──► CPU multithreaded code ──rustc──► CPU fallback binary
```

- Rust syntax passes through **unchanged**.
- Infunx-only syntax (L1 built-ins, vooda) is expanded into function calls / SPIR-V / CPU-parallel code by the transpiler.
- The vooda part produces **two backends** (§2.5); runtime selects one.
- No stable ABI promise yet (see §5).

---

## 5. Memory platform (OS-level, future)

- In the target OS, shared spaces (FM bands, library code) live in kernel/fixed address space, unreadable by normal processes.
- Functions are static PIC; a call is a single PC switch (no memory read unless self-modifying).
- Shared-space layout is fixed per OS version (append-only, never reorder). Therefore **code is not portable across OS versions**.
- L1 functions are called via fixed addresses (no address table); EL2/EL3 entrances are fixed 128-bit entries.
- User-custom libraries normally replace an existing library: recompile the entrance; the entrance itself stays fixed.

---

## 6. Open questions

1. L1 built-in naming and full list.
2. vooda v1 feature scope: types, loops, thread indexing, tiles.
3. Exact `gpu fn` syntax and shared-memory view.
4. GPU backend compiler strategy (SPIR-V → Vulkan / Metal / OpenGL binary shaders).

## 7. Decisions log

- 12-17: mixing syntax = `gpu fn` keyword (option C).
- 12-17: vooda memory model = shared memory view, compiler inserts explicit memcpy + optimizations.
- 12-17: L1 binding = compile-time direct `jmp` to fixed PIC entry, no `use`/`crate`.

---

## 8. Grammar v0.1 / v0.2 (REDEFINED 12-18)

> Earlier v0.1 syntax sugar (sum/max/fft/matmul/blur as built-ins) is **removed**.
> v0.1 is now the **low-level foundation**; automatic high-level ops come in v0.2.

### 8.1 v0.1 Rust-side L1 functions (pure compute, common, complex)

These are L1 pure-compute functions available as syntax in v0.1. They are complex but fundamental and commonly used:

- `zip` and other collection operations
- `sha256` / cryptographic hashes
- **GUI algorithm**: from a UI tree, compute drawing methods and points; derive each UI element's front/back order (z-order) and covered area. **Does NOT compute per-pixel rendering.**

All are L1 (no permission), callable directly, no `use`/`crate`. On host: dynamic-library linking; in OS: fixed-address direct `jmp`.

### 8.2 v0.1 vooda syntax (low-level, hard to read)

v0.1 vooda exposes only the **lowest-level primitives**:

- explicit `memcpy` (host ↔ device)
- thread index (thread id / block id)
- tile operations
- basic compute primitives

These are deliberately low-level. Automatic high-level operations are **NOT** in v0.1.

### 8.3 v0.2 (later, not now)

v0.2 adds compiler-automatic high-level operations:
- pixel rendering, gaussian blur, sum/reduction, convolution, FFT, matmul, etc.

These were previously (mistakenly) placed in v0.1; they belong here.

### 8.4 Compiler output

```
infunx source → transpiler → {
    *.rs      (CPU/Rust side, compiled by rustc; L1 funcs via dynamic lib)
    *.spv     (vooda → SPIR-V 1.6)
}
```

### 8.5 GPU backend target (DECIDED 12-18)

- SPIR-V **has versions**: 1.0 … 1.6 (latest, 2021, still revised). We target **SPIR-V 1.6** (matches Vulkan 1.3).
- vooda compiler emits **optimized SPIR-V 1.6**; the driver turns it into machine code.
- **Metal does not consume SPIR-V natively** (it uses MSL → AIR → metallib). Path: `SPIR-V → SPIRV-Cross → MSL → Metal compiler`. No VM/OS workaround needed for now.

---

## 9. GPU status (DECIDED 12-18)

- GPU is **not an external device**. It is a form of **single-source heterogeneous computing** — a compute domain like the CPU.
- Therefore GPU calls **do not go through L2** (L2 is for real external devices: window, file, network).
- GPU is implicitly available to developers (no permission gate at call site).

## 10. Binding modes (DECIDED 12-18)

| Mode | Library binding | Address |
|---|---|---|
| Current host (macOS App) | dynamic library linking | resolved at runtime (ASLR) |
| Future OS | fixed-address direct `jmp` to PIC entry | compile-time known, append-only |

Same syntax in both modes; only the compiler's binding backend differs.

---

## 11. Syntax sugar & library levels (DECIDED 12-18)

### 11.1 Developer-facing model

Developers do **not** see L1/L2/L3. Levels are an **internal implementation detail** visible only after Infunx is transpiled into vooda + Rust.

What developers see is a single question per function: **does it need permission?**

| Developer view | Backing level | Examples |
|---|---|---|
| Pure compute (no permission) | L1 | compression, encryption, **GUI layout algorithm**, zip, sha256; GPU-side L1 compute funcs also exist |
| Device access (needs permission) | L2 | mouse, keyboard, disk, screen |
| FM / ISC shared memory | L3 | publish/subscribe, cross-service communication |

> Note: automatic high-level GPU ops (blur, rendering, sum, fft, matmul, convolution) are **v0.2**, not v0.1. GPU-side L1 pure-compute functions exist in v0.1 but are low-level (see §8.2).

### 11.2 Permission semantics

- L2 functions are compressed to one line of code, but **implicitly check permissions** and **explicitly report errors** on denial.
- Developers do not write the check; the compiler inserts it.
- L3 functions (FM / ISC) always route through the L3 entrance.

### 11.3 Rule for the compiler

The compiler holds an internal table: `function name -> (level, permission requirement)`.
- Developer calls are level-agnostic.
- After transpile to vooda + Rust, the level determines the binding:
  - L1 → direct call (dynamic lib on host, PIC jmp on OS)
  - L2 → entrance call with permission check + error
  - L3 → ISC entrance

---

## 12. Memory boundaries & dual artifact (DECIDED 12-18)

### 12.1 Host memory reality (macOS)

- The compiler decides, based on current device/environment, which memory addresses are usable.
- **macOS kernel space must not be touched** (user process cannot; enforced by hardware).
- **A reserved "forbidden zone" is defined** to hold Earth's function library and related data. Generated code must not access it.
- The compiler emits **address-boundary checks** so generated code cannot cross into kernel space or the forbidden zone.

### 12.2 Dual artifact

- Infunx v0.1 contains BOTH vooda and Rust.
- The compiler produces **two artifacts**:
  - **CPU artifact** (Rust source → rustc)
  - **GPU artifact** (vooda → SPIR-V 1.6)
- The CPU artifact can **link and launch** the GPU artifact at runtime.
- The developer sees **one source file**; the dual nature is invisible.

### 12.3 vooda base semantics (v0.1, required)

v0.1 vooda must have real base semantics — not just syntax placeholders:
- explicit memcpy (host ↔ device)
- thread index (thread id / block id)
- tile operations
- basic compute primitives

### 12.4 Library binding on host

- On host (macOS), L1 functions are resolved by **dynamic library linking**; the compiler determines usable addresses at compile time based on environment.
- Fixed-address direct `jmp` is the future-OS mode only.

---

## 13. Execution model (DECIDED 12-18)

### 13.1 One source, multiple异构 binary segments

- A single Infunx source file compiles into **multiple binary segments** that cooperate — NOT two copies of the same functionality.
- Each process has a CPU thread/process and GPU machine code available at any time.
- The compiler decides which segments run on CPU and which on GPU, by hardware strength.

### 13.2 Example: transformer

```
single Infunx source:
  embedding(...)   -> CPU segment
  tensor_op(...)   -> GPU segment
  output(...)      -> CPU segment
```

Runtime flow:
1. CPU runs embedding.
2. CPU copies commands/data to GPU and rings the doorbell (GPU is always on standby).
3. GPU runs tensor computation autonomously.
4. On completion, control returns to CPU, which wakes up and continues with output.

### 13.3 Developer view

- Developer writes **one source file**.
- The heterogeneity (CPU segment / GPU segment / doorbell handoff) is invisible.
- Compiler inserts the CPU↔GPU handoff.

### 13.4 GPU toolchain

- SPIR-V toolchain will be installed (via Rust `naga` crate: pure Rust, no Vulkan SDK / brew needed).
- vooda → SPIR-V 1.6; driver → machine code.
