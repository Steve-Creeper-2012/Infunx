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

## 8. Grammar v0.1 (DECIDED 12-18)

v0.1 is the minimum grammar for the first compiler test. It deliberately supports only what is needed to prove the pipeline.

### 8.1 GPU function

```
gpu fn <name>(<params>) -> <type> {
    <Rust-like body>
}
```

- `gpu fn` marks a function whose body is compiled to both SPIR-V (GPU) and CPU-multithreaded code.
- Parameters and return types use Rust type syntax.
- Body v0.1 supports: `let`, arithmetic, `for x in slice`, built-in calls.

### 8.2 Built-in functions (v0.1 subset)

Called directly as syntax, no import:

| Built-in | Meaning |
|---|---|
| `sum(slice)` | reduction |
| `max(slice)` | reduction |
| `gaussian_blur(slice, sigma)` | image op |
| `matmul(a, b)` | matrix multiply |
| `fft(slice)` | Fourier transform |

Others (Gaussian noise, normalization, SHA, reflection/refraction) remain in the catalog (§2.4) but are out of v0.1.

### 8.3 CPU/Rust part

- Plain Rust code passes through unchanged.
- L1 built-ins are compile-time direct-`jmp` bindings **in the future OS** (§3).
- **Current host (macOS App) mode (DECIDED 12-18): the compiler links library functions via a dynamic library.** Fixed-address direct `jmp` is not possible under ASLR; runtime linking resolves the address. Syntax stays identical across modes — only the binding mechanism differs.

### 8.4 Compiler output

```
infunx source → transpiler → {
    *.rs   (CPU backend, compiled by rustc)
    *.spv  (GPU backend, SPIR-V — interface defined in v0.1, full codegen later)
}
```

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
| Pure compute (no permission) | L1 | compression, encryption, blur, rendering, sum/max/fft/matmul |
| Device access (needs permission) | L2 | mouse, keyboard, disk, screen |
| FM / ISC shared memory | L3 | publish/subscribe, cross-service communication |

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
