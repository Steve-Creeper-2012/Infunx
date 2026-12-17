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

- vooda is a CUDA-like GPU language.
- It compiles down to SPIR-V for cross-platform GPU execution.
- Name honors CUDA and Voodoo.
- Approach inspired by early BrookGPU: make all GPUs programmable through a portable IR.

**TODO (syntax not decided):**
- How vooda code is delimited inside a Rust file (attribute / macro block / keyword).
- Thread index, shared memory, tile primitives.
- First-version feature scope.

---

## 3. L1 functions as syntax

- L1 functions are library-level functions that require no device/privilege and no permission check.
- In Infunx, L1 functions are exposed as **macros / built-in syntax**: developers call them directly, **without writing `use` or `crate`**.
- The transpiler expands these names into real function calls.

**TODO (not decided):**
- Naming convention for L1 built-ins (prefix / namespace / bare name).
- Full L1 built-in list.

---

## 4. Compilation pipeline

```
Infunx source
  ├─ CPU part (plain Rust) ──────────────► Rust source ──rustc──► host binary
  └─ GPU part (vooda syntax) ──► SPIR-V ──► GPU backend compiler ──► GPU binary
```

- Rust syntax passes through **unchanged**.
- Infunx-only syntax (L1 built-ins, vooda) is expanded into function calls / SPIR-V by the transpiler.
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

1. vooda/Rust mixing syntax (attribute vs macro block vs keyword).
2. L1 built-in naming and expansion rules.
3. vooda v1 feature scope and type system.
4. GPU backend compiler strategy (SPIR-V → Vulkan / Metal / OpenGL binary shaders).
