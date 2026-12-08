# Synarith status

This page records what Synarith implements, how it is verified, and its known
limits. It is kept honest on purpose. If something here disagrees with the code,
the code is right and this page needs fixing.

Synarith is two-dimensional. Every field is a function of the document position
`p` (plus time, parameters, and the uniform `detail` and `tiles`). It produces
images, data maps, and physically based materials; it does not build meshes,
terrain, instance distributions, or volumes.

## Implemented

| Area | What exists | Where |
| --- | --- | --- |
| Language | `vec3` values, `detail`, `raster` slots, layers, named materials | `crates/core` |
| Optimizer | Common-subexpression sharing, exact constant folding, per-output dead-code removal, parameter specialization | `crates/core/src/compiler/optimize.rs`, `Program::specialize` |
| Analysis | Output dependencies, outputs affected by a parameter, capability (CPU-only) routing | `Program::dependencies`, `outputs_using_parameter`, `Renderer` |
| Materials | 16 channels, layer stacks with masks, height blending, and blend modes; normals derived by finite differences from height; analytic gradients for noise (`noise_gradient`, `fbm_gradient`) | `crates/core/src/material.rs`, `crates/stdlib` |
| Regional evaluation | Point evaluation; integer texel lattices; padded tiles; bit-identical overlaps | `crates/cpu/src/region.rs` |
| Height fields | `carve`, `flatten`, and `polyline` helpers for height outputs | `crates/stdlib` |
| Export | PNG material channels and data outputs | `crates/synarith/src/export.rs` |

## Verification

- `cargo test --workspace --release` covers language features, every operation on the CPU, GPU parity where an adapter exists, regional determinism, layers, named materials, and rasters.
- `cargo clippy --workspace --all-targets` and `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps` are clean. Every library crate denies missing documentation.

## Known limitations

- **The GPU path renders images and materials only.** Regional point evaluation runs on the CPU. `sample_raster` is CPU-only, and outputs that read rasters are routed to the CPU automatically.
- **Material normals use finite differences of height.** Analytic gradients exist for the noise helpers and can be used directly, but the material pipeline does not differentiate arbitrary expressions symbolically.
- **The CPU interpreter has no JIT.** Large regions are parallel across cores but interpreter-bound.
