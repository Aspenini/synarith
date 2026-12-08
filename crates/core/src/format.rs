//! # Synarith text format, version 1
//!
//! ## Document structure
//!
//! Files are self-contained UTF-8 text with a required `syar 1;` header. Unsupported versions are
//! errors. Identifiers use ASCII letters, digits, and underscores, starting with a letter or
//! underscore. Whitespace, `//` line comments, and `/* … */` block comments are permitted between
//! tokens. Strings use JSON escaping. Semicolons terminate declarations.
//!
//! ```text
//! syar 1;
//! use std;
//! seed 4294967295;
//! viewbox (-1.0, -0.5, 2.0, 1.0);
//!
//! param tint: color = srgb("#75ecd9cc");
//! param radius: float = 0.2;
//! param enabled: bool = true;
//!
//! group badge(q: vec2, paint: color) -> color {
//!     let distance = circle(q, radius);
//!     return fill(distance, paint);
//! }
//!
//! let position = rotate(p, t * 0.2);
//! let foreground = badge(position, tint);
//! output main = select(enabled, foreground, rgba(0, 0, 0, 0));
//! ```
//!
//! Grammar outline:
//!
//! ```text
//! document  = "syar" "1" ";" declaration+
//! declaration = "use" "std" ";"
//!             | "seed" u32 ";"
//!             | "viewbox" "(" number "," number "," number "," number ")" ";"
//!             | "param" identifier ":" type "=" constant ("in" number ".." number)? ";"
//!             | "let" identifier "=" expression ";"
//!             | "output" identifier "=" expression ";"
//!             | "tile" ";"
//!             | "material" identifier? "{" surface-item* "}"
//!             | "layer" identifier "(" typed-arguments? ")" "{" surface-item* "}"
//!             | "raster" identifier ";"
//!             | "group" identifier "(" typed-arguments? ")" "->" type
//!                   "{" let-declaration* "return" expression ";" "}"
//!             | "fn" identifier "(" typed-arguments? ")" "->" type block
//!             | "editor" json-string ";"
//! typed-argument = identifier ":" type ("=" constant)?
//! type = "float" | "int" | "bool" | "vec2" | "vec3" | "color"
//! surface-item = (channel | "slope" | "mask" | "height_blend") "=" expression ";"
//!              | "let" identifier "=" expression ";"
//!              | "layer" identifier "(" arguments? ")" ";"
//!              | "blend" channel "=" blend-mode ";"
//! channel = "albedo" | "height" | "roughness" | "metallic" | "occlusion" | "emissive"
//!         | "opacity" | "specular" | "transmission" | "ior" | "clearcoat"
//!         | "clearcoat_roughness" | "subsurface" | "subsurface_color" | "subsurface_radius"
//! blend-mode = "mix" | "add" | "multiply" | "screen" | "overlay" | "min" | "max"
//! ```
//!
//! There must be at least one output, material, or asset block. Names are unique within their namespace; output
//! names are separate from expression names. Groups and global values share a declaration
//! namespace together with functions. Built-in function names may also be value names
//! (`param scale: float = 6.0;` is valid), but cannot name groups/functions. Built-in variables,
//! boolean literals, declaration keywords, and control-flow keywords are reserved.
//!
//! Global and group-local references may point forward, but must form acyclic graphs. Groups have
//! typed inputs and exactly one typed result. Direct and indirect recursion are errors. Groups can
//! capture global parameters/fields; explicit inputs are recommended when reusing a group with
//! different sources. Every group is validated, including unused definitions.
//!
//! ## Small core and source-defined library
//!
//! Only scalar/vector math, logic, color construction/channels/interpolation,
//! premultiplied alpha compositing, deterministic hashing, and field sampling are native
//! operations. [`crate::operations`] lists the complete core. Noise algorithms, shapes,
//! gradients, paths, transforms, blend modes, and effects are ordinary typed Synarith
//! functions/groups in [`crate::standard_library_source`]. `use std;` explicitly opts into
//! that bundled source library. Only reachable definitions are added; unused helpers do not
//! consume graph limits. Local definitions can replace library helpers. No file lookup,
//! network access, external imports, or hidden native algorithm substitution occurs.
//!
//! [`crate::expand_standard_library`] and `syar fmt FILE --expand-std` embed the required
//! definitions and remove the directive, producing a standalone document. Original comments
//! and layout remain intact. The expanded source follows the same type, recursion, loop,
//! node, and evaluation limits as handwritten definitions. Errors in imported definitions
//! are reported at the `use std;` directive; errors in document expressions retain their
//! original positions. Mandelbrot and other named fractals are never implicitly provided.
//!
//! Both functions and groups accept optional constant argument defaults, e.g.
//! `fn circle(q: vec2, radius: float = 0.3) -> float { return length(q)-abs(radius); }`.
//! Defaults use the parameter-constant grammar, are checked even when unused, and may be
//! omitted with positional or named calls. Each argument is supplied at most once.
//!
//! ### Compilation and runtime layers
//!
//! `synarith-stdlib` owns portable algorithm source and has no dependencies. The
//! compiler owns parsing, source-preserving expansion, typing, bounds, and lowering.
//! [`crate::ExecutionPlan`] schedules reachable expression blocks in dependency order,
//! reusing a shared node within one expression. Source samplers and their coordinate
//! expressions have independent blocks. Each statement reevaluates its values after local
//! mutation; function calls and resampling create separate register contexts.
//! All source definitions are still semantically validated, including unused ones.
//!
//! Both backends consume this schedule and the same structured function instructions.
//! CPU renders evaluate each node across batches of up to 64 samples, with
//! per-sample masks in loops and branches; point sampling uses registers where
//! sharing justifies them. GPU emission uses explicit temporaries and native shader loops.
//! Loops are never expanded into thousands of copied expression nodes. Prepared
//! CPU schedules and GPU pipelines are reusable across time, parameters, and tiles.
//! CPU code remains interpreted; no machine-code JIT is included. A plan is limited
//! to 262144 scheduled operations, independently of source and per-sample work limits.
//!
//! ### Sampling primitives
//!
//! `sample_at(source, coordinates)` reevaluates a field at arbitrary document coordinates.
//! Its footprint is propagated using forward differences of the coordinate expression.
//! `pixel_size()` is the current scalar sample spacing in document units (zero for an
//! unfiltered point sample). `footprint(source)` returns zero at zero spacing; otherwise
//! it measures the absolute X plus absolute Y central differences for a scalar, or the
//! maximum X/Y forward-difference vector length for `vec2`. Differencing evaluates the
//! source with zero footprint, preventing recursive derivative estimation.
//!
//! Groups preserve field expressions, so a blur group can call `sample_at` repeatedly.
//! Functions evaluate arguments once, so expensive sampled values should be passed to a
//! function for reuse. Sampling cannot recover spatial variation from an already evaluated
//! function-local value; wrap the complete function call in `sample_at` or a filter group.
//! `footprint` and `pixel_size` describe sampling, not an image's composition or view box.
//!
//! ### Deterministic randomness
//!
//! `hash(cell, seed: 0, stream: 0, channel: 0)` floors XY and clamps them to the f32-representable
//! i32 range [-2147483648, 2147483520]. All hash arithmetic wraps in u32. The effective seed
//! is `((document_seed XOR u32(seed)) + u32(stream)) XOR (u32(channel) * 0x68bc21eb)`.
//! The lattice word is `u32(x)*0x9e3779b9 XOR u32(y)*0x85ebca6b XOR effective_seed`.
//! Avalanche steps are `v ^= v >> 16; v *= 0x7feb352d; v ^= v >> 15; v *= 0x846ca68b;
//! v ^= v >> 16`. The top 24 bits divided by 16777216 produce a value in [0,1).
//! Seed overrides replace the full document u32 seed; integer arguments use the checked
//! language integer range. CPU/GPU share the exact algorithm. Continuous noise,
//! interpolation, octave accumulation, and cellular searches are implemented in `.syar`.
//!
//! ## Mathematical functions and iteration
//!
//! Pure `fn` definitions support typed arguments/results, immutable `let`, mutable `var`,
//! assignment (`=`, `+=`, `-=`, `*=`, `/=`), `if`/`else if`/`else`, bounded loops, `break`,
//! `continue`, and early `return`. They may call other functions, groups, and built-ins.
//! Every definition is validated, including unused ones. Direct/indirect recursion is rejected.
//!
//! ```
//! use synarith_core::{parse, compile};
//! let program = compile(&parse(r##"syar 1;use std;
//! fn julia(q: vec2, c: vec2, steps: int) -> float {
//!     var z = q;
//!     for i in 0..256 {
//!         if i >= steps { break; }
//!         z = vec2(x(z)*x(z)-y(z)*y(z), 2.0*x(z)*y(z)) + c;
//!         if dot(z,z) > 256.0 { return float(i) / float(steps); }
//!     }
//!     return 1.0;
//! }
//! output main = mix(srgb("#071326"), srgb("#efc68b"), julia(p, vec2(-0.72,0.19), 80));
//! "##)?)?;
//! assert_eq!(program.functions.len(), 1);
//! assert!(program.nodes.len() < 80); // The loop body is compiled only once.
//! # Ok::<(), synarith_core::Diagnostic>(())
//! ```
//!
//! ```text
//! block     = "{" statement* "}"
//! statement = ("let" | "var") identifier (":" type)? "=" expression ";"
//!           | identifier ("=" | "+=" | "-=" | "*=" | "/=") expression ";"
//!           | "if" expression block ("else" (block | if-statement))?
//!           | "for" identifier "in" integer-expression ".." integer-expression block
//!           | "while" expression "limit" integer-expression block
//!           | ("break" | "continue") ";"
//!           | "return" expression ";"
//! ```
//!
//! Local types are inferred unless annotated. Assignment preserves a variable's type, permitting
//! integer-to-float promotion. Arguments and loop indices are immutable. Bindings are visible
//! after declaration and inside nested blocks; block-local names do not leak, and locals cannot
//! shadow another visible local. Every path must return the declared type. Unreachable statements
//! following a guaranteed exit are errors.
//!
//! `for` ranges are half open, with `0 <= start <= end <= 4096`. `while condition limit N` tests
//! the boolean condition before each step and executes at most `N` times; exhausting the limit
//! exits normally. Bounds must be compile-time integer arithmetic, including immutable integer
//! constants. For a dynamic iteration count, use a constant bound and `if i >= steps { break; }`.
//!
//! ```text
//! var estimate = 1.0;
//! var error = 1.0;
//! while error > 0.00001 limit 64 {
//!     let next = 0.5 * (estimate + 2.0 / estimate);
//!     error = abs(next - estimate);
//!     estimate = next;
//! }
//! ```
//!
//! Documents accept at most 128 functions and 4096 total function instructions. Each function
//! accepts at most 16 arguments and 128 local slots, including arguments and nested-block
//! bindings. CPU and WGSL execute structured loop bodies directly, without graph unrolling.
//! Worst-case work, including nested loops, calls, conditions, and source sampling, counts toward
//! the two-million-step sample budget. All state belongs to one call at one sample; there is no
//! shared mutation, frame history, I/O, or imported executable shader code.
//!
//! Function locals hold evaluated values; sampling a local again within its call reads that
//! stored value. To resample an algorithm spatially, wrap its complete call, for example
//! `blur(field(p), 0.01)` or `sample_at(field(p), p * 2.0)`. The whole function is then reevaluated
//! at each requested coordinate. Footprint inference cannot recover derivatives through stored
//! iterative values; use supersampling for high-frequency custom algorithms.
//! See `examples/algorithms.syar` and the volumetric `examples/deep-space.syar` wallpaper.
//!
//! ## Expressions and types
//!
//! Expressions include numeric/boolean literals, named fields, parenthesized expressions, calls,
//! unary `+ - !`, arithmetic `+ - * / %`, comparisons `< <= > >= == !=`, and logical `&& ||`.
//! Precedence follows conventional arithmetic, comparison, and logical ordering. Calls accept
//! positional arguments followed by named arguments; duplicate, unknown, or missing required
//! arguments are errors. Calls permit a trailing comma.
//!
//! Numeric literals without a decimal point or exponent are integers. Integers are represented
//! exactly within `[-16777216,16777216]` in the evaluator's four-component f32 representation. The
//! document seed is a separate exact unsigned 32-bit value. Integers promote to floats; floats
//! require an explicit `int()` conversion when an integer input is expected. Integer division
//! produces a float. Scalars broadcast in arithmetic with vectors or colors; vectors and colors
//! cannot be mixed arithmetically.
//!
//! Parameters have constant defaults: literals, unary signed literals, `vec2()`, `rgba()`, or
//! `srgb()`. A float or int parameter may give a range, `param wear: float = 0.3 in 0..1;`, as a
//! hint for editors that show it as a slider; the default must lie inside it. Overrides are not
//! clamped. Parameters cannot depend on time, position, or other fields. Overrides retain the
//! declared type. Colors are premultiplied linear RGBA internally; public color parameter values
//! use the same representation.
//!
//! `vec2(x,y)` constructs a coordinate/vector and `vec3(x,y,z)` a three-component one; `z(v)`,
//! `xy(v)`, `xz(v)`, and `cross(a,b)` complete the vec3 set, and `length`, `dot`, and `normalize`
//! accept either vector type (both arguments of `dot` the same). `rgba(r,g,b,a)` takes **straight linear** RGB,
//! clamps alpha to `[0,1]`, and premultiplies it; alpha defaults to one. `srgb("#RRGGBB")` and
//! `srgb("#RRGGBBAA")` decode sRGB channels to linear light and premultiply by alpha. sRGB hex
//! literals must use exactly six or eight hexadecimal digits.
//!
//! `mix(a,b,amount)` interpolates compatible fields. `select(condition,a,b)` selects the true or
//! false field. Component and channel extractors are `x`, `y`, `red`, `green`, `blue`, and `alpha`;
//! RGB channel extraction unpremultiplies the color.
//!
//! Obtain the authoritative operation signatures, defaults, categories, and descriptions with:
//!
//! ```sh
//! syar inspect --operations
//! ```
//!
//! Rust callers can inspect [`crate::operations`], [`crate::Operation`], and [`crate::Op`].
//!
//! ## Coordinates, sampling, color, and animation
//!
//! `p` is a continuous document-space coordinate, independent of export dimensions. The default
//! view box is `(0,0,1,1)`, with X rightward and Y downward. Shapes centered at the origin can be
//! positioned with `p - vec2(0.5,0.5)` or a translate node. A view box is `(x,y,width,height)` with
//! strictly positive dimensions. Renderers preserve its aspect ratio and use transparent padding.
//!
//! `t` is time in seconds supplied by the host. There is no mutable frame state. `loop(t,duration)`
//! returns a phase in `[0,1)`; `pulse(phase)` returns a smooth periodic pulse. A looped document
//! must use that phase consistently; wrapping a linear translation does not automatically make its
//! content seamless. Seeded noise is stable across sampling order, tile boundaries, and frame
//! seeking.
//!
//! Supersampling uses a deterministic square sample grid, with 1–8 samples **per axis**. Shape
//! coverage uses the local distance footprint; value/gradient and fractal noise filter unresolved
//! frequencies. Sampling transforms propagate a scalar footprint estimate. These filters improve
//! sampling but do not promise perfect analytic antialiasing of every arbitrary nonlinear field.
//!
//! All compositing and effects operate in linear light with premultiplied alpha.
//! `over(foreground,background)` is source-over. `multiply`, `screen`, and `overlay` use the same
//! source-over alpha treatment. PNG pixels are converted to straight sRGB RGBA8; RGBA32F pixels
//! remain linear and premultiplied.
//!
//! Runtime division by an effectively zero denominator yields zero. Invalid/nonfinite numeric
//! results are sanitized to zero. Invalid known constant core mathematical domains are diagnosed
//! before rendering. Source-library algorithms clamp count/radius controls as specified in their
//! code, equally for constant and dynamic inputs.
//! Seeded noise uses a fixed integer hash. Transcendentals and platform arithmetic can produce
//! small differences; bitwise identity across platforms is not guaranteed.
//!
//! ## Level of detail: `detail`
//!
//! `detail` is a float, the level of detail the host asked for; 1 is full detail, and it is the
//! same for every sample of a request. It lets an expression drop octaves or features at coarse
//! levels (`fbm(q, octaves: int(2.0 + 4.0 * detail))`); results then depend on the host's level
//! choice. Like `tiles`, the name is built in only when a document does not declare it.
//!
//! ## Outputs: color and data
//!
//! An output may be a `color`, a number, a `vec2`, or a `vec3`. Color outputs are display color and are
//! encoded as straight sRGB when stored in 8 bits. Number and vector outputs are *data*: a float
//! is stored as opaque grey (`[v, v, v, 1]`), a `vec2` in red and green (`[x, y, 0, 1]`), and a
//! `vec3` in red, green, and blue (`[x, y, z, 1]`), and
//! 8-bit storage keeps them linear. Use data outputs for masks, roughness, heights, and flow maps.
//! [`crate::Program::output_kind`] reports which is which. Booleans need `select()`.
//!
//! ```text
//! output main = mix(srgb("#13254b"), srgb("#f4c879"), clouds);
//! output mask = smoothstep(0.4, 0.6, clouds);   // data: linear grey
//! ```
//!
//! ## Tiling
//!
//! `tile;` declares that the document repeats across its view box, for textures that wrap. Every
//! sample position is wrapped into the view box, so zoomed-out views and differently shaped images
//! show repeats instead of transparent padding, and `sample_at` wraps its coordinates, so blurs,
//! warps, and derived normals stay seamless across the edge. Tiling does not make a field
//! periodic by itself: build it from periodic pieces, such as the `tile_*` and `periodic_*`
//! noise, or patterns with a whole number of cells per tile.
//!
//! A host can render a *span* of tiles that repeats only after `tiles` tiles per axis
//! (`RenderOptions::tiles`, `syar render --tiles`), so that a wall or ceiling built from many
//! copies doesn't show the same stains every tile. The span covers `p` from the view box origin
//! across `tiles` view boxes, and wrapping uses that wider period. Documents read the span as the
//! vec2 `tiles` and the current tile as `tile_id` (whole numbers from zero); both names are built
//! in unless the document declares them. The `tile_*` noise repeats after the span, and patterns
//! keyed by cells of `p` (`hash(floor(p * 8.0))`) differ per tile on their own. Anything with a
//! one-tile period written by hand should multiply its period by `tiles`:
//!
//! ```text
//! let stained = step(0.6, hash(tile_id, 9));          // about 40% of tiles get a stain
//! let streaks = periodic_noise(p * 12.0, vec2(12.0, 12.0) * tiles);
//! ```
//!
//! ## Materials
//!
//! A `material` block describes a physically based surface in the metallic-roughness model used
//! by glTF and real-time engines, with the common extensions. Each channel is an expression:
//!
//! | Channel | Type | Meaning |
//! | --- | --- | --- |
//! | `albedo` | color | Base color; alpha is opacity unless `opacity` is given. Required. |
//! | `height` | float | Surface relief in document units (the units of `p`). |
//! | `roughness` | float | 0 smooth to 1 rough. |
//! | `metallic` | float | 0 dielectric to 1 metal. |
//! | `occlusion` | float | Ambient occlusion, 0 occluded to 1 open. |
//! | `emissive` | color | Emitted linear light; may exceed one. |
//! | `opacity` | float | Coverage, 0 to 1, for cutout or blended surfaces. |
//! | `specular` | float | Dielectric specular level, 0 to 1; 0.5 is F0 = 4%. |
//! | `transmission` | float | Light transmitted through a thin surface, 0 to 1. |
//! | `ior` | float | Index of refraction, 1 to 3 (1.5 for most dielectrics). |
//! | `clearcoat` | float | Strength of a clear lacquer layer, 0 to 1. |
//! | `clearcoat_roughness` | float | Roughness of the lacquer, 0 to 1. |
//! | `subsurface` | float | Subsurface scattering weight, 0 to 1. |
//! | `subsurface_color` | color | Scattering color. |
//! | `subsurface_radius` | float | Mean scattering distance in document units. |
//!
//! `Channel::range` gives each scalar's physical range, which exporters clamp to; 8-bit
//! storage maps IOR 1–3 onto 0–1 (`Channel::to_unit`). Albedo, emissive, and subsurface color
//! are color; the other channels are data.
//!
//! ```text
//! syar 1;
//! use std;
//! tile;
//! let face = coverage(rounded_box(fract(p * 4.0) - 0.5, size: vec2(0.44, 0.44), radius: 0.06));
//! material {
//!     albedo = mix(srgb("#8a8f90"), srgb("#d9eef4"), face);
//!     height = face * 0.004;
//!     roughness = mix(0.9, 0.1, face);
//! }
//! ```
//!
//! Channels compile to outputs named `material.albedo`, `material.height`, and so on, which
//! render like any other output; without its own `main`, the document answers `main` with its
//! albedo. When the block assigns `slope` (a vec2: the height's derivatives along x and y of
//! `p`), the material has an *analytic* `material.normal` computed from it, which needs no
//! neighboring samples; `fbm_gradient` and `noise_gradient` give exact slopes of the library
//! noise. Otherwise, when `height` is present, the material also has a derived `material.normal`: the
//! tangent-space normal of the height field, encoded `n * 0.5 + 0.5`, with +Y pointing up the
//! image (the OpenGL and glTF convention). Because height is in document units, its slopes are
//! the true slopes of the surface: with a unit view box, a height of 0.01 is a hundredth of a
//! tile. The normal is a central difference of heights one sample apart (or a thousandth of the
//! view box for point samples). Albedo and emissive are color; the other channels are data.
//!
//! Hosts render every channel at once with a fused material render (`render_material` in the
//! CPU, GPU, and `synarith` crates): one evaluation per sample computes all channels, so work they
//! share runs once, and the normal is derived from the rendered heights instead of four extra
//! height evaluations. The scalar channels travel packed together, one per component of a
//! plane per four, so a material moves little more data than a few images. With one sample per
//! axis the derived normal equals `material.normal` up to rounding; with supersampling it is the
//! slope of the supersampled height. Material renders are not clipped to the view box.
//!
//! ### Named materials
//!
//! `material NAME { ... }` declares a named material whose channels compile to
//! `material.NAME.CHANNEL`. A document may hold any number; `RenderOptions::material` selects
//! one by name, and the empty name selects the default (the anonymous `material { ... }` block, or
//! else the first named one).
//!
//! ### Layers
//!
//! `layer NAME(arguments) { ... }` defines a reusable, parameterized stack of channel
//! assignments; `layer NAME(values);` inside a material or another layer applies it on top of
//! the channels assigned so far. Inside a layer, `below_CHANNEL` reads the channel underneath (or
//! its default when nothing below sets it), and the bare channel name reads the layer's own value
//! assigned earlier. Three properties control how the layer composites:
//!
//! * `mask = expression;` — a float weight, 0 keeps the channels below, 1 shows the layer.
//! * `blend CHANNEL = MODE;` — combine that channel with the one below by `mix` (the default),
//!   `add`, `multiply`, `screen`, `overlay`, `min`, or `max`, weighted by the mask.
//! * `height_blend = width;` — where the mask is partial, show the layer first where its height
//!   stands above the height below, over a transition of `width` height units. Masks of 0 and 1
//!   are unchanged.
//!
//! ```text
//! layer worn_paint(color: color, wear: float = 0.3) {
//!     mask = 1.0 - smoothstep(wear - 0.05, wear + 0.05, fbm(p * 8.0));
//!     albedo = color;
//!     roughness = 0.35;
//!     height = below_height + 0.0002;
//!     height_blend = 0.0004;
//! }
//! material door {
//!     layer wood_planks(width: 0.12);
//!     layer worn_paint(srgb("#3a5f4b"), wear: 0.4);
//!     layer dirt(0.3);
//! }
//! ```
//!
//! Layers expand at compile time: they are as fast as writing the arithmetic by hand, and work
//! they share is computed once. The source library provides generator layers (`bricks`,
//! `wood_planks`, `concrete`, `asphalt`, `gravel`, `rock`, `metal`, `soil`, `mud`, `leaves`,
//! `plaster`) and weathering layers (`wet`, `moss`, `dirt`, `rust`); their parameters are
//! ordinary layer arguments, and document parameters passed to them stay adjustable at runtime.
//!
//! ### Parameters and partial regeneration
//!
//! `Program::dependencies(output)` reports what an output reads (parameters, `p`, `t`,
//! `detail`, `tiles`, rasters, and whether it resamples), and
//! `Program::outputs_using_parameter(i)` lists the outputs a parameter change invalidates, so a
//! host that changes `wetness` re-renders only the channels that read it.
//! `Program::specialize(&[(index, value)])` bakes fixed parameter values into a copy of the
//! program and folds them through the graph.
//!
//! ## Rasters
//!
//! `raster NAME;` declares an image input that the host binds by slot (declaration order;
//! `RenderOptions::rasters`). `sample_raster(NAME, coordinates)` samples it bilinearly at
//! document coordinates inside the raster's bounds, wrapping or clamping as the host chose; an
//! unbound slot reads as transparent black. Rasters are evaluated on the CPU only, so an output
//! that reads one renders on the CPU even when a GPU is available.
//!
//! ## Source-library algorithm families
//!
//! Image algorithms are written in `.syar`. The families below require `use std;` or their
//! explicit source definitions, rather than native opcodes. For example,
//! `examples/mandelbrot.syar` defines `mandelbrot(c, iterations)` as an ordinary typed function:
//! a radius-16 escape test, bounded iteration of `z = z² + c`, and logarithmic smoothing.
//! The example preserves its animated palette and clamps its own count to 1–1024.
//! Copy its definition into documents that need it; calling an undefined `mandelbrot()` is an
//! unknown-operation error. Julia, Barnsley fern, and nebula integration likewise live in their
//! example documents. Finite iteration approximates membership, and f32 precision limits zooms;
//! long boundary orbits can amplify small CPU/GPU arithmetic differences.
//!
//! - **Math and logic:** arithmetic nodes, trigonometry, power, exponential/logarithmic functions,
//!   clamps, steps, interpolation, conversions, comparisons, boolean operations, vector
//!   length/dot/normalization.
//! - **Noise:** quintic-interpolated value noise, gradient noise, cellular distance, fractal noise,
//!   turbulence, ridged noise, and integral-period lattice noise. Fractals use 1–12 octaves.
//!   `periodic_fbm`, `periodic_turbulence`, and `periodic_ridged` repeat every `period`
//!   units (whole lattice cells) through all octaves, with lacunarity fixed at 2, for
//!   seamless tiles: sample `p * period` to repeat once per unit square.
//!   Cellular uses a bounded 3×3 neighborhood. `periodic_noise` and `periodic_cellular` take
//!   positive integral lattice periods, rounded and clamped to at least one by the library.
//!   `tile_noise`, `tile_fbm`, `tile_turbulence`, `tile_ridged`, and `tile_cellular` take `p`
//!   directly and a whole number of `cells` per unit, so `tile_fbm(p, 8.0)` repeats once per tile.
//! - **Gradients:** linear projection, radial distance, angular position, and a four-stop color
//!   ramp. Ramp endpoints are 0 and 1, with two movable internal stops `p1` and `p2`.
//! - **Shapes:** circle, half-extent rectangle, rounded rectangle, approximate ellipse distance,
//!   regular polygon (3–64 sides), and star (2–32 points). Combine distances with
//!   union/intersection/subtraction/smooth union.
//! - **Paths:** `bezier` is cubic stroke distance using 64 segments. `path` is an open or closed
//!   cubic path with a document-unit tolerance and 8–256 segments selected from curvature. Closing
//!   adds a straight segment to the start and uses even/odd interior classification.
//!   `fill(path(...))` fills it; `stroke(path(...),width)` outlines it. Multiple fields can be
//!   combined through distance operations. Tolerance has a practical bound at the segment cap.
//! - **Coordinates and resampling:** translation, rotation, per-axis scaling, centered repetition,
//!   mirroring, polar mapping, arbitrary coordinate sampling with `sample_at(source,coordinates)`,
//!   and a scalar `warp(source,displacement)` helper. Use `sample_at` directly for other types.
//! - **Effects:** signed-distance fill/stroke/exterior outline/glow, antialiased `coverage`
//!   (the inside fraction of a distance, as a number), opacity and masking,
//!   straight-RGB inversion, linear grayscale/contrast/saturation, bounded 3×3 Gaussian blur, and
//!   height-derived normal color. Blur radius and derivative epsilon are in document units. No
//!   operation imports or caches a raster asset as document content.
//!
//! ## Metadata, preservation, and limits
//!
//! For compatibility, version 1 accepts legacy `editor` layout metadata as a JSON object encoded in
//! a JSON string. It has no effect on compilation or rendering. Text-preserving library operations
//! retain its contents.
//!
//! ```text
//! editor "{\"positions\":{\"::clouds\":[210,0]},\"zoom\":0.8}";
//! ```
//!
//! Use [`crate::Document::replace_expression`] to replace an expression while retaining surrounding
//! comments and formatting. Explicit `fmt` conservatively normalizes line endings outside strings
//! and ensures a final newline; it does not regenerate the document from the typed graph.
//!
//! Limits: 4 MiB source, 128 parser nesting levels, 4096 compiled nodes, 96 graph levels, and an
//! estimated expanded evaluation budget of two million per sample. Compilation includes reusable
//! group validation. Individual float render regions are capped at 1 GiB; streamed PNG export uses
//! smaller strips. Dimensions are 1–1048576 per axis, subject to resource and PNG limits. No file,
//! network, process, include, plugin, or external code execution is part of the language.
//!
//!
//! ## Parse and inspect a document
//!
//! ```
//! use synarith_core::{parse, compile};
//! let document = parse(r#"syar 1;use std;
//! param radius: float = 0.2;
//! let distance = circle(p - vec2(0.5, 0.5), radius);
//! output main = fill(distance, rgba(0.3, 0.7, 1.0));
//! "#)?;
//! let program = compile(&document)?;
//! assert_eq!(program.defaults()[0].data[0], 0.2);
//! assert_eq!(program.outputs.len(), 1);
//! # Ok::<(), synarith_core::Diagnostic>(())
//! ```
