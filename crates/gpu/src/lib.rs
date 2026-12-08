//! # Native GPU compute renderer
//!
//! [`GpuRenderer`] compiles typed [`Program`] fields into WGSL, dispatches compute
//! work, and reads back linear premultiplied float pixels. No surface or window is
//! required. Prefer the `synarith` facade for backend selection, automatic CPU
//! fallback, pipeline caching, and streamed PNG export.
//!
//! # Data flow
//!
//! Each scheduled expression becomes a WGSL function with explicit position and footprint
//! inputs. Shared graph nodes become reusable temporaries; unreachable functions are omitted.
//! Lazy sampling operations call source functions at transformed coordinates.
//! Uniforms contain view mapping, region, sampling quality, time, and seed; a
//! separate storage buffer contains typed parameter components. Workgroups of
//! 8×8 threads write float pixels, which are copied to a mapped staging buffer.
//!
//! [`GpuRenderer::compile`] returns a pipeline for one output; reuse it across
//! frames and parameter overrides. Keep the pipeline, source graph, and device
//! paired. Calls on a renderer are serialized to preserve device error scopes.
//! Buffer and dispatch limits are checked before allocation. GPU work is
//! synchronous; submitted dispatches finish before readback cancellation returns.
//!
//! # Backend parity
//!
//! All operations in [`synarith_core::operations`] are implemented. Integer hashes
//! match the CPU implementation, while floating-point and transcendental results
//! may differ. Tests compare representative cases with a 0.004 absolute tolerance
//! per linear premultiplied RGBA component and tile agreement within 0.00001.
//! Set `SYAR_REQUIRE_GPU=1` when running tests to require actual GPU execution;
//! without it, unavailable adapters produce an explicit skip message.
//!
//! # Hosting the shaders yourself
//!
//! The shader generator and buffer layout need no graphics library, so an
//! application that already owns a GPU device (a game engine, for example) can
//! dispatch Synarith fields itself. Disable default features to omit wgpu, then:
//!
//! 1. [`wgsl`] produces a compute shader for one output, entry point `main`,
//!    with workgroups of [`WORKGROUP_SIZE`]×[`WORKGROUP_SIZE`] threads.
//! 2. Bind group 0 holds three buffers: binding 0 is a uniform buffer with the
//!    80 bytes from [`uniform_bytes`]; binding 1 is a read-only storage buffer of
//!    `vec4<f32>` from [`parameter_data`]; binding 2 is a read-write storage buffer
//!    of `region.width * region.height` `vec4<f32>` pixels.
//! 3. Dispatch `ceil(width / 8) × ceil(height / 8)` workgroups for the region. Pixels
//!    are row-major, linear, premultiplied RGBA, exactly as [`synarith_cpu::Pixel`].
//!
//! Render large images in regions (strips) so each output buffer stays within the
//! device's storage-binding limit; full-image coordinates keep regions aligned.
//! [`host_output`] and [`host_material`] plan all of this for a device's
//! [`HostLimits`]: the shader, parameter bytes, buffer size, and each strip's
//! uniform, workgroups, and readback size, so a host only runs the dispatches.
//! The `device` feature (on by default, native only) adds [`GpuRenderer`], which does all
//! of this on a wgpu device: its own ([`GpuRenderer::new`]) or a host's
//! ([`GpuRenderer::from_device`]), such as the one a game renders with.
#![deny(missing_docs)]
mod host;
mod shader;
pub use host::*;
use synarith_core::Program;
#[cfg(all(feature = "device", not(target_arch = "wasm32")))]
use synarith_cpu::Pixel;
#[cfg(all(feature = "device", not(target_arch = "wasm32")))]
use synarith_cpu::check_material;
use synarith_cpu::{Mapping, MaterialArea, Region, RenderOptions};
#[cfg(all(feature = "device", not(target_arch = "wasm32")))]
use wgpu::util::DeviceExt;

/// Edge length of the square compute workgroups used by [`wgsl`] shaders.
pub const WORKGROUP_SIZE: u32 = 8;

/// Generate the WGSL compute shader for one named output of a compiled graph.
///
/// The shader needs no device features beyond baseline WebGPU compute. See the
/// [crate documentation](crate#hosting-the-shaders-yourself) for its bindings.
///
/// # Errors
/// Returns unknown-output or execution-plan errors.
pub fn wgsl(program: &Program, output: &str) -> Result<String, String> {
    shader::generate(program, output)
}

/// The 80-byte uniform block (binding 0) for rendering `region` of an image.
///
/// Encodes the image size, region origin and size, view mapping, sampling
/// quality, seed, and time, little-endian, in the shader's uniform layout. Call
/// once per region. Options are not validated here; use
/// [`RenderOptions::validate`] first. `precise_viewport` is ignored: shaders
/// evaluate in f32.
pub fn uniform_bytes(program: &Program, options: &RenderOptions, region: Region) -> [u8; 80] {
    uniform_area(
        program,
        options,
        region.x as i32,
        region.y as i32,
        region.width,
        region.height,
    )
}

/// Generate the compute shader that renders every plane of a document's material.
///
/// Bindings match [`wgsl`], except that binding 2 holds `planes × area` pixels:
/// [`synarith_core::Material::planes`] in order, each [`MaterialArea::around`] the region,
/// row-major. Color channels fill a plane each; the scalar channels share one plane, one
/// per component. Shared expressions run once per sample for all channels. Dispatch
/// `ceil(area.width / 8) × ceil(area.height / 8)` workgroups with
/// [`material_uniform_bytes`], then pass the read-back pixels to
/// [`synarith_cpu::MaterialPixels::assemble`], which crops the apron and derives the normal.
///
/// # Errors
/// Returns an error for documents without a material, or execution-plan errors.
pub fn material_wgsl(program: &Program) -> Result<String, String> {
    shader::generate_material(program, "")
}
/// [`material_wgsl`] for one material: `""` is the default material, otherwise
/// a `material NAME { ... }` block, as [`RenderOptions::material`] selects.
///
/// # Errors
/// Returns an error for unknown materials, or execution-plan errors.
pub fn named_material_wgsl(program: &Program, name: &str) -> Result<String, String> {
    shader::generate_material(program, name)
}

/// The uniform block for rendering `region` of a document's material, covering
/// [`MaterialArea::around`] the region. Use [`synarith_cpu::check_material`] first.
pub fn material_uniform_bytes(
    program: &Program,
    options: &RenderOptions,
    region: Region,
) -> [u8; 80] {
    let Ok(material) = options.material(program) else {
        return uniform_bytes(program, options, region);
    };
    let area = MaterialArea::around(material, region);
    uniform_area(program, options, area.x, area.y, area.width, area.height)
}

fn uniform_area(
    program: &Program,
    options: &RenderOptions,
    x: i32,
    y: i32,
    width: u32,
    height: u32,
) -> [u8; 80] {
    let viewbox = options.view(program);
    let mapping = Mapping::new(viewbox, options.width, options.height);
    let words: [u32; 20] = [
        options.width,
        options.height,
        x as u32,
        y as u32,
        mapping.origin[0].to_bits(),
        mapping.origin[1].to_bits(),
        mapping.units_per_pixel.to_bits(),
        0,
        viewbox[0].to_bits(),
        viewbox[1].to_bits(),
        viewbox[2].to_bits(),
        viewbox[3].to_bits(),
        width,
        height,
        options.samples,
        options.seed.unwrap_or(program.seed),
        options.time.to_bits(),
        (options.tiles[0] as f32).to_bits(),
        (options.tiles[1] as f32).to_bits(),
        options.detail.to_bits(),
    ];
    let mut bytes = [0; 80];
    for (i, word) in words.iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    bytes
}

/// Parameter components for the storage buffer at binding 1, in declaration order.
///
/// Empty `options.parameters` selects the document defaults. Always returns at
/// least one element, because storage buffers cannot be empty.
pub fn parameter_data(program: &Program, options: &RenderOptions) -> Vec<[f32; 4]> {
    let values = if options.parameters.is_empty() {
        program.defaults()
    } else {
        options.parameters.clone()
    };
    let mut parameters = values.iter().map(|v| v.data).collect::<Vec<_>>();
    if parameters.is_empty() {
        parameters.push([0.; 4]);
    }
    parameters
}

/// Native compute device and synchronous render/readback executor.
///
/// Calls on one renderer are serialized so device error scopes cannot
/// interleave. Clones share the device and that serialization, so one device
/// can render many documents. No window or surface is needed.
#[cfg(all(feature = "device", not(target_arch = "wasm32")))]
#[derive(Clone)]
pub struct GpuRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    execution: std::sync::Arc<std::sync::Mutex<()>>,
    /// Selected adapter name and graphics backend, suitable for status messages.
    pub adapter_name: String,
}
/// Compiled compute pipeline for one output of one source graph.
///
/// Keep it paired with the same [`Program`] and [`GpuRenderer`] used to compile
/// it. Parameter overrides, time, seed, and sampling options may change.
#[cfg(all(feature = "device", not(target_arch = "wasm32")))]
pub struct GpuProgram {
    pipeline: wgpu::ComputePipeline,
    output: String,
    material: bool,
}
#[cfg(all(feature = "device", not(target_arch = "wasm32")))]
impl GpuRenderer {
    /// Select a native adapter and request a compute device with baseline limits.
    ///
    /// # Errors
    /// Returns an error when no compatible adapter is available or device creation fails.
    pub fn new() -> Result<Self, String> {
        pollster::block_on(async {
            let instance = wgpu::Instance::new(
                wgpu::InstanceDescriptor::new_without_display_handle_from_env(),
            );
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    ..Default::default()
                })
                .await
                .map_err(|e| format!("no compatible GPU adapter: {e}"))?;
            let info = adapter.get_info();
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("Synarith"),
                    memory_hints: wgpu::MemoryHints::MemoryUsage,
                    ..Default::default()
                })
                .await
                .map_err(|e| format!("GPU device creation: {e}"))?;
            Self::from_device(device, queue, format!("{} ({:?})", info.name, info.backend))
        })
    }
    /// Render on an existing device, such as the one a game renders with.
    ///
    /// `adapter_name` is only reported in status messages. Every pipeline and buffer is
    /// created on `device`, so its `wgpu` must be the version this crate uses.
    ///
    /// # Errors
    /// Returns an error when the device was created without compute shaders and
    /// storage buffers (downlevel limits); render on the CPU there instead.
    pub fn from_device(
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_name: String,
    ) -> Result<Self, String> {
        let limits = device.limits();
        if limits.max_compute_workgroups_per_dimension == 0
            || limits.max_storage_buffers_per_shader_stage < 2
            || limits.max_compute_invocations_per_workgroup < 64
        {
            return Err(format!("{adapter_name} has no compute shaders"));
        }
        Ok(Self {
            device,
            queue,
            execution: std::sync::Arc::default(),
            adapter_name,
        })
    }
    /// The device this renderer dispatches on.
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }
    /// The queue this renderer submits to.
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }
    fn scoped<T>(&self, action: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
        // Error scopes belong to the device, so keep concurrent callers from interleaving them.
        let _guard = self
            .execution
            .lock()
            .map_err(|_| "GPU execution lock poisoned")?;
        let scopes = [
            wgpu::ErrorFilter::OutOfMemory,
            wgpu::ErrorFilter::Internal,
            wgpu::ErrorFilter::Validation,
        ]
        .map(|filter| self.device.push_error_scope(filter));
        let result = action();
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let mut errors = Vec::new();
        // Scopes pop innermost first.
        for scope in scopes.into_iter().rev() {
            if let Some(error) = pollster::block_on(scope.pop()) {
                errors.push(error.to_string());
            }
        }
        if !errors.is_empty() {
            return Err(format!("GPU: {}", errors.join("; ")));
        }
        result
    }
    /// Compile one named output of a validated graph into WGSL and a compute pipeline.
    ///
    /// The source graph must come from [`synarith_core::compile`]. Retain the
    /// returned pipeline for subsequent frames and keep it paired with this device.
    ///
    /// # Errors
    /// Returns unknown-output, shader validation, pipeline, or device-resource errors.
    pub fn compile(&self, program: &Program, output: &str) -> Result<GpuProgram, String> {
        self.pipeline(wgsl(program, output)?, output, false)
    }
    /// Compile the fused shader that renders every plane of a document's material.
    ///
    /// # Errors
    /// Returns an error for documents without a material, or shader, pipeline,
    /// or device-resource errors.
    pub fn compile_material(&self, program: &Program) -> Result<GpuProgram, String> {
        self.compile_named_material(program, "")
    }
    /// [`Self::compile_material`] for the material [`RenderOptions::material`] names.
    ///
    /// # Errors
    /// Returns an error for unknown materials, or shader, pipeline, or
    /// device-resource errors.
    pub fn compile_named_material(
        &self,
        program: &Program,
        name: &str,
    ) -> Result<GpuProgram, String> {
        self.pipeline(named_material_wgsl(program, name)?, name, true)
    }
    fn pipeline(&self, source: String, label: &str, material: bool) -> Result<GpuProgram, String> {
        self.scoped(|| {
            let module = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("Synarith fields"),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                });
            // Keep all bindings even when a document uses no parameters or uniforms.
            let entries = [
                wgpu::BufferBindingType::Uniform,
                wgpu::BufferBindingType::Storage { read_only: true },
                wgpu::BufferBindingType::Storage { read_only: false },
            ]
            .into_iter()
            .enumerate()
            .map(|(binding, ty)| wgpu::BindGroupLayoutEntry {
                binding: binding as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect::<Vec<_>>();
            let bindings = self
                .device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("Synarith bindings"),
                    entries: &entries,
                });
            let layout = self
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: None,
                    bind_group_layouts: &[Some(&bindings)],
                    immediate_size: 0,
                });
            let pipeline = self
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(if material { "material" } else { label }),
                    layout: Some(&layout),
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                });
            Ok(GpuProgram {
                pipeline,
                output: label.into(),
                material,
            })
        })
    }
    /// Dispatch a region and read back row-major linear premultiplied RGBA pixels.
    ///
    /// `compiled` must correspond to `program`, the selected output, and this device.
    /// Coordinates use the full image mapping. Cancellation is checked before
    /// dispatch and after readback; submitted GPU work is allowed to finish.
    ///
    /// # Errors
    /// Returns invalid settings, mismatched output, device buffer/dispatch limits,
    /// allocation, validation, mapping/readback, or cancellation errors.
    pub fn render_region(
        &self,
        program: &Program,
        compiled: &GpuProgram,
        options: &RenderOptions,
        region: Region,
    ) -> Result<Vec<Pixel>, String> {
        options.validate(program, region)?;
        if options.precise_viewport.is_some() {
            return Err("GPU execution does not support f64 cameras; use Auto or CPU".into());
        }
        if compiled.material || compiled.output != options.output {
            return Err("GPU program output does not match render options".into());
        }
        let settings = uniform_bytes(program, options, region);
        self.dispatch(
            program,
            compiled,
            options,
            settings,
            [region.width, region.height],
            1,
        )
    }
    /// Dispatch every plane of a material region; see [`material_wgsl`] for the
    /// layout. Pass the result to [`synarith_cpu::MaterialPixels::assemble`].
    ///
    /// # Errors
    /// Returns [`synarith_cpu::check_material`] errors, a program not compiled
    /// with [`Self::compile_material`], and device, readback, or cancellation errors.
    pub fn render_material_planes(
        &self,
        program: &Program,
        compiled: &GpuProgram,
        options: &RenderOptions,
        region: Region,
    ) -> Result<Vec<Pixel>, String> {
        let material = check_material(program, options, region)?;
        if !compiled.material || compiled.output != options.material {
            return Err("GPU program was not compiled for this material".into());
        }
        let area = MaterialArea::around(material, region);
        let settings = material_uniform_bytes(program, options, region);
        self.dispatch(
            program,
            compiled,
            options,
            settings,
            [area.width, area.height],
            material.planes().len() as u64,
        )
    }
    fn dispatch(
        &self,
        program: &Program,
        compiled: &GpuProgram,
        options: &RenderOptions,
        settings: [u8; 80],
        size: [u32; 2],
        planes: u64,
    ) -> Result<Vec<Pixel>, String> {
        if options.cancellation.is_cancelled() {
            return Err("render cancelled".into());
        }
        let bytes = u64::from(size[0]) * u64::from(size[1]) * 16 * planes;
        let limits = self.device.limits();
        let groups = [
            size[0].div_ceil(WORKGROUP_SIZE),
            size[1].div_ceil(WORKGROUP_SIZE),
        ];
        if bytes > limits.max_storage_buffer_binding_size
            || bytes > limits.max_buffer_size
            || groups
                .iter()
                .any(|&n| n > limits.max_compute_workgroups_per_dimension)
        {
            return Err("region exceeds GPU limits; render smaller tiles".into());
        }
        let parameters = parameter_data(program, options);
        if parameters.len() as u64 * 16 > limits.max_storage_buffer_binding_size {
            return Err("parameters exceed GPU buffer limits".into());
        }
        self.scoped(|| {
            let uniform = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: &settings,
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let params = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: bytemuck::cast_slice(&parameters),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let output = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let entries = [&uniform, &params, &output]
                .into_iter()
                .enumerate()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: buffer.as_entire_binding(),
                })
                .collect::<Vec<_>>();
            let bindings = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &compiled.pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: None,
                });
                pass.set_pipeline(&compiled.pipeline);
                pass.set_bind_group(0, &bindings, &[]);
                pass.dispatch_workgroups(groups[0], groups[1], 1);
            }
            encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, bytes);
            self.queue.submit(Some(encoder.finish()));
            let (tx, rx) = std::sync::mpsc::channel();
            staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    let _ = tx.send(result);
                });
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv()
                .map_err(|e| e.to_string())?
                .map_err(|e| format!("GPU readback: {e}"))?;
            if options.cancellation.is_cancelled() {
                staging.unmap();
                return Err("render cancelled".into());
            }
            let data = staging
                .slice(..)
                .get_mapped_range()
                .map_err(|e| format!("GPU readback: {e}"))?;
            let mut pixels = Vec::new();
            pixels
                .try_reserve_exact((bytes / 16) as usize)
                .map_err(|_| "unable to allocate GPU readback")?;
            pixels.extend_from_slice(bytemuck::cast_slice::<u8, Pixel>(&data));
            drop(data);
            staging.unmap();
            Ok(pixels)
        })
    }
}
