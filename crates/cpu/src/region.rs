//! Regional evaluation: batches of arbitrary sample points, and tiles of a
//! global texel lattice that hosts stream independently.
//!
//! Every Syar field is a pure function of its sample position, so evaluating a
//! region never depends on which other regions were evaluated. Tiles here are
//! cut from one global lattice whose texel centers are computed from integer
//! texel indices in f64, so a texel shared by two padded tiles gets the same
//! position, and therefore the same value, bit for bit, in both.
//!
//! The only non-local channel is a derived material normal, which reads the
//! heights one texel away; tiles provide it from their padding. Hosts own
//! policy: which tiles, at which level, when, and with what budget.
use crate::*;

/// One sample to evaluate: the document position a field reads as `p`, plus
/// the sampling footprint used for antialiasing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    /// `p`: document position.
    pub p: [f32; 2],
    /// Distance between neighboring samples in `p` units; zero disables filtering.
    pub footprint: f32,
}
impl Point {
    /// A sample at document position `p`.
    pub fn planar(p: [f32; 2], footprint: f32) -> Self {
        Self { p, footprint }
    }
    fn is_finite(&self) -> bool {
        self.p.iter().all(|v| v.is_finite())
            && self.footprint.is_finite()
            && self.footprint >= 0.
    }
}

/// A prepared evaluation of several outputs at arbitrary points, sharing work
/// between outputs within each sample.
#[derive(Clone, Debug)]
pub struct FieldEvaluator {
    plan: ExecutionPlan,
    outputs: Vec<String>,
}
impl FieldEvaluator {
    /// Prepare `outputs` for evaluation; one fused schedule computes them all.
    ///
    /// # Errors
    /// Rejects an empty list, unknown outputs, and scheduling-allocation errors.
    pub fn new(program: &Program, outputs: &[&str]) -> Result<Self, String> {
        if outputs.is_empty() {
            return Err("no outputs to evaluate".into());
        }
        Ok(Self {
            plan: ExecutionPlan::fused(program, outputs)?,
            outputs: outputs.iter().map(|s| s.to_string()).collect(),
        })
    }
    /// The outputs, in result order.
    pub fn outputs(&self) -> &[String] {
        &self.outputs
    }
    /// Evaluate every output at every point, in parallel.
    ///
    /// Returns `points.len() * outputs().len()` pixels, point-major: output `k`
    /// of point `i` is at `i * outputs().len() + k`. Scalar outputs repeat in
    /// red, green and blue; vectors fill the leading components; alpha is 1.
    /// `options` supplies time, seed, `tiles`, `detail`, parameters, rasters and
    /// cancellation; its image size, camera, samples and output are ignored.
    ///
    /// # Errors
    /// Rejects nonfinite points or negative footprints, invalid uniforms, and
    /// cancellation.
    pub fn evaluate(
        &self,
        program: &Program,
        options: &RenderOptions,
        points: &[Point],
    ) -> Result<Vec<Pixel>, String> {
        check_uniforms(program, options)?;
        if let Some(i) = points.iter().position(|p| !p.is_finite()) {
            return Err(format!(
                "point {i} must be finite with a nonnegative footprint"
            ));
        }
        let block = self.plan.fused_block().ok_or("missing fused schedule")?;
        let parameters = if options.parameters.is_empty() {
            program.defaults()
        } else {
            options.parameters.clone()
        };
        let uniforms = options.uniforms(program, &parameters);
        let evaluator = batch::BatchEvaluator::new(program, uniforms, &self.plan);
        let count = self.outputs.len();
        let mut out = Vec::new();
        out.try_reserve_exact(points.len() * count)
            .map_err(|_| "unable to allocate evaluation results")?;
        out.resize(points.len() * count, [0.; 4]);
        out.par_chunks_mut(batch::LANES * count)
            .zip(points.par_chunks(batch::LANES))
            .try_for_each_init(batch::Scratch::default, |scratch, (out, points)| {
                if options.cancellation.is_cancelled() {
                    return Err("evaluation cancelled".to_string());
                }
                let mut lanes = batch::Lanes::new();
                lanes.n = points.len();
                for (lane, point) in points.iter().enumerate() {
                    let (x, y) = evaluator.wrap_point(point.p);
                    lanes.x[lane] = x;
                    lanes.y[lane] = y;
                    lanes.fp[lane] = point.footprint;
                }
                let mask = if lanes.n == 64 {
                    u64::MAX
                } else {
                    (1u64 << lanes.n) - 1
                };
                evaluator.eval_fused(block, &lanes, mask, scratch, |result, lane, value| {
                    out[lane * count + result] = value.map(finite);
                });
                Ok(())
            })?;
        Ok(out)
    }
}

/// Check the uniform inputs of an evaluation that has no image.
fn check_uniforms(program: &Program, options: &RenderOptions) -> Result<(), String> {
    if !options.time.is_finite() {
        return Err("time must be finite".into());
    }
    if !options.detail.is_finite() || options.detail < 0. {
        return Err("detail must be finite and nonnegative".into());
    }
    if options.tiles.iter().any(|n| !(1..=256).contains(n)) {
        return Err("tiles per axis must be between 1 and 256".into());
    }
    if options.rasters.len() > program.rasters.len() {
        return Err("more rasters bound than the document declares".into());
    }
    if !options.parameters.is_empty() {
        program.check_parameters(&options.parameters)?;
    }
    Ok(())
}

/// A global grid of texels in document space shared by every
/// tile and mip level of a streamed texture.
///
/// Level `n` texels are `texel * 2^n` wide; texel `(i, j)` of a level covers
/// `origin + [i, i + 1) * size` on each axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TexelLattice {
    /// Corner of texel `(0, 0)` at every level.
    pub origin: [f64; 2],
    /// Texel size at level 0, in document units.
    pub texel: f64,
}
impl TexelLattice {
    /// Texel size at `level`.
    pub fn texel_size(&self, level: u32) -> f64 {
        self.texel * f64::from(1u32 << level.min(31))
    }
    /// Position of a point inside texel `(i, j)` at `level`; `(0.5, 0.5)` is its center.
    pub fn position(&self, level: u32, i: i64, j: i64, offset: [f64; 2]) -> [f32; 2] {
        let size = self.texel_size(level);
        [
            (self.origin[0] + (i as f64 + offset[0]) * size) as f32,
            (self.origin[1] + (j as f64 + offset[1]) * size) as f32,
        ]
    }
    /// The level-`level` texel containing a document position.
    pub fn texel_at(&self, level: u32, p: [f64; 2]) -> [i64; 2] {
        let size = self.texel_size(level);
        [
            ((p[0] - self.origin[0]) / size).floor() as i64,
            ((p[1] - self.origin[1]) / size).floor() as i64,
        ]
    }
}

/// One tile of a [`TexelLattice`]: `size` texels per axis, starting at texel
/// `tile * size`, plus `padding` texels on every side.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tile {
    /// The lattice the tile is cut from.
    pub lattice: TexelLattice,
    /// Mip level; texels are `2^level` level-0 texels wide.
    pub level: u32,
    /// Tile coordinates; tile `(tx, ty)` starts at texel `(tx * size[0], ty * size[1])`.
    pub tile: [i64; 2],
    /// Texels per axis, excluding padding (1–16384).
    pub size: [u32; 2],
    /// Extra texels evaluated on every side (0–256), for filtering, normals, or seams.
    pub padding: u32,
    /// Square-grid samples per texel axis (1–8), averaged.
    pub samples: u32,
}
impl Tile {
    /// First texel of the padded tile.
    pub fn first_texel(&self) -> [i64; 2] {
        [
            self.tile[0] * i64::from(self.size[0]) - i64::from(self.padding),
            self.tile[1] * i64::from(self.size[1]) - i64::from(self.padding),
        ]
    }
    /// Padded width and height in texels.
    pub fn padded_size(&self) -> [u32; 2] {
        [
            self.size[0] + 2 * self.padding,
            self.size[1] + 2 * self.padding,
        ]
    }
    fn check(&self) -> Result<(), String> {
        if self.size.iter().any(|n| !(1..=16384).contains(n)) {
            return Err("tile size must be between 1 and 16384 texels".into());
        }
        if self.padding > 256 {
            return Err("tile padding must be at most 256 texels".into());
        }
        if !(1..=8).contains(&self.samples) {
            return Err("samples per axis must be between 1 and 8".into());
        }
        if self.level > 30 {
            return Err("mip level must be at most 30".into());
        }
        let size = self.lattice.texel_size(self.level);
        if !self.lattice.origin.iter().all(|v| v.is_finite()) || !(size.is_finite() && size > 0.) {
            return Err("lattice must have a finite origin and positive texel size".into());
        }
        let [x, y] = self.first_texel();
        let [w, h] = self.padded_size();
        let corners = [
            self.lattice.position(self.level, x, y, [0., 0.]),
            self.lattice.position(self.level, x + i64::from(w), y + i64::from(h), [0., 0.]),
        ];
        if !corners.iter().flatten().all(|v| v.is_finite()) {
            return Err("tile lies outside the f32 coordinate range".into());
        }
        if [w, h].iter().map(|n| u64::from(*n)).product::<u64>() > 67_108_864 {
            return Err("tile exceeds 1 GiB of float pixels".into());
        }
        Ok(())
    }
}

/// Evaluated outputs of one padded tile.
#[derive(Clone, Debug)]
pub struct TilePixels {
    /// Padded width in texels.
    pub width: u32,
    /// Padded height in texels.
    pub height: u32,
    /// Padding on every side, in texels.
    pub padding: u32,
    /// One row-major plane per output, in [`FieldEvaluator::outputs`] order.
    pub planes: Vec<Vec<Pixel>>,
}
impl TilePixels {
    /// A plane cropped to the unpadded tile.
    pub fn interior(&self, plane: usize) -> Vec<Pixel> {
        let (w, p) = (self.width as usize, self.padding as usize);
        let inner = w - 2 * p;
        self.planes[plane]
            .chunks_exact(w)
            .skip(p)
            .take(self.height as usize - 2 * p)
            .flat_map(|row| row[p..p + inner].iter().copied())
            .collect()
    }
}

impl FieldEvaluator {
    /// Evaluate every output over a padded lattice tile.
    ///
    /// Texels shared by overlapping padded tiles evaluate identically, so tiles
    /// join without seams. Footprints are the texel size divided by
    /// [`Tile::samples`], so higher mip levels are filtered, not aliased.
    ///
    /// # Errors
    /// Rejects invalid tiles and the errors of [`Self::evaluate`].
    pub fn evaluate_tile(
        &self,
        program: &Program,
        options: &RenderOptions,
        tile: &Tile,
    ) -> Result<TilePixels, String> {
        tile.check()?;
        let [x0, y0] = tile.first_texel();
        let [w, h] = tile.padded_size();
        let s = tile.samples;
        let per = (s * s) as usize;
        let footprint = (tile.lattice.texel_size(tile.level) / f64::from(s)) as f32;
        let mut points = Vec::new();
        points
            .try_reserve_exact(w as usize * h as usize * per)
            .map_err(|_| "unable to allocate tile samples")?;
        for j in 0..h {
            for i in 0..w {
                for sy in 0..s {
                    for sx in 0..s {
                        let offset = [
                            (f64::from(sx) + 0.5) / f64::from(s),
                            (f64::from(sy) + 0.5) / f64::from(s),
                        ];
                        let p = tile.lattice.position(
                            tile.level,
                            x0 + i64::from(i),
                            y0 + i64::from(j),
                            offset,
                        );
                        points.push(Point::planar(p, footprint));
                    }
                }
            }
        }
        let values = self.evaluate(program, options, &points)?;
        let count = self.outputs.len();
        let texels = w as usize * h as usize;
        let mut planes = vec![vec![[0f32; 4]; texels]; count];
        for texel in 0..texels {
            for (k, plane) in planes.iter_mut().enumerate() {
                let mut total = [0f32; 4];
                for sample in 0..per {
                    let v = values[(texel * per + sample) * count + k];
                    for c in 0..4 {
                        total[c] += v[c];
                    }
                }
                plane[texel] = total.map(|v| v / per as f32);
            }
        }
        Ok(TilePixels {
            width: w,
            height: h,
            padding: tile.padding,
            planes,
        })
    }
}

/// Render every channel of a material over one lattice tile, without padding in
/// the result. The tile's padding must cover [`Material::apron`]; the derived
/// normal reads it, so adjacent tiles' normals agree at their shared edge.
///
/// [`RenderOptions::material`] selects the material.
///
/// # Errors
/// Rejects unknown materials, too little padding, and the errors of
/// [`FieldEvaluator::evaluate_tile`].
pub fn render_material_tile(
    program: &Program,
    options: &RenderOptions,
    tile: &Tile,
) -> Result<MaterialPixels, String> {
    let material = options.material(program)?;
    if tile.padding < material.apron() {
        return Err(format!(
            "material tiles need at least {} texel of padding for the derived normal",
            material.apron()
        ));
    }
    let channels = material.evaluated();
    let names: Vec<String> = channels.iter().map(|c| material.output(*c)).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let evaluator = FieldEvaluator::new(program, &names)?;
    let pixels = evaluator.evaluate_tile(program, options, tile)?;
    let [w, h] = tile.size;
    let mut result = MaterialPixels::new(material, w, h);
    let (stride, pad) = (pixels.width as usize, pixels.padding as usize);
    let unit = tile.lattice.texel_size(tile.level) as f32;
    for (channel, data) in &mut result.channels {
        let plane = channels.iter().position(|c| c == channel);
        match (data, plane) {
            (ChannelData::Rgba(dest), Some(k)) => *dest = pixels.interior(k),
            (ChannelData::Scalar(dest), Some(k)) => {
                *dest = pixels.interior(k).iter().map(|p| p[0]).collect();
            }
            (ChannelData::Rgba(dest), None) if *channel == Channel::Normal => {
                let k = channels
                    .iter()
                    .position(|c| *c == Channel::Height)
                    .ok_or("material normal requires a height channel")?;
                let heights = &pixels.planes[k];
                for y in 0..h as usize {
                    for x in 0..w as usize {
                        let i = (y + pad) * stride + x + pad;
                        let hx = (heights[i + 1][0] - heights[i - 1][0]) / (2. * unit);
                        let hy = (heights[i + stride][0] - heights[i - stride][0]) / (2. * unit);
                        dest[y * w as usize + x] = surface_normal(hx, hy);
                    }
                }
            }
            _ => return Err(format!("material channel {channel} has no plane")),
        }
    }
    Ok(result)
}
