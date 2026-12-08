//! Host-supplied raster images sampled by `sample_raster`.
use std::sync::Arc;

/// An image a host binds to a document's `raster NAME;` slot.
///
/// Pixels are row-major, linear premultiplied RGBA, top row first, covering the
/// document-space rectangle `bounds = [x, y, width, height]` (row 0 at `y`).
/// Sampling is bilinear between texel centers. Outside the bounds a raster either
/// repeats (`wrap`) or extends its edge texels.
#[derive(Clone, Debug, PartialEq)]
pub struct Raster {
    /// Width in texels (at least one).
    pub width: u32,
    /// Height in texels (at least one).
    pub height: u32,
    /// `width * height` linear premultiplied RGBA texels.
    pub pixels: Vec<[f32; 4]>,
    /// Document-space rectangle the image covers.
    pub bounds: [f32; 4],
    /// Repeat outside the bounds instead of clamping to the edge.
    pub wrap: bool,
}
impl Raster {
    /// A raster from texels, checking its size.
    ///
    /// # Errors
    /// Rejects empty images, a pixel count that does not match, and bounds that are
    /// not finite with a positive size.
    pub fn new(
        width: u32,
        height: u32,
        pixels: Vec<[f32; 4]>,
        bounds: [f32; 4],
        wrap: bool,
    ) -> Result<Self, String> {
        if width == 0 || height == 0 || pixels.len() != width as usize * height as usize {
            return Err("raster pixel count must equal width × height (both nonzero)".into());
        }
        if !bounds.iter().all(|v| v.is_finite()) || bounds[2] <= 0. || bounds[3] <= 0. {
            return Err("raster bounds must be finite with positive size".into());
        }
        Ok(Self {
            width,
            height,
            pixels,
            bounds,
            wrap,
        })
    }
    /// Bilinear sample at document coordinates.
    pub fn sample(&self, x: f64, y: f64) -> [f32; 4] {
        let u = (x - f64::from(self.bounds[0])) / f64::from(self.bounds[2]) * f64::from(self.width)
            - 0.5;
        let v = (y - f64::from(self.bounds[1])) / f64::from(self.bounds[3])
            * f64::from(self.height)
            - 0.5;
        if !u.is_finite() || !v.is_finite() {
            return [0.; 4];
        }
        let (x0, fx) = (u.floor(), u - u.floor());
        let (y0, fy) = (v.floor(), v - v.floor());
        let texel = |ix: f64, iy: f64| -> [f32; 4] {
            let (w, h) = (i64::from(self.width), i64::from(self.height));
            let (mut i, mut j) = (ix.clamp(-1e15, 1e15) as i64, iy.clamp(-1e15, 1e15) as i64);
            if self.wrap {
                i = i.rem_euclid(w);
                j = j.rem_euclid(h);
            } else {
                i = i.clamp(0, w - 1);
                j = j.clamp(0, h - 1);
            }
            self.pixels[(j * w + i) as usize]
        };
        let (a, b) = (texel(x0, y0), texel(x0 + 1., y0));
        let (c, d) = (texel(x0, y0 + 1.), texel(x0 + 1., y0 + 1.));
        let (fx, fy) = (fx as f32, fy as f32);
        std::array::from_fn(|k| {
            let top = a[k] + (b[k] - a[k]) * fx;
            let bottom = c[k] + (d[k] - c[k]) * fx;
            top + (bottom - top) * fy
        })
    }
}

/// Rasters bound to a document's slots, in [`synarith_core::Program::rasters`] order.
/// An unbound slot samples as transparent black.
pub type Rasters = Vec<Option<Arc<Raster>>>;

pub(crate) fn sample_slot(rasters: &[Option<Arc<Raster>>], slot: f64, x: f64, y: f64) -> [f32; 4] {
    if !(0. ..4096.).contains(&slot) {
        return [0.; 4];
    }
    match rasters.get(slot as usize) {
        Some(Some(raster)) => raster.sample(x, y),
        _ => [0.; 4],
    }
}
