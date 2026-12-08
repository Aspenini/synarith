//! Physically based material channels declared by `material { ... }` blocks.
use crate::{Type, Value};
use std::fmt;

/// How an output's values are meant to be read and stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputKind {
    /// Linear premultiplied color for display; 8-bit storage encodes straight sRGB.
    Color,
    /// Linear data such as roughness, height, or an encoded normal; 8-bit storage
    /// keeps values linear, without sRGB encoding or unpremultiplication.
    Data,
}

/// One physically based surface channel.
///
/// Channels follow the metallic-roughness model used by glTF and most real-time
/// engines, extended with the glTF `KHR_materials_*` parameters (specular,
/// transmission, IOR, clearcoat) and subsurface scattering. [`Channel::Normal`] is
/// never written directly: it is derived from [`Channel::Height`] by finite
/// differences, or from an analytic `slope` property when the document gives one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Channel {
    /// Base color (`color`, required). Alpha is surface opacity unless
    /// [`Channel::Opacity`] is given.
    Albedo,
    /// Tangent-space normal, encoded `n * 0.5 + 0.5` with +Y pointing up the image
    /// (the OpenGL and glTF convention).
    Normal,
    /// Surface height (`float`) in document units, the same units as `p`; it is the
    /// true relief, so its slopes set the normal.
    Height,
    /// Perceptual roughness (`float`, 0 smooth to 1 rough).
    Roughness,
    /// Metalness (`float`, 0 dielectric to 1 metal).
    Metallic,
    /// Ambient occlusion (`float`, 0 fully occluded to 1 open).
    Occlusion,
    /// Emitted light (`color`, linear, may exceed one).
    Emissive,
    /// Coverage for alpha-tested or blended surfaces (`float`, 0 to 1).
    Opacity,
    /// Dielectric specular level (`float`, 0 to 1; 0.5 is F0 = 4%, `F0 = 0.08 * specular`).
    Specular,
    /// Fraction of light transmitted through a thin surface (`float`, 0 to 1).
    Transmission,
    /// Index of refraction (`float`, at least 1; 1.5 for most dielectrics).
    Ior,
    /// Strength of a clear lacquer layer (`float`, 0 to 1).
    Clearcoat,
    /// Roughness of the clear lacquer layer (`float`, 0 to 1).
    ClearcoatRoughness,
    /// Subsurface scattering weight (`float`, 0 to 1).
    Subsurface,
    /// Subsurface scattering color (`color`).
    SubsurfaceColor,
    /// Mean scattering distance in document units (`float`, at least 0).
    SubsurfaceRadius,
}

impl Channel {
    /// Every channel in canonical order.
    pub const ALL: [Channel; 16] = [
        Channel::Albedo,
        Channel::Normal,
        Channel::Height,
        Channel::Roughness,
        Channel::Metallic,
        Channel::Occlusion,
        Channel::Emissive,
        Channel::Opacity,
        Channel::Specular,
        Channel::Transmission,
        Channel::Ior,
        Channel::Clearcoat,
        Channel::ClearcoatRoughness,
        Channel::Subsurface,
        Channel::SubsurfaceColor,
        Channel::SubsurfaceRadius,
    ];
    /// The seven channels of the original metallic-roughness model, in canonical order.
    pub const CORE: [Channel; 7] = [
        Channel::Albedo,
        Channel::Normal,
        Channel::Height,
        Channel::Roughness,
        Channel::Metallic,
        Channel::Occlusion,
        Channel::Emissive,
    ];
    /// The channel's name inside a `material` block.
    pub fn name(self) -> &'static str {
        match self {
            Channel::Albedo => "albedo",
            Channel::Normal => "normal",
            Channel::Height => "height",
            Channel::Roughness => "roughness",
            Channel::Metallic => "metallic",
            Channel::Occlusion => "occlusion",
            Channel::Emissive => "emissive",
            Channel::Opacity => "opacity",
            Channel::Specular => "specular",
            Channel::Transmission => "transmission",
            Channel::Ior => "ior",
            Channel::Clearcoat => "clearcoat",
            Channel::ClearcoatRoughness => "clearcoat_roughness",
            Channel::Subsurface => "subsurface",
            Channel::SubsurfaceColor => "subsurface_color",
            Channel::SubsurfaceRadius => "subsurface_radius",
        }
    }
    /// Find a channel by its block name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.name() == name)
    }
    /// The output name of the channel in the anonymous material, such as `material.albedo`.
    /// Named materials use [`Material::output`].
    pub fn output_name(self) -> String {
        format!("material.{}", self.name())
    }
    /// The type the document must give the channel. The normal is derived, not written.
    pub fn ty(self) -> Type {
        match self {
            Channel::Albedo | Channel::Emissive | Channel::Normal | Channel::SubsurfaceColor => {
                Type::Color
            }
            _ => Type::Float,
        }
    }
    /// How the channel's values are stored.
    pub fn kind(self) -> OutputKind {
        match self {
            Channel::Albedo | Channel::Emissive | Channel::SubsurfaceColor => OutputKind::Color,
            _ => OutputKind::Data,
        }
    }
    /// The value a layer composites over when nothing below sets the channel.
    pub fn default_value(self) -> Value {
        match self {
            Channel::Albedo => Value::color(0.5, 0.5, 0.5, 1.),
            Channel::Normal => Value::color(0.5, 0.5, 1., 1.),
            Channel::Emissive => Value::color(0., 0., 0., 1.),
            Channel::SubsurfaceColor => Value::color(1., 1., 1., 1.),
            Channel::Height | Channel::Metallic | Channel::Transmission | Channel::Clearcoat => {
                Value::float(0.)
            }
            Channel::Subsurface => Value::float(0.),
            Channel::Roughness | Channel::Specular => Value::float(0.5),
            Channel::Occlusion | Channel::Opacity => Value::float(1.),
            Channel::Ior => Value::float(1.5),
            Channel::ClearcoatRoughness => Value::float(0.03),
            Channel::SubsurfaceRadius => Value::float(0.01),
        }
    }
    /// The physically meaningful range of a scalar channel, which exporters and
    /// engine integrations clamp to. `None` for colors and height.
    pub fn range(self) -> Option<[f32; 2]> {
        match self {
            Channel::Roughness
            | Channel::Metallic
            | Channel::Occlusion
            | Channel::Opacity
            | Channel::Specular
            | Channel::Transmission
            | Channel::Clearcoat
            | Channel::ClearcoatRoughness
            | Channel::Subsurface => Some([0., 1.]),
            Channel::Ior => Some([1., 3.]),
            Channel::SubsurfaceRadius => Some([0., f32::MAX]),
            _ => None,
        }
    }
    /// Map a scalar value into `[0, 1]` for 8-bit storage: IOR 1–3 maps linearly,
    /// other ranged channels clamp, and height and subsurface radius clamp to
    /// `[0, 1]` document units (store them as floats when they exceed it).
    pub fn to_unit(self, v: f32) -> f32 {
        let v = if v.is_finite() { v } else { 0. };
        match self {
            Channel::Ior => ((v - 1.) * 0.5).clamp(0., 1.),
            _ => v.clamp(0., 1.),
        }
    }
    /// Inverse of [`Self::to_unit`] within the stored range.
    pub fn from_unit(self, u: f32) -> f32 {
        match self {
            Channel::Ior => 1. + 2. * u,
            _ => u,
        }
    }
}
impl fmt::Display for Channel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The channels a material provides.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Material {
    /// Material name; empty for a document's anonymous `material { ... }` block.
    pub name: String,
    /// Present channels in canonical order, including the normal when one exists.
    pub channels: Vec<Channel>,
    /// Whether the normal is derived from neighboring heights (needs an apron), as
    /// opposed to being evaluated from an analytic `slope`.
    pub derived_normal: bool,
}
impl Material {
    /// Whether the material provides `channel`.
    pub fn has(&self, channel: Channel) -> bool {
        self.channels.contains(&channel)
    }
    /// The output a channel compiles to: `material.<channel>` for the anonymous
    /// material, `material.<name>.<channel>` for a named one.
    pub fn output(&self, channel: Channel) -> String {
        if self.name.is_empty() {
            channel.output_name()
        } else {
            format!("material.{}.{}", self.name, channel.name())
        }
    }
    /// Channels a fused material render evaluates, in plane order: every present
    /// channel except a derived normal, which comes from the rendered heights.
    pub fn evaluated(&self) -> Vec<Channel> {
        self.planes().concat()
    }
    /// The planes a fused material render writes, and the channels in each.
    ///
    /// Each color channel (albedo, emissive, subsurface color, and an analytic
    /// normal) fills a plane of RGBA. The scalar channels present share the
    /// remaining planes in canonical order, four per plane, one per component;
    /// unused components are zero.
    pub fn planes(&self) -> Vec<Vec<Channel>> {
        let (colors, scalars): (Vec<Channel>, Vec<Channel>) = self
            .channels
            .iter()
            .copied()
            .filter(|c| *c != Channel::Normal || !self.derived_normal)
            .partition(|c| c.ty() == Type::Color);
        let mut planes: Vec<Vec<Channel>> = colors.into_iter().map(|c| vec![c]).collect();
        planes.extend(scalars.chunks(4).map(<[Channel]>::to_vec));
        planes
    }
    /// Pixels of border a fused render evaluates around each region: one when the
    /// normal is derived from neighboring heights, otherwise zero.
    pub fn apron(&self) -> u32 {
        u32::from(self.has(Channel::Normal) && self.derived_normal)
    }
}
