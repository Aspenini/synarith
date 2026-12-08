//! Materials and layers: channel environments, layer compositing, derived normals.
use super::*;

/// Blend modes a layer may use for a channel.
pub const BLEND_MODES: [&str; 7] = ["mix", "add", "multiply", "screen", "overlay", "min", "max"];

// Channel values set so far, by name (channels, plus the `slope` vec2).
type Env = BTreeMap<String, usize>;

// What a layer body sets besides channels.
#[derive(Default)]
struct LayerExtras {
    mask: Option<usize>,
    height_blend: Option<usize>,
    modes: BTreeMap<String, String>,
}

fn channel_type(name: &str) -> Option<Type> {
    if name == "slope" {
        return Some(Type::Vec2);
    }
    Channel::from_name(name)
        .filter(|c| *c != Channel::Normal)
        .map(Channel::ty)
}

impl Compiler<'_> {
    pub(super) fn material(&mut self, block: &MaterialBlock) -> Result<(), Diagnostic> {
        self.compile_material("", &block.items, block.span)
    }

    pub(super) fn named_materials(&mut self) -> Result<(), Diagnostic> {
        let doc = self.doc;
        for asset in &doc.materials {
            if self.program.materials.contains_key(&asset.name) {
                return Err(self.err(
                    asset.span,
                    format!("duplicate material '{}'", asset.name),
                ));
            }
            self.compile_material(&asset.name, &asset.items, asset.span)?;
        }
        if self.program.material.is_none()
            && let Some(first) = doc.materials.first()
        {
            self.program.material = self.program.materials.get(&first.name).cloned();
        }
        Ok(())
    }

    fn compile_material(
        &mut self,
        name: &str,
        items: &[BlockItem],
        span: Span,
    ) -> Result<(), Diagnostic> {
        let mut env = Env::new();
        let mut locals = BTreeMap::new();
        self.surface_items(items, &mut env, &mut locals, None, None)?;
        if !env.contains_key("albedo") {
            return Err(self.err(span, "material requires an albedo channel"));
        }
        let mut channels = BTreeMap::new();
        for (channel_name, id) in &env {
            if channel_name == "slope" {
                continue;
            }
            let channel = Channel::from_name(channel_name).expect("checked when assigned");
            let id = if channel.ty() == Type::Color {
                *id
            } else {
                self.data_color(*id, span)?
            };
            channels.insert(channel, id);
        }
        let mut derived_normal = false;
        if let Some(slope) = env.get("slope") {
            let normal = self.template(
                &format!("{NORMAL_HELPER}(x(slope), y(slope))"),
                &[("slope", *slope)],
                span,
            )?;
            channels.insert(Channel::Normal, normal);
        } else if let Some(height) = env.get("height") {
            let normal = self.surface_normal(*height, span)?;
            channels.insert(Channel::Normal, normal);
            derived_normal = true;
        }
        let material = Material {
            name: name.to_string(),
            channels: channels.keys().copied().collect(),
            derived_normal,
        };
        for (channel, id) in &channels {
            let output = material.output(*channel);
            self.program.outputs.insert(output.clone(), *id);
            if channel.kind() == OutputKind::Data {
                self.program.data_outputs.insert(output);
            }
        }
        if name.is_empty() {
            self.program.material = Some(material.clone());
        }
        self.program.materials.insert(name.to_string(), material);
        Ok(())
    }

    // Compile an expression template whose free names are the given nodes.
    pub(super) fn template(
        &mut self,
        source: &str,
        names: &[(&str, usize)],
        span: Span,
    ) -> Result<usize, Diagnostic> {
        let mut expr =
            crate::language::parse_expression(source).expect("compiler templates are valid");
        respan(&mut expr, span);
        let locals = names.iter().map(|(n, id)| (n.to_string(), *id)).collect();
        self.expr(&expr, &locals)
    }

    // The tangent-space normal of a height field: central differences one sample
    // apart (or a small fixed step for point samples), +Y up the image.
    fn surface_normal(&mut self, height: usize, span: Span) -> Result<usize, Diagnostic> {
        let step = 0.001 * self.program.viewbox[2].min(self.program.viewbox[3]);
        let mut locals = BTreeMap::from([("height".to_string(), height)]);
        let lines = [
            ("s", format!("select(pixel_size() > 0.0, pixel_size(), {step:e})")),
            ("hx", "(sample_at(height, p + vec2(s, 0.0)) - sample_at(height, p - vec2(s, 0.0))) / (2.0 * s)".into()),
            ("hy", "(sample_at(height, p + vec2(0.0, s)) - sample_at(height, p - vec2(0.0, s))) / (2.0 * s)".into()),
            // A function evaluates each slope once (see `compile`).
            ("normal", format!("{NORMAL_HELPER}(hx, hy)")),
        ];
        let mut id = height;
        for (name, source) in lines {
            let mut expr = crate::language::parse_expression(&source)
                .expect("normal template is valid syntax");
            respan(&mut expr, span);
            id = self.expr(&expr, &locals)?;
            locals.insert(name.into(), id);
        }
        Ok(id)
    }

    // Process material or layer statements into `env`. `extras` is present in a
    // layer body; `below` holds the channels the layer will composite over.
    fn surface_items(
        &mut self,
        items: &[BlockItem],
        env: &mut Env,
        locals: &mut BTreeMap<String, usize>,
        mut extras: Option<&mut LayerExtras>,
        below: Option<&Env>,
    ) -> Result<(), Diagnostic> {
        // Channels and layer properties this block assigns directly; layers may
        // override channels, but one block assigning a channel twice is an error.
        let mut assigned = BTreeSet::new();
        for item in items {
            let mut scope = locals.clone();
            scope.extend(env.iter().map(|(k, v)| (k.clone(), *v)));
            if let Some(below) = below {
                scope.extend(below.iter().map(|(k, v)| (format!("below_{k}"), *v)));
                // A channel nothing below sets reads as its default.
                let mut names = BTreeSet::new();
                match item {
                    BlockItem::Let(d) | BlockItem::Assign(d) => below_names(&d.expr, &mut names),
                    BlockItem::Layer { args, .. } => {
                        args.iter().for_each(|a| below_names(&a.value, &mut names));
                    }
                    _ => (),
                }
                for name in names {
                    let channel = name
                        .strip_prefix("below_")
                        .and_then(Channel::from_name)
                        .filter(|c| *c != Channel::Normal);
                    if let (Some(channel), false) = (channel, scope.contains_key(&name)) {
                        let id = self.literal(channel.default_value(), item.span())?;
                        scope.insert(name, id);
                    }
                }
            }
            if let Some(extras) = extras.as_deref()
                && let Some(mask) = extras.mask {
                    scope.insert("mask".into(), mask);
                }
            match item {
                BlockItem::Let(d) => {
                    if reserved(&d.name) || locals.contains_key(&d.name) {
                        return Err(self.err(
                            d.span,
                            format!("duplicate or reserved local name '{}'", d.name),
                        ));
                    }
                    let id = self.expr(&d.expr, &scope)?;
                    locals.insert(d.name.clone(), id);
                }
                BlockItem::Assign(d) => {
                    if !assigned.insert(d.name.clone()) {
                        return Err(self.err(
                            d.span,
                            format!("duplicate material channel '{}'", d.name),
                        ));
                    }
                    let layer_property = matches!(d.name.as_str(), "mask" | "height_blend");
                    if layer_property {
                        let Some(extras) = extras.as_deref_mut() else {
                            return Err(self.err(
                                d.span,
                                format!("'{}' belongs in a layer definition", d.name),
                            ));
                        };
                        let id = self.expr(&d.expr, &scope)?;
                        if !compatible(self.program.nodes[id].ty, Type::Float) {
                            return Err(self.err(d.expr.span, format!("'{}' must be float", d.name)));
                        }
                        if d.name == "mask" {
                            extras.mask = Some(id);
                        } else {
                            extras.height_blend = Some(id);
                        }
                        continue;
                    }
                    let Some(ty) = channel_type(&d.name) else {
                        let message = if d.name == "normal" {
                            "the normal is derived from height or slope; assign height instead"
                                .to_string()
                        } else {
                            format!(
                                "unknown material channel '{}'; expected one of {}, or slope",
                                d.name,
                                Channel::ALL
                                    .iter()
                                    .filter(|c| **c != Channel::Normal)
                                    .map(|c| c.name())
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            )
                        };
                        return Err(self.err(d.span, message));
                    };
                    let id = self.expr(&d.expr, &scope)?;
                    if !compatible(self.program.nodes[id].ty, ty) {
                        return Err(self.err(
                            d.expr.span,
                            format!("material channel '{}' must be {ty}", d.name),
                        ));
                    }
                    let id = if self.program.nodes[id].ty != ty {
                        self.push(NodeKind::Unary(UnaryOp::Plus), vec![id], ty, d.expr.span)?
                    } else {
                        id
                    };
                    env.insert(d.name.clone(), id);
                }
                BlockItem::Layer { name, args, span } => {
                    self.apply_layer(name, args, &scope, env, *span)?;
                }
                BlockItem::Blend {
                    channel,
                    mode,
                    span,
                } => {
                    let Some(extras) = extras.as_deref_mut() else {
                        return Err(self.err(*span, "blend modes belong in a layer definition"));
                    };
                    if channel_type(channel).is_none() {
                        return Err(self.err(*span, format!("unknown channel '{channel}'")));
                    }
                    if !BLEND_MODES.contains(&mode.as_str()) {
                        return Err(self.err(
                            *span,
                            format!(
                                "unknown blend mode '{mode}'; expected {}",
                                BLEND_MODES.join(", ")
                            ),
                        ));
                    }
                    extras.modes.insert(channel.clone(), mode.clone());
                }
            }
        }
        Ok(())
    }

    fn apply_layer(
        &mut self,
        name: &str,
        args: &[Argument],
        scope: &BTreeMap<String, usize>,
        env: &mut Env,
        span: Span,
    ) -> Result<(), Diagnostic> {
        let doc = self.doc;
        let Some(definition) = doc.layers.iter().find(|l| l.name == name) else {
            return Err(self.err(span, format!("unknown layer '{name}'")));
        };
        if self.active_layers.iter().any(|l| l == name) {
            return Err(self.err(span, format!("recursive layer '{name}'")));
        }
        // Bind arguments like a group: positional, then named, then defaults.
        let mut ids = vec![None; definition.args.len()];
        let mut positional = 0;
        let mut named = false;
        for arg in args {
            let index = if let Some(label) = &arg.name {
                named = true;
                definition
                    .args
                    .iter()
                    .position(|(n, _)| n == label)
                    .ok_or_else(|| {
                        self.err(arg.value.span, format!("unknown layer argument '{label}'"))
                    })?
            } else {
                if named {
                    return Err(self.err(
                        arg.value.span,
                        "positional arguments must precede named arguments",
                    ));
                }
                positional += 1;
                positional - 1
            };
            if index >= ids.len() || ids[index].is_some() {
                return Err(self.err(span, "extra or duplicate layer argument"));
            }
            let id = self.expr(&arg.value, scope)?;
            if !compatible(self.program.nodes[id].ty, definition.args[index].1) {
                return Err(self.err(arg.value.span, "incorrect layer argument type"));
            }
            ids[index] = Some(id);
        }
        let mut locals = BTreeMap::new();
        for (index, id) in ids.into_iter().enumerate() {
            let (arg_name, ty) = &definition.args[index];
            let id = match id {
                Some(id) => id,
                None => {
                    let Some(expr) = &definition.defaults[index] else {
                        return Err(self.err(span, format!("missing layer argument '{arg_name}'")));
                    };
                    let value = constant_expression(expr).map_err(|m| self.err(expr.span, m))?;
                    self.literal(Value { ty: *ty, ..value }, span)?
                }
            };
            locals.insert(arg_name.clone(), id);
        }
        self.active_layers.push(name.to_string());
        let below = env.clone();
        let mut layer_env = Env::new();
        let mut extras = LayerExtras::default();
        let result = self.surface_items(
            &definition.items,
            &mut layer_env,
            &mut locals,
            Some(&mut extras),
            Some(&below),
        );
        self.active_layers.pop();
        result?;
        self.composite(layer_env, extras, env, span)
    }

    // Combine a layer's channels with the channels below it.
    fn composite(
        &mut self,
        layer: Env,
        extras: LayerExtras,
        env: &mut Env,
        span: Span,
    ) -> Result<(), Diagnostic> {
        let one = || Value::float(1.);
        let mask = extras.mask;
        // Height blending: where the mask is partial, the layer shows first where it
        // stands higher than the surface below; mask 0 and 1 are unchanged.
        let height_weight = match (extras.height_blend, layer.get("height")) {
            (Some(width), Some(top)) => {
                let m = match mask {
                    Some(m) => m,
                    None => self.literal(one(), span)?,
                };
                let bottom = match env.get("height") {
                    Some(h) => *h,
                    None => self.literal(Value::float(0.), span)?,
                };
                Some(self.template(
                    "clamp(m + 4.0 * m * (1.0 - m) * (top - bottom) / max(width, 0.000001), 0.0, 1.0)",
                    &[("m", m), ("top", *top), ("bottom", bottom), ("width", width)],
                    span,
                )?)
            }
            _ => None,
        };
        for (name, top) in layer {
            let ty = channel_type(&name).expect("layer channels are checked");
            let weight = height_weight.or(mask);
            let mode = extras.modes.get(&name).map_or("mix", String::as_str);
            if weight.is_none() && mode == "mix" {
                env.insert(name, top);
                continue;
            }
            let bottom = match env.get(&name) {
                Some(id) => *id,
                None => {
                    let value = match Channel::from_name(&name) {
                        Some(channel) => channel.default_value(),
                        None => Value::vec2(0., 0.),
                    };
                    self.literal(value, span)?
                }
            };
            let weight = match weight {
                Some(w) => w,
                None => self.literal(one(), span)?,
            };
            let unit = match ty {
                Type::Color => "rgba(1.0, 1.0, 1.0, 1.0)",
                Type::Vec2 => "vec2(1.0, 1.0)",
                _ => "1.0",
            };
            let overlay = |c: &str| {
                format!(
                    "select({c}(b) < 0.5, 2.0 * {c}(b) * {c}(l), 1.0 - 2.0 * (1.0 - {c}(b)) * (1.0 - {c}(l)))"
                )
            };
            let source = match mode {
                "mix" => "mix(b, l, w)".to_string(),
                "add" => "b + l * w".to_string(),
                "multiply" => format!("b * mix({unit}, l, w)"),
                "screen" => "mix(b, b + l - b * l, w)".to_string(),
                "min" => "mix(b, min(b, l), w)".to_string(),
                "max" => "mix(b, max(b, l), w)".to_string(),
                "overlay" => match ty {
                    Type::Color => format!(
                        "mix(b, rgba({}, {}, {}, alpha(b)), w)",
                        overlay("red"),
                        overlay("green"),
                        overlay("blue")
                    ),
                    Type::Float => "mix(b, select(b < 0.5, 2.0 * b * l, 1.0 - 2.0 * (1.0 - b) * (1.0 - l)), w)".to_string(),
                    _ => return Err(self.err(span, "overlay is not defined for slope")),
                },
                _ => unreachable!("modes are checked"),
            };
            let id = self.template(
                &source,
                &[("b", bottom), ("l", top), ("w", weight)],
                span,
            )?;
            env.insert(name, id);
        }
        Ok(())
    }

    pub(super) fn validate_layers(&mut self) -> Result<(), Diagnostic> {
        let doc = self.doc;
        let mut names = BTreeSet::new();
        for definition in &doc.layers {
            let conflict = operation(&definition.name).is_some()
                || doc.groups.iter().any(|g| g.name == definition.name)
                || doc.functions.iter().any(|f| f.name == definition.name)
                || reserved(&definition.name);
            if conflict || !names.insert(definition.name.as_str()) {
                return Err(self.err(
                    definition.span,
                    format!("duplicate or reserved layer name '{}'", definition.name),
                ));
            }
            let args: Vec<Argument> = definition
                .args
                .iter()
                .map(|(_, ty)| Argument {
                    name: None,
                    value: placeholder(*ty, definition.span),
                })
                .collect();
            let mut env = Env::new();
            self.apply_layer(
                &definition.name,
                &args,
                &BTreeMap::new(),
                &mut env,
                definition.span,
            )?;
        }
        Ok(())
    }
}

// Names starting with `below_` referenced by an expression.
fn below_names(expr: &Expr, out: &mut BTreeSet<String>) {
    match &expr.kind {
        ExprKind::Name(n) if n.starts_with("below_") => {
            out.insert(n.clone());
        }
        ExprKind::Unary(_, a) => below_names(a, out),
        ExprKind::Binary(_, a, b) => {
            below_names(a, out);
            below_names(b, out);
        }
        ExprKind::Call(_, args) => args.iter().for_each(|a| below_names(&a.value, out)),
        _ => (),
    }
}
