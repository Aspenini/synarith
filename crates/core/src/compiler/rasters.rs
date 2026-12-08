//! Raster inputs: host-supplied images read with `sample_raster`.
use super::*;

impl Compiler<'_> {
    pub(super) fn raster_call(
        &mut self,
        args: &[Argument],
        locals: &BTreeMap<String, usize>,
        span: Span,
    ) -> Result<usize, Diagnostic> {
        let usage = "sample_raster expects a raster name and vec2 coordinates";
        if args.len() != 2 {
            return Err(self.err(span, usage));
        }
        let (mut raster, mut coordinates) = (None, None);
        for (position, arg) in args.iter().enumerate() {
            match (arg.name.as_deref(), position) {
                (Some("raster"), _) | (None, 0) => raster = Some(&arg.value),
                (Some("coordinates"), _) | (None, 1) => coordinates = Some(&arg.value),
                _ => return Err(self.err(arg.value.span, usage)),
            }
        }
        let (Some(raster), Some(coordinates)) = (raster, coordinates) else {
            return Err(self.err(span, usage));
        };
        let ExprKind::Name(name) = &raster.kind else {
            return Err(self.err(raster.span, "expected the name of a `raster` declaration"));
        };
        let Some(slot) = self.program.rasters.iter().position(|r| r == name) else {
            return Err(self.err(raster.span, format!("unknown raster '{name}'")));
        };
        let coordinates = self.expr(coordinates, locals)?;
        if self.program.nodes[coordinates].ty != Type::Vec2 {
            return Err(self.err(span, "raster coordinates must be vec2"));
        }
        let slot = self.literal(Value::int(slot as i32), span)?;
        self.push(
            NodeKind::Builtin(Op::SampleRaster),
            vec![slot, coordinates],
            Type::Color,
            span,
        )
    }

    pub(super) fn rasters(&mut self) -> Result<(), Diagnostic> {
        let doc = self.doc;
        let mut rasters = BTreeSet::new();
        for (name, span) in &doc.rasters {
            if reserved(name) || !rasters.insert(name) {
                return Err(self.err(*span, format!("duplicate or reserved raster '{name}'")));
            }
        }
        Ok(())
    }
}
