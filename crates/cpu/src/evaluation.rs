// One evaluator implementation is instantiated for ordinary and deep-camera arithmetic.
// Constants and parameters retain the format's f32 representation; intermediate
// coordinates, operations, function frames, and sampling use the selected precision.
macro_rules! evaluator {
    ($scalar:ty) => {
        type Pixel = [$scalar; 4];
        fn finite(v: $scalar) -> $scalar {
            if v.is_finite() { v } else { 0. }
        }
        fn splat(x: $scalar) -> Pixel {
            [x; 4]
        }
        // Components a vector type uses: two for vec2, three for vec3.
        fn dims(ty: Type) -> usize {
            if ty == Type::Vec3 { 3 } else { 2 }
        }
        fn len(v: Pixel, n: usize) -> $scalar {
            (0..n).map(|i| v[i] * v[i]).sum::<$scalar>().sqrt()
        }
        fn mix(a: Pixel, b: Pixel, t: $scalar) -> Pixel {
            std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
        }
        fn smooth(a: $scalar, b: $scalar, x: $scalar) -> $scalar {
            let t = if (b - a).abs() < 1e-10 {
                if x >= b { 1. } else { 0. }
            } else {
                ((x - a) / (b - a)).clamp(0., 1.)
            };
            t * t * (3. - 2. * t)
        }
        fn safe_div(a: $scalar, b: $scalar) -> $scalar {
            if b.abs() > 1e-20 { a / b } else { 0. }
        }
        fn truth(v: bool) -> $scalar {
            if v { 1. } else { 0. }
        }
        fn binary(op: BinaryOp, a: Pixel, b: Pixel) -> Pixel {
            match op {
                BinaryOp::Add => std::array::from_fn(|i| a[i] + b[i]),
                BinaryOp::Sub => std::array::from_fn(|i| a[i] - b[i]),
                BinaryOp::Mul => std::array::from_fn(|i| a[i] * b[i]),
                BinaryOp::Div => std::array::from_fn(|i| safe_div(a[i], b[i])),
                BinaryOp::Rem => {
                    std::array::from_fn(|i| a[i] - b[i] * safe_div(a[i], b[i]).floor())
                }
                BinaryOp::Less => splat(truth(a[0] < b[0])),
                BinaryOp::Greater => splat(truth(a[0] > b[0])),
                BinaryOp::LessEqual => splat(truth(a[0] <= b[0])),
                BinaryOp::GreaterEqual => splat(truth(a[0] >= b[0])),
                BinaryOp::Equal => splat(truth(a[0] == b[0])),
                BinaryOp::NotEqual => splat(truth(a[0] != b[0])),
                BinaryOp::And => splat(truth(a[0] != 0. && b[0] != 0.)),
                BinaryOp::Or => splat(truth(a[0] != 0. || b[0] != 0.)),
            }
        }

        /// Fixed wrapping 32-bit avalanche hash shared with the WGSL backend.
        pub fn hash(mut x: u32) -> u32 {
            x ^= x >> 16;
            x = x.wrapping_mul(0x7feb352d);
            x ^= x >> 15;
            x = x.wrapping_mul(0x846ca68b);
            x ^ (x >> 16)
        }
        /// Hash an integer lattice coordinate and seed to a value in `[0, 1)`.
        pub fn hash2(x: i32, y: i32, seed: u32) -> $scalar {
            ((hash(
                (x as u32).wrapping_mul(0x9e3779b9) ^ (y as u32).wrapping_mul(0x85ebca6b) ^ seed,
            ) >> 8) as $scalar)
                / 16_777_216.
        }
        fn lattice(v: $scalar) -> i32 {
            v.floor().clamp(-2147483648., 2147483520.) as i32
        }
        fn mixed_seed(base: u32, seed: $scalar, stream: $scalar, channel: $scalar) -> u32 {
            (base ^ (seed as i32 as u32)).wrapping_add(stream as i32 as u32)
                ^ (channel as i32 as u32).wrapping_mul(0x68bc21eb)
        }
        /// The sample context a field is evaluated in.
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub struct Sample {
            /// `p`: document position.
            pub p: [$scalar; 2],
        }
        impl Sample {
            /// A sample at document position `p`.
            pub fn planar(p: [$scalar; 2]) -> Self {
                Self { p }
            }
            // Move `p`.
            fn at(mut self, p: [$scalar; 2]) -> Self {
                self.p = p;
                self
            }
        }
        /// Low-level recursive CPU field evaluator with the full sample context.
        ///
        /// Like [`Evaluator`], plus `detail`, ground-plane tracking, and bound rasters.
        /// Callers must provide a compiler-produced graph and a matching validated
        /// parameter slice.
        pub struct ContextEvaluator<'a> {
            /// Compiler-produced graph; graph indices and types must remain valid.
            pub program: &'a Program,
            /// Complete parameter values matching [`Program::parameters`].
            pub parameters: &'a [Value],
            /// Finite frame time in seconds.
            pub time: $scalar,
            /// Exact effective seed after applying any override.
            pub seed: u32,
            /// Tiles the render spans ([`RenderOptions::tiles`]), read as `tiles`.
            pub tiles: [$scalar; 2],
            /// Requested level of detail, read as `detail`.
            pub detail: $scalar,
            /// Rasters bound to the document's slots.
            pub rasters: &'a [Option<std::sync::Arc<crate::Raster>>],
        }
        enum Flow {
            Next,
            Break,
            Continue,
            Return(Pixel),
        }
        impl ContextEvaluator<'_> {
            fn call_function(
                &self,
                index: usize,
                argument: impl Fn(usize) -> Pixel,
                s: Sample,
                fp: $scalar,
                plan: Option<&ExecutionPlan>,
            ) -> Pixel {
                let function = &self.program.functions[index];
                let mut frame = [[0.; 4]; MAX_FUNCTION_LOCALS];
                for (slot, value) in frame.iter_mut().enumerate().take(function.parameters.len()) {
                    *value = argument(slot);
                }
                match self.execute(
                    &function.body,
                    s,
                    fp,
                    &mut frame[..function.locals.len()],
                    plan,
                ) {
                    Flow::Return(value) => value,
                    _ => [0.; 4], // Compiler validation guarantees a return on every path.
                }
            }
            fn execute(
                &self,
                body: &[Instruction],
                s: Sample,
                fp: $scalar,
                locals: &mut [Pixel],
                plan: Option<&ExecutionPlan>,
            ) -> Flow {
                for instruction in body {
                    match instruction {
                        Instruction::Store { slot, value } => {
                            locals[*slot] = self.eval_with(*value, s, fp, locals, plan)
                        }
                        Instruction::Return(value) => {
                            return Flow::Return(self.eval_with(*value, s, fp, locals, plan));
                        }
                        Instruction::Break => return Flow::Break,
                        Instruction::Continue => return Flow::Continue,
                        Instruction::If { condition, yes, no } => {
                            let selected =
                                if self.eval_with(*condition, s, fp, locals, plan)[0] != 0. {
                                    yes
                                } else {
                                    no
                                };
                            let flow = self.execute(selected, s, fp, locals, plan);
                            if !matches!(flow, Flow::Next) {
                                return flow;
                            }
                        }
                        Instruction::For {
                            slot,
                            start,
                            end,
                            body,
                        } => {
                            for index in *start..*end {
                                locals[*slot] = [index as $scalar; 4];
                                match self.execute(body, s, fp, locals, plan) {
                                    Flow::Break => break,
                                    Flow::Return(value) => return Flow::Return(value),
                                    _ => (),
                                }
                            }
                        }
                        Instruction::While {
                            condition,
                            limit,
                            body,
                        } => {
                            for _ in 0..*limit {
                                if self.eval_with(*condition, s, fp, locals, plan)[0] == 0. {
                                    break;
                                }
                                match self.execute(body, s, fp, locals, plan) {
                                    Flow::Break => break,
                                    Flow::Return(value) => return Flow::Return(value),
                                    _ => (),
                                }
                            }
                        }
                    }
                }
                Flow::Next
            }
            fn footprint(
                &self,
                id: usize,
                s: Sample,
                fp: $scalar,
                locals: &[Pixel],
                plan: Option<&ExecutionPlan>,
            ) -> $scalar {
                if fp <= 0. {
                    return 0.;
                }
                let n = dims(self.program.nodes[id].ty);
                let p = s.p;
                let center = self.eval_with(id, s, 0., locals, plan);
                let dx = self.eval_with(id, s.at([p[0] + fp, p[1]]), 0., locals, plan);
                let dy = self.eval_with(id, s.at([p[0], p[1] + fp]), 0., locals, plan);
                let distance = |a: Pixel| {
                    (0..n)
                        .map(|i| (a[i] - center[i]) * (a[i] - center[i]))
                        .sum::<$scalar>()
                        .sqrt()
                };
                distance(dx).max(distance(dy))
            }
            /// Evaluate a graph node at a document-space position and sampling footprint.
            ///
            /// Callers must supply a valid node index, finite inputs, a nonnegative footprint,
            /// and a complete validated parameter slice.
            /// Function-internal nodes require a local frame and must not be passed here;
            /// evaluate an output or function-call node instead.
            ///
            /// # Panics
            /// Panics on invalid graph/parameter indices; use [`sample`] for checked access.
            pub fn eval(&self, id: usize, p: [$scalar; 2], fp: $scalar) -> Pixel {
                self.eval_with(id, Sample::planar(p), fp, &[], None)
            }
            /// Evaluate a graph node in a full sample context; see [`Self::eval`].
            ///
            /// # Panics
            /// Panics on invalid graph/parameter indices.
            pub fn eval_sample(&self, id: usize, sample: Sample, fp: $scalar) -> Pixel {
                self.eval_with(id, sample, fp, &[], None)
            }
            pub(crate) fn eval_with(
                &self,
                id: usize,
                s: Sample,
                fp: $scalar,
                locals: &[Pixel],
                plan: Option<&ExecutionPlan>,
            ) -> Pixel {
                if let Some(plan) = plan {
                    let block = plan.block(id).expect("scheduled expression root");
                    if block.reuse_registers {
                        return self.eval_registered(block, s, fp, locals, plan);
                    }
                }
                self.eval_node::<false>(id, s, fp, locals, plan, None)
            }
            /// Wrap a position into the view box of a `tile;` document; others pass through.
            pub fn wrap(&self, q: [$scalar; 2]) -> [$scalar; 2] {
                if !self.program.tile {
                    return q;
                }
                let v = self.program.viewbox;
                std::array::from_fn(|i| {
                    let origin = <$scalar>::from(v[i]);
                    let size = <$scalar>::from(v[i + 2]) * self.tiles[i];
                    let d = q[i] - origin;
                    origin + d - size * (d / size).floor()
                })
            }
            #[inline(never)]
            fn eval_registered(
                &self,
                block: &ExpressionBlock,
                s: Sample,
                fp: $scalar,
                locals: &[Pixel],
                plan: &ExecutionPlan,
            ) -> Pixel {
                let mut small = [[0.; 4]; 32];
                let mut large;
                let values: &mut [Pixel] = if block.nodes.len() <= small.len() {
                    &mut small[..block.nodes.len()]
                } else {
                    large = vec![[0.; 4]; block.nodes.len()];
                    &mut large
                };
                for (register, instruction) in block.nodes.iter().enumerate() {
                    values[register] = self.eval_node::<true>(
                        instruction.node,
                        s,
                        fp,
                        locals,
                        Some(plan),
                        Some((values, &instruction.inputs)),
                    );
                }
                values[block.nodes.len() - 1]
            }
            fn eval_node<const REGISTERED: bool>(
                &self,
                id: usize,
                s: Sample,
                fp: $scalar,
                locals: &[Pixel],
                plan: Option<&ExecutionPlan>,
                registers: Option<(&[Pixel], &[Option<usize>])>,
            ) -> Pixel {
                let node = &self.program.nodes[id];
                let at = |index: usize| {
                    if REGISTERED {
                        let (values, inputs) = registers.unwrap();
                        values[inputs[index]
                            .expect("lazy sources are evaluated only by sampling operations")]
                    } else {
                        self.eval_node::<false>(node.inputs[index], s, fp, locals, plan, None)
                    }
                };
                let result = match &node.kind {
                    NodeKind::Constant(value) => value.data.map(<$scalar>::from),
                    NodeKind::Local(slot) => locals[*slot],
                    NodeKind::Call(index) => self.call_function(*index, at, s, fp, plan),
                    NodeKind::Position => [s.p[0], s.p[1], 0., 0.],
                    NodeKind::Detail => splat(self.detail),
                    NodeKind::Time => splat(self.time),
                    NodeKind::Tiles => [self.tiles[0], self.tiles[1], 0., 0.],
                    NodeKind::Parameter(index) => self.parameters[*index].data.map(<$scalar>::from),
                    NodeKind::Unary(op) => {
                        let a = at(0);
                        match op {
                            UnaryOp::Neg => a.map(|v| -v),
                            UnaryOp::Not => splat(if a[0] == 0. { 1. } else { 0. }),
                            UnaryOp::Plus => a,
                        }
                    }
                    NodeKind::Binary(op) => binary(*op, at(0), at(1)),
                    NodeKind::Builtin(op) => {
                        // Source expressions stay lazy, including through expanded library groups.
                        if *op == Op::SampleAt {
                            let coords = at(1);
                            let transformed_fp =
                                self.footprint(node.inputs[1], s, fp, locals, plan);
                            let moved = s.at(self.wrap([coords[0], coords[1]]));
                            return self.eval_with(
                                node.inputs[0],
                                moved,
                                transformed_fp,
                                locals,
                                plan,
                            );
                        }
                        if *op == Op::PixelSize {
                            return splat(fp);
                        }
                        if *op == Op::Footprint {
                            let src = node.inputs[0];
                            if fp <= 0. {
                                return splat(0.);
                            }
                            if matches!(self.program.nodes[src].ty, Type::Vec2 | Type::Vec3) {
                                return splat(self.footprint(src, s, fp, locals, plan));
                            }
                            let p = s.p;
                            let dx = self.eval_with(
                                src,
                                s.at([p[0] + fp * 0.5, p[1]]),
                                0.,
                                locals,
                                plan,
                            )[0] - self.eval_with(
                                src,
                                s.at([p[0] - fp * 0.5, p[1]]),
                                0.,
                                locals,
                                plan,
                            )[0];
                            let dy = self.eval_with(
                                src,
                                s.at([p[0], p[1] + fp * 0.5]),
                                0.,
                                locals,
                                plan,
                            )[0] - self.eval_with(
                                src,
                                s.at([p[0], p[1] - fp * 0.5]),
                                0.,
                                locals,
                                plan,
                            )[0];
                            return splat(dx.abs() + dy.abs());
                        }
                        let n = dims(self.program.nodes[node.inputs[0]].ty);
                        let a = at(0);
                        let b = if node.inputs.len() > 1 {
                            at(1)
                        } else {
                            [0.; 4]
                        };
                        let c = if node.inputs.len() > 2 {
                            at(2)
                        } else {
                            [0.; 4]
                        };
                        use Op::*;
                        match op {
                            Add => std::array::from_fn(|i| a[i] + b[i]),
                            Sub => std::array::from_fn(|i| a[i] - b[i]),
                            Mul => std::array::from_fn(|i| a[i] * b[i]),
                            Div => std::array::from_fn(|i| safe_div(a[i], b[i])),
                            Mod => {
                                std::array::from_fn(|i| a[i] - b[i] * safe_div(a[i], b[i]).floor())
                            }
                            Less => splat(if a[0] < b[0] { 1. } else { 0. }),
                            Greater => splat(if a[0] > b[0] { 1. } else { 0. }),
                            Equal => splat(if a[0] == b[0] { 1. } else { 0. }),
                            Not => splat(if a[0] == 0. { 1. } else { 0. }),
                            And => splat(if a[0] != 0. && b[0] != 0. { 1. } else { 0. }),
                            Or => splat(if a[0] != 0. || b[0] != 0. { 1. } else { 0. }),
                            ToInt => splat(a[0].clamp(-16_777_216., 16_777_216.).trunc()),
                            ToFloat => splat(a[0]),
                            Vec2 => [a[0], b[0], 0., 0.],
                            Rgba => {
                                let d = at(3)[0].clamp(0., 1.);
                                [a[0] * d, b[0] * d, c[0] * d, d]
                            }
                            X => splat(a[0]),
                            Y => splat(a[1]),
                            Red | Green | Blue => splat(safe_div(
                                a[match op {
                                    Red => 0,
                                    Green => 1,
                                    _ => 2,
                                }],
                                a[3],
                            )),
                            Alpha => splat(a[3]),
                            Sin => a.map(<$scalar>::sin),
                            Cos => a.map(<$scalar>::cos),
                            Tan => a.map(<$scalar>::tan),
                            Abs => a.map(<$scalar>::abs),
                            Floor => a.map(<$scalar>::floor),
                            Ceil => a.map(<$scalar>::ceil),
                            Fract => a.map(|v| v - v.floor()),
                            Sqrt => a.map(|v| v.max(0.).sqrt()),
                            Exp => a.map(|v| v.min(80.).exp()),
                            Log => a.map(|v| if v > 0. { v.ln() } else { 0. }),
                            Pow => a.map(|v| finite(v.powf(b[0]))),
                            Min => std::array::from_fn(|i| a[i].min(b[i])),
                            Max => std::array::from_fn(|i| a[i].max(b[i])),
                            Clamp => a.map(|v| v.clamp(b[0].min(c[0]), b[0].max(c[0]))),
                            Step => splat(if b[0] >= a[0] { 1. } else { 0. }),
                            Smoothstep => splat(smooth(a[0], b[0], c[0])),
                            Mix => mix(a, b, c[0]),
                            Select => {
                                if a[0] != 0. {
                                    b
                                } else {
                                    c
                                }
                            }
                            Length => splat(len(a, n)),
                            Dot => splat((0..n).map(|i| a[i] * b[i]).sum::<$scalar>()),
                            Normalize => {
                                let l = len(a, n);
                                std::array::from_fn(|i| if i < n { safe_div(a[i], l) } else { 0. })
                            }
                            Vec3 => [a[0], b[0], c[0], 0.],
                            Z => splat(a[2]),
                            Xy => [a[0], a[1], 0., 0.],
                            Xz => [a[0], a[2], 0., 0.],
                            Cross => [
                                a[1] * b[2] - a[2] * b[1],
                                a[2] * b[0] - a[0] * b[2],
                                a[0] * b[1] - a[1] * b[0],
                                0.,
                            ],
                            SampleRaster => {
                                let v = crate::raster::sample_slot(
                                    self.rasters,
                                    a[0] as f64,
                                    b[0] as f64,
                                    b[1] as f64,
                                );
                                v.map(|x| x as $scalar)
                            }
                            Atan2 => splat(a[0].atan2(b[0])),
                            Hash => splat(hash2(
                                lattice(a[0]),
                                lattice(a[1]),
                                mixed_seed(self.seed, b[0], c[0], at(3)[0]),
                            )),
                            Over => {
                                let aa = a[3].clamp(0., 1.);
                                [
                                    a[0] + b[0] * (1. - aa),
                                    a[1] + b[1] * (1. - aa),
                                    a[2] + b[2] * (1. - aa),
                                    aa + b[3].clamp(0., 1.) * (1. - aa),
                                ]
                            }
                            Mask | Opacity => a.map(|v| v * b[0].clamp(0., 1.)),
                            SampleAt | Footprint | PixelSize => unreachable!(),
                        }
                    }
                };
                result.map(finite)
            }
        }

        /// Low-level recursive CPU field evaluator for planar (2D image) sampling.
        ///
        /// Prefer [`sample`] for checked point sampling. Callers of this type must
        /// provide a compiler-produced graph and a matching validated parameter slice.
        /// `detail` reads as 1 and no rasters are bound; use [`ContextEvaluator`] to
        /// control those.
        pub struct Evaluator<'a> {
            /// Compiler-produced graph; graph indices and types must remain valid.
            pub program: &'a Program,
            /// Complete parameter values matching [`Program::parameters`].
            pub parameters: &'a [Value],
            /// Finite frame time in seconds.
            pub time: $scalar,
            /// Exact effective seed after applying any override.
            pub seed: u32,
            /// Tiles the render spans ([`RenderOptions::tiles`]), read as `tiles`.
            pub tiles: [$scalar; 2],
        }
        impl<'a> Evaluator<'a> {
            /// This evaluator with the full sample context.
            pub fn context(&self) -> ContextEvaluator<'a> {
                ContextEvaluator {
                    program: self.program,
                    parameters: self.parameters,
                    time: self.time,
                    seed: self.seed,
                    tiles: self.tiles,
                    detail: 1.,
                    rasters: &[],
                }
            }
            /// See [`ContextEvaluator::eval`].
            ///
            /// # Panics
            /// Panics on invalid graph/parameter indices; use [`sample`] for checked access.
            pub fn eval(&self, id: usize, p: [$scalar; 2], fp: $scalar) -> Pixel {
                self.context().eval(id, p, fp)
            }
            /// See [`ContextEvaluator::eval_sample`].
            ///
            /// # Panics
            /// Panics on invalid graph/parameter indices.
            pub fn eval_sample(&self, id: usize, sample: Sample, fp: $scalar) -> Pixel {
                self.context().eval_sample(id, sample, fp)
            }
            /// Wrap a position into the view box of a `tile;` document; others pass through.
            pub fn wrap(&self, q: [$scalar; 2]) -> [$scalar; 2] {
                self.context().wrap(q)
            }
        }
    };
}
pub mod single {
    use super::super::*;
    evaluator!(f32);
}
pub mod double {
    use super::super::*;
    evaluator!(f64);
}
