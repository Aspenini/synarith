//! Graph optimization after semantic compilation: constant folding and common
//! subexpression elimination, plus parameter specialization for baked assets.
//!
//! Node indices stay stable: replaced nodes remain in [`Program::nodes`] but are no
//! longer referenced, and execution plans schedule only reachable nodes (dead code
//! elimination happens there). Folding reproduces the CPU interpreter's arithmetic
//! exactly, including its division and non-finite rules, so folded and unfolded
//! graphs produce identical CPU results. Transcendental functions are not folded.
use super::*;
use std::collections::HashMap;

pub(super) fn optimize(program: &mut Program) {
    let count = program.nodes.len();
    let mut canon: Vec<usize> = (0..count).collect();
    let mut table: HashMap<String, usize> = HashMap::with_capacity(count);
    for i in 0..count {
        let inputs: Vec<usize> = program.nodes[i].inputs.iter().map(|x| canon[*x]).collect();
        program.nodes[i].inputs = inputs;
        if let Some(value) = fold(program, i) {
            let node = &mut program.nodes[i];
            node.kind = NodeKind::Constant(value);
            node.inputs.clear();
            node.varying = false;
        }
        let node = &program.nodes[i];
        let key = format!("{:?}|{}|{:?}", node.kind, node.ty, node.inputs);
        match table.entry(key) {
            std::collections::hash_map::Entry::Occupied(e) => canon[i] = *e.get(),
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(i);
            }
        }
    }
    for id in program.outputs.values_mut() {
        *id = canon[*id];
    }
    for id in program.named_nodes.values_mut() {
        *id = canon[*id];
    }
    for function in &mut program.functions {
        remap(&mut function.body, &canon);
    }
}

fn remap(body: &mut [Instruction], canon: &[usize]) {
    for instruction in body {
        match instruction {
            Instruction::Store { value, .. } | Instruction::Return(value) => *value = canon[*value],
            Instruction::If { condition, yes, no } => {
                *condition = canon[*condition];
                remap(yes, canon);
                remap(no, canon);
            }
            Instruction::For { body, .. } => remap(body, canon),
            Instruction::While {
                condition, body, ..
            } => {
                *condition = canon[*condition];
                remap(body, canon);
            }
            Instruction::Break | Instruction::Continue => (),
        }
    }
}

fn finite(v: f32) -> f32 {
    if v.is_finite() { v } else { 0. }
}
fn safe_div(a: f32, b: f32) -> f32 {
    if b.abs() > 1e-20 { a / b } else { 0. }
}
fn truth(v: bool) -> f32 {
    if v { 1. } else { 0. }
}
fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = if (b - a).abs() < 1e-10 {
        if x >= b { 1. } else { 0. }
    } else {
        ((x - a) / (b - a)).clamp(0., 1.)
    };
    t * t * (3. - 2. * t)
}
fn width(ty: Type) -> usize {
    match ty {
        Type::Vec2 => 2,
        Type::Vec3 => 3,
        Type::Color => 4,
        _ => 1,
    }
}

// The constant value of node `id` if it is a foldable operation on constants.
fn fold(program: &Program, id: usize) -> Option<Value> {
    let node = &program.nodes[id];
    if node.inputs.is_empty() {
        return None;
    }
    let mut values = Vec::with_capacity(node.inputs.len());
    for input in &node.inputs {
        match program.nodes[*input].kind {
            NodeKind::Constant(v) => values.push(v.data),
            _ => return None,
        }
    }
    let types: Vec<Type> = node.inputs.iter().map(|i| program.nodes[*i].ty).collect();
    let a = values[0];
    let b = values.get(1).copied().unwrap_or([0.; 4]);
    let c = values.get(2).copied().unwrap_or([0.; 4]);
    let splat = |v: f32| [v; 4];
    let each = |f: &dyn Fn(f32, f32) -> f32| -> [f32; 4] { std::array::from_fn(|i| f(a[i], b[i])) };
    let n0 = width(types[0]).min(3);
    let data: [f32; 4] = match &node.kind {
        NodeKind::Unary(op) => match op {
            UnaryOp::Neg => a.map(|v| -v),
            UnaryOp::Plus => a,
            UnaryOp::Not => splat(truth(a[0] == 0.)),
        },
        NodeKind::Binary(op) => match op {
            BinaryOp::Add => each(&|x, y| x + y),
            BinaryOp::Sub => each(&|x, y| x - y),
            BinaryOp::Mul => each(&|x, y| x * y),
            BinaryOp::Div => each(&safe_div),
            BinaryOp::Rem => each(&|x, y| x - y * safe_div(x, y).floor()),
            BinaryOp::Less => splat(truth(a[0] < b[0])),
            BinaryOp::Greater => splat(truth(a[0] > b[0])),
            BinaryOp::LessEqual => splat(truth(a[0] <= b[0])),
            BinaryOp::GreaterEqual => splat(truth(a[0] >= b[0])),
            BinaryOp::Equal => splat(truth(a[0] == b[0])),
            BinaryOp::NotEqual => splat(truth(a[0] != b[0])),
            BinaryOp::And => splat(truth(a[0] != 0. && b[0] != 0.)),
            BinaryOp::Or => splat(truth(a[0] != 0. || b[0] != 0.)),
        },
        NodeKind::Builtin(op) => {
            use Op::*;
            match op {
                Add => each(&|x, y| x + y),
                Sub => each(&|x, y| x - y),
                Mul => each(&|x, y| x * y),
                Div => each(&safe_div),
                Mod => each(&|x, y| x - y * safe_div(x, y).floor()),
                Less => splat(truth(a[0] < b[0])),
                Greater => splat(truth(a[0] > b[0])),
                Equal => splat(truth(a[0] == b[0])),
                Not => splat(truth(a[0] == 0.)),
                And => splat(truth(a[0] != 0. && b[0] != 0.)),
                Or => splat(truth(a[0] != 0. || b[0] != 0.)),
                ToInt => splat(a[0].clamp(-16_777_216., 16_777_216.).trunc()),
                ToFloat | X => splat(a[0]),
                Y => splat(a[1]),
                Z => splat(a[2]),
                Vec2 => [a[0], b[0], 0., 0.],
                Vec3 => [a[0], b[0], c[0], 0.],
                Xy => [a[0], a[1], 0., 0.],
                Xz => [a[0], a[2], 0., 0.],
                Rgba => {
                    let d = values[3][0].clamp(0., 1.);
                    [a[0] * d, b[0] * d, c[0] * d, d]
                }
                Red => splat(safe_div(a[0], a[3])),
                Green => splat(safe_div(a[1], a[3])),
                Blue => splat(safe_div(a[2], a[3])),
                Alpha => splat(a[3]),
                Abs => a.map(f32::abs),
                Floor => a.map(f32::floor),
                Ceil => a.map(f32::ceil),
                Fract => a.map(|v| v - v.floor()),
                Sqrt => a.map(|v| v.max(0.).sqrt()),
                Min => each(&f32::min),
                Max => each(&f32::max),
                Clamp => a.map(|v| v.clamp(b[0].min(c[0]), b[0].max(c[0]))),
                Step => splat(truth(b[0] >= a[0])),
                Smoothstep => splat(smooth(a[0], b[0], c[0])),
                Mix => std::array::from_fn(|i| a[i] + (b[i] - a[i]) * c[0]),
                Select => {
                    if a[0] != 0. {
                        b
                    } else {
                        c
                    }
                }
                Length => splat((0..n0).map(|i| a[i] * a[i]).sum::<f32>().sqrt()),
                Dot => splat((0..n0).map(|i| a[i] * b[i]).sum::<f32>()),
                Normalize => {
                    let l = (0..n0).map(|i| a[i] * a[i]).sum::<f32>().sqrt();
                    std::array::from_fn(|i| if i < n0 { safe_div(a[i], l) } else { 0. })
                }
                Cross => [
                    a[1] * b[2] - a[2] * b[1],
                    a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0],
                    0.,
                ],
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
                _ => return None,
            }
        }
        _ => return None,
    };
    Some(Value {
        ty: node.ty,
        data: data.map(finite),
    })
}

impl Program {
    /// A copy with the given parameters fixed to constants and the graph re-optimized.
    ///
    /// Use it for assets whose parameters will not change at runtime (prebaking):
    /// fixed values fold into the arithmetic around them. Parameter indices and
    /// [`Program::parameters`] stay the same, so parameter sets remain valid; the
    /// fixed parameters' runtime values are ignored.
    ///
    /// # Errors
    /// Rejects unknown parameter indices and values of the wrong type.
    pub fn specialize(&self, fixed: &[(usize, Value)]) -> Result<Program, String> {
        let mut program = self.clone();
        for (index, value) in fixed {
            let parameter = self
                .parameters
                .get(*index)
                .ok_or_else(|| format!("unknown parameter {index}"))?;
            if parameter.ty != value.ty || !value.finite() {
                return Err(format!(
                    "parameter '{}' requires a finite {} value",
                    parameter.name, parameter.ty
                ));
            }
        }
        for node in &mut program.nodes {
            if let NodeKind::Parameter(index) = node.kind
                && let Some((_, value)) = fixed.iter().find(|(i, _)| *i == index)
            {
                node.kind = NodeKind::Constant(*value);
                node.varying = false;
            }
        }
        optimize(&mut program);
        Ok(program)
    }
}
