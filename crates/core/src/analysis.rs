//! Dependency analysis: which parameters and sample inputs a field reads.
//!
//! Hosts use this to regenerate only what a change affects: a parameter edit
//! invalidates the outputs whose [`Dependencies::parameters`] contain it, and a
//! field that reads no time does not need re-evaluating every frame.
use crate::{Instruction, NodeKind, Op, Program};
use std::collections::BTreeSet;

/// The inputs a field depends on, directly or through functions and resampling.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Dependencies {
    /// Parameter indices, in [`Program::parameters`] order.
    pub parameters: BTreeSet<usize>,
    /// Reads `p` (or `tile_id`).
    pub position: bool,
    /// Reads `t`.
    pub time: bool,
    /// Reads `detail`.
    pub detail: bool,
    /// Reads `tiles`.
    pub tiles: bool,
    /// Reads the sampling width (`pixel_size`, `footprint`, or footprint-aware std noise).
    pub sampling: bool,
    /// Reads the seed (`hash`).
    pub seed: bool,
    /// Re-evaluates the field at other coordinates (`sample_at`, `footprint`). Still
    /// exactly regional: no stored neighbor data is needed.
    pub resamples: bool,
    /// Raster slots sampled.
    pub rasters: BTreeSet<usize>,
}
impl Dependencies {
    /// Whether the value varies across samples within one request.
    pub fn spatial(&self) -> bool {
        self.position
    }
    /// Merge another set into this one.
    pub fn extend(&mut self, other: &Dependencies) {
        self.parameters.extend(&other.parameters);
        self.rasters.extend(&other.rasters);
        self.position |= other.position;
        self.time |= other.time;
        self.detail |= other.detail;
        self.tiles |= other.tiles;
        self.sampling |= other.sampling;
        self.seed |= other.seed;
        self.resamples |= other.resamples;
    }
}

fn instruction_values(body: &[Instruction], out: &mut Vec<usize>) {
    for instruction in body {
        match instruction {
            Instruction::Store { value, .. } | Instruction::Return(value) => out.push(*value),
            Instruction::If { condition, yes, no } => {
                out.push(*condition);
                instruction_values(yes, out);
                instruction_values(no, out);
            }
            Instruction::For { body, .. } => instruction_values(body, out),
            Instruction::While {
                condition, body, ..
            } => {
                out.push(*condition);
                instruction_values(body, out);
            }
            Instruction::Break | Instruction::Continue => (),
        }
    }
}

/// Dependencies of one graph node, including called function bodies.
///
/// Works on any compiler-produced (or partially built) program.
pub fn node_dependencies(program: &Program, root: usize) -> Dependencies {
    let mut deps = Dependencies::default();
    let mut visited = vec![false; program.nodes.len()];
    let mut functions = BTreeSet::new();
    let mut pending = vec![root];
    while let Some(id) = pending.pop() {
        if std::mem::replace(&mut visited[id], true) {
            continue;
        }
        let node = &program.nodes[id];
        match &node.kind {
            NodeKind::Position => deps.position = true,
            NodeKind::Time => deps.time = true,
            NodeKind::Detail => deps.detail = true,
            NodeKind::Tiles => deps.tiles = true,
            NodeKind::Parameter(i) => {
                deps.parameters.insert(*i);
            }
            NodeKind::Call(index) => {
                if functions.insert(*index)
                    && let Some(function) = program.functions.get(*index)
                {
                    instruction_values(&function.body, &mut pending);
                }
            }
            NodeKind::Builtin(op) => match op {
                Op::PixelSize => deps.sampling = true,
                Op::Footprint => {
                    deps.sampling = true;
                    deps.resamples = true;
                }
                Op::SampleAt => deps.resamples = true,
                Op::Hash => deps.seed = true,
                Op::SampleRaster => {
                    if let NodeKind::Constant(v) = program.nodes[node.inputs[0]].kind {
                        deps.rasters.insert(v.data[0] as usize);
                    }
                }
                _ => (),
            },
            _ => (),
        }
        pending.extend(&node.inputs);
    }
    deps
}

impl Program {
    /// Dependencies of a named output.
    ///
    /// # Errors
    /// Returns an error for an unknown output.
    pub fn dependencies(&self, output: &str) -> Result<Dependencies, String> {
        Ok(node_dependencies(self, self.output(output)?))
    }
    /// Outputs whose value depends on a parameter, alphabetically.
    pub fn outputs_using_parameter(&self, parameter: usize) -> Vec<String> {
        self.outputs
            .iter()
            .filter(|(_, id)| {
                node_dependencies(self, **id)
                    .parameters
                    .contains(&parameter)
            })
            .map(|(name, _)| name.clone())
            .collect()
    }
}
