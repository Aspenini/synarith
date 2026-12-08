use std::fmt::Write;
use synarith_core::*;

pub fn generate(program: &Program, output: &str) -> Result<String, String> {
    let root = program.output(output)?;
    let plan = ExecutionPlan::for_output(program, output)?;
    let mut source = prelude(program, &plan)?;
    for block in plan.blocks() {
        writeln!(
            source,
            "fn n{}(ctx:Ctx,fp:f32,env:ptr<function,Frame>)->vec4<f32>{{",
            block.root
        )
        .unwrap();
        registers(program, &block.nodes, &mut source);
        writeln!(source, "return r{};}}", block.nodes.len() - 1).unwrap();
    }
    user_functions(program, &plan, &mut source);
    // Tile documents repeat instead of clipping to the view box.
    let sample = if program.tile {
        format!("sum+=n{root}(planar(wrap(p)),cfg.geom.z/f32(samples),env);")
    } else {
        format!(
            "if all(p>=cfg.viewbox.xy) && all(p<=cfg.viewbox.xy+cfg.viewbox.zw) {{sum+=n{root}(planar(p),cfg.geom.z/f32(samples),env);}}"
        )
    };
    write!(
        source,
        r#"
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) gid:vec3<u32>) {{
    if gid.x>=cfg.state.x || gid.y>=cfg.state.y {{return;}}
    var root_env:Frame;let env=&root_env;
    var sum=vec4<f32>(0.0);let samples=cfg.state.z;
    for(var sy=0u;sy<samples;sy++) {{for(var sx=0u;sx<samples;sx++) {{
        let pixel=origin()+vec2<f32>(gid.xy)+(vec2<f32>(f32(sx),f32(sy))+0.5)/f32(samples);
        let p=cfg.geom.xy+pixel*cfg.geom.z;
        {sample}
    }}}}
    pixels[gid.y*cfg.state.x+gid.x]=clean(sum/f32(samples*samples));
}}
"#
    )
    .unwrap();
    Ok(source)
}

/// One compute shader evaluating every material plane at once, unclipped.
pub fn generate_material(program: &Program, name: &str) -> Result<String, String> {
    let material = synarith_cpu::select_material(program, name)?;
    let names: Vec<String> = material
        .evaluated()
        .iter()
        .map(|c| material.output(*c))
        .collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let plan = ExecutionPlan::fused(program, &names)?;
    let fused = plan
        .fused_block()
        .ok_or("material plan has no fused block")?;
    let count = material.planes().len();
    let mut source = prelude(program, &plan)?;
    for block in plan.blocks() {
        writeln!(
            source,
            "fn n{}(ctx:Ctx,fp:f32,env:ptr<function,Frame>)->vec4<f32>{{",
            block.root
        )
        .unwrap();
        registers(program, &block.nodes, &mut source);
        writeln!(source, "return r{};}}", block.nodes.len() - 1).unwrap();
    }
    writeln!(
        source,
        "fn fused(ctx:Ctx,fp:f32,env:ptr<function,Frame>)->array<vec4<f32>,{count}>{{"
    )
    .unwrap();
    registers(program, &fused.nodes, &mut source);
    // A color plane is its channel; the scalar plane packs one channel per component.
    let mut next = fused.results.iter();
    let results: Vec<String> = material
        .planes()
        .iter()
        .map(|plane| {
            let mut registers = plane
                .iter()
                .map(|_| next.next().expect("one result per channel"));
            if plane.len() == 1 && plane[0].ty() == Type::Color {
                format!("r{}", registers.next().unwrap())
            } else {
                let mut parts: Vec<String> = registers.map(|r| format!("r{r}.x")).collect();
                parts.resize(4, "0.0".into());
                format!("vec4<f32>({})", parts.join(","))
            }
        })
        .collect();
    writeln!(
        source,
        "return array<vec4<f32>,{count}>({});}}",
        results.join(",")
    )
    .unwrap();
    user_functions(program, &plan, &mut source);
    let wrap = if program.tile { "wrap" } else { "" };
    let mut accumulate = String::new();
    let mut store = String::new();
    for c in 0..count {
        write!(accumulate, "sums[{c}]+=v[{c}];").unwrap();
        write!(
            store,
            "pixels[{c}u*plane+i]=clean(sums[{c}]/f32(samples*samples));"
        )
        .unwrap();
    }
    write!(
        source,
        r#"
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) gid:vec3<u32>) {{
    if gid.x>=cfg.state.x || gid.y>=cfg.state.y {{return;}}
    var root_env:Frame;let env=&root_env;
    var sums:array<vec4<f32>,{count}>;let samples=cfg.state.z;
    for(var sy=0u;sy<samples;sy++) {{for(var sx=0u;sx<samples;sx++) {{
        let pixel=origin()+vec2<f32>(gid.xy)+(vec2<f32>(f32(sx),f32(sy))+0.5)/f32(samples);
        let v=fused(planar({wrap}(cfg.geom.xy+pixel*cfg.geom.z)),cfg.geom.z/f32(samples),env);
        {accumulate}
    }}}}
    let plane=cfg.state.x*cfg.state.y;let i=gid.y*cfg.state.x+gid.x;
    {store}
}}
"#
    )
    .unwrap();
    Ok(source)
}

// Shared bindings and helpers, the function frame, and tile wrapping.
fn prelude(program: &Program, plan: &ExecutionPlan) -> Result<String, String> {
    let raster = |b: &[ScheduledNode]| {
        b.iter().any(|n| {
            matches!(
                program.nodes[n.node].kind,
                NodeKind::Builtin(Op::SampleRaster)
            )
        })
    };
    let reachable = plan.blocks().any(|b| raster(&b.nodes))
        || plan.fused_block().is_some_and(|b| raster(&b.nodes));
    if reachable {
        return Err("sample_raster is CPU only; render this output on the CPU".into());
    }
    let mut source = include_str!("common.wgsl").to_owned();
    let slots = plan
        .functions
        .iter()
        .map(|i| program.functions[*i].locals.len())
        .max()
        .unwrap_or(1)
        .max(1);
    writeln!(source, "alias Frame = array<vec4<f32>,{slots}>;").unwrap();
    if program.tile {
        let [x, y, w, h] = program.viewbox;
        writeln!(source, "const TILE_ORIGIN=vec2<f32>({x:.9e},{y:.9e});const TILE_SIZE=vec2<f32>({w:.9e},{h:.9e});").unwrap();
        // The period spans the render's tiles (uniform clock.yz).
        source.push_str("fn wrap(q:vec2<f32>)->vec2<f32>{let d=q-TILE_ORIGIN;let span=TILE_SIZE*cfg.clock.yz;return TILE_ORIGIN+d-span*floor(d/span);}\n");
    }
    Ok(source)
}

// Scheduled nodes as WGSL temporaries `r0`, `r1`, ...
fn registers(program: &Program, nodes: &[ScheduledNode], source: &mut String) {
    for (register, instruction) in nodes.iter().enumerate() {
        let node = &program.nodes[instruction.node];
        writeln!(source, "var r{register}:vec4<f32>;{{").unwrap();
        for (i, input) in instruction.inputs.iter().enumerate() {
            if let Some(input) = input {
                writeln!(source, "let {}=r{input};", (b'a' + i as u8) as char).unwrap();
            }
        }
        let expression = match &node.kind {
            NodeKind::Constant(v) => format!(
                "vec4<f32>({:.9e},{:.9e},{:.9e},{:.9e})",
                v.data[0], v.data[1], v.data[2], v.data[3]
            ),
            NodeKind::Local(slot) => format!("(*env)[{slot}]"),
            NodeKind::Call(index) => format!(
                "f{index}(ctx,fp{})",
                (0..node.inputs.len())
                    .map(|i| format!(",{}", (b'a' + i as u8) as char))
                    .collect::<String>()
            ),
            NodeKind::Position => "vec4<f32>(ctx.p,0.0,0.0)".into(),
            NodeKind::Detail => "vec4<f32>(cfg.clock.w)".into(),
            NodeKind::Time => "vec4<f32>(cfg.clock.x)".into(),
            NodeKind::Tiles => "vec4<f32>(cfg.clock.yz,0.0,0.0)".into(),
            NodeKind::Parameter(index) => format!("params[{index}]"),
            NodeKind::Unary(op) => match op {
                UnaryOp::Neg => "-a",
                UnaryOp::Not => "vec4<f32>(select(0.0,1.0,a.x==0.0))",
                UnaryOp::Plus => "a",
            }
            .into(),
            NodeKind::Binary(op) => binary(op.symbol()),
            NodeKind::Builtin(op) => builtin(*op, node, program, source),
        };
        writeln!(source, "r{register}=clean({expression});}}").unwrap();
    }
}
fn binary(op: &str) -> String {
    match op {
        "+" | "-" | "*" => format!("a{op}b"),
        "/" => "vd(a,b)".into(),
        "%" => "a-b*floor(vd(a,b))".into(),
        "&&" => "vec4<f32>(select(0.0,1.0,a.x!=0.0 && b.x!=0.0))".into(),
        "||" => "vec4<f32>(select(0.0,1.0,a.x!=0.0 || b.x!=0.0))".into(),
        _ => format!("vec4<f32>(select(0.0,1.0,a.x{op}b.x))"),
    }
}
fn user_functions(program: &Program, plan: &ExecutionPlan, source: &mut String) {
    for index in &plan.functions {
        let function = &program.functions[*index];
        write!(source, "fn f{index}(ctx:Ctx,fp:f32").unwrap();
        for i in 0..function.parameters.len() {
            write!(source, ",arg{i}:vec4<f32>").unwrap();
        }
        source.push_str(")->vec4<f32>{\nvar local_env:Frame;let env=&local_env;\n");
        for i in 0..function.parameters.len() {
            writeln!(source, "local_env[{i}]=arg{i};").unwrap();
        }
        instructions(&function.body, source, &mut 0);
        source.push_str("}\n");
    }
}
fn instructions(body: &[Instruction], source: &mut String, counter: &mut usize) {
    for instruction in body {
        match instruction {
            Instruction::Store { slot, value } => {
                writeln!(source, "(*env)[{slot}]=n{value}(ctx,fp,env);").unwrap()
            }
            Instruction::Return(value) => writeln!(source, "return n{value}(ctx,fp,env);").unwrap(),
            Instruction::Break => source.push_str("break;\n"),
            Instruction::Continue => source.push_str("continue;\n"),
            Instruction::If { condition, yes, no } => {
                writeln!(source, "if n{condition}(ctx,fp,env).x!=0.0 {{").unwrap();
                instructions(yes, source, counter);
                source.push_str("}else{\n");
                instructions(no, source, counter);
                source.push_str("}\n");
            }
            Instruction::For {
                slot,
                start,
                end,
                body,
            } => {
                let id = *counter;
                *counter += 1;
                writeln!(source, "for(var i{id}={start}u;i{id}<{end}u;i{id}++){{\n(*env)[{slot}]=vec4<f32>(f32(i{id}));").unwrap();
                instructions(body, source, counter);
                source.push_str("}\n");
            }
            Instruction::While {
                condition,
                limit,
                body,
            } => {
                let id = *counter;
                *counter += 1;
                writeln!(source, "for(var i{id}=0u;i{id}<{limit}u;i{id}++){{\nif n{condition}(ctx,fp,env).x==0.0{{break;}}").unwrap();
                instructions(body, source, counter);
                source.push_str("}\n");
            }
        }
    }
}
// WGSL swizzle covering a value's components.
fn components(ty: Type) -> &'static str {
    match ty {
        Type::Vec2 => "xy",
        Type::Vec3 => "xyz",
        Type::Color => "xyzw",
        _ => "x",
    }
}
// How far a coordinate moves across one sampling footprint, as `name`.
fn coordinate_footprint(program: &Program, input: usize, name: &str, source: &mut String) {
    let w = components(program.nodes[input].ty);
    writeln!(source,"var {name}=0.0;if fp>0.0 {{let center=n{input}(ctx,0.0,env).{w};let dx=n{input}(shift(ctx,vec2<f32>(fp,0.0)),0.0,env).{w};let dy=n{input}(shift(ctx,vec2<f32>(0.0,fp)),0.0,env).{w};{name}=max(length(dx-center),length(dy-center));}}").unwrap();
}
fn builtin(op: Op, node: &Node, program: &Program, source: &mut String) -> String {
    use Op::*;
    match op {
        Add=>"a+b".into(),Sub=>"a-b".into(),Mul=>"a*b".into(),Div=>"vd(a,b)".into(),Mod=>"a-b*floor(vd(a,b))".into(),
        Less=>binary("<"),Greater=>binary(">"),Equal=>binary("=="),Not=>"vec4<f32>(select(0.0,1.0,a.x==0.0))".into(),And=>binary("&&"),Or=>binary("||"),
        ToInt=>"vec4<f32>(trunc(clamp(a.x,-16777216.0,16777216.0)))".into(),ToFloat|X=>"vec4<f32>(a.x)".into(),Y=>"vec4<f32>(a.y)".into(),
        Vec2=>"vec4<f32>(a.x,b.x,0.0,0.0)".into(),Rgba=>"vec4<f32>(vec3<f32>(a.x,b.x,c.x)*clamp(d.x,0.0,1.0),clamp(d.x,0.0,1.0))".into(),
        Red|Green|Blue=>format!("vec4<f32>(sd(a.{},a.w))",match op {Red=>"x",Green=>"y",_=>"z"}),Alpha=>"vec4<f32>(a.w)".into(),
        Sin=>"sin(a)".into(),Cos=>"cos(a)".into(),Tan=>"tan(a)".into(),Abs=>"abs(a)".into(),Floor=>"floor(a)".into(),Ceil=>"ceil(a)".into(),Fract=>"a-floor(a)".into(),
        Sqrt=>"sqrt(max(a,vec4<f32>(0.0)))".into(),Exp=>"exp(min(a,vec4<f32>(80.0)))".into(),
        Log=>"select(vec4<f32>(0.0),log(max(a,vec4<f32>(1e-38))),a>vec4<f32>(0.0))".into(),
        Pow=>"vec4<f32>(power(a.x,b.x),power(a.y,b.x),power(a.z,b.x),power(a.w,b.x))".into(),
        Min=>"min(a,b)".into(),Max=>"max(a,b)".into(),Clamp=>"clamp(a,vec4<f32>(min(b.x,c.x)),vec4<f32>(max(b.x,c.x)))".into(),
        Step=>"vec4<f32>(select(0.0,1.0,b.x>=a.x))".into(),Smoothstep=>"vec4<f32>(sm(a.x,b.x,c.x))".into(),Mix=>"a+(b-a)*c.x".into(),Select=>"select(c,b,a.x!=0.0)".into(),
        Length|Dot|Normalize=>{
            let w=components(program.nodes[node.inputs[0]].ty);
            let pad=match w.len() {1=>",0.0,0.0,0.0",2=>",0.0,0.0",3=>",0.0",_=>""};
            match op {
                Length=>format!("vec4<f32>(length(a.{w}))"),
                Dot=>format!("vec4<f32>(dot(a.{w},b.{w}))"),
                _=>{
                    let n=w.len();
                    format!("vec4<f32>(select(vec{n}<f32>(0.0),a.{w}/length(a.{w}),abs(length(a.{w}))>1e-20){pad})")
                },
            }
        },
        Vec3=>"vec4<f32>(a.x,b.x,c.x,0.0)".into(),Z=>"vec4<f32>(a.z)".into(),
        Xy=>"vec4<f32>(a.xy,0.0,0.0)".into(),Xz=>"vec4<f32>(a.xz,0.0,0.0)".into(),
        Cross=>"vec4<f32>(cross(a.xyz,b.xyz),0.0)".into(),
        SampleRaster=>unreachable!("rejected by prelude"),
        Atan2=>"vec4<f32>(atan2(a.x,b.x))".into(),
        Hash=>"vec4<f32>(hash2(vec2<i32>(clamp(floor(a.xy),vec2<f32>(-2147483648.0),vec2<f32>(2147483520.0))),(cfg.state.w ^ bitcast<u32>(i32(b.x)))+bitcast<u32>(i32(c.x)) ^ (bitcast<u32>(i32(d.x))*0x68bc21ebu)))".into(),
        PixelSize=>"vec4<f32>(fp)".into(),
        Footprint=>{
            let input=node.inputs[0];
            if matches!(program.nodes[input].ty,Type::Vec2|Type::Vec3) {
                coordinate_footprint(program,input,"footprint",source);
            } else {
                writeln!(source,"var footprint=0.0;if fp>0.0 {{let dx=n{input}(shift(ctx,vec2<f32>(fp*0.5,0.0)),0.0,env).x-n{input}(shift(ctx,vec2<f32>(-fp*0.5,0.0)),0.0,env).x;let dy=n{input}(shift(ctx,vec2<f32>(0.0,fp*0.5)),0.0,env).x-n{input}(shift(ctx,vec2<f32>(0.0,-fp*0.5)),0.0,env).x;footprint=abs(dx)+abs(dy);}}").unwrap();
            }
            "vec4<f32>(footprint)".into()
        },
        SampleAt=>{
            let input=node.inputs[1];let src=node.inputs[0];
            coordinate_footprint(program,input,"transformed_fp",source);
            let wrap = if program.tile { "wrap" } else { "" };
            format!("n{src}(at(ctx,{wrap}(b.xy)),transformed_fp,env)")
        },
        Over=>"vec4<f32>(a.xyz+b.xyz*(1.0-clamp(a.w,0.0,1.0)),clamp(a.w,0.0,1.0)+clamp(b.w,0.0,1.0)*(1.0-clamp(a.w,0.0,1.0)))".into(),
        Mask|Opacity=>"a*clamp(b.x,0.0,1.0)".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_calls_emit_one_temporary_and_unreachable_functions_are_omitted() {
        let program=compile(&parse("syar 1;fn field(v:float)->float{var x=v;for i in 0..4096{x=cos(x);}return x;}fn unused()->float{return 0.3;}let v=field(x(p));output main=rgba(v+v,v*v,v);output other=rgba(unused(),0,0);").unwrap()).unwrap();
        let source = generate(&program, "main").unwrap();
        assert_eq!(source.matches("clean(f0(ctx,fp").count(), 1);
        assert!(source.contains("i0<4096u"));
        assert!(!source.contains("fn f1("));
        assert!(source.len() < 20_000, "loop must stay structured");
    }
}
