//! Sample context, layered materials, regional evaluation, rasters, and the
//! optimizer.
use std::sync::Arc;
use synarith_core::*;
use synarith_cpu::*;

fn program(source: &str) -> Program {
    compile(&parse(source).unwrap()).unwrap_or_else(|e| panic!("{e}"))
}

fn options() -> RenderOptions {
    RenderOptions {
        width: 8,
        height: 8,
        ..Default::default()
    }
}

#[test]
fn sample_at_moves_p() {
    let p = program("syar 1;let f=rgba(x(p),y(p),0);output main=sample_at(f,p+vec2(1,2));");
    let v = sample(&p, "main", [0.25, 0.5], 0., &[], None, 0.).unwrap();
    assert!((v.data[0] - 1.25).abs() < 1e-6 && (v.data[1] - 2.5).abs() < 1e-6);
    assert!(
        parse("syar 1;output main=sample_at(rgba(1,0,0),vec3(1,2,3));")
            .and_then(|d| compile(&d))
            .is_err()
    );
}

#[test]
fn vector_operations_follow_their_dimension() {
    let p = program(
        "syar 1;let v=vec3(3,4,12);output main=rgba(length(v)/13,dot(v,vec3(1,0,0))/3,z(normalize(v))*13/12);output c=rgba(x(cross(vec3(1,0,0),vec3(0,1,0))),y(xz(v))/12,length(xy(v))/5);",
    );
    let v = sample(&p, "main", [0., 0.], 0., &[], None, 0.).unwrap();
    for c in &v.data[..3] {
        assert!((c - 1.).abs() < 1e-6, "{v:?}");
    }
    let v = sample(&p, "c", [0., 0.], 0., &[], None, 0.).unwrap();
    assert!(
        v.data[..3]
            .iter()
            .all(|c| (c - 0.).abs() < 1e-6 || (c - 1.).abs() < 1e-6)
    );
    assert!((v.data[1] - 1.).abs() < 1e-6 && (v.data[2] - 1.).abs() < 1e-6);
}

#[test]
fn layers_composite_with_masks_modes_and_height() {
    let source = "syar 1;
        layer paint(tint: color, amount: float = 1) {
            mask = amount;
            albedo = tint;
            roughness = 0.2;
            blend roughness = multiply;
        }
        layer bumps() {
            height = 0.5;
            height_blend = 0.1;
            mask = 0.5;
            albedo = rgba(0, 0, 1);
            metallic = below_roughness;
        }
        material {
            albedo = rgba(1, 0, 0);
            roughness = 0.5;
            height = 0;
            layer paint(rgba(0, 1, 0), amount: 0.25);
            layer bumps();
        }";
    let p = program(source);
    let m = p.material.as_ref().unwrap();
    assert!(m.has(Channel::Metallic) && m.derived_normal);
    let at = |c: Channel| {
        sample(&p, &m.output(c), [0.3, 0.3], 0., &[], None, 0.)
            .unwrap()
            .data
    };
    // Paint: albedo mixes 25% toward green; roughness multiplies by 0.2 at 25%.
    let roughness = 0.5 + (0.5 * 0.2 - 0.5) * 0.25;
    assert!((at(Channel::Roughness)[0] - roughness).abs() < 1e-6);
    // Bumps stand 0.5 above the surface with a 0.1 blend width: fully shown.
    let albedo = at(Channel::Albedo);
    assert!(
        (albedo[2] - 1.).abs() < 1e-6 && albedo[0].abs() < 1e-6,
        "{albedo:?}"
    );
    assert!((at(Channel::Height)[0] - 0.5).abs() < 1e-6);
    // `below_roughness` read the composited roughness under the layer.
    assert!((at(Channel::Metallic)[0] - roughness).abs() < 1e-6);
}

#[test]
fn layer_errors_are_diagnosed() {
    for (source, expected) in [
        (
            "syar 1;material{albedo=rgba(1,1,1);layer nope();}",
            "unknown layer",
        ),
        (
            "syar 1;layer a(){albedo=rgba(1,1,1);layer a();}material{albedo=rgba(1,1,1);layer a();}",
            "recursive layer",
        ),
        (
            "syar 1;material{albedo=rgba(1,1,1);mask=1;}",
            "belongs in a layer",
        ),
        (
            "syar 1;layer a(){albedo=rgba(1,1,1);blend albedo=burn;}material{albedo=rgba(1,1,1);layer a();}",
            "unknown blend mode",
        ),
    ] {
        let err = parse(source).and_then(|d| compile(&d)).unwrap_err();
        assert!(err.message.contains(expected), "{expected}: {err}");
    }
}

#[test]
fn named_materials_render_by_name() {
    let p = program(
        "syar 1;material brick{albedo=rgba(0.6,0.2,0.1);roughness=0.9;ior=1.6;}material steel{albedo=rgba(0.5,0.5,0.5);metallic=1;slope=vec2(0.1,0);}",
    );
    assert_eq!(p.material.as_ref().unwrap().name, "brick");
    let steel = p.named_material("steel").unwrap();
    assert!(steel.has(Channel::Normal) && !steel.derived_normal && steel.apron() == 0);
    let options = RenderOptions {
        material: "steel".into(),
        ..options()
    };
    let pixels = render_material(&p, &options, options.full_region()).unwrap();
    assert!(
        pixels
            .scalar(Channel::Metallic)
            .unwrap()
            .iter()
            .all(|v| *v == 1.)
    );
    let normal = pixels.rgba(Channel::Normal).unwrap()[0];
    assert!(
        normal[0] < 0.5,
        "analytic slope tilts the normal: {normal:?}"
    );
    let brick = render_material(
        &p,
        &RenderOptions::default(),
        Region {
            x: 0,
            y: 0,
            width: 2,
            height: 2,
        },
    )
    .unwrap();
    let ior = brick.channel_rgba8(Channel::Ior).unwrap();
    assert_eq!(ior[0], (0.3f32 * 255. + 0.5) as u8);
    assert!(
        render_material(
            &p,
            &RenderOptions {
                material: "glass".into(),
                ..options
            },
            Region {
                x: 0,
                y: 0,
                width: 1,
                height: 1
            }
        )
        .is_err()
    );
}

#[test]
fn lattice_tiles_agree_bit_for_bit_where_they_overlap() {
    let p = program(
        "syar 1;use std;output main=rgba(fbm(p*3, 5, 2, 0.5, 3), fract(x(p)*7.3), detail, 1);",
    );
    let field = FieldEvaluator::new(&p, &["main"]).unwrap();
    let lattice = TexelLattice {
        origin: [-1000.25, 17.5],
        texel: 1. / 64.,
    };
    let tile = |tx: i64, size: u32, padding: u32| Tile {
        lattice,
        level: 0,
        tile: [tx, 3],
        size: [size, size],
        padding,
        samples: 2,
    };
    let options = RenderOptions {
        detail: 0.5,
        ..Default::default()
    };
    let left = field.evaluate_tile(&p, &options, &tile(0, 16, 4)).unwrap();
    let right = field.evaluate_tile(&p, &options, &tile(1, 16, 4)).unwrap();
    // Left's padded columns 16..24 are right's padded columns 0..8.
    for row in 0..24 {
        for k in 0..8 {
            let a = left.planes[0][row * 24 + 16 + k];
            let b = right.planes[0][row * 24 + k];
            assert_eq!(a, b, "row {row} column {k}");
        }
    }
    assert!(left.planes[0].iter().all(|v| v[2] == 0.5));
    // A tile matches point evaluation at its texel centers (one sample per texel).
    let single = Tile {
        samples: 1,
        ..tile(0, 4, 0)
    };
    let pixels = field.evaluate_tile(&p, &options, &single).unwrap();
    let points: Vec<Point> = (0..16)
        .map(|i| {
            let p = lattice.position(0, i % 4, 12 + i / 4, [0.5, 0.5]);
            Point::planar(p, 1. / 64.)
        })
        .collect();
    let values = field.evaluate(&p, &options, &points).unwrap();
    assert_eq!(pixels.planes[0], values);
    assert_eq!(pixels.interior(0), values);
}

#[test]
fn material_tiles_join_without_normal_seams() {
    let p = program(
        "syar 1;use std;material{albedo=rgba(0.5,0.4,0.3);height=fbm(p*4,4,2,0.5,1)*0.1;roughness=0.6;}",
    );
    let lattice = TexelLattice {
        origin: [0., 0.],
        texel: 1. / 32.,
    };
    let wide = Tile {
        lattice,
        level: 1,
        tile: [0, 0],
        size: [16, 8],
        padding: 1,
        samples: 1,
    };
    let whole = render_material_tile(&p, &RenderOptions::default(), &wide).unwrap();
    for half in 0..2 {
        let part = Tile {
            tile: [half, 0],
            size: [8, 8],
            ..wide
        };
        let piece = render_material_tile(&p, &RenderOptions::default(), &part).unwrap();
        for channel in [Channel::Normal, Channel::Albedo] {
            let a = whole.rgba(channel).unwrap();
            let b = piece.rgba(channel).unwrap();
            for y in 0..8 {
                for x in 0..8 {
                    assert_eq!(a[y * 16 + half as usize * 8 + x], b[y * 8 + x], "{channel}");
                }
            }
        }
    }
    let unpadded = Tile { padding: 0, ..wide };
    assert!(render_material_tile(&p, &RenderOptions::default(), &unpadded).is_err());
}

#[test]
fn rasters_sample_bilinearly_and_missing_slots_are_transparent() {
    let p = program(
        "syar 1;raster photo;raster other;output main=sample_raster(photo,p);output none=sample_raster(other,p);",
    );
    assert_eq!(p.rasters, ["photo", "other"]);
    let raster = Raster::new(
        2,
        1,
        vec![[0., 0., 0., 1.], [1., 1., 1., 1.]],
        [0., 0., 2., 1.],
        false,
    )
    .unwrap();
    let options = RenderOptions {
        rasters: vec![Some(Arc::new(raster))],
        ..Default::default()
    };
    let field = FieldEvaluator::new(&p, &["main", "none"]).unwrap();
    let v = field
        .evaluate(&p, &options, &[Point::planar([1., 0.5], 0.)])
        .unwrap();
    assert!((v[0][0] - 0.5).abs() < 1e-6, "{v:?}");
    assert_eq!(v[1], [0.; 4]);
    let too_many = RenderOptions {
        rasters: vec![None, None, None],
        ..Default::default()
    };
    assert!(too_many.validate(&p, too_many.full_region()).is_err());
    let unknown = parse("syar 1;output main=sample_raster(nothing,p);")
        .and_then(|d| compile(&d))
        .unwrap_err();
    assert!(unknown.message.contains("raster"), "{unknown}");
}

#[test]
fn optimizer_folds_constants_and_shares_subexpressions() {
    let p = program(
        "syar 1;param k: float = 2;let a=sin(x(p)*k);let b=sin(x(p)*k);output main=rgba(a+b,(1+2)*3/9*(k*k/4),a*b);",
    );
    // `a` and `b` are one node; `(1+2)*3/9` is one constant. Replaced nodes stay
    // in the graph but are unreachable, so count what the schedule runs.
    let scheduled = |p: &Program, op: Op| {
        let plan = ExecutionPlan::for_output(p, "main").unwrap();
        let block = plan.block(p.output("main").unwrap()).unwrap();
        block
            .nodes
            .iter()
            .filter(|n| matches!(p.nodes[n.node].kind, NodeKind::Builtin(o) if o == op))
            .count()
    };
    assert_eq!(scheduled(&p, Op::Sin), 1);
    let plan = |p: &Program| {
        ExecutionPlan::for_output(p, "main")
            .unwrap()
            .instruction_count
    };
    let v = sample(&p, "main", [0.3, 0.], 0., &p.defaults(), None, 0.).unwrap();
    assert!((v.data[1] - 1.).abs() < 1e-6);
    // Specialization folds a fixed parameter and keeps results identical.
    let fixed = p.specialize(&[(0, Value::float(2.))]).unwrap();
    assert!(plan(&fixed) < plan(&p), "{} {}", plan(&fixed), plan(&p));
    let a = render(&p, &options()).unwrap();
    let b = render(&fixed, &options()).unwrap();
    assert_eq!(a, b);
    assert!(p.specialize(&[(0, Value::color(1., 1., 1., 1.))]).is_err());
}

#[test]
fn dependencies_identify_partial_regeneration() {
    let p = program(
        "syar 1;param wet: float = 0.5;param age: float = 0;material{albedo=rgba(0.4,0.3,0.2)*(1-wet*0.5);roughness=0.8-wet*0.6;metallic=age;}output flat=rgba(t,0,0);",
    );
    let wet = p.outputs_using_parameter(0);
    assert!(wet.contains(&"material.albedo".to_string()));
    assert!(wet.contains(&"material.roughness".to_string()));
    assert!(!wet.contains(&"material.metallic".to_string()));
    let flat = p.dependencies("flat").unwrap();
    assert!(flat.time && !flat.spatial() && flat.parameters.is_empty());
    let albedo = p.dependencies("material.albedo").unwrap();
    assert_eq!(albedo.parameters.iter().copied().collect::<Vec<_>>(), [0]);
}
