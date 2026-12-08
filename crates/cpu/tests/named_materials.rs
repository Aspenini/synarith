//! The format guide's layer and named-material examples compile and render.
use synarith_core::*;
use synarith_cpu::*;

const GUIDE: &str = r##"syar 1;
use std;
layer worn_paint(color: color, wear: float = 0.3) {
    mask = 1.0 - smoothstep(wear - 0.05, wear + 0.05, fbm(p * 8.0));
    albedo = color;
    roughness = 0.35;
    height = below_height + 0.0002;
    height_blend = 0.0004;
}
material door {
    layer wood_planks(width: 0.12);
    layer worn_paint(srgb("#3a5f4b"), wear: 0.4);
    layer dirt(0.3);
}
material granite { layer rock(); }
material grass { albedo = rgba(0.1, 0.3, 0.05); roughness = 0.9; }
material rock { layer rock(scale: 0.5); }
output height = 40.0 * fbm(p * 0.004, 6) - 10.0;
"##;

#[test]
fn guide_examples_compile_and_evaluate() {
    let program = compile(&parse(GUIDE).unwrap()).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(program.materials.len(), 4);
    assert_eq!(program.material.as_ref().unwrap().name, "door");
    // The door material renders with every layer applied.
    let options = RenderOptions {
        width: 4,
        height: 4,
        material: "door".into(),
        ..Default::default()
    };
    let door = render_material(&program, &options, options.full_region()).unwrap();
    assert!(door.get(Channel::Normal).is_some());
    // A height field is an ordinary data output, evaluated at any points.
    let field = FieldEvaluator::new(&program, &["height"]).unwrap();
    let v = field
        .evaluate(
            &program,
            &RenderOptions::default(),
            &[Point::planar([0., 0.], 0.), Point::planar([500., 250.], 0.)],
        )
        .unwrap();
    assert!(v.iter().all(|h| (-10. ..=30.).contains(&h[0])));
}

#[test]
fn removed_block_kinds_are_rejected() {
    for source in [
        "syar 1;mesh m : sdf { distance = 1.0; }output main=rgba(1,0,0);",
        "syar 1;terrain t { height = 1.0; }output main=rgba(1,0,0);",
        "syar 1;output main=rgba(x(pos),0,0);",
    ] {
        assert!(parse(source).and_then(|d| compile(&d)).is_err(), "{source}");
    }
}
