//! Every standard-library layer compiles, renders finite values in its
//! channels' physical ranges, and stays deterministic.
use synarith_core::*;
use synarith_cpu::*;

#[test]
fn standard_layers_render_physical_values() {
    let library = parse(standard_library_source()).unwrap();
    assert!(library.layers.len() >= 15);
    for layer in &library.layers {
        let source = format!(
            "syar 1;use std;material{{albedo=rgba(0.5,0.5,0.5);roughness=0.5;height=0;occlusion=0.8;layer {}();}}",
            layer.name
        );
        let program =
            compile(&parse(&source).unwrap()).unwrap_or_else(|e| panic!("{}: {e}", layer.name));
        let options = RenderOptions {
            width: 6,
            height: 6,
            viewport: Some([0.1, 0.2, 0.5, 0.5]),
            ..Default::default()
        };
        let pixels = render_material(&program, &options, options.full_region())
            .unwrap_or_else(|e| panic!("{}: {e}", layer.name));
        for (channel, data) in &pixels.channels {
            match data {
                ChannelData::Rgba(p) => {
                    assert!(
                        p.iter().flatten().all(|v| v.is_finite() && *v >= -1e-6),
                        "{} {channel}",
                        layer.name
                    )
                }
                ChannelData::Scalar(v) => {
                    assert!(v.iter().all(|v| v.is_finite()), "{} {channel}", layer.name);
                    if let Some([lo, hi]) = channel.range() {
                        assert!(
                            v.iter().all(|v| *v >= lo - 1e-4 && *v <= hi + 1e-4),
                            "{} {channel} {v:?}",
                            layer.name
                        );
                    }
                }
            }
        }
        let again = render_material(&program, &options, options.full_region()).unwrap();
        assert_eq!(again.channels, pixels.channels, "{}", layer.name);
    }
}

#[test]
fn fbm_gradient_matches_finite_differences() {
    let source = "syar 1;use std;output value=fbm(p*3,4,2,0.5,5);output gradient=fbm_gradient(p*3,4,2,0.5,5)*3;";
    let program = compile(&parse(source).unwrap()).unwrap();
    let field = FieldEvaluator::new(&program, &["value", "gradient"]).unwrap();
    let e = 1e-3f32;
    for (x, y) in [(0.13f32, 0.71f32), (0.52, 0.33), (0.9, 0.05)] {
        let points: Vec<Point> = [(x, y), (x + e, y), (x - e, y), (x, y + e), (x, y - e)]
            .iter()
            .map(|(x, y)| Point::planar([*x, *y], 0.))
            .collect();
        let v = field
            .evaluate(&program, &RenderOptions::default(), &points)
            .unwrap();
        let dx = (v[2][0] - v[4][0]) / (2. * e);
        let dy = (v[6][0] - v[8][0]) / (2. * e);
        let g = v[1];
        assert!((g[0] - dx).abs() < 0.02 * (1. + dx.abs()), "{g:?} vs {dx}");
        assert!((g[1] - dy).abs() < 0.02 * (1. + dy.abs()), "{g:?} vs {dy}");
    }
}
