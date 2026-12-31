//! `--synth-stages N` is GRAPH-LIVE: the `rlx! { }` block sums exactly
//! `cfg.synth_stages` residual-VQ codebook stages per projection (via a runtime
//! `repeat s` stage loop), so the number of codebook lookups in the built
//! graph scales linearly with `synth_stages`. This is the proof that the CLI
//! knob actually drives the graph (it used to only affect PQ-init scaling while
//! the block hardcoded exactly two stages).

use rlx_tiny::config::GptConfig;
use rlx_tiny::model;

/// Count the codebook reconstructions in the model's forward graph (logits
/// mode): `synth_reconstruct` is a `Gather` from a `cb_*` parameter between
/// reshapes. Matched on the derived `Debug` text so no `rlx-ir` dependency is
/// needed.
fn reconstruct_nodes(cfg: &GptConfig) -> usize {
    let f = model::build(cfg, 1, false);
    let nodes = f.graph().nodes();
    let codebook = |id| {
        let node = nodes.iter().find(|n| n.id == id);
        node.is_some_and(|n| format!("{:?}", n.op).contains("name: \"cb_"))
    };
    nodes
        .iter()
        .filter(|n| format!("{:?}", n.op).starts_with("Gather") && codebook(n.inputs[0]))
        .count()
}

#[test]
fn synth_stages_drives_reconstruct_node_count() {
    let with_stages = |s: usize| {
        let mut c = GptConfig::smoke();
        c.synth_stages = s;
        c
    };
    let base = GptConfig::smoke();
    // Six synth projections (wq wk wv wo w1 w2) per layer, each summed over
    // `synth_stages` codebook stages → 6·n_layer reconstructions PER STAGE.
    let per_stage = 6 * base.n_layer;

    let n1 = reconstruct_nodes(&with_stages(1));
    let n2 = reconstruct_nodes(&with_stages(2));
    let n3 = reconstruct_nodes(&with_stages(3));

    // Exact per-stage scaling.
    assert_eq!(
        n1, per_stage,
        "stages=1 → one reconstruction per projection"
    );
    assert_eq!(
        n2,
        2 * per_stage,
        "stages=2 reproduces the old fixed-2 behavior"
    );
    assert_eq!(
        n3,
        3 * per_stage,
        "stages=3 → three reconstructions per projection"
    );

    // The headline relationship: stages=3 builds 3× the per-projection
    // reconstruct nodes of stages=1 — `--synth-stages N` is now live.
    assert_eq!(
        n3,
        3 * n1,
        "synth_stages must scale the graph linearly (3× at 3 vs 1)"
    );
    assert_eq!(n2, 2 * n1);
}
