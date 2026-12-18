use super::den_p10_c1b as den;
use super::n3_oend_c1b as n3;
use crate::fasr_next::c2p_verify::verify::LinClaim;

/// Verifier state that the replay of a layer staged and the hand-off did not take.
pub const NAME_V6_REPLAY_LEFTOVER: &str = "v6 replay: a staged claim is left on the replay thread";

/// Layer `L - 1` of a hiding `0xF6` row handed off other than 16 N3 layer claims and 1 `XCLOSE_B[0]`.
pub const NAME_V6_REPLAY_N3_COUNT: &str = "v6 replay: layer L - 1 hand-off is not 16 N3 claims and 1 XCLOSE_B[0]";

/// The 16 N3 Mode T claims of layer `L - 1` at `0xF6` (2 SinkG closings, 14 Mode T).
pub const N3_LAYER_CLAIMS: usize = 16;
/// The 224 N3 Mode T v2 claims per layer at `0xF7` Step C (`2` sites x (`110` Mode T v2 + `2` SinkG v2)).
pub const N3_LAYER_CLAIMS_V7: usize = 224;

/// The public inputs of the hand-off: `log_n` of the layer main oracle, the shape `PE(1, seq, layers)`,
/// whether the statement hides weights, and the statement byte (`0xF6` vs `0xF7`).
#[derive(Clone, Copy, Debug)]
pub struct ReplayCtx {
    pub log_n: u32,
    pub seq: u32,
    pub layers: u32,
    pub hides_weights: bool,
    pub stmt: u8,
}

/// The hand-off inputs of the live replay of layer `layer` with explicit statement byte `stmt`.
pub fn replay_ctx_at(
    layer: u16,
    log_n: Option<u32>,
    end: Option<(u32, u32, u8)>,
    stmt: u8,
) -> Result<ReplayCtx, String> {
    let log_n = log_n.ok_or_else(|| format!("layer {layer} has no C2' main"))?;
    let (seq, layers, hiding) = end.ok_or_else(|| format!("layer {layer} has no proof-end layout"))?;
    let hides_weights = zkml_verifier::sound_inference::HidingPolicy(hiding).weights();
    Ok(ReplayCtx { log_n, seq, layers, hides_weights, stmt })
}

/// The hand-off inputs of the live replay of layer `layer`: `log_n` of its C2' main and
/// `(seq, layers, hiding)` of the proof-end state. Reads `skel::stmt_version()` for `0xF7`
/// dispatch while defaulting to `STMT_DEV_V6ZK` on `0xF6`/test threads.
pub fn replay_ctx(layer: u16, log_n: Option<u32>, end: Option<(u32, u32, u8)>) -> Result<ReplayCtx, String> {
    let sv = crate::skel::stmt_version();
    let stmt = if zkml_verifier::fasr_next::is_v7zk(sv) {
        sv
    } else {
        zkml_verifier::fasr_next::STMT_DEV_V6ZK
    };
    replay_ctx_at(layer, log_n, end, stmt)
}

/// The claims the replay of 1 layer staged on its thread.
#[derive(Clone, Debug, Default)]
pub struct ReplayLists {
    /// The T39b `O_l` claims (X7 incoming included).
    pub t39b: Vec<LinClaim>,
    /// The X3 root of the T39b stage.
    pub x3: Option<[u8; 32]>,
    /// The `O_end` claims (the N3 `XCLOSE_B[0]` claim at layer `L - 1` included).
    pub oend: Vec<LinClaim>,
    /// The N3 Mode T `O_l` claims of layer `L - 1` (`n3_oend_c1b::layer_lin_claims`; empty elsewhere).
    pub n3: Vec<LinClaim>,
}

/// Take layer `l`'s staged T39b claims and X3 root, the staged `O_end` claims, the N3 layer claims
/// the verifier adds to `O_l` (after the T39b epilogue, where SinkG is verified) and the N3
/// `XCLOSE_B[0]` claim its `bind_oend` adds to `Lambda`, then refuse any staged claim left on the
/// thread ([`NAME_V6_REPLAY_LEFTOVER`]).
pub fn take_replay_lists(l: u32, ctx: &ReplayCtx) -> Result<ReplayLists, String> {
    let (t39b, x3) = den::take_staged_t39b_layer_lin(l).ok_or_else(|| format!("layer {l} staged no T39b claims"))?;
    let (n3, _, _) = n3::layer_lin_claims(l, ctx.log_n).map_err(|r| format!("layer {l} N3 layer claims: {}", r.why))?;
    let mut oend = den::take_staged_oend_lin();
    let xb0 = n3::replay_take_xclose_b0_all(l, ctx.seq, ctx.layers, ctx.hides_weights)
        .map_err(|r| format!("layer {l} N3 XCLOSE_B[0]: {}", r.why))?;
    let n_xb0 = xb0.len();
    oend.extend(xb0);
    let rep = ReplayLists { t39b, x3, oend, n3 };
    check_replay_leftover().map_err(|e| format!("layer {l}: {e}"))?;
    if zkml_verifier::fasr_next::is_v7zk(ctx.stmt) {
        if ctx.hides_weights && l < ctx.layers && (rep.n3.len(), n_xb0) != (N3_LAYER_CLAIMS_V7, 2) {
            return Err(format!(
                "{NAME_V6_REPLAY_N3_COUNT}: v7 layer {l} N3 {} XCLOSE_B[0] {n_xb0} (expected ({N3_LAYER_CLAIMS_V7}, 2))",
                rep.n3.len()
            ));
        }
    } else if ctx.hides_weights && l + 1 == ctx.layers && (rep.n3.len(), n_xb0) != (N3_LAYER_CLAIMS, 1) {
        return Err(format!("{NAME_V6_REPLAY_N3_COUNT}: layer {l} N3 {} XCLOSE_B[0] {n_xb0}", rep.n3.len()));
    }
    Ok(rep)
}

/// Refuse by name verifier state the replay staged and nobody took: an untaken N3 note, a staged
/// or verified SinkG, a T39b `O_l` list of any layer, or an `O_end` claim.
pub fn check_replay_leftover() -> Result<(), String> {
    let mut left = Vec::new();
    if n3::layer_claims_open() {
        left.push("N3 layer claims".to_string());
    }
    if n3::xclose_b0_open() {
        left.push("N3 XCLOSE_B[0]".to_string());
    }
    if n3::sink_g_pending() {
        left.push("SinkG".to_string());
    }
    let (t39b, oend) = den::staged_leftover();
    if !t39b.is_empty() {
        left.push(format!("T39b O_l of layers {t39b:?}"));
    }
    if oend > 0 {
        left.push(format!("{oend} O_end claims"));
    }
    if left.is_empty() {
        return Ok(());
    }
    Err(format!("{NAME_V6_REPLAY_LEFTOVER}: {}", left.join(", ")))
}

/// `O_l` less its port list: `L2'`, the Den bundle and the replay's lists.
pub fn ol_rest(l2p: Vec<LinClaim>, den_lin: &[LinClaim], rep: &ReplayLists) -> Vec<LinClaim> {
    let mut rest = l2p;
    rest.extend(den_lin.iter().cloned());
    rest.extend(rep.t39b.iter().cloned());
    rest.extend(rep.n3.iter().cloned());
    rest
}
