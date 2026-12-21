use std::collections::BTreeMap;

/// The 3 launch lists of one proof (T-SC1): AK3 entries, WX words (4 per
/// launch, id first: 1 is `k_score`, 3 is WX-3 `k_slots`, 4 is WX-4 `k_e`), K-ATTN words (5).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tsc1Rec {
    pub ak3: Vec<[u32; 4]>,
    pub wx: Vec<u32>,
    pub kattn: Vec<u32>,
}

impl Tsc1Rec {
    /// FNV-1a over the ordered words (AK3, then WX, then K-ATTN).
    pub fn hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for x in self.ak3.iter().flatten().chain(self.wx.iter()).chain(self.kattn.iter()) {
            h = (h ^ u64::from(*x)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    /// Launches of WX kernel `id` (words come 4 per launch).
    pub fn wx_count(&self, id: u32) -> usize {
        self.wx.chunks(4).filter(|c| c[0] == id).count()
    }

    /// Launches of K-ATTN id `id` (words come 5 per launch; `KATTN_LG_*`:
    /// 5 is `k_pass2`, 6 is `k_av`).
    pub fn kattn_count(&self, id: u32) -> usize {
        self.kattn.chunks(5).filter(|c| c[0] == id).count()
    }

    /// The report line the proof-level compare reads (`tsc1_cmp.rs`).
    pub fn line(&self) -> String {
        format!(
            "[WIT-TSC1] ak3_launches={} wx_launches={} wx3={} wx4={} wx1={} kattn_launches={} kp2={} kav={} hash={:016x}",
            self.ak3.len(),
            self.wx.len() / 4,
            self.wx_count(3),
            self.wx_count(4),
            self.wx_count(1),
            self.kattn.len() / 5,
            self.kattn_count(5),
            self.kattn_count(6),
            self.hash()
        )
    }
}

/// What a passing compare saw (all nonzero).
#[derive(Debug, PartialEq, Eq)]
pub struct Seen {
    pub lines: usize,
    pub ak3: u64,
    pub wx3: u64,
    pub wx4: u64,
    pub wx1: u64,
    pub kattn: u64,
    pub kp2: u64,
    /// `k_av` runs in the wf and FWD5 attention path, not in the exp witness: reported, not required.
    pub kav: u64,
    pub proof_bytes: u64,
}

type Line = BTreeMap<String, String>;

fn parse(log: &str) -> Result<(Vec<Line>, u64), String> {
    let mut lines = Vec::new();
    let mut bytes = None;
    for l in log.lines() {
        if let Some(rest) = l.strip_prefix("[WIT-TSC1] ") {
            let m: Line = rest
                .split_whitespace()
                .filter_map(|kv| kv.split_once('='))
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect();
            lines.push(m);
        } else if let Some(rest) = l.strip_prefix("zkp_bytes:") {
            bytes = rest.trim().parse::<u64>().ok();
        }
    }
    if lines.is_empty() {
        return Err("no [WIT-TSC1] line (empty or wrong log)".into());
    }
    Ok((lines, bytes.ok_or("no zkp_bytes line")?))
}

/// The effective `ZKML_WIT_DEV` of a prove log (the `  C  ZKML_WIT_DEV=<v>` line).
fn mode_of(log: &str) -> Result<String, String> {
    let mut m: Option<String> = None;
    for l in log.lines() {
        if let Some(v) = l.trim().strip_prefix("C  ZKML_WIT_DEV=") {
            let v = v.trim().to_string();
            if m.as_ref().is_some_and(|o| *o != v) {
                return Err("log has 2 different ZKML_WIT_DEV lines".into());
            }
            m = Some(v);
        }
    }
    m.ok_or_else(|| "no effective ZKML_WIT_DEV line in the log".to_string())
}

fn num(l: &Line, k: &str) -> Result<u64, String> {
    l.get(k).ok_or_else(|| format!("field {k} missing"))?.parse::<u64>().map_err(|e| format!("field {k}: {e}"))
}

pub fn compare(a: &str, b: &str) -> Result<Seen, String> {
    compare_with(a, b, true)
}

/// A window's off-arm and on-arm proof files (M-X90 guard).
pub struct Window<'a> {
    pub off: &'a [u8],
    pub on: &'a [u8],
}

/// The same-window off/on proof byte compare: empty or any differing byte is a refusal.
pub fn off_on_bytes_equal(w: &Window, name: &str) -> Result<(), String> {
    if w.off.is_empty() || w.on.is_empty() {
        return Err(format!("M-X90: window {name} has an empty off or on proof"));
    }
    if w.off.len() != w.on.len() {
        return Err(format!("M-X90: window {name} off/on proof lengths differ, {} vs {}", w.off.len(), w.on.len()));
    }
    if let Some(i) = w.off.iter().zip(w.on).position(|(x, y)| x != y) {
        return Err(format!("M-X90: window {name} off/on proofs differ at byte {i}"));
    }
    Ok(())
}

pub fn compare_proof(a: &str, b: &str, wa: &Window, wb: &Window, row: &str) -> Result<(Seen, Vec<String>), String> {
    off_on_bytes_equal(wa, "a")?;
    off_on_bytes_equal(wb, "b")?;
    let s = compare_with(a, b, false)?;
    let (pa, pb) = (parse(a)?.1, parse(b)?.1);
    if pa != wa.on.len() as u64 || pb != wb.on.len() as u64 {
        return Err(format!("M-X90: zkp_bytes of a log differs from its on proof file, {pa}/{pb} vs {}/{}", wa.on.len(), wb.on.len()));
    }
    let notes = vec![
        format!("lengths a={pa} b={pb}"),
        "PG-4 raw length: NOT COMPARED (M-X90)".to_string(),
        format!("PG-4 (pg4_len.py b1, b2): NOT RUN, row {row} OPEN"),
    ];
    Ok((s, notes))
}

/// The pin file a prove log bound: its `S  ZKML_STMT_MANIFEST=<path>` line (1 value).
fn manifest_path_of(log: &str) -> Result<String, String> {
    let mut m: Option<String> = None;
    for l in log.lines() {
        let Some(rest) = l.trim().strip_prefix('S') else { continue };
        let Some(v) = rest.trim_start_matches('!').trim_start().strip_prefix("ZKML_STMT_MANIFEST=") else { continue };
        let v = v.split_whitespace().next().unwrap_or("").to_string();
        if v.is_empty() || v == "<unset>" {
            return Err("T-SC1: a log binds no ZKML_STMT_MANIFEST".into());
        }
        if m.as_ref().is_some_and(|o| *o != v) {
            return Err("T-SC1: a log has 2 different ZKML_STMT_MANIFEST lines".into());
        }
        m = Some(v);
    }
    m.ok_or_else(|| "T-SC1: no ZKML_STMT_MANIFEST line in a log".to_string())
}

/// 1 weight set of the pair: the manifest path its row bound and the manifest text.
pub struct WeightSet<'a> {
    pub path: &'a str,
    pub text: &'a str,
}

/// Refusal of a pair whose 2 rows name 1 weight set.
pub const SAME_WEIGHTS: &str = "T-SC1: the 2 rows name 1 weight set";

/// The 64-hex value of `key` in a manifest (`key=value` lines, the first one wins).
fn manifest_hex(text: &str, key: &str) -> Result<String, String> {
    let v = text
        .lines()
        .find_map(|l| l.split_once('=').filter(|(k, _)| k.trim() == key).map(|(_, v)| v.trim().to_ascii_lowercase()))
        .ok_or_else(|| format!("T-SC1: a manifest has no {key}= line"))?;
    if v.len() != 64 || !v.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("T-SC1: a manifest {key} is not 64 hex digits"));
    }
    Ok(v)
}

/// The pair has 2 weight sets: each log binds its own manifest, and the 2 manifests name
/// different files (`zkll_sha256`) of different weights (`weights_sha256`). Prints no digest.
pub fn weights_differ(a_log: &str, b_log: &str, wa: &WeightSet, wb: &WeightSet) -> Result<(), String> {
    for (log, w, side) in [(a_log, wa, "a"), (b_log, wb, "b")] {
        if manifest_path_of(log)? != w.path {
            return Err(format!("T-SC1: log {side} binds another manifest than the one given for it"));
        }
    }
    let same_file = manifest_hex(wa.text, "zkll_sha256")? == manifest_hex(wb.text, "zkll_sha256")?;
    let same_weights = manifest_hex(wa.text, "weights_sha256")? == manifest_hex(wb.text, "weights_sha256")?;
    if same_file || same_weights {
        return Err(format!("{SAME_WEIGHTS} (zkll_sha256 equal: {same_file}; weights_sha256 equal: {same_weights})"));
    }
    Ok(())
}

/// Refusal of a pair whose declared ledger fracs differ at the input: the launch
/// lists may then differ by a declared value (leak list row 5), so T-SC1 says nothing.
pub const DECLARED_LEDGERS_DIFFER: &str = "T-SC1 precondition: the declared ledgers differ at the input";

/// The declared data-fixed ledger fracs a prove log prints, in log order: `mlp.normed` and
/// `mlp.normed_op` ('[OPERAND-EDGE] mlp normed'), `mlp.h_lo` and `mlp.h_op` ('[SKEL] B1 mlp.h
/// staged'). The requant order row `avn` is not printed: not covered.
fn declared_ledger(log: &str) -> Vec<(&'static str, u64)> {
    let num_after = |l: &str, key: &str| -> Option<u64> {
        let r = l.split(key).nth(1)?;
        r.trim_start().split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
    };
    let mut v = Vec::new();
    for l in log.lines() {
        if l.starts_with("[OPERAND-EDGE] mlp normed") {
            if let (Some(n), Some(o)) = (num_after(l, "normed_frac "), num_after(l, "op_frac ")) {
                v.push(("mlp.normed", n));
                v.push(("mlp.normed_op", o));
            }
        } else if l.starts_with("[SKEL] B1 mlp.h staged:") {
            if let (Some(lo), Some(f)) = (num_after(l, " F_lo "), num_after(l, " F ")) {
                v.push(("mlp.h_lo", lo));
                v.push(("mlp.h_op", f));
            }
        }
    }
    v
}

/// The named precondition of a 2-weight-set pair: both logs print the same nonempty list of
/// declared ledger fracs. Returns the count compared.
pub fn ledgers_equal(a: &str, b: &str) -> Result<usize, String> {
    let (la, lb) = (declared_ledger(a), declared_ledger(b));
    if la.is_empty() || lb.is_empty() {
        return Err(format!("{DECLARED_LEDGERS_DIFFER}: a log prints no declared ledger line ({} vs {} values)", la.len(), lb.len()));
    }
    if la != lb {
        let d: Vec<String> = la.iter().zip(&lb).filter(|(x, y)| x != y).map(|(x, y)| format!("{} {} vs {}", x.0, x.1, y.1)).collect();
        return Err(format!("{DECLARED_LEDGERS_DIFFER} ({} vs {} values; {})", la.len(), lb.len(), d.join(", ")));
    }
    Ok(la.len())
}

/// [`compare_proof`] for the private pair of 2 weight sets: [`weights_differ`], then the
/// precondition [`ledgers_equal`], then the FULL launch lists, then the window byte guard.
pub fn compare_pair(a: &str, b: &str, wa: &Window, wb: &Window, row: &str, ma: &WeightSet, mb: &WeightSet) -> Result<(Seen, Vec<String>), String> {
    weights_differ(a, b, ma, mb)?;
    let nl = ledgers_equal(a, b)?;
    let lists = compare_with(a, b, false)?;
    let (s, mut notes) = compare_proof(a, b, wa, wb, row).map_err(|e| format!("the launch lists are equal ({lists:?}); then {e}"))?;
    notes.push("weights: 2 sets (zkll_sha256 and weights_sha256 differ; each log binds its manifest)".to_string());
    notes.push(format!("declared ledgers: {nl} values equal (avn not printed: not covered)"));
    Ok((s, notes))
}

fn compare_with(a: &str, b: &str, same_len: bool) -> Result<Seen, String> {
    let ((la, pa), (lb, pb)) = (parse(a)?, parse(b)?);
    let (ma, mb) = (mode_of(a)?, mode_of(b)?);
    if ma != mb {
        return Err(format!("T-SC1: ZKML_WIT_DEV differs between the logs, {ma} vs {mb}"));
    }
    let kattn_mode = ma == "2";
    if la.len() != lb.len() {
        return Err(format!("PG-4: line counts differ, {} vs {}", la.len(), lb.len()));
    }
    if same_len && pa != pb {
        return Err(format!("PG-4: proof lengths differ, {pa} vs {pb}"));
    }
    let mut s = Seen { lines: la.len(), ak3: 0, wx3: 0, wx4: 0, wx1: 0, kattn: 0, kp2: 0, kav: 0, proof_bytes: pa };
    for (i, (x, y)) in la.iter().zip(&lb).enumerate() {
        for k in ["ak3_launches", "wx_launches", "wx3", "wx4", "wx1", "kattn_launches", "kp2", "kav"] {
            let (u, v) = (num(x, k)?, num(y, k)?);
            if u != v {
                return Err(format!("T-SC1: line {i} field {k} differs, {u} vs {v}"));
            }
        }
        if x.get("hash") != y.get("hash") || x.get("hash").is_none() {
            return Err(format!("T-SC1: line {i} hash differs or is missing"));
        }
        s.ak3 += num(x, "ak3_launches")?;
        s.wx3 += num(x, "wx3")?;
        s.wx4 += num(x, "wx4")?;
        s.wx1 += num(x, "wx1")?;
        s.kattn += num(x, "kattn_launches")?;
        s.kp2 += num(x, "kp2")?;
        s.kav += num(x, "kav")?;
    }
    let mut req = vec![("ak3", s.ak3), ("wx3 (k_slots)", s.wx3), ("wx4 (k_e)", s.wx4), ("kattn", s.kattn), ("kp2 (k_pass2)", s.kp2)];
    if !kattn_mode {
        req.push(("wx1 (k_score)", s.wx1));
    }
    for (n, v) in req {
        if v == 0 {
            return Err(format!("zero {n} launches in both logs: the compare saw nothing"));
        }
    }
    if kattn_mode && s.wx1 != 0 {
        return Err(format!("mode 2 (K-ATTN) must launch no k_score, saw wx1={}", s.wx1));
    }
    Ok(s)
}
