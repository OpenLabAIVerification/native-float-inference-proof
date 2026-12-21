use super::cast_table::CodeRow;
use super::field::{canon, embed, ChallengeField, B, P};
use ark_ff::{Field, One, Zero};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

pub type Masks<C> = BTreeMap<String, C>;
pub type Res<T> = Result<T, Refusal>;

/// A named refusal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal(pub &'static str);

pub const R_SHAPE: &str = "T39b ref: wire shape";
pub const R_ROUND_SUM: &str = "T39b ref: round sum differs from the claim";
pub const R_ROOT_IDENT: &str = "T39b ref: unit root cross product differs";
pub const R_ROOT_ZERO: &str = "T39b ref: unit root denominator is zero";
pub const R_Z_ZERO: &str = "T39b ref: stripped coordinate is zero";
pub const R_CLOSING: &str = "T39b ref: closing identity differs";
pub const R_RANGE: &str = "T39b ref: range identity differs";
pub const R_TAIL: &str = "T39b ref: 2 atoms of 1 product share a tail round";
pub const R_READ_ONCE: &str = "T39b ref: mask cell read count differs";

fn refuse<T>(n: &'static str) -> Res<T> {
    Err(Refusal(n))
}

// ------------------------------------------------------------ small helpers

pub fn fe<C: ChallengeField>(v: u64) -> C {
    C::from_base(B::from(v))
}

pub fn pow2<C: ChallengeField>(k: usize) -> C {
    let mut a = C::one();
    for _ in 0..k {
        a = a + a;
    }
    a
}

pub fn inv_pow2<C: ChallengeField>(k: usize) -> C {
    pow2::<C>(k).inverse().expect("2^k is a unit")
}

pub fn eq1<C: ChallengeField>(a: C, b: C) -> C {
    a * b + (C::one() - a) * (C::one() - b)
}

pub fn eq_table<C: ChallengeField>(z: &[C]) -> Vec<C> {
    let mut t = vec![C::one()];
    for &zi in z {
        let mut n = Vec::with_capacity(2 * t.len());
        n.extend(t.iter().map(|&v| v * (C::one() - zi)));
        n.extend(t.iter().map(|&v| v * zi));
        t = n;
    }
    t
}

pub fn eq_bits<C: ChallengeField>(z: &[C], bits: u64) -> C {
    let mut a = C::one();
    for (i, &zi) in z.iter().enumerate() {
        a *= if (bits >> i) & 1 == 1 { zi } else { C::one() - zi };
    }
    a
}

pub fn fold_lo<C: ChallengeField>(v: &[C], r: C) -> Vec<C> {
    (0..v.len() / 2).map(|i| v[2 * i] + r * (v[2 * i + 1] - v[2 * i])).collect()
}

pub fn mle_at<C: ChallengeField>(v: &[C], z: &[C]) -> C {
    assert_eq!(v.len(), 1usize << z.len(), "mle_at length");
    let mut cur = v.to_vec();
    for &r in z {
        cur = fold_lo(&cur, r);
    }
    cur[0]
}

/// `sum_i 2^i z_i`, the MLE of the identity table.
pub fn id_mle2<C: ChallengeField>(z: &[C]) -> C {
    let mut acc = C::zero();
    let mut w = C::one();
    for &zi in z {
        acc += w * zi;
        w = w + w;
    }
    acc
}

pub fn poly_eval<C: ChallengeField>(cf: &[C], x: C) -> C {
    cf.iter().rev().fold(C::zero(), |a, &c| a * x + c)
}

pub fn lagrange<C: ChallengeField>(ys: &[C], r: C) -> C {
    let n = ys.len();
    let mut acc = C::zero();
    for i in 0..n {
        let mut num = C::one();
        let mut den: i128 = 1;
        for j in 0..n {
            if j != i {
                num *= r - fe::<C>(j as u64);
                den *= i as i128 - j as i128;
            }
        }
        acc += ys[i] * num * embed::<C>(den).inverse().expect("small unit");
    }
    acc
}

pub fn clog2(n: usize) -> usize {
    let mut k = 0;
    while (1usize << k) < n {
        k += 1;
    }
    k
}

/// SplitMix64.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// A canonical base cell (rejection below `p`).
    pub fn cell(&mut self) -> u64 {
        loop {
            let v = self.next_u64();
            if v < P {
                return v;
            }
        }
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
    pub fn ext<C: ChallengeField>(&mut self) -> C {
        let cs: Vec<B> = (0..C::DEGREE).map(|_| B::from(self.cell())).collect();
        C::from_coords(&cs).expect("DEGREE coordinates")
    }
    pub fn ext_nz<C: ChallengeField>(&mut self) -> C {
        loop {
            let v = self.ext::<C>();
            if !v.is_zero() {
                return v;
            }
        }
    }
}

/// The challenge tape: `draw` gives a fresh non-zero element and logs it.
#[derive(Clone, Debug)]
pub struct Tape {
    rng: Rng,
    pub log: Vec<(String, Vec<u64>)>,
}

impl Tape {
    pub fn new(seed: u64) -> Self {
        Tape { rng: Rng::new(seed ^ 0x7A39_B4C0_FFEE_0001), log: vec![] }
    }
    pub fn draw<C: ChallengeField>(&mut self, label: &str) -> C {
        let v = self.rng.ext_nz::<C>();
        self.log.push((label.to_string(), v.coords().into_iter().map(canon).collect()));
        v
    }
}

pub struct Kat(Sha256);

impl Kat {
    pub fn new(domain: &str) -> Self {
        let mut k = Kat(Sha256::new());
        k.label("t39b-ref-kat/v1");
        k.label(domain);
        k
    }
    pub fn label(&mut self, l: &str) {
        self.0.update((l.len() as u64).to_le_bytes());
        self.0.update(l.as_bytes());
    }
    pub fn u64(&mut self, v: u64) {
        self.0.update(v.to_le_bytes());
    }
    pub fn c<C: ChallengeField>(&mut self, v: &C) {
        let mut buf = vec![0u8; 8 * C::DEGREE];
        v.write_le(&mut buf);
        self.0.update(&buf);
    }
    pub fn cs<C: ChallengeField>(&mut self, vs: &[C]) {
        self.u64(vs.len() as u64);
        for v in vs {
            self.c(v);
        }
    }
    pub fn tape(&mut self, t: &Tape) {
        self.u64(t.log.len() as u64);
        for (l, cs) in &t.log {
            self.label(l);
            for &c in cs {
                self.u64(c);
            }
        }
    }
    pub fn masks<C: ChallengeField>(&mut self, m: &Masks<C>) {
        self.u64(m.len() as u64);
        for (k, v) in m {
            self.label(k);
            self.c(v);
        }
    }
    pub fn hex(self) -> String {
        let d = self.0.finalize();
        d.as_slice().iter().map(|b| format!("{b:02x}")).collect()
    }
}

// ------------------------------------------------------------ closings

/// `sum coef * mask[key] = value` (a linear claim on mask cells).
#[derive(Clone, Debug)]
pub struct Closing<C> {
    pub name: String,
    pub terms: Vec<(String, C)>,
    pub value: C,
}

pub fn closing_holds<C: ChallengeField>(c: &Closing<C>, store: &Masks<C>) -> bool {
    let mut acc = C::zero();
    for (k, coef) in &c.terms {
        match store.get(k) {
            Some(&m) => acc += *coef * m,
            None => return false,
        }
    }
    acc == c.value
}

/// Index of the first closing that fails, else `None`.
pub fn first_failing<C: ChallengeField>(cs: &[Closing<C>], store: &Masks<C>) -> Option<usize> {
    cs.iter().position(|c| !closing_holds(c, store))
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReadReport {
    pub missing: Vec<String>,
    pub unread: Vec<String>,
    pub over: Vec<(String, usize)>,
    pub under: Vec<(String, usize)>,
}

impl ReadReport {
    pub fn clean(&self) -> bool {
        self.missing.is_empty() && self.unread.is_empty() && self.over.is_empty() && self.under.is_empty()
    }
}

/// Read-once census: every cell once, the blind `c` twice.
pub fn read_report<C: ChallengeField>(cs: &[Closing<C>], store: &Masks<C>, allow_unread: &[String]) -> ReadReport {
    let mut cnt: BTreeMap<&str, usize> = BTreeMap::new();
    for c in cs {
        for (k, _) in &c.terms {
            *cnt.entry(k.as_str()).or_insert(0) += 1;
        }
    }
    let mut r = ReadReport::default();
    for (k, &n) in &cnt {
        if !store.contains_key(*k) {
            r.missing.push(k.to_string());
        } else {
            let want = if *k == "c" { 2 } else { 1 };
            if n > want {
                r.over.push((k.to_string(), n));
            } else if n < want {
                r.under.push((k.to_string(), n));
            }
        }
    }
    for k in store.keys() {
        if !cnt.contains_key(k.as_str()) && !allow_unread.contains(k) {
            r.unread.push(k.clone());
        }
    }
    r
}

// ------------------------------------------------------------ Part 1b: RangeTab

/// Blocks `(width, offset)` of region 1 for the width set `widths`.
pub fn rt_blocks(rt: u32, widths: &[u32]) -> Vec<(u32, u64)> {
    let mut w: Vec<u32> = widths.iter().copied().filter(|&b| b < rt).collect();
    w.sort_unstable();
    w.dedup();
    w.reverse();
    let mut off: u64 = 0;
    let mut out = vec![];
    for b in w {
        let a = 1u64 << b;
        off = off.div_ceil(a) * a;
        out.push((b, off));
        off += a;
    }
    out
}

/// The end of the last block (the start of the trailing gap).
pub fn rt_end(blocks: &[(u32, u64)]) -> u64 {
    blocks.last().map_or(0, |&(b, off)| off + (1u64 << b))
}

/// Entry `j` as `(value, tag)`.
pub fn rt_entry(rt: u32, blocks: &[(u32, u64)], j: u64) -> (u64, u32) {
    let half = 1u64 << rt;
    if j < half {
        return (j, rt);
    }
    let r = j - half;
    for &(b, off) in blocks {
        if r >= off && r < off + (1u64 << b) {
            return (r - off, b);
        }
    }
    (0, rt)
}

/// Table index of `(v, b)`, `None` when the table has no such entry.
pub fn rt_index(rt: u32, blocks: &[(u32, u64)], v: u64, b: u32) -> Option<u64> {
    if b == rt {
        return (v < (1u64 << rt)).then_some(v);
    }
    let &(_, off) = blocks.iter().find(|&&(bb, _)| bb == b)?;
    (v < (1u64 << b)).then_some((1u64 << rt) + off + v)
}

/// `sum_j eq(z, j) (v_j + mu tag_j)` by direct summation (`rt + 1` coords).
pub fn rt_mle_direct<C: ChallengeField>(rt: u32, widths: &[u32], mu: C, z: &[C]) -> C {
    assert_eq!(z.len(), rt as usize + 1);
    let blocks = rt_blocks(rt, widths);
    let h = z.len() / 2;
    let lo = eq_table(&z[..h]);
    let hi = eq_table(&z[h..]);
    let mut acc = C::zero();
    for j in 0..(1u64 << (rt + 1)) {
        let (v, t) = rt_entry(rt, &blocks, j);
        let w = lo[(j as usize) & ((1 << h) - 1)] * hi[(j >> h) as usize];
        acc += w * (fe::<C>(v) + mu * fe::<C>(t as u64));
    }
    acc
}

/// `sum_{x < 2^b} eq(z, a + x)` for `a` a multiple of `2^b`.
fn aligned_mass<C: ChallengeField>(z: &[C], a: u64, b: u32) -> C {
    eq_bits(&z[b as usize..], a >> b)
}

/// `sum_{r in [lo, hi)} eq(z, r)` by the greedy dyadic cover.
pub fn interval_mass<C: ChallengeField>(z: &[C], lo: u64, hi: u64) -> C {
    let mut acc = C::zero();
    let mut cur = lo;
    while cur < hi {
        let mut b = 0usize;
        while b < z.len() && (cur == 0 || cur.trailing_zeros() as usize > b) && cur + (1u64 << (b + 1)) <= hi {
            b += 1;
        }
        acc += aligned_mass(z, cur, b as u32);
        cur += 1u64 << b;
    }
    acc
}

/// The closed form: region 0 identity, region 1 blocks plus gap masses.
pub fn rt_mle_closed<C: ChallengeField>(rt: u32, widths: &[u32], mu: C, z: &[C]) -> C {
    assert_eq!(z.len(), rt as usize + 1);
    let zl = &z[..rt as usize];
    let top = z[rt as usize];
    let blocks = rt_blocks(rt, widths);
    let tag_rt = mu * fe::<C>(rt as u64);
    let r0 = id_mle2(zl) + tag_rt;
    let mut r1 = C::zero();
    let mut cur = 0u64;
    let mut gap = C::zero();
    for &(b, off) in &blocks {
        r1 += aligned_mass(zl, off, b) * (id_mle2(&zl[..b as usize]) + mu * fe::<C>(b as u64));
        if off > cur {
            gap += interval_mass(zl, cur, off);
        }
        cur = off + (1u64 << b);
    }
    if cur < (1u64 << rt) {
        gap += interval_mass(zl, cur, 1u64 << rt);
    }
    r1 += tag_rt * gap;
    (C::one() - top) * r0 + top * r1
}

// ------------------------------------------------------------ Part 1a: levels

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rel {
    Frac,
    RagA,
    RagB,
}

impl Rel {
    pub fn slots(self) -> usize {
        match self {
            Rel::Frac => 4,
            _ => 3,
        }
    }
    pub fn eval<C: ChallengeField>(self, lam: C, s: &[C]) -> C {
        match self {
            Rel::Frac => s[0] * s[3] + s[2] * s[1] + lam * s[1] * s[3],
            Rel::RagA => (s[0] + lam * s[1]) * s[2],
            Rel::RagB => s[0] + s[2] * s[1] + lam * s[1],
        }
    }
}

pub fn ks(pfx: &str, i: usize, e: usize) -> String {
    format!("{pfx}/s{i}.{e}")
}
pub fn km(pfx: &str, t: usize) -> String {
    format!("{pfx}/m{t}")
}

#[derive(Clone, Debug)]
pub struct PrevTerm<C> {
    pub key: String,
    pub coef: C,
    pub is_q: bool,
}

#[derive(Clone, Debug)]
pub struct LevelMasks<C> {
    pub s: Vec<Vec<C>>,
    pub m: Vec<C>,
}

pub fn level_masks<C: ChallengeField>(rng: &mut Rng, j: usize, ns: usize) -> LevelMasks<C> {
    let s = (0..j).map(|i| (0..if i + 1 == j { 5 } else { 4 }).map(|_| rng.ext::<C>()).collect()).collect();
    let m = (0..ns).map(|_| rng.ext::<C>()).collect();
    LevelMasks { s, m }
}

pub fn put_level_masks<C: ChallengeField>(store: &mut Masks<C>, pfx: &str, m: &LevelMasks<C>) {
    for (i, s) in m.s.iter().enumerate() {
        for (e, &v) in s.iter().enumerate() {
            store.insert(ks(pfx, i, e), v);
        }
    }
    for (t, &v) in m.m.iter().enumerate() {
        store.insert(km(pfx, t), v);
    }
}

#[derive(Clone, Debug)]
pub struct LevelWire<C> {
    pub mu_t: C,
    pub rounds: Vec<Vec<C>>,
    pub children: Vec<C>,
}

#[derive(Clone, Debug)]
pub struct LevelOut<C> {
    pub y: Vec<C>,
    pub kap: C,
    pub children: Vec<C>,
    pub closing: Closing<C>,
}

fn level_closing<C: ChallengeField>(
    pfx: &str,
    prev: &[PrevTerm<C>],
    lam: C,
    eps: C,
    y: &[C],
    sigma: C,
) -> Closing<C> {
    let mut terms = vec![];
    for t in prev {
        let q = if t.is_q { lam } else { C::one() };
        terms.push((t.key.clone(), eps * t.coef * q));
    }
    for (i, &r) in y.iter().enumerate() {
        let n = if i + 1 == y.len() { 5 } else { 4 };
        let mut pw = C::one();
        for e in 0..n {
            terms.push((ks(pfx, i, e), pw));
            pw *= r;
        }
    }
    Closing { name: format!("{pfx}/level"), terms, value: sigma }
}

/// One masked level, honest prover (eq-stripped rounds, raised last round).
#[allow(clippy::too_many_arguments)]
pub fn prove_level<C: ChallengeField>(
    pfx: &str,
    rel: Rel,
    z: &[C],
    kids: &[Vec<C>],
    p_in: C,
    q_in: C,
    prev: &[PrevTerm<C>],
    store: &Masks<C>,
    masks: &LevelMasks<C>,
    tape: &mut Tape,
) -> (LevelWire<C>, LevelOut<C>) {
    let j = z.len();
    let ns = rel.slots();
    assert!(j >= 1 && kids.len() == ns && kids.iter().all(|k| k.len() == 1 << j));
    let one = C::one();
    let lam = tape.draw::<C>("ft/lam");
    let s0 = |i: usize| masks.s[i][0];
    let s1 = |i: usize| masks.s[i].iter().fold(C::zero(), |a, &b| a + b);
    let mu_t = (0..j).fold(C::zero(), |a, i| a + (one - z[i]) * s0(i) + z[i] * s1(i));
    let eps = tape.draw::<C>("msc/eps");
    let mut kprime = C::zero();
    for t in prev {
        let q = if t.is_q { lam } else { one };
        kprime += t.coef * store[&t.key] * q;
    }
    kprime *= eps;
    let mut cur: Vec<Vec<C>> = kids.to_vec();
    let mut sprev = C::zero();
    let mut ys = vec![];
    let mut rounds = vec![];
    let mut v = C::zero();
    for i in 0..j {
        let last = i + 1 == j;
        let eqt = eq_table(&z[i + 1..]);
        let tail = (i + 1..j).fold(C::zero(), |a, l| a + (one - z[l]) * s0(l) + z[l] * s1(l));
        let npts = if last { 5 } else { 4 };
        let mut hv = vec![];
        for x in 0..npts {
            let xe = fe::<C>(x as u64);
            let mut hs = C::zero();
            for (y, &ew) in eqt.iter().enumerate() {
                let slots: Vec<C> = (0..ns)
                    .map(|s| {
                        let (a, b) = (cur[s][2 * y], cur[s][2 * y + 1]);
                        let lin = a + xe * (b - a);
                        if last { lin + xe * (one - xe) * masks.m[s] } else { lin }
                    })
                    .collect();
                hs += ew * rel.eval(lam, &slots);
            }
            hv.push(eps * hs + poly_eval(&masks.s[i], xe) + sprev + tail + kprime);
        }
        let mut sent = vec![hv[0], hv[2], hv[3]];
        if last {
            sent.push(hv[4]);
        }
        rounds.push(sent);
        let r = tape.draw::<C>("sc/ch");
        sprev += poly_eval(&masks.s[i], r);
        v = lagrange(&hv, r);
        cur = cur.iter().map(|c| fold_lo(c, r)).collect();
        ys.push(r);
    }
    let rl = ys[j - 1];
    let kap = rl * (one - rl);
    let children: Vec<C> = (0..ns).map(|s| cur[s][0] + kap * masks.m[s]).collect();
    let sigma = v - eps * rel.eval(lam, &children);
    let closing = level_closing(pfx, prev, lam, eps, &ys, sigma);
    (
        LevelWire { mu_t, rounds, children: children.clone() },
        LevelOut { y: ys, kap, children, closing },
    )
}

/// Verifier replay of one masked level.
pub fn verify_level<C: ChallengeField>(
    pfx: &str,
    rel: Rel,
    z: &[C],
    p_in: C,
    q_in: C,
    prev: &[PrevTerm<C>],
    w: &LevelWire<C>,
    tape: &mut Tape,
) -> Res<LevelOut<C>> {
    let j = z.len();
    let ns = rel.slots();
    if j == 0 || w.rounds.len() != j || w.children.len() != ns {
        return refuse(R_SHAPE);
    }
    for (i, r) in w.rounds.iter().enumerate() {
        if r.len() != if i + 1 == j { 4 } else { 3 } {
            return refuse(R_SHAPE);
        }
    }
    let one = C::one();
    let lam = tape.draw::<C>("ft/lam");
    let eps = tape.draw::<C>("msc/eps");
    let mut chat = eps * (p_in + lam * q_in) + w.mu_t;
    let mut y = vec![];
    for i in 0..j {
        if z[i].is_zero() {
            return refuse(R_Z_ZERO);
        }
        let h = &w.rounds[i];
        let g1 = (chat - (one - z[i]) * h[0]) * z[i].inverse().expect("non-zero");
        let mut ev = vec![h[0], g1, h[1], h[2]];
        if i + 1 == j {
            ev.push(h[3]);
        }
        let r = tape.draw::<C>("sc/ch");
        chat = lagrange(&ev, r);
        y.push(r);
    }
    let rl = y[j - 1];
    let kap = rl * (one - rl);
    let sigma = chat - eps * rel.eval(lam, &w.children);
    let closing = level_closing(pfx, prev, lam, eps, &y, sigma);
    Ok(LevelOut { y, kap, children: w.children.clone(), closing })
}

// ------------------------------------------------------------ Part 1a: the pair

pub type Layer<C> = (Vec<C>, Vec<C>);

pub fn frac_add<C: ChallengeField>(a: (C, C), b: (C, C)) -> (C, C) {
    (a.0 * b.1 + b.0 * a.1, a.1 * b.1)
}

/// The layers `1..=dd+1` of the fraction tree over a leaf layer.
fn layers_of<C: ChallengeField>(leaf: Layer<C>, dd: usize) -> Vec<Layer<C>> {
    let mut ls: Vec<Layer<C>> = vec![(vec![], vec![]); dd + 2];
    ls[dd + 1] = leaf;
    for m in (1..=dd).rev() {
        let (mut p, mut q) = (vec![], vec![]);
        for y in 0..(1usize << m) {
            let f = frac_add(
                (ls[m + 1].0[2 * y], ls[m + 1].1[2 * y]),
                (ls[m + 1].0[2 * y + 1], ls[m + 1].1[2 * y + 1]),
            );
            p.push(f.0);
            q.push(f.1);
        }
        ls[m] = (p, q);
    }
    ls
}

fn group_leaf<C: ChallengeField>(d: usize, trees: &[Layer<C>]) -> (Layer<C>, usize) {
    let k = clog2(trees.len());
    let dd = d + k;
    let size = 1usize << (dd + 1);
    let mut p = vec![C::zero(); size];
    let mut q = vec![C::one(); size];
    for (t, (tp, tq)) in trees.iter().enumerate() {
        for x in 0..(1usize << d) {
            p[(t << d) | x] = tp[x];
            q[(t << d) | x] = tq[x];
        }
    }
    ((p, q), dd)
}

#[derive(Clone, Debug)]
pub struct GroupWire<C> {
    pub split: Option<LevelWire<C>>,
    pub deep: Vec<LevelWire<C>>,
}

#[derive(Clone, Debug)]
pub struct SideProof<C> {
    pub rag_a: LevelWire<C>,
    pub rag_b: LevelWire<C>,
    pub groups: Vec<GroupWire<C>>,
}

#[derive(Clone, Debug)]
struct Cur<C> {
    z: Vec<C>,
    p: C,
    q: C,
    prev: Vec<PrevTerm<C>>,
}

fn prev_pair<C: ChallengeField>(pfx: &str, t0: usize, coef: C) -> [PrevTerm<C>; 2] {
    [
        PrevTerm { key: km(pfx, t0), coef, is_q: false },
        PrevTerm { key: km(pfx, t0 + 1), coef, is_q: true },
    ]
}

struct SideRun<C> {
    proof: SideProof<C>,
    root: (C, C),
    pq: (C, C),
}

#[allow(clippy::too_many_arguments)]
fn prove_side<C: ChallengeField>(
    side: &str,
    layers: &[Vec<Layer<C>>],
    c: C,
    d: C,
    rng: &mut Rng,
    store: &mut Masks<C>,
    tape: &mut Tape,
    root_override: Option<(C, C)>,
) -> SideRun<C> {
    let g_n = layers.len();
    let (one, zero) = (C::one(), C::zero());
    let mut rest: Vec<Layer<C>> = vec![(vec![], vec![]); g_n];
    rest[g_n - 1] = layers[g_n - 1][1].clone();
    for g in (0..g_n - 1).rev() {
        let (mut rp, mut rq) = (vec![], vec![]);
        for y in 0..2 {
            let f = frac_add(
                (layers[g][1].0[y], layers[g][1].1[y]),
                (rest[g + 1].0[y], rest[g + 1].1[y]),
            );
            rp.push(f.0);
            rq.push(f.1);
        }
        rest[g] = (rp, rq);
    }
    let a = rest[0].clone();
    let pq = (a.0[0], a.1[0]);
    let bp = vec![a.0[0] + c * a.1[0], a.0[1]];
    let bq = a.1.clone();
    let up = [bp[0] * d, bp[1]];
    let uq = [bq[0] * d, bq[1]];
    let root = root_override.unwrap_or((up[0], uq[0]));
    let zeta = tape.draw::<C>("ft/stack");
    let p_in = (one - zeta) * root.0 + zeta * up[1];
    let q_in = (one - zeta) * root.1 + zeta * uq[1];
    let pa = format!("{side}/ra");
    let ma = level_masks::<C>(rng, 1, 3);
    put_level_masks(store, &pa, &ma);
    let (wa, oa) = prove_level(
        &pa,
        Rel::RagA,
        &[zeta],
        &[bp.clone(), bq.clone(), vec![d, one]],
        p_in,
        q_in,
        &[],
        store,
        &ma,
        tape,
    );
    let pb = format!("{side}/rb");
    let mb = level_masks::<C>(rng, 1, 3);
    put_level_masks(store, &pb, &mb);
    let prev_b = prev_pair(&pa, 0, oa.kap);
    let (wb, ob) = prove_level(
        &pb,
        Rel::RagB,
        &oa.y,
        &[a.0.clone(), a.1.clone(), vec![c, zero]],
        oa.children[0],
        oa.children[1],
        &prev_b,
        store,
        &mb,
        tape,
    );
    let mut cur = Cur {
        z: ob.y.clone(),
        p: ob.children[0],
        q: ob.children[1],
        prev: prev_pair(&pb, 0, ob.kap).to_vec(),
    };
    let mut gws = vec![];
    for g in 0..g_n {
        let dd = layers[g].len() - 2;
        let mut split = None;
        let start;
        if g + 1 < g_n {
            let ps = format!("{side}/g{g}/sp");
            let msk = level_masks::<C>(rng, 1, 4);
            put_level_masks(store, &ps, &msk);
            let kids = [
                layers[g][1].0.clone(),
                layers[g][1].1.clone(),
                rest[g + 1].0.clone(),
                rest[g + 1].1.clone(),
            ];
            let (w, o) = prove_level(&ps, Rel::Frac, &cur.z, &kids, cur.p, cur.q, &cur.prev, store, &msk, tape);
            split = Some(w);
            start = Cur { z: o.y.clone(), p: o.children[0], q: o.children[1], prev: prev_pair(&ps, 0, o.kap).to_vec() };
            cur = Cur { z: o.y.clone(), p: o.children[2], q: o.children[3], prev: prev_pair(&ps, 2, o.kap).to_vec() };
        } else {
            start = cur.clone();
        }
        let mut st = start;
        let mut deep = vec![];
        for m in 0..dd {
            let pl = format!("{side}/g{g}/l{m}");
            let child = &layers[g][m + 2];
            let np = 1usize << (m + 1);
            let kids = vec![
                (0..np).map(|y| child.0[2 * y]).collect::<Vec<C>>(),
                (0..np).map(|y| child.1[2 * y]).collect::<Vec<C>>(),
                (0..np).map(|y| child.0[2 * y + 1]).collect::<Vec<C>>(),
                (0..np).map(|y| child.1[2 * y + 1]).collect::<Vec<C>>(),
            ];
            let msk = level_masks::<C>(rng, m + 1, 4);
            put_level_masks(store, &pl, &msk);
            let (w, o) = prove_level(&pl, Rel::Frac, &st.z, &kids, st.p, st.q, &st.prev, store, &msk, tape);
            let xi = tape.draw::<C>("ft/layer");
            st = next_cur(&pl, &o, xi);
            deep.push(w);
        }
        gws.push(GroupWire { split, deep });
    }
    SideRun { proof: SideProof { rag_a: wa, rag_b: wb, groups: gws }, root, pq }
}

fn next_cur<C: ChallengeField>(pl: &str, o: &LevelOut<C>, xi: C) -> Cur<C> {
    let one = C::one();
    let (a0, b0, a1, b1) = (o.children[0], o.children[1], o.children[2], o.children[3]);
    let mut z = vec![xi];
    z.extend(o.y.iter().copied());
    let mut prev = prev_pair(pl, 0, o.kap * (one - xi)).to_vec();
    prev.extend(prev_pair(pl, 2, o.kap * xi));
    Cur { z, p: a0 + xi * (a1 - a0), q: b0 + xi * (b1 - b0), prev }
}

#[derive(Clone, Debug)]
pub struct GroupEnd<C> {
    pub z: Vec<C>,
    pub p: C,
    pub q: C,
    pub prev: Vec<PrevTerm<C>>,
}

fn verify_side<C: ChallengeField>(
    side: &str,
    dkey: &str,
    depths: &[usize],
    root: (C, C),
    sp: &SideProof<C>,
    tape: &mut Tape,
    cl: &mut Vec<Closing<C>>,
) -> Res<Vec<GroupEnd<C>>> {
    let g_n = depths.len();
    if sp.groups.len() != g_n || g_n == 0 {
        return refuse(R_SHAPE);
    }
    let one = C::one();
    let zeta = tape.draw::<C>("ft/stack");
    let p_in = (one - zeta) * root.0;
    let q_in = (one - zeta) * root.1 + zeta;
    let pa = format!("{side}/ra");
    let oa = verify_level(&pa, Rel::RagA, &[zeta], p_in, q_in, &[], &sp.rag_a, tape)?;
    cl.push(oa.closing.clone());
    cl.push(Closing {
        name: format!("{side}/blind-d"),
        terms: vec![(dkey.to_string(), one - oa.y[0]), (km(&pa, 2), oa.kap)],
        value: oa.children[2] - oa.y[0],
    });
    let pb = format!("{side}/rb");
    let prev_b = prev_pair(&pa, 0, oa.kap);
    let ob = verify_level(&pb, Rel::RagB, &oa.y, oa.children[0], oa.children[1], &prev_b, &sp.rag_b, tape)?;
    cl.push(ob.closing.clone());
    cl.push(Closing {
        name: format!("{side}/blind-c"),
        terms: vec![("c".to_string(), one - ob.y[0]), (km(&pb, 2), ob.kap)],
        value: ob.children[2],
    });
    let mut cur = Cur {
        z: ob.y.clone(),
        p: ob.children[0],
        q: ob.children[1],
        prev: prev_pair(&pb, 0, ob.kap).to_vec(),
    };
    let mut ends = vec![];
    for g in 0..g_n {
        let gw = &sp.groups[g];
        if gw.split.is_some() != (g + 1 < g_n) || gw.deep.len() != depths[g] {
            return refuse(R_SHAPE);
        }
        let start;
        if let Some(sw) = &gw.split {
            let ps = format!("{side}/g{g}/sp");
            let o = verify_level(&ps, Rel::Frac, &cur.z, cur.p, cur.q, &cur.prev, sw, tape)?;
            cl.push(o.closing.clone());
            start = Cur { z: o.y.clone(), p: o.children[0], q: o.children[1], prev: prev_pair(&ps, 0, o.kap).to_vec() };
            cur = Cur { z: o.y.clone(), p: o.children[2], q: o.children[3], prev: prev_pair(&ps, 2, o.kap).to_vec() };
        } else {
            start = cur.clone();
        }
        let mut st = start;
        for (m, lw) in gw.deep.iter().enumerate() {
            let pl = format!("{side}/g{g}/l{m}");
            let o = verify_level(&pl, Rel::Frac, &st.z, st.p, st.q, &st.prev, lw, tape)?;
            cl.push(o.closing.clone());
            let xi = tape.draw::<C>("ft/layer");
            st = next_cur(&pl, &o, xi);
        }
        ends.push(GroupEnd { z: st.z, p: st.p, q: st.q, prev: st.prev });
    }
    Ok(ends)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TabKind {
    /// RangeTab: `rt` and the width set `W'`.
    Range { rt: u32, widths: Vec<u32> },
    /// Identity table over `depth` variables (code tables).
    Ident { depth: usize },
}

impl TabKind {
    pub fn depth(&self) -> usize {
        match self {
            TabKind::Range { rt, .. } => *rt as usize + 1,
            TabKind::Ident { depth } => *depth,
        }
    }
    pub fn val_mle<C: ChallengeField>(&self, mu: C, z: &[C]) -> C {
        match self {
            TabKind::Range { rt, widths } => rt_mle_closed(*rt, widths, mu, z),
            TabKind::Ident { .. } => id_mle2(z),
        }
    }
    pub fn val_at<C: ChallengeField>(&self, mu: C, j: u64) -> C {
        match self {
            TabKind::Range { rt, widths } => {
                let (v, t) = rt_entry(*rt, &rt_blocks(*rt, widths), j);
                fe::<C>(v) + mu * fe::<C>(t as u64)
            }
            TabKind::Ident { .. } => fe::<C>(j),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sink {
    Column,
    Consumer,
}

#[derive(Clone, Debug)]
pub struct GroupPublic {
    pub d: usize,
    pub tags: Vec<u32>,
    pub sink: Sink,
}

impl GroupPublic {
    pub fn k(&self) -> usize {
        clog2(self.tags.len())
    }
    pub fn dd(&self) -> usize {
        self.d + self.k()
    }
}

#[derive(Clone, Debug)]
pub struct PairPublic<C> {
    pub gamma: C,
    pub mu: C,
    pub tab: TabKind,
    pub groups: Vec<GroupPublic>,
}

#[derive(Clone, Debug)]
pub struct TreeData<C> {
    pub p: Vec<C>,
    pub code: Vec<u64>,
}

#[derive(Clone, Debug)]
pub struct PairWitness<C> {
    pub groups: Vec<Vec<TreeData<C>>>,
    pub tab_p: Vec<C>,
}

/// The pushforward table multiplicities; `unmatched` counts witness cells
/// that have no table entry (a forger cannot count them).
pub fn honest_tab_p<C: ChallengeField>(pubi: &PairPublic<C>, groups: &[Vec<TreeData<C>>]) -> (Vec<C>, usize) {
    let mut tp = vec![C::zero(); 1usize << pubi.tab.depth()];
    let mut unmatched = 0;
    for (g, trees) in groups.iter().enumerate() {
        for (t, tr) in trees.iter().enumerate() {
            for (x, &code) in tr.code.iter().enumerate() {
                let idx = match &pubi.tab {
                    TabKind::Range { rt, widths } => rt_index(*rt, &rt_blocks(*rt, widths), code, pubi.groups[g].tags[t]),
                    TabKind::Ident { depth } => (code < (1u64 << depth)).then_some(code),
                };
                match idx {
                    Some(i) => tp[i as usize] += tr.p[x],
                    None => unmatched += 1,
                }
            }
        }
    }
    (tp, unmatched)
}

pub fn build_witness<C: ChallengeField>(pubi: &PairPublic<C>, groups: Vec<Vec<TreeData<C>>>) -> PairWitness<C> {
    let (tab_p, _) = honest_tab_p(pubi, &groups);
    PairWitness { groups, tab_p }
}

#[derive(Clone, Debug)]
pub struct PairProof<C> {
    pub roots_w: (C, C),
    pub roots_t: (C, C),
    pub w: SideProof<C>,
    pub t: SideProof<C>,
}

pub struct PairRun<C> {
    pub proof: PairProof<C>,
    pub store: Masks<C>,
    /// `(P, Q)` of the witness side and of the table side (unblinded).
    pub pq_w: (C, C),
    pub pq_t: (C, C),
}

/// Honest prover of the masked pair; `root_override` lets a forger lie.
pub fn prove_pair<C: ChallengeField>(
    pubi: &PairPublic<C>,
    wit: &PairWitness<C>,
    rng: &mut Rng,
    tape: &mut Tape,
    root_override: Option<[(C, C); 2]>,
) -> PairRun<C> {
    let mut wl: Vec<Vec<Layer<C>>> = vec![];
    for (g, gp) in pubi.groups.iter().enumerate() {
        let trees: Vec<Layer<C>> = wit.groups[g]
            .iter()
            .enumerate()
            .map(|(t, td)| {
                let tag = fe::<C>(gp.tags[t] as u64);
                let q = td.code.iter().map(|&c| pubi.gamma - pubi.mu * tag - fe::<C>(c)).collect();
                (td.p.clone(), q)
            })
            .collect();
        let (leaf, dd) = group_leaf(gp.d, &trees);
        wl.push(layers_of(leaf, dd));
    }
    let td = pubi.tab.depth();
    let tq: Vec<C> = (0..(1u64 << td)).map(|j| pubi.gamma - pubi.tab.val_at(pubi.mu, j)).collect();
    let (tleaf, tdd) = group_leaf(td, &[(wit.tab_p.clone(), tq)]);
    let tl = vec![layers_of(tleaf, tdd)];
    let mut store = Masks::new();
    let c = rng.ext_nz::<C>();
    let dw = rng.ext_nz::<C>();
    let dt = rng.ext_nz::<C>();
    store.insert("c".into(), c);
    store.insert("d.W".into(), dw);
    store.insert("d.T".into(), dt);
    let (ow, ot) = match root_override {
        Some([a, b]) => (Some(a), Some(b)),
        None => (None, None),
    };
    let w = prove_side("W", &wl, c, dw, rng, &mut store, tape, ow);
    let t = prove_side("T", &tl, c, dt, rng, &mut store, tape, ot);
    PairRun {
        proof: PairProof { roots_w: w.root, roots_t: t.root, w: w.proof, t: t.proof },
        store,
        pq_w: w.pq,
        pq_t: t.pq,
    }
}

/// What the verifier asks of the committed columns and public weights.
pub trait Oracle<C> {
    fn wit_p(&self, g: usize, t: usize, z: &[C]) -> C;
    fn wit_col(&self, g: usize, t: usize, z: &[C]) -> C;
    fn tab_p(&self, z: &[C]) -> C;
}

pub struct HonestOracle<'a, C> {
    pub w: &'a PairWitness<C>,
}

impl<C: ChallengeField> Oracle<C> for HonestOracle<'_, C> {
    fn wit_p(&self, g: usize, t: usize, z: &[C]) -> C {
        mle_at(&self.w.groups[g][t].p, z)
    }
    fn wit_col(&self, g: usize, t: usize, z: &[C]) -> C {
        let v: Vec<C> = self.w.groups[g][t].code.iter().map(|&c| fe::<C>(c)).collect();
        mle_at(&v, z)
    }
    fn tab_p(&self, z: &[C]) -> C {
        mle_at(&self.w.tab_p, z)
    }
}

#[derive(Clone, Debug)]
pub struct ConsumerClaim<C> {
    pub g: usize,
    pub z_end: Vec<C>,
    pub q_hat: C,
    pub q_prev: Vec<PrevTerm<C>>,
}

#[derive(Clone, Debug)]
pub struct PairOut<C> {
    pub closings: Vec<Closing<C>>,
    pub consumers: Vec<ConsumerClaim<C>>,
}

fn split_prev<C: Clone>(prev: &[PrevTerm<C>]) -> (Vec<(String, C)>, Vec<(String, C)>) {
    let p = prev.iter().filter(|t| !t.is_q).map(|t| (t.key.clone(), t.coef.clone())).collect();
    let q = prev.iter().filter(|t| t.is_q).map(|t| (t.key.clone(), t.coef.clone())).collect();
    (p, q)
}

pub fn verify_pair<C: ChallengeField>(
    pubi: &PairPublic<C>,
    proof: &PairProof<C>,
    oracle: &dyn Oracle<C>,
    tape: &mut Tape,
) -> Res<PairOut<C>> {
    let (pw, qw) = proof.roots_w;
    let (pt, qt) = proof.roots_t;
    if qw.is_zero() || qt.is_zero() {
        return refuse(R_ROOT_ZERO);
    }
    if pw * qt != pt * qw {
        return refuse(R_ROOT_IDENT);
    }
    let one = C::one();
    let mut cl = vec![];
    let depths: Vec<usize> = pubi.groups.iter().map(|g| g.dd()).collect();
    let ends_w = verify_side("W", "d.W", &depths, proof.roots_w, &proof.w, tape, &mut cl)?;
    let ends_t = verify_side("T", "d.T", &[pubi.tab.depth()], proof.roots_t, &proof.t, tape, &mut cl)?;
    let mut consumers = vec![];
    for (g, gp) in pubi.groups.iter().enumerate() {
        let e = &ends_w[g];
        let (d, dd, k) = (gp.d, gp.dd(), gp.k());
        let (zl, zt, ztree) = (&e.z[..d], &e.z[d..dd], e.z[dd]);
        let ntr = gp.tags.len();
        let (mut p_true, mut q_true) = (C::zero(), C::zero());
        for t in 0..(1usize << k) {
            let w = eq_bits(zt, t as u64);
            if t < ntr {
                p_true += w * oracle.wit_p(g, t, zl);
                let tag = fe::<C>(gp.tags[t] as u64);
                q_true += w * (pubi.gamma - pubi.mu * tag - oracle.wit_col(g, t, zl));
            } else {
                q_true += w;
            }
        }
        p_true *= one - ztree;
        q_true = q_true * (one - ztree) + ztree;
        let (pp, qp) = split_prev(&e.prev);
        cl.push(Closing { name: format!("W/g{g}/leaf-p"), terms: pp, value: e.p - p_true });
        match gp.sink {
            Sink::Column => cl.push(Closing { name: format!("W/g{g}/leaf-q"), terms: qp, value: e.q - q_true }),
            Sink::Consumer => consumers.push(ConsumerClaim {
                g,
                z_end: e.z.clone(),
                q_hat: e.q,
                q_prev: e.prev.iter().filter(|t| t.is_q).cloned().collect(),
            }),
        }
    }
    let e = &ends_t[0];
    let td = pubi.tab.depth();
    let (zl, ztree) = (&e.z[..td], e.z[td]);
    let p_true = (one - ztree) * oracle.tab_p(zl);
    let q_true = (one - ztree) * (pubi.gamma - pubi.tab.val_mle(pubi.mu, zl)) + ztree;
    let (pp, qp) = split_prev(&e.prev);
    cl.push(Closing { name: "T/leaf-p".into(), terms: pp, value: e.p - p_true });
    cl.push(Closing { name: "T/leaf-q".into(), terms: qp, value: e.q - q_true });
    Ok(PairOut { closings: cl, consumers })
}

pub fn kat_level_wire<C: ChallengeField>(k: &mut Kat, w: &LevelWire<C>) {
    k.c(&w.mu_t);
    for r in &w.rounds {
        k.cs(r);
    }
    k.cs(&w.children);
}

pub fn kat_side<C: ChallengeField>(k: &mut Kat, s: &SideProof<C>) {
    kat_level_wire(k, &s.rag_a);
    kat_level_wire(k, &s.rag_b);
    for g in &s.groups {
        if let Some(sp) = &g.split {
            kat_level_wire(k, sp);
        }
        for d in &g.deep {
            kat_level_wire(k, d);
        }
    }
}

pub fn kat_pair<C: ChallengeField>(k: &mut Kat, p: &PairProof<C>) {
    k.cs(&[p.roots_w.0, p.roots_w.1, p.roots_t.0, p.roots_t.1]);
    kat_side(k, &p.w);
    kat_side(k, &p.t);
}

// ------------------------------------------------------------ Part 2: FULL

#[derive(Clone, Debug)]
pub struct Mono<C> {
    pub coef: C,
    pub w: Option<usize>,
    pub a: Option<usize>,
    pub b: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct FullPublic<C> {
    pub n: usize,
    pub wtabs: Vec<Vec<C>>,
    pub monos: Vec<Mono<C>>,
    /// Per atom: the round whose coordinate carries the raise (`None`: plain).
    pub tail: Vec<Option<usize>>,
}

/// The exact degree of every round polynomial.
pub fn exact_round_degs<C>(monos: &[Mono<C>], tail: &[Option<usize>], n: usize) -> Vec<usize> {
    (0..n)
        .map(|j| {
            let da = |a: &Option<usize>| match a {
                None => 0,
                Some(i) => 1 + usize::from(tail[*i] == Some(j)),
            };
            monos.iter().map(|m| usize::from(m.w.is_some()) + da(&m.a) + da(&m.b)).max().unwrap_or(1).max(1)
        })
        .collect()
}

/// 2 different atoms of 1 product may not share a tail round.
pub fn check_tail_rule<C>(monos: &[Mono<C>], tail: &[Option<usize>]) -> Res<()> {
    for m in monos {
        if let (Some(a), Some(b)) = (m.a, m.b) {
            if a != b && tail[a].is_some() && tail[a] == tail[b] {
                return refuse(R_TAIL);
            }
        }
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct FullMasks<C> {
    pub s: Vec<Vec<C>>,
    pub m: Vec<C>,
}

pub fn full_masks<C: ChallengeField>(rng: &mut Rng, degs: &[usize], nat: usize) -> FullMasks<C> {
    FullMasks {
        s: degs.iter().map(|&d| (0..=d).map(|_| rng.ext::<C>()).collect()).collect(),
        m: (0..nat).map(|_| rng.ext::<C>()).collect(),
    }
}

pub fn put_full_masks<C: ChallengeField>(store: &mut Masks<C>, pfx: &str, m: &FullMasks<C>, tail: &[Option<usize>]) {
    for (j, s) in m.s.iter().enumerate() {
        for (e, &v) in s.iter().enumerate() {
            store.insert(ks(pfx, j, e), v);
        }
    }
    for (a, &v) in m.m.iter().enumerate() {
        if tail[a].is_some() {
            store.insert(km(pfx, a), v);
        }
    }
}

#[derive(Clone, Debug)]
pub struct Recv<C> {
    pub coef: C,
    pub key: String,
}

#[derive(Clone, Debug)]
pub struct FullWire<C> {
    pub mu_t: C,
    pub rounds: Vec<Vec<C>>,
    pub hats: Vec<C>,
}

#[derive(Clone, Debug)]
pub struct FullInfo<C> {
    pub plain: C,
    pub off: C,
    pub claim: C,
    pub y: Vec<C>,
    pub kap: Vec<Option<C>>,
    pub sigma: C,
}

fn g_at<C: ChallengeField>(monos: &[Mono<C>], wv: &[C], av: &[C]) -> C {
    let mut acc = C::zero();
    for m in monos {
        let mut v = m.coef;
        if let Some(w) = m.w {
            v *= wv[w];
        }
        if let Some(a) = m.a {
            v *= av[a];
        }
        if let Some(b) = m.b {
            v *= av[b];
        }
        acc += v;
    }
    acc
}

/// Honest masked FULL prover: all `deg + 1` values per round.
#[allow(clippy::too_many_arguments)]
pub fn prove_full<C: ChallengeField>(
    pubf: &FullPublic<C>,
    atoms: &[Vec<C>],
    degs: &[usize],
    masks: &FullMasks<C>,
    recv: &[Recv<C>],
    store: &Masks<C>,
    claim_override: Option<C>,
    tape: &mut Tape,
) -> (FullWire<C>, FullInfo<C>) {
    let n = pubf.n;
    let nat = atoms.len();
    let one = C::one();
    let size = 1usize << n;
    let mut plain = C::zero();
    for x in 0..size {
        let wv: Vec<C> = pubf.wtabs.iter().map(|t| t[x]).collect();
        let av: Vec<C> = atoms.iter().map(|t| t[x]).collect();
        plain += g_at(&pubf.monos, &wv, &av);
    }
    let off = recv.iter().fold(C::zero(), |a, r| a + r.coef * store[&r.key]);
    let claim = claim_override.unwrap_or(plain + off);
    let s0 = |j: usize| masks.s[j][0];
    let s1 = |j: usize| masks.s[j].iter().fold(C::zero(), |a, &b| a + b);
    let mu_t = pow2::<C>(n - 1) * (0..n).fold(C::zero(), |a, j| a + s0(j) + s1(j));
    let eps = tape.draw::<C>("msc/eps");
    let mut cw = pubf.wtabs.clone();
    let mut ca: Vec<Vec<C>> = atoms.to_vec();
    let mut kap: Vec<Option<C>> = vec![None; nat];
    let mut sprev = C::zero();
    let mut rounds = vec![];
    let mut ys = vec![];
    let mut v = C::zero();
    for j in 0..n {
        let half = 1usize << (n - j - 1);
        let tail = (j + 1..n).fold(C::zero(), |a, i| a + s0(i) + s1(i));
        let ws = pow2::<C>(n - j - 1);
        let wt = if n - j >= 2 { pow2::<C>(n - j - 2) } else { C::zero() };
        let shift = off * inv_pow2::<C>(j + 1);
        let mut hs = vec![];
        for t in 0..=degs[j] {
            let te = fe::<C>(t as u64);
            let mut g = C::zero();
            for y in 0..half {
                let wv: Vec<C> = cw.iter().map(|tb| tb[2 * y] + te * (tb[2 * y + 1] - tb[2 * y])).collect();
                let av: Vec<C> = (0..nat)
                    .map(|a| {
                        let lin = ca[a][2 * y] + te * (ca[a][2 * y + 1] - ca[a][2 * y]);
                        match pubf.tail[a] {
                            Some(tj) if tj == j => lin + te * (one - te) * masks.m[a],
                            Some(tj) if tj < j => lin + kap[a].expect("bound") * masks.m[a],
                            _ => lin,
                        }
                    })
                    .collect();
                g += g_at(&pubf.monos, &wv, &av);
            }
            hs.push(eps * (g + shift) + ws * (sprev + poly_eval(&masks.s[j], te)) + wt * tail);
        }
        let r = tape.draw::<C>("sc/ch");
        v = lagrange(&hs, r);
        sprev += poly_eval(&masks.s[j], r);
        for a in 0..nat {
            if pubf.tail[a] == Some(j) {
                kap[a] = Some(r * (one - r));
            }
        }
        rounds.push(hs);
        cw = cw.iter().map(|t| fold_lo(t, r)).collect();
        ca = ca.iter().map(|t| fold_lo(t, r)).collect();
        ys.push(r);
    }
    let hats: Vec<C> = (0..nat)
        .map(|a| match kap[a] {
            Some(k) => ca[a][0] + k * masks.m[a],
            None => ca[a][0],
        })
        .collect();
    let wv: Vec<C> = cw.iter().map(|t| t[0]).collect();
    let phi = g_at(&pubf.monos, &wv, &hats);
    let sigma = v - eps * phi;
    (FullWire { mu_t, rounds, hats }, FullInfo { plain, off, claim, y: ys, kap, sigma })
}

#[derive(Clone, Debug)]
pub struct FullOut<C> {
    pub y: Vec<C>,
    pub kap: Vec<Option<C>>,
    pub hats: Vec<C>,
    pub closing: Closing<C>,
}

pub fn verify_full<C: ChallengeField>(
    pfx: &str,
    pubf: &FullPublic<C>,
    claim_pub: C,
    w: &FullWire<C>,
    recv: &[Recv<C>],
    tape: &mut Tape,
) -> Res<FullOut<C>> {
    let n = pubf.n;
    let nat = pubf.tail.len();
    let degs = exact_round_degs(&pubf.monos, &pubf.tail, n);
    if w.rounds.len() != n || w.hats.len() != nat {
        return refuse(R_SHAPE);
    }
    if w.rounds.iter().zip(&degs).any(|(r, &d)| r.len() != d + 1) {
        return refuse(R_SHAPE);
    }
    let one = C::one();
    let eps = tape.draw::<C>("msc/eps");
    let mut claim = eps * claim_pub + w.mu_t;
    let mut y = vec![];
    for h in &w.rounds {
        if h[0] + h[1] != claim {
            return refuse(R_ROUND_SUM);
        }
        let r = tape.draw::<C>("sc/ch");
        claim = lagrange(h, r);
        y.push(r);
    }
    let kap: Vec<Option<C>> = pubf
        .tail
        .iter()
        .map(|t| t.map(|j| y[j] * (one - y[j])))
        .collect();
    let wv: Vec<C> = pubf.wtabs.iter().map(|t| mle_at(t, &y)).collect();
    let phi = g_at(&pubf.monos, &wv, &w.hats);
    let sigma = claim - eps * phi;
    let mut terms = vec![];
    for (j, &r) in y.iter().enumerate() {
        let mut pw = one;
        for e in 0..=degs[j] {
            terms.push((ks(pfx, j, e), pw));
            pw *= r;
        }
    }
    let sc = eps * inv_pow2::<C>(n);
    for r in recv {
        terms.push((r.key.clone(), sc * r.coef));
    }
    Ok(FullOut {
        y,
        kap,
        hats: w.hats.clone(),
        closing: Closing { name: format!("{pfx}/full"), terms, value: sigma },
    })
}

/// `atom~(y) = hat - kappa m` for every raised atom, against the true atoms.
pub fn atom_closings<C: ChallengeField>(
    pfx: &str,
    out: &FullOut<C>,
    true_at: &dyn Fn(usize, &[C]) -> C,
) -> Vec<Closing<C>> {
    let mut v = vec![];
    for (a, k) in out.kap.iter().enumerate() {
        if let Some(k) = k {
            v.push(Closing {
                name: format!("{pfx}/atom{a}"),
                terms: vec![(km(pfx, a), *k)],
                value: out.hats[a] - true_at(a, &out.y),
            });
        }
    }
    v
}

pub fn kat_full<C: ChallengeField>(k: &mut Kat, w: &FullWire<C>) {
    k.c(&w.mu_t);
    for r in &w.rounds {
        k.cs(r);
    }
    k.cs(&w.hats);
}

// ------------------------------------------------------------ RLD toy group

pub const TOY_RT: u32 = 4;
const TOY_T: u64 = 1 << TOY_RT;
/// Atoms of 1 requant head: sigma, m_lo, m_hi, a_lo, b_lo, z, d, dh.
pub const RQ_ATOMS: usize = 8;
pub const RQ_TREES: usize = 6;
pub const CAST_ATOMS: usize = 3;
pub const CAST_TREES: usize = 4;
/// Tags of the 6 requant legs and of the 4 cast legs (leg width 6).
pub const RQ_TAGS: [u32; 6] = [4, 2, 4, 2, 4, 2];
pub const CAST_TAGS: [u32; 4] = [4, 2, 4, 2];

#[derive(Clone, Copy, Debug)]
pub struct RldCfg {
    pub seed: u64,
    pub n: usize,
    pub n_rq: usize,
    pub n_cast: usize,
}

#[derive(Clone, Debug)]
pub struct RldToy<C> {
    pub cfg: RldCfg,
    pub pubi: PairPublic<C>,
    pub wit: PairWitness<C>,
    pub atoms: Vec<Vec<C>>,
    pub pair: PairProof<C>,
    pub wire: FullWire<C>,
    pub store: Masks<C>,
}

fn rld_tails(cfg: &RldCfg) -> Vec<Option<usize>> {
    let mut t = vec![];
    for _ in 0..cfg.n_rq {
        t.extend([0, 0, 0, 0, 0, 1, 1, 1].map(Some));
    }
    for _ in 0..cfg.n_cast {
        t.extend([0, 0, 0].map(Some));
    }
    t
}

/// The public side of the group: weights, monomials, `S_pub` and the `K`
/// terms, from the consumer point `z_end` (the verifier derives all of it).
pub struct RldDerived<C> {
    pub public: FullPublic<C>,
    pub s_pub: C,
    pub k_terms: Vec<(usize, C)>,
    pub cs: Vec<C>,
}

pub fn rld_derive<C: ChallengeField>(cfg: &RldCfg, gp: &GroupPublic, gamma: C, mu: C, z_end: &[C]) -> RldDerived<C> {
    let (d, dd, k) = (gp.d, gp.dd(), gp.k());
    let (zl, zt, ztree) = (&z_end[..d], &z_end[d..dd], z_end[dd]);
    let one = C::one();
    let ntr = gp.tags.len();
    let cs: Vec<C> = (0..ntr).map(|s| (one - ztree) * eq_bits(zt, s as u64)).collect();
    let mut s_pub = ztree;
    for s in 0..ntr {
        s_pub += cs[s] * (gamma - mu * fe::<C>(gp.tags[s] as u64));
    }
    for s in ntr..(1usize << k) {
        s_pub += (one - ztree) * eq_bits(zt, s as u64);
    }
    let it = inv_pow2::<C>(TOY_RT as usize);
    let tf = fe::<C>(TOY_T);
    let mut monos: Vec<Mono<C>> = vec![];
    let mut push = |coef: C, a: Option<usize>, b: Option<usize>| monos.push(Mono { coef, w: Some(0), a, b });
    for r in 0..cfg.n_rq {
        let ab = r * RQ_ATOMS;
        let (sg, ml, mh, al, bl, z, dn, dh) =
            (ab, ab + 1, ab + 2, ab + 3, ab + 4, ab + 5, ab + 6, ab + 7);
        let tb = r * RQ_TREES;
        let a_poly: Vec<(C, Option<usize>, Option<usize>)> = vec![
            (one, Some(z), None),
            (-fe::<C>(2), Some(sg), Some(z)),
            (-one, Some(ml), Some(dn)),
            (-tf, Some(mh), Some(dn)),
            (one, Some(dn), None),
            (-one, None, None),
            (-one, Some(dh), None),
        ];
        let b_poly: Vec<(C, Option<usize>, Option<usize>)> = vec![
            (one, Some(dh), None),
            (one, Some(ml), Some(dn)),
            (tf, Some(mh), Some(dn)),
            (-one, Some(z), None),
            (fe::<C>(2), Some(sg), Some(z)),
        ];
        push(cs[tb], Some(ml), None);
        push(cs[tb + 1], Some(mh), None);
        push(cs[tb + 2], Some(al), None);
        for &(c0, a, b) in &a_poly {
            push(cs[tb + 3] * it * c0, a, b);
        }
        push(-cs[tb + 3] * it, Some(al), None);
        push(cs[tb + 4], Some(bl), None);
        for &(c0, a, b) in &b_poly {
            push(cs[tb + 5] * it * c0, a, b);
        }
        push(-cs[tb + 5] * it, Some(bl), None);
    }
    let mut k_terms = vec![];
    for c in 0..cfg.n_cast {
        let ab = cfg.n_rq * RQ_ATOMS + c * CAST_ATOMS;
        let (w, lo, hi) = (ab, ab + 1, ab + 2);
        let tb = cfg.n_rq * RQ_TREES + c * CAST_TREES;
        push(cs[tb + 1] * it, Some(w), None);
        push(-cs[tb + 1] * it, Some(lo), None);
        push(cs[tb + 3] * it, Some(hi), None);
        push(-cs[tb + 3] * it, Some(w), None);
        k_terms.push((tb, cs[tb] - it * cs[tb + 1]));
        k_terms.push((tb + 2, cs[tb + 2] - it * cs[tb + 3]));
    }
    let nat = cfg.n_rq * RQ_ATOMS + cfg.n_cast * CAST_ATOMS;
    let public = FullPublic { n: d, wtabs: vec![eq_table(zl)], monos, tail: rld_tails(cfg) };
    debug_assert_eq!(public.tail.len(), nat);
    RldDerived { public, s_pub, k_terms, cs }
}

fn rld_pair_public<C: ChallengeField>(cfg: &RldCfg, gamma: C, mu: C) -> PairPublic<C> {
    let mut tags = vec![];
    for _ in 0..cfg.n_rq {
        tags.extend(RQ_TAGS);
    }
    for _ in 0..cfg.n_cast {
        tags.extend(CAST_TAGS);
    }
    PairPublic {
        gamma,
        mu,
        tab: TabKind::Range { rt: TOY_RT, widths: vec![2] },
        groups: vec![
            GroupPublic { d: cfg.n, tags, sink: Sink::Consumer },
            GroupPublic { d: 3, tags: vec![4, 2], sink: Sink::Column },
        ],
    }
}

/// A planted forgery of the toy group.
#[derive(Clone, Copy, Debug)]
pub enum ToyForge {
    /// Replace 1 committed limb of a tree before the pair is proved.
    Limb { tree: usize, pos: usize, val: u64 },
    /// Add 1 to an atom cell after the pair, before the FULL proof.
    Atom { atom: usize, pos: usize },
}

/// Build an honest toy group: random valid units, pair proof, FULL proof.
pub fn rld_toy<C: ChallengeField>(cfg: RldCfg) -> RldToy<C> {
    rld_toy_forged(cfg, None)
}

pub fn rld_toy_forged<C: ChallengeField>(cfg: RldCfg, forge: Option<ToyForge>) -> RldToy<C> {
    let mut rng = Rng::new(cfg.seed);
    let size = 1usize << cfg.n;
    let ones = vec![C::one(); size];
    let mut atoms: Vec<Vec<C>> = vec![];
    let mut trees: Vec<TreeData<C>> = vec![];
    let mk = |code: Vec<u64>| TreeData { p: ones.clone(), code };
    for _ in 0..cfg.n_rq {
        let mut cols: Vec<Vec<C>> = vec![vec![]; RQ_ATOMS];
        let mut legs: Vec<Vec<u64>> = vec![vec![]; RQ_TREES];
        for _ in 0..size {
            let d = 2 + rng.below(39);
            let dh = d / 2;
            let m = rng.below(64);
            let lo_r = if m == 0 { 0 } else { d - 1 - dh };
            let r = rng.below(lo_r + dh + 1) as i64 - lo_r as i64;
            let absz = (m * d) as i64 + r;
            let neg = absz > 0 && rng.below(2) == 1;
            let a = (r + (d - 1 - dh) as i64) as u64;
            let b = (dh as i64 - r) as u64;
            let vals: [u64; 8] = [neg as u64, m & 15, m >> 4, a & 15, b & 15, 0, d, dh];
            for (i, v) in vals.iter().enumerate() {
                cols[i].push(if i == 5 { embed::<C>(sgn(neg, absz)) } else { fe::<C>(*v) });
            }
            let lg = [m & 15, m >> 4, a & 15, a >> 4, b & 15, b >> 4];
            for (i, v) in lg.iter().enumerate() {
                legs[i].push(*v);
            }
        }
        atoms.extend(cols);
        trees.extend(legs.into_iter().map(mk));
    }
    for _ in 0..cfg.n_cast {
        let (mut w, mut lo, mut hi) = (vec![], vec![], vec![]);
        let mut legs: Vec<Vec<u64>> = vec![vec![]; CAST_TREES];
        for _ in 0..size {
            let wv = 100 + rng.below(900);
            let (ul, uh) = (rng.below(64), rng.below(64));
            w.push(fe::<C>(wv));
            lo.push(fe::<C>(wv - ul));
            hi.push(fe::<C>(wv + uh));
            for (i, v) in [ul & 15, ul >> 4, uh & 15, uh >> 4].iter().enumerate() {
                legs[i].push(*v);
            }
        }
        atoms.extend([w, lo, hi]);
        trees.extend(legs.into_iter().map(mk));
    }
    let mut g1: Vec<TreeData<C>> = vec![];
    for t in 0..2 {
        let code = (0..8).map(|_| rng.below(if t == 0 { 16 } else { 4 })).collect();
        g1.push(TreeData { p: vec![C::one(); 8], code });
    }
    let gamma = rng.ext::<C>();
    let mu = rng.ext::<C>();
    let pubi = rld_pair_public(&cfg, gamma, mu);
    if let Some(ToyForge::Limb { tree, pos, val }) = forge {
        trees[tree].code[pos] = val;
    }
    let wit = build_witness(&pubi, vec![trees, g1]);
    let ts = cfg.seed ^ 0x51D3;
    let mut tape = Tape::new(ts);
    let run = prove_pair(&pubi, &wit, &mut rng, &mut tape, None);
    let mut store = run.store;
    let Ok(out) = verify_pair(&pubi, &run.proof, &HonestOracle { w: &wit }, &mut Tape::new(ts)) else {
        let wire = FullWire { mu_t: C::zero(), rounds: vec![], hats: vec![] };
        return RldToy { cfg, pubi, wit, atoms, pair: run.proof, wire, store };
    };
    if let Some(ToyForge::Atom { atom, pos }) = forge {
        atoms[atom][pos] += C::one();
    }
    let cc = &out.consumers[0];
    let der = rld_derive(&cfg, &pubi.groups[0], gamma, mu, &cc.z_end);
    let degs = exact_round_degs(&der.public.monos, &der.public.tail, cfg.n);
    let masks = full_masks::<C>(&mut rng, &degs, atoms.len());
    put_full_masks(&mut store, "rld", &masks, &der.public.tail);
    let recv: Vec<Recv<C>> = cc.q_prev.iter().map(|t| Recv { coef: -t.coef, key: t.key.clone() }).collect();
    let (wire, _) = prove_full(&der.public, &atoms, &degs, &masks, &recv, &store, None, &mut tape);
    RldToy { cfg, pubi, wit, atoms, pair: run.proof, wire, store }
}

#[derive(Clone, Debug)]
pub struct ToyVerdict {
    pub n_closings: usize,
    pub n_atom_closings: usize,
    pub degs: Vec<usize>,
    pub reads: ReadReport,
}

/// Full verification of a toy group; every stage by its refusal name.
pub fn rld_toy_verify<C: ChallengeField>(t: &RldToy<C>) -> Res<ToyVerdict> {
    let ts = t.cfg.seed ^ 0x51D3;
    let mut tape = Tape::new(ts);
    let out = verify_pair(&t.pubi, &t.pair, &HonestOracle { w: &t.wit }, &mut tape)?;
    let cc = out.consumers.first().ok_or(Refusal(R_SHAPE))?;
    let gp = &t.pubi.groups[0];
    let der = rld_derive(&t.cfg, gp, t.pubi.gamma, t.pubi.mu, &cc.z_end);
    let zl = &cc.z_end[..gp.d];
    let oracle = HonestOracle { w: &t.wit };
    let mut kk = C::zero();
    for (s, coef) in &der.k_terms {
        kk += *coef * oracle.wit_col(0, *s, zl);
    }
    let claim_pub = der.s_pub - kk - cc.q_hat;
    let recv: Vec<Recv<C>> = cc.q_prev.iter().map(|p| Recv { coef: -p.coef, key: p.key.clone() }).collect();
    check_tail_rule(&der.public.monos, &der.public.tail)?;
    let fo = verify_full("rld", &der.public, claim_pub, &t.wire, &recv, &mut tape)?;
    let atoms = &t.atoms;
    let ac = atom_closings("rld", &fo, &|a, y| mle_at(&atoms[a], y));
    let mut all = out.closings.clone();
    all.push(fo.closing.clone());
    let n_atom = ac.len();
    all.extend(ac);
    if first_failing(&all, &t.store).is_some() {
        return refuse(R_CLOSING);
    }
    let reads = read_report(&all, &t.store, &[]);
    if !reads.clean() {
        return refuse(R_READ_ONCE);
    }
    Ok(ToyVerdict {
        n_closings: all.len(),
        n_atom_closings: n_atom,
        degs: exact_round_degs(&der.public.monos, &der.public.tail, t.cfg.n),
        reads,
    })
}

/// `S_pub - Q - K = A` on a random point, by direct arrays (the identity of
/// the batched cast bodies), with `Q` from the leaf layer itself.
pub fn rld_group_identity<C: ChallengeField>(t: &RldToy<C>, seed: u64) -> (C, C) {
    let gp = &t.pubi.groups[0];
    let mut tp = Tape::new(seed);
    let z: Vec<C> = (0..=gp.dd()).map(|_| tp.draw::<C>("z")).collect();
    let der = rld_derive(&t.cfg, gp, t.pubi.gamma, t.pubi.mu, &z);
    let zl = &z[..gp.d];
    let ntr = gp.tags.len();
    let trees: Vec<Layer<C>> = (0..ntr)
        .map(|s| {
            let td = &t.wit.groups[0][s];
            let tag = fe::<C>(gp.tags[s] as u64);
            (td.p.clone(), td.code.iter().map(|&c| t.pubi.gamma - t.pubi.mu * tag - fe::<C>(c)).collect())
        })
        .collect();
    let (leaf, _) = group_leaf(gp.d, &trees);
    let q_direct = mle_at(&leaf.1, &z);
    let oracle = HonestOracle { w: &t.wit };
    let mut kk = C::zero();
    for (s, coef) in &der.k_terms {
        kk += *coef * oracle.wit_col(0, *s, zl);
    }
    let rhs = der.s_pub - q_direct - kk;
    let size = 1usize << t.cfg.n;
    let mut a = C::zero();
    for x in 0..size {
        let wv = [der.public.wtabs[0][x]];
        let av: Vec<C> = t.atoms.iter().map(|c| c[x]).collect();
        a += g_at(&der.public.monos, &wv, &av);
    }
    (rhs, a)
}

pub fn kat_rld_toy<C: ChallengeField>(cfg: RldCfg, name: &str) -> String {
    let t = rld_toy::<C>(cfg);
    let mut k = Kat::new(name);
    kat_pair(&mut k, &t.pair);
    kat_full(&mut k, &t.wire);
    k.masks(&t.store);
    k.hex()
}

// ------------------------------------------------------------ B1 and wo DS

fn sgn(neg: bool, v: i64) -> i128 {
    if neg { -(v as i128) } else { v as i128 }
}

fn mono<C: ChallengeField>(coef: C, w: Option<usize>, a: Option<usize>, b: Option<usize>) -> Mono<C> {
    Mono { coef, w, a, b }
}

/// The `mlp.h` B1 form: weights `e1`, `e2` and the 10 atoms of the cast DS.
/// The witness satisfies every constraint term, so only the free terms
/// (7 to 10) remain: the public claim is their plain sum.
pub struct B1Toy<C> {
    pub public: FullPublic<C>,
    pub atoms: Vec<Vec<C>>,
    pub lambdas: Vec<C>,
}

pub const B1_ATOM_NAMES: [&str; 10] = ["oh", "w", "sig", "v", "t", "l0", "l1", "l2", "ph", "pl"];

pub fn b1_toy<C: ChallengeField>(seed: u64, n_c: usize, n_b: usize) -> B1Toy<C> {
    let mut rng = Rng::new(seed);
    let n = n_c + n_b;
    let size = 1usize << n;
    let blk = 1usize << n_c;
    let zeta: Vec<C> = (0..n).map(|_| rng.ext::<C>()).collect();
    let e1 = eq_table(&zeta);
    let eh = eq_table(&zeta[n_c..]);
    let e2: Vec<C> = (0..size).map(|x| eh[x >> n_c]).collect();
    let mut at: Vec<Vec<C>> = vec![vec![C::zero(); size]; 10];
    for b in 0..(1usize << n_b) {
        let hot = rng.below(blk as u64) as usize;
        let sig = rng.below(2);
        let a = rng.below(1 << 20);
        let (t, l0) = (a / 224, a % 224);
        let v = embed::<C>(sgn(sig == 1, (a + 1) as i64));
        let wv: Vec<u64> = (0..blk).map(|_| rng.below(1 << 20)).collect();
        for x in 0..blk {
            let i = b * blk + x;
            at[0][i] = fe::<C>(u64::from(x == hot));
            at[1][i] = if x == hot { v } else { fe::<C>(wv[x]) };
            at[2][i] = fe::<C>(sig);
            at[3][i] = v;
            at[4][i] = fe::<C>(t);
            at[5][i] = fe::<C>(l0);
            at[8][i] = fe::<C>(rng.below(2));
            at[9][i] = fe::<C>(rng.below(2));
        }
    }
    let lambdas: Vec<C> = (0..11).map(|_| rng.ext::<C>()).collect();
    let l = &lambdas;
    let c = inv_pow2::<C>(n_c);
    let (oh, w, sig, v, t, l0, l1, l2, ph, pl) =
        (Some(0), Some(1), Some(2), Some(3), Some(4), Some(5), Some(6), Some(7), Some(8), Some(9));
    let (k24, k48, k224) = (pow2::<C>(24), pow2::<C>(48), fe::<C>(224));
    let (a1, a2) = (Some(0usize), Some(1usize));
    let two = fe::<C>(2);
    let monos = vec![
        mono(l[0], a1, oh, oh),
        mono(-l[0], a1, oh, None),
        mono(l[1], a2, oh, None),
        mono(-l[1] * c, a2, None, None),
        mono(l[2], a2, oh, w),
        mono(-l[2] * c, a2, v, None),
        mono(l[3] * c, a2, sig, sig),
        mono(-l[3] * c, a2, sig, None),
        mono(l[4] * c, a2, v, None),
        mono(-two * l[4] * c, a2, sig, v),
        mono(-k224 * l[4] * c, a2, t, None),
        mono(-l[4] * c, a2, None, None),
        mono(-l[4] * c, a2, l0, None),
        mono(-k24 * l[4] * c, a2, l1, None),
        mono(-k48 * l[4] * c, a2, l2, None),
        mono(l[5] * c, a2, ph, ph),
        mono(-l[5] * c, a2, ph, None),
        mono(l[6] * c, a2, pl, pl),
        mono(-l[6] * c, a2, pl, None),
        mono(l[7] * c, None, ph, None),
        mono(l[8] * c, None, ph, t),
        mono(l[9] * c, None, pl, None),
        mono(l[10] * c, None, pl, t),
    ];
    let m = n - 1;
    let tail = [m, m - 1, m - 2, m - 3, m, 0, 0, 0, m - 1, m - 2].map(Some).to_vec();
    B1Toy {
        public: FullPublic { n, wtabs: vec![e1, e2], monos, tail },
        atoms: at,
        lambdas,
    }
}

/// The F-1 `wo` unit: 6 raised finals (sg, mlo, mhi, alo, blo, z) and the
/// plain `d`, `dh`; 3 public weights `eq(zeta)`, `eq(tau)`, `eq(r_out)`.
pub struct WoToy<C> {
    pub public: FullPublic<C>,
    pub atoms: Vec<Vec<C>>,
}

pub fn wo_toy<C: ChallengeField>(seed: u64, n: usize) -> WoToy<C> {
    let mut rng = Rng::new(seed);
    let size = 1usize << n;
    let mut cols: Vec<Vec<C>> = vec![vec![]; RQ_ATOMS];
    for _ in 0..size {
        let d = 2 + rng.below(39);
        let dh = d / 2;
        let m = rng.below(64);
        let lo_r = if m == 0 { 0 } else { d - 1 - dh };
        let r = rng.below(lo_r + dh + 1) as i64 - lo_r as i64;
        let absz = (m * d) as i64 + r;
        let neg = absz > 0 && rng.below(2) == 1;
        let a = (r + (d - 1 - dh) as i64) as u64;
        let b = (dh as i64 - r) as u64;
        let vals: [u64; 8] = [neg as u64, m & 15, m >> 4, a & 15, b & 15, 0, d, dh];
        for (i, v) in vals.iter().enumerate() {
            cols[i].push(if i == 5 { embed::<C>(sgn(neg, absz)) } else { fe::<C>(*v) });
        }
    }
    let one = C::one();
    let zeta: Vec<C> = (0..n).map(|_| rng.ext::<C>()).collect();
    let tau: Vec<C> = (0..n).map(|_| rng.ext::<C>()).collect();
    let rout: Vec<C> = (0..n).map(|_| rng.ext::<C>()).collect();
    let (nu, eps) = (rng.ext::<C>(), rng.ext::<C>());
    let lam: Vec<C> = (0..6).map(|_| rng.ext::<C>()).collect();
    let (sg, ml, mh, al, bl, z, dn, dh) = (0, 1, 2, 3, 4, 5, 6, 7);
    let it = inv_pow2::<C>(TOY_RT as usize);
    let tf = fe::<C>(TOY_T);
    let w0 = Some(0usize);
    let mut ms: Vec<Mono<C>> = vec![];
    let s = |i: usize| Some(i);
    ms.push(mono(lam[0], w0, s(ml), None));
    ms.push(mono(lam[1], w0, s(mh), None));
    ms.push(mono(lam[2], w0, s(al), None));
    let a_poly = [
        (one, s(z), None),
        (-fe::<C>(2), s(sg), s(z)),
        (-one, s(ml), s(dn)),
        (-tf, s(mh), s(dn)),
        (one, s(dn), None),
        (-one, None, None),
        (-one, s(dh), None),
    ];
    for &(c0, a, b) in &a_poly {
        ms.push(mono(lam[3] * it * c0, w0, a, b));
    }
    ms.push(mono(-lam[3] * it, w0, s(al), None));
    ms.push(mono(lam[4], w0, s(bl), None));
    let b_poly = [
        (one, s(dh), None),
        (one, s(ml), s(dn)),
        (tf, s(mh), s(dn)),
        (-one, s(z), None),
        (fe::<C>(2), s(sg), s(z)),
    ];
    for &(c0, a, b) in &b_poly {
        ms.push(mono(lam[5] * it * c0, w0, a, b));
    }
    ms.push(mono(-lam[5] * it, w0, s(bl), None));
    let w1 = Some(1usize);
    ms.push(mono(nu, w1, s(sg), s(sg)));
    ms.push(mono(-nu, w1, s(sg), None));
    let w2 = Some(2usize);
    ms.push(mono(eps, w2, s(ml), None));
    ms.push(mono(eps * tf, w2, s(mh), None));
    ms.push(mono(-fe::<C>(2) * eps, w2, s(sg), s(ml)));
    ms.push(mono(-fe::<C>(2) * eps * tf, w2, s(sg), s(mh)));
    let tail = vec![Some(0), Some(1), Some(1), Some(0), Some(0), Some(1), None, None];
    WoToy {
        public: FullPublic { n, wtabs: vec![eq_table(&zeta), eq_table(&tau), eq_table(&rout)], monos: ms, tail },
        atoms: cols,
    }
}

/// Honest run of a plain FULL instance: wire, closings, verdict.
pub struct FullRun<C> {
    pub wire: FullWire<C>,
    pub store: Masks<C>,
    pub info: FullInfo<C>,
    pub claim: C,
}

pub fn full_run<C: ChallengeField>(
    public: &FullPublic<C>,
    atoms: &[Vec<C>],
    recv_keys: &[(C, &str)],
    claim_free: Option<C>,
    seed: u64,
) -> FullRun<C> {
    let mut rng = Rng::new(seed);
    let degs = exact_round_degs(&public.monos, &public.tail, public.n);
    let masks = full_masks::<C>(&mut rng, &degs, atoms.len());
    let mut store = Masks::new();
    put_full_masks(&mut store, "full", &masks, &public.tail);
    for (_, k) in recv_keys {
        store.insert(k.to_string(), rng.ext::<C>());
    }
    let recv: Vec<Recv<C>> = recv_keys.iter().map(|(c, k)| Recv { coef: *c, key: k.to_string() }).collect();
    let mut tape = Tape::new(seed ^ 0xF011);
    let (wire, info) = prove_full(public, atoms, &degs, &masks, &recv, &store, claim_free, &mut tape);
    let claim = info.claim;
    FullRun { wire, store, info, claim }
}

pub fn full_verify<C: ChallengeField>(
    public: &FullPublic<C>,
    atoms: &[Vec<C>],
    recv_keys: &[(C, &str)],
    run: &FullRun<C>,
    claim_pub: C,
    seed: u64,
) -> Res<usize> {
    let recv: Vec<Recv<C>> = recv_keys.iter().map(|(c, k)| Recv { coef: *c, key: k.to_string() }).collect();
    let mut tape = Tape::new(seed ^ 0xF011);
    let out = verify_full("full", public, claim_pub, &run.wire, &recv, &mut tape)?;
    let mut all = vec![out.closing.clone()];
    all.extend(atom_closings("full", &out, &|a, y| mle_at(&atoms[a], y)));
    if first_failing(&all, &run.store).is_some() {
        return refuse(R_CLOSING);
    }
    if !read_report(&all, &run.store, &[]).clean() {
        return refuse(R_READ_ONCE);
    }
    Ok(all.len())
}

// ------------------------------------------------------------ Part 3: Den

pub const DEN_TAGS: [u32; 3] = [1, 24, 7];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenLimbs {
    pub c: u64,
    pub ul: u64,
    pub utop: u64,
}

/// `D - 1 = c + 2 ul + 2^25 utop`, `D` in `[1, 2^32]`.
pub fn den_decompose(d: u64) -> Option<DenLimbs> {
    if d == 0 || d > (1u64 << 32) {
        return None;
    }
    let dm = d - 1;
    let u = dm >> 1;
    Some(DenLimbs { c: dm & 1, ul: u & ((1 << 24) - 1), utop: u >> 24 })
}

pub fn den_recompose(l: &DenLimbs) -> u128 {
    let u = l.ul as u128 + ((l.utop as u128) << 24);
    2 * u + l.c as u128 + 1
}

pub fn den_in_range(l: &DenLimbs) -> bool {
    l.c < (1 << DEN_TAGS[0]) && l.ul < (1 << DEN_TAGS[1]) && l.utop < (1 << DEN_TAGS[2])
}

/// `u = 2^31`, `c = 0`: the tag-7 limb overflows, `D = 2^32 + 1`.
pub fn den_forge_tag7() -> DenLimbs {
    DenLimbs { c: 0, ul: 0, utop: 1 << 7 }
}

/// `u = 2^31 - 1`, `c = 2`: the tag-1 limb overflows, `D = 2^32 + 1`.
pub fn den_forge_tag1() -> DenLimbs {
    DenLimbs { c: 2, ul: (1 << 24) - 1, utop: (1 << 7) - 1 }
}

/// Sparse LogUp at the real `RT`: `sum_w 1/(g - v - mu b)` against the
/// table cells that the multiplicities hit. `Ok` only when every witness
/// cell has a table entry (a forger cannot add a multiplicity elsewhere).
pub fn den_sparse_identity<C: ChallengeField>(rt: u32, widths: &[u32], cells: &[(u64, u32)], gamma: C, mu: C) -> bool {
    let blocks = rt_blocks(rt, widths);
    let mut lhs = C::zero();
    let mut mult: BTreeMap<u64, u64> = BTreeMap::new();
    for &(v, b) in cells {
        lhs += (gamma - fe::<C>(v) - mu * fe::<C>(b as u64)).inverse().expect("gamma off the table");
        if let Some(i) = rt_index(rt, &blocks, v, b) {
            *mult.entry(i).or_insert(0) += 1;
        }
    }
    let mut rhs = C::zero();
    for (&i, &m) in &mult {
        let (v, b) = rt_entry(rt, &blocks, i);
        rhs += fe::<C>(m) * (gamma - fe::<C>(v) - mu * fe::<C>(b as u64)).inverse().expect("gamma off the table");
    }
    lhs == rhs
}

pub fn den_cells(l: &DenLimbs) -> [(u64, u32); 3] {
    [(l.c, DEN_TAGS[0]), (l.ul, DEN_TAGS[1]), (l.utop, DEN_TAGS[2])]
}

/// The toy (`rt = 5`) scale of the Den trees: tags 1, rt, 3.
pub const DEN_TOY_RT: u32 = 5;
pub const DEN_TOY_TAGS: [u32; 3] = [1, 5, 3];

pub fn den_toy_decompose(d: u64) -> DenLimbs {
    let dm = d - 1;
    let u = dm >> 1;
    DenLimbs { c: dm & 1, ul: u & 31, utop: u >> 5 }
}

pub fn den_toy_recompose(l: &DenLimbs) -> u64 {
    2 * (l.ul + (l.utop << 5)) + l.c + 1
}

/// A pair with the 3 Den trees over 8 positions; `forge` swaps position 3.
pub fn den_toy_pair<C: ChallengeField>(
    seed: u64,
    forge: Option<DenLimbs>,
    tags: [u32; 3],
    widths: &[u32],
    with_den: bool,
) -> (PairPublic<C>, PairWitness<C>, PairRun<C>, Res<PairOut<C>>) {
    let mut rng = Rng::new(seed);
    let mut ds = vec![1u64, 64, 512, 2, 63, 65, 511, 100];
    ds[7] = 1 + rng.below(512);
    let mut limbs: Vec<DenLimbs> = ds.iter().map(|&d| den_toy_decompose(d)).collect();
    if let Some(f) = forge {
        limbs[3] = f;
    }
    let one = vec![C::one(); 8];
    let trees_all = [
        TreeData { p: one.clone(), code: limbs.iter().map(|l| l.c).collect() },
        TreeData { p: one.clone(), code: limbs.iter().map(|l| l.ul).collect() },
        TreeData { p: one.clone(), code: limbs.iter().map(|l| l.utop).collect() },
    ];
    let (use_tags, trees): (Vec<u32>, Vec<TreeData<C>>) = if with_den {
        (tags.to_vec(), trees_all.to_vec())
    } else {
        (vec![tags[1]], vec![trees_all[1].clone()])
    };
    let pubi = PairPublic {
        gamma: rng.ext::<C>(),
        mu: rng.ext::<C>(),
        tab: TabKind::Range { rt: DEN_TOY_RT, widths: widths.to_vec() },
        groups: vec![GroupPublic { d: 3, tags: use_tags, sink: Sink::Column }],
    };
    let wit = build_witness(&pubi, vec![trees]);
    let mut tape = Tape::new(seed ^ 0xDE17);
    let run = prove_pair(&pubi, &wit, &mut rng, &mut tape, None);
    let res = verify_pair(&pubi, &run.proof, &HonestOracle { w: &wit }, &mut Tape::new(seed ^ 0xDE17));
    (pubi, wit, run, res)
}

// ------------------------------------------------------------ Part 4: SinkG

pub const SINKG_SH: u32 = 23;
pub const SINKG_LIM_LOG: u32 = 33;
pub const NCODES: usize = 1 << 16;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GTab {
    pub sq0: Vec<u64>,
    pub sq1: Vec<u64>,
    pub big: Vec<u8>,
}

/// `G_tab` from the bf16 grid alone: live codes are `0` and the exponents
/// `113..=138` of either sign (`|X| < 2^33` at `f = fx = 21`); every other
/// code is `BIG` with `SQ0 = SQ1 = 0`.
pub fn g_tab_first_principles() -> GTab {
    let (mut sq0, mut sq1, mut big) = (vec![], vec![], vec![]);
    for k in 0..NCODES {
        let (e, m) = ((k >> 7) & 0xFF, (k & 0x7F) as u128);
        if k == 0 {
            sq0.push(0);
            sq1.push(0);
            big.push(0);
        } else if (113..=138).contains(&e) {
            let x = (128 + m) << (e - 113);
            let sq = x * x;
            sq0.push((sq & ((1u128 << SINKG_SH) - 1)) as u64);
            sq1.push((sq >> SINKG_SH) as u64);
            big.push(0);
        } else {
            sq0.push(0);
            sq1.push(0);
            big.push(1);
        }
    }
    GTab { sq0, sq1, big }
}

/// `G_tab` from the code table rows of the producing cast at `f = 21`.
pub fn g_tab_from_rows(rows: &[CodeRow]) -> GTab {
    let (mut sq0, mut sq1, mut big) = (vec![], vec![], vec![]);
    let lim = 1i128 << SINKG_LIM_LOG;
    for r in rows {
        let x = r.val as i128;
        if r.is_empty() || x.abs() >= lim {
            sq0.push(0);
            sq1.push(0);
            big.push(1);
        } else {
            let sq = (x * x) as u128;
            sq0.push((sq & ((1u128 << SINKG_SH) - 1)) as u64);
            sq1.push((sq >> SINKG_SH) as u64);
            big.push(0);
        }
    }
    GTab { sq0, sq1, big }
}

pub fn g_tab_digest(g: &GTab) -> String {
    let mut h = Sha256::new();
    for (i, v) in [&g.sq0, &g.sq1].iter().enumerate() {
        h.update([b's', b'q', b'0' + i as u8]);
        for &x in v.iter() {
            h.update(x.to_le_bytes());
        }
    }
    h.update(b"big");
    h.update(&g.big);
    h.finalize().as_slice().iter().map(|b| format!("{b:02x}")).collect()
}

/// `SQ0 + l1 SQ1 + l2 BIG` over every code.
pub fn g_by_code<C: ChallengeField>(g: &GTab, l1: C, l2: C) -> Vec<C> {
    (0..NCODES).map(|k| fe::<C>(g.sq0[k]) + l1 * fe::<C>(g.sq1[k]) + l2 * fe::<C>(g.big[k] as u64)).collect()
}

/// `Y(k) = sum_{x: code_x = k} eq(rho, x)`.
pub fn pushforward<C: ChallengeField>(codes: &[u16], rho: &[C]) -> Vec<C> {
    assert_eq!(codes.len(), 1usize << rho.len());
    let eqt = eq_table(rho);
    let mut y = vec![C::zero(); NCODES];
    for (x, &k) in codes.iter().enumerate() {
        y[k as usize] += eqt[x];
    }
    y
}

pub fn y_rho_is_pushforward<C: ChallengeField>(y: &[C], codes: &[u16], rho: &[C]) -> bool {
    y == pushforward(codes, rho).as_slice()
}

/// The 3 base columns `Y_j` with `Y = Y0 + X Y1 + X^2 Y2`.
pub fn y_columns<C: ChallengeField>(y: &[C]) -> Vec<Vec<C>> {
    (0..C::DEGREE)
        .map(|j| y.iter().map(|v| C::from_base(v.coords()[j])).collect())
        .collect()
}

pub fn sinkg_public<C: ChallengeField>(g: &GTab, l1: C, l2: C) -> FullPublic<C> {
    let monos = (0..C::DEGREE).map(|j| mono(C::basis(j), Some(0), Some(j), None)).collect();
    FullPublic {
        n: 16,
        wtabs: vec![g_by_code(g, l1, l2)],
        monos,
        tail: vec![Some(15); C::DEGREE],
    }
}

pub struct SinkRun<C> {
    pub public: FullPublic<C>,
    pub cols: Vec<Vec<C>>,
    pub wire: FullWire<C>,
    pub store: Masks<C>,
    pub a_g: C,
    pub kappa: C,
    pub rho: Vec<C>,
    pub l1: C,
    pub l2: C,
    pub plain: C,
}

/// The sink claim `G~(rho) + kappa m_G = a_g` as a 16-round masked IP over
/// the pushforward columns; `y_override` plants a forged `Y`.
pub fn sinkg_run<C: ChallengeField>(
    g: &GTab,
    codes: &[u16],
    seed: u64,
    y_override: Option<Vec<C>>,
) -> SinkRun<C> {
    let mut tape = Tape::new(seed);
    let l1 = tape.draw::<C>("n3t/lambda");
    let l2 = tape.draw::<C>("n3t/lambda");
    let n_rho = codes.len().trailing_zeros() as usize;
    let rho: Vec<C> = (0..n_rho).map(|_| tape.draw::<C>("n3/rho")).collect();
    let kappa = tape.draw::<C>("n3/kappa");
    let y_true = pushforward(codes, &rho);
    let y = y_override.clone().unwrap_or_else(|| y_true.clone());
    let cols = y_columns(&y);
    let public = sinkg_public(g, l1, l2);
    let mut rng = Rng::new(seed ^ 0x51);
    let degs = exact_round_degs(&public.monos, &public.tail, 16);
    let masks = full_masks::<C>(&mut rng, &degs, C::DEGREE);
    let mut store = Masks::new();
    put_full_masks(&mut store, "sinkg", &masks, &public.tail);
    store.insert("mG".into(), rng.ext::<C>());
    let recv = [Recv { coef: kappa, key: "mG".to_string() }];
    // the claim of a forged Y is still the true G~(rho) + kappa m_G
    let gt = &public.wtabs[0];
    let true_plain: C = y_true.iter().zip(gt).fold(C::zero(), |a, (&yy, &gg)| a + yy * gg);
    let claim = true_plain + kappa * store["mG"];
    let (wire, info) = prove_full(&public, &cols, &degs, &masks, &recv, &store, Some(claim), &mut tape);
    SinkRun { public, cols, wire, store, a_g: claim, kappa, rho, l1, l2, plain: info.plain }
}

/// Verifier of the sink IP: claim `a_g` with the receiver `kappa m_G`.
pub fn sinkg_verify<C: ChallengeField>(g: &GTab, r: &SinkRun<C>, true_cols: &[Vec<C>], seed: u64) -> Res<usize> {
    let mut tape = Tape::new(seed);
    let l1 = tape.draw::<C>("n3t/lambda");
    let l2 = tape.draw::<C>("n3t/lambda");
    let n_rho = r.rho.len();
    for _ in 0..n_rho {
        tape.draw::<C>("n3/rho");
    }
    let kappa = tape.draw::<C>("n3/kappa");
    let public = sinkg_public(g, l1, l2);
    let recv = [Recv { coef: kappa, key: "mG".to_string() }];
    let out = verify_full("sinkg", &public, r.a_g, &r.wire, &recv, &mut tape)?;
    let mut all = vec![out.closing.clone()];
    all.extend(atom_closings("sinkg", &out, &|a, y| mle_at(&true_cols[a], y)));
    if first_failing(&all, &r.store).is_some() {
        return refuse(R_CLOSING);
    }
    if !read_report(&all, &r.store, &[]).clean() {
        return refuse(R_READ_ONCE);
    }
    Ok(all.len())
}

/// A toy code column: `2^n` live bf16 codes (exponents 120..=135).
pub fn toy_codes(seed: u64, n: usize) -> Vec<u16> {
    let mut rng = Rng::new(seed);
    (0..(1usize << n))
        .map(|_| {
            let e = 120 + rng.below(16) as u16;
            let m = rng.below(128) as u16;
            let s = rng.below(2) as u16;
            (s << 15) | (e << 7) | m
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpKind {
    Fp8,
    Bf16,
}

pub struct CpToy<C> {
    pub pubi: PairPublic<C>,
    pub wit: PairWitness<C>,
    pub codes: Vec<u64>,
    pub beta: Vec<C>,
    pub pts: Vec<Vec<C>>,
}

/// CP8 (fp8 `YTab`, 2 weight families, 8-bit codes) and CP16 (bf16 `YTab`,
/// 3 families, the third is the `Y_rho` term): 1 group whose trees share the
/// code column; the table is the weighted pushforward `Y`.
pub fn cp_toy<C: ChallengeField>(seed: u64, n: usize, kind: CpKind) -> CpToy<C> {
    let mut rng = Rng::new(seed);
    let (depth, nt) = match kind {
        CpKind::Fp8 => (8usize, 2usize),
        CpKind::Bf16 => (16, 3),
    };
    let codes: Vec<u64> = match kind {
        CpKind::Fp8 => (0..(1usize << n)).map(|_| rng.below(256)).collect(),
        CpKind::Bf16 => toy_codes(seed ^ 0xC0DE, n).into_iter().map(u64::from).collect(),
    };
    let pts: Vec<Vec<C>> = (0..nt).map(|_| (0..n).map(|_| rng.ext::<C>()).collect()).collect();
    let beta: Vec<C> = (0..nt).map(|_| rng.ext::<C>()).collect();
    let trees: Vec<TreeData<C>> = (0..nt)
        .map(|i| TreeData {
            p: eq_table(&pts[i]).into_iter().map(|e| beta[i] * e).collect(),
            code: codes.clone(),
        })
        .collect();
    let pubi = PairPublic {
        gamma: rng.ext::<C>(),
        mu: rng.ext::<C>(),
        tab: TabKind::Ident { depth },
        groups: vec![GroupPublic { d: n, tags: vec![0; nt], sink: Sink::Column }],
    };
    let wit = build_witness(&pubi, vec![trees]);
    CpToy { pubi, wit, codes, beta, pts }
}
