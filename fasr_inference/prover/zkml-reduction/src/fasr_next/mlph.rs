use super::cast_table::{CodeTable, EMPTY, derive, r_bits};
use super::field::{B, ChallengeField, eq_eval, id_mle, table_mle};
use zkml_verifier::fasr_next::{
    CAST_FRAC_MAX, CAST_FRAC_MIN, CastQuantizer, GRID_OCP448, MLPH_TABLE_BITS, OPERAND_F,
    TIE_EVEN, TYPE_FP8, ZERO_Z1,
};

/// Rows per sub-table (fp8 codes).
const SUB: usize = 256;

/// The statement data of option (c) at 1 layer.
#[derive(Clone, Debug)]
pub struct MlpH {
    /// `lf.silu + 9 + lf.up`: the verifier's analytic frac (rule L6').
    pub h_an: u32,
    /// `log2(h_op_block)`: the in-block index is on the low `n_c` variables.
    pub n_c: u32,
    /// The P2 `global/hfracs` values, 1 per block, in block order.
    pub hfracs: Vec<u32>,
    /// The distinct `f_b`, ascending.
    pub fset: Vec<u32>,
    /// `j_b`: the position of `f_b` in `fset`.
    pub jb: Vec<u32>,
    /// Sub-table `j` at `fset[j]`; empty unless every `f_b` is in the domain.
    pub subs: Vec<CodeTable>,
}

/// The version-3 fp8 non-saturable quantizer at `f` (OCP448, EVEN, Z1).
pub fn ocp_nonsat(f: u32) -> CastQuantizer {
    CastQuantizer {
        ty: TYPE_FP8,
        grid: GRID_OCP448,
        tie: TIE_EVEN,
        zero: ZERO_Z1,
        f,
        saturable: 0,
    }
}

/// A column of the `mlp.h` table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Col {
    Val,
    Lo,
    Hi,
}

impl MlpH {
    /// Derive `Fset`, `j_b` and the sub-tables. `None` only if `h_an`
    /// overflows; domain faults are left to the screen, which names them.
    pub fn new(lf_silu: u32, lf_up: u32, n_c: u32, hfracs: Vec<u32>) -> Option<Self> {
        Self::with_operand_f(lf_silu, lf_up, OPERAND_F, n_c, hfracs)
    }

    /// [`Self::new`] with the data-driven operand frac of the `mlp.normed`
    /// edge (spec 10.18 (c0), v1.4.4): `operand_f <= 9`, 9 on the
    /// committed arm. `None` above 9 or on overflow.
    pub fn with_operand_f(lf_silu: u32, lf_up: u32, operand_f: u32, n_c: u32, hfracs: Vec<u32>) -> Option<Self> {
        if operand_f > OPERAND_F {
            return None;
        }
        let h_an = lf_silu.checked_add(operand_f)?.checked_add(lf_up)?;
        let mut fset = hfracs.clone();
        fset.sort_unstable();
        fset.dedup();
        let jb = hfracs
            .iter()
            .map(|f| fset.binary_search(f).map(|j| j as u32))
            .collect::<Result<Vec<u32>, _>>()
            .ok()?;
        let dom = |f: &u32| (CAST_FRAC_MIN..=CAST_FRAC_MAX).contains(f);
        let subs = if !fset.is_empty() && fset.iter().all(dom) {
            fset.iter()
                .map(|&f| derive(&ocp_nonsat(f)))
                .collect::<Option<Vec<_>>>()?
        } else {
            Vec::new()
        };
        Some(MlpH {
            h_an,
            n_c,
            hfracs,
            fset,
            jb,
            subs,
        })
    }

    /// Form B1 (spec 11.3 (e2)): the table of `[F_lo, F]`, no block fracs.
    /// `fset` is empty (the screen refuses first) unless `F_lo <= F` and
    /// every frac is in the domain.
    pub fn for_b1(h_an: u32, n_c: u32, f_lo: u32, f: u32) -> Option<Self> {
        let dom = |x: &u32| (CAST_FRAC_MIN..=CAST_FRAC_MAX).contains(x);
        let fset: Vec<u32> = if f_lo <= f { (f_lo..=f).collect() } else { Vec::new() };
        let subs = if !fset.is_empty() && fset.iter().all(dom) {
            fset.iter().map(|&x| derive(&ocp_nonsat(x))).collect::<Option<Vec<_>>>()?
        } else {
            Vec::new()
        };
        Some(MlpH {
            h_an,
            n_c,
            hfracs: Vec::new(),
            fset,
            jb: Vec::new(),
            subs,
        })
    }

    /// `F = max_b f_b` (0 with no block).
    pub fn f_max(&self) -> u32 {
        self.fset.last().copied().unwrap_or(0)
    }

    /// Is every `f_b` (so `F`) in `[10, 53]` with its sub-table derived?
    pub fn in_domain(&self) -> bool {
        !self.subs.is_empty() && self.subs.len() == self.fset.len()
    }

    /// The `2^16`-row table (rows past `256 |Fset|` empty), `R = F + 6`.
    /// Outside the domain: all rows empty (the screen refuses first).
    pub fn table(&self) -> CodeTable {
        let f = self.f_max().clamp(CAST_FRAC_MIN, CAST_FRAC_MAX);
        let q = ocp_nonsat(f);
        let mut rows = vec![EMPTY; 1 << MLPH_TABLE_BITS];
        if self.in_domain() {
            for (j, t) in self.subs.iter().enumerate() {
                rows[j * SUB..(j + 1) * SUB].copy_from_slice(&t.rows);
            }
        }
        CodeTable {
            q,
            rows,
            r_bits: r_bits(&q),
            kcap: None,
        }
    }

    /// `X~(z) = sum_j eq(z_hi, j) X_j~(z_lo) + [X = LO] (1 - sum_j eq(z_hi,
    /// j))` over 16 variables (`z[0]` the LSB), in `O(256 |Fset|)`.
    pub fn mle<C: ChallengeField>(&self, col: Col, z: &[C]) -> Option<C> {
        if z.len() != MLPH_TABLE_BITS as usize || !self.in_domain() {
            return None;
        }
        let (lo, hi) = z.split_at(8);
        let (mut acc, mut sum_eq) = (C::zero(), C::zero());
        for (j, t) in self.subs.iter().enumerate() {
            let e = eq_eval(hi, &bits::<C>(j, 8))?;
            let colv = match col {
                Col::Val => t.col_val(),
                Col::Lo => t.col_lo(),
                Col::Hi => t.col_hi(),
            };
            acc += e * table_mle(&colv, lo)?;
            sum_eq += e;
        }
        if col == Col::Lo {
            // Empty rows hold LO = 1 (VAL = HI = 0).
            acc += C::one() - sum_eq;
        }
        Some(acc)
    }

    pub fn seg_mle<C: ChallengeField>(z: &[C]) -> Option<C> {
        if z.len() != MLPH_TABLE_BITS as usize {
            return None;
        }
        Some(id_mle(&z[8..]))
    }

    /// The `SEG` column, `i >> 8` (the prover's and the direct-MLE check's).
    pub fn seg_col() -> Vec<B> {
        (0..1u64 << MLPH_TABLE_BITS).map(|i| B::from(i >> 8)).collect()
    }

    /// `j~(rho) = sum_b eq(rho_high, b) j_b`: the `SEG` claim value at the
    /// cast's DS end point (cell `x`: in-block index on the low `n_c`
    /// variables, block on the high ones).
    pub fn j_tilde<C: ChallengeField>(&self, rho: &[C]) -> Option<C> {
        let n_c = self.n_c as usize;
        if n_c > rho.len() {
            return None;
        }
        let jb: Vec<B> = self.jb.iter().map(|&j| B::from(j as u64)).collect();
        table_mle(&jb, &rho[n_c..])
    }

    /// The `global/hfracs` payload (spec 9.4): `u16 layer`, then each `f_b`
    /// as u32 in block order.
    pub fn payload(&self, layer: u16) -> Vec<u8> {
        let mut b = layer.to_le_bytes().to_vec();
        for f in &self.hfracs {
            b.extend_from_slice(&f.to_le_bytes());
        }
        b
    }

    /// Block of cell `x`.
    pub fn block_of(&self, x: usize) -> usize {
        x >> self.n_c
    }

    /// The index `I = 256 j_b + c` of code `c` in the block of cell `x`.
    pub fn index(&self, x: usize, c: usize) -> usize {
        SUB * self.jb[self.block_of(x)] as usize + c
    }
}

/// The `n` low bits of `j` as field elements (`[0]` the LSB).
fn bits<C: ChallengeField>(j: usize, n: usize) -> Vec<C> {
    (0..n)
        .map(|k| if (j >> k) & 1 == 1 { C::one() } else { C::zero() })
        .collect()
}
