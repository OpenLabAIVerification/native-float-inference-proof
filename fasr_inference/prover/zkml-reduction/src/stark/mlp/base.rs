use ark_ff::PrimeField;

/// `x / (1 + e^-x)`. THE DEFINITION of SiLU/swish, and the reference every
/// faithful-MLP table in the repo is checked against.
pub fn silu_ref(x: f64) -> f64 {
    crate::profile::hist("f64.exp", 0, 1);
    // `x / (1 + e^-x)`, algebraically rearranged so the exponential is ALWAYS of
    // a negative argument. `crate::dyadic::exp_neg` is libm-free (and therefore
    // bit-identical on every IEEE-754 platform) but only defined there, which is
    // what this branch buys: for `x < 0`, `e^-x = 1/t` and
    // `x/(1 + 1/t) = x·t/(t + 1)`.
    //
    // Why it matters that this is libm-free: `check_table_spec` compares
    // `outputs[j] == spec(inputs[j])` INSIDE a verifier, so a libm that rounded
    // one table entry differently would have refused an honest proof. Same bug
    // as `WideExpTables::matches_spec` had, same fix.
    //
    // The tails behave exactly as the old form did: `t = 0` past |x| = 45 gives
    // `x` for large positive `x` and `±0.0` for large negative `x`, where the
    // old form divided by an infinity.
    let t = crate::dyadic::exp_neg(x.abs());
    if x >= 0.0 {
        x / (1.0 + t)
    } else {
        x * t / (t + 1.0)
    }
}

crate::field_bound! {

    name: faithful_silu_mag,
    bits: 53,
    fields: [crate::goldilocks::Goldilocks, ark_bn254::Fr],
    max_admitted_fraction: 1e-3,
    const_bits_ident: FAITHFUL_SILU_MAG_BITS,
    predicate_ident: faithful_silu_mag_admits,
    test_mod_ident: faithful_silu_mag_field_bound,
}
const _: () = assert!(FAITHFUL_SILU_MAG_BITS == crate::wide::MAX_EXACT_F64_MAGNITUDE_BITS);
// `< 64` PERMITTED THE VACUOUS 63 and is why T4 was not caught at build time.
const _: () = assert!(
    FAITHFUL_SILU_MAG_BITS <= crate::wide::CONST_EFFECTIVE_MAGNITUDE_BOUND,
    "a magnitude budget above 62 cannot reject anything over Goldilocks"
);
const _: () = assert!(
    FAITHFUL_SILU_MAG_BITS <= crate::wide::MAX_EXACT_F64_MAGNITUDE_BITS,
    "the magnitude must round-trip exactly through f64"
);

/// The frac at which every BF16 stream value is an exact integer multiple of
/// `2^-FAITHFUL_SILU_FRAC`. The field-generic mirror of
/// [`crate::stark::mlp::ext::FAITHFUL_SILU_FRAC`]; `faithful_silu_spec_matches_the_ext_twin`
/// pins the two together so they cannot drift.
pub const FAITHFUL_SILU_FRAC: u32 = 21;

pub fn faithful_silu_spec<F: PrimeField>(v: F) -> F {
    match crate::wide::decompose_exact_dyadic::<F>(v, FAITHFUL_SILU_FRAC, FAITHFUL_SILU_MAG_BITS) {
        Some((sign, magnitude)) => {
            // Exact in f64 at any width: a BF16 magnitude carries <= 8 significant bits.
            let x = (magnitude as f64) * 2f64.powi(-(FAITHFUL_SILU_FRAC as i32));
            let x = if sign { -x } else { x };
            crate::bf16::Bf16::quantize(silu_ref(x)).to_field::<F>()
        }
        None => F::from(0xDEAD_BEEF_DEAD_BEEFu64),
    }
}
