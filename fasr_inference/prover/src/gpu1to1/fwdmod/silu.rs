use super::arena::{Alloc, Elem, Region};
use super::step::{Op, RunErr, StepCx};
use super::Field;
use crate::gpu_ntt::{silu_gather_dst, silu_params, SiluParams};

pub const TABLE_LEN: usize = 256;

pub struct SiluGatherOp {
    gate: Region,
    table: Region,
    out: Region,
    q: SiluParams,
    field: Option<(Field, usize)>,
}

/// Allocate `out` (same length as `gate`) and build the op. `table` is the
/// public 256-word SiLU output table. `field` names the capture slot the
/// compare gate reads after the op (`Field::Silu`).
pub fn plan_silu(
    a: &mut dyn Alloc,
    name: &'static str,
    gate: Region,
    table: Region,
    gate_frac: u32,
    gate_shift: i64,
    field: Option<(Field, usize)>,
) -> Result<(Box<dyn Op>, Region), RunErr> {
    crate::resident::model::faithful_inference::silu_fused_allowed().map_err(RunErr::Refused)?;
    if table.len != TABLE_LEN || table.elem != Elem::Gl64 || gate.elem != Elem::Gl64 {
        return Err(RunErr::Refused("fwdmod.silu: table must be 256 Gl64 words and gate Gl64".to_string()));
    }
    let out = a.alloc_secret(name, gate.len, Elem::Gl64)?;
    let q = silu_params(gate_frac, gate_shift);
    Ok((Box::new(SiluGatherOp { gate, table, out, q, field }), out))
}

impl Op for SiluGatherOp {
    fn name(&self) -> &'static str {
        "mlp.silu.gather"
    }
    fn run(&self, cx: &StepCx) -> Result<(), RunErr> {
        // SAFETY: the regions lie in the live arena and have the sizes checked at plan.
        let rc = unsafe {
            silu_gather_dst(self.gate.ptr, self.table.ptr, self.out.ptr, TABLE_LEN, self.gate.len, self.q, cx.stream.raw())
        };
        if rc != 0 {
            return Err(RunErr::Op { op: "mlp.silu.gather", rc });
        }
        Ok(())
    }
    fn outputs(&self) -> Vec<(Field, usize)> {
        self.field.into_iter().collect()
    }
}
