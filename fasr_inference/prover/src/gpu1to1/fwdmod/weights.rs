use super::arena::{Elem, Region};
use super::step::{RunErr, WeightSet};
use crate::gpu_pipeline::{DeviceResident, GpuPipeline, TableKind, WeightSite};
use crate::resident::model::faithful_inference::InferenceDims;
use std::sync::Arc;

type B = crate::goldilocks::Goldilocks;

pub(crate) fn region_of(d: &DeviceResident<B>, name: &'static str, idx: usize) -> Result<Region, RunErr> {
    let h = d
        .device_handle()
        .ok_or_else(|| RunErr::Refused(format!("fwdmod: weight `{name}[{idx}]` has no device copy")))?;
    Ok(Region { ptr: h.dev_ptr() as usize, off: 0, len: d.len(), elem: Elem::Gl64, secret: false })
}

/// Upload a public table (canonical Gl64 words) and name it in the set. The
/// buffer lives as long as the set. Public data: not secret.
pub fn put_public_table(set: &mut WeightSet, name: &'static str, words: &[u64]) -> Result<(), RunErr> {
    let gm = crate::gpu_ntt::GpuMatrix::register(words)
        .ok_or_else(|| RunErr::Refused(format!("fwdmod: upload of public table `{name}` failed")))?;
    let r = Region { ptr: gm.dev_ptr() as usize, off: 0, len: words.len(), elem: Elem::Gl64, secret: false };
    set.put(name, r);
    set.keep(gm);
    Ok(())
}

/// Build the set for the layer the pipeline is on (`weight_site_layer`).
pub fn weights_from_cache(
    p: &GpuPipeline,
    dims: &InferenceDims,
    ws: &crate::scale::WeightScales,
) -> Result<WeightSet, RunErr> {
    let l = p.weight_site_layer();
    let mut set = WeightSet::default();
    let mut take = |site: WeightSite, name: &'static str, idx: usize| -> Result<(), RunErr> {
        let d: Arc<DeviceResident<B>> = p
            .cached_weight(site)
            .ok_or_else(|| RunErr::Refused(format!("fwdmod: weight `{name}[{idx}]` of layer {l} is not pinned")))?;
        set.put_i(name, idx, region_of(&d, name, idx)?);
        set.keep(d);
        Ok(())
    };
    for h in 0..dims.n_q_heads {
        take(WeightSite::Wq { layer: l, head: h, s: ws.wq }, "w.q", h)?;
        take(WeightSite::Wo { layer: l, head: h, s: ws.wo }, "w.o", h)?;
    }
    for g in 0..dims.n_kv_heads {
        take(WeightSite::Wk { layer: l, group: g, s: ws.wk }, "w.k", g)?;
        take(WeightSite::Wv { layer: l, group: g, s: ws.wv }, "w.v", g)?;
    }
    take(WeightSite::Gate { layer: l, s: ws.gate }, "w.gate", 0)?;
    take(WeightSite::Up { layer: l, s: ws.up }, "w.up", 0)?;
    take(WeightSite::Down { layer: l, s: ws.down }, "w.down", 0)?;
    take(WeightSite::Table { which: TableKind::Silu, idx: l }, "silu_tab", 0)?;
    Ok(set)
}
