use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

/// Which chain an event ran on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stream {
    /// The port transcript `t` through `TView`.
    T,
    /// The layer chain `C_l` through its `OrderGuard`.
    C,
    /// A marker (layer end).
    Mark,
}

/// What the event did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Absorb,
    Squeeze,
    LayerEnd,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ev {
    pub stream: Stream,
    pub kind: Kind,
    pub tag: Vec<u8>,
    /// The layer index of a `LayerEnd` marker, else 0.
    pub layer: u32,
}

static ARMED: AtomicBool = AtomicBool::new(false);
static LOG: Mutex<Vec<Ev>> = Mutex::new(Vec::new());
static FILE: OnceLock<Option<Mutex<std::fs::File>>> = OnceLock::new();

fn file() -> Option<&'static Mutex<std::fs::File>> {
    FILE.get_or_init(|| {
        let p = std::env::var_os("ZKML_A14_TRACE").filter(|v| !v.is_empty() && v != "0")?;
        let f = std::fs::OpenOptions::new().create(true).append(true).open(p).ok()?;
        Some(Mutex::new(f))
    })
    .as_ref()
}

/// Start recording in memory (clears the log).
pub fn arm() {
    LOG.lock().unwrap_or_else(|e| e.into_inner()).clear();
    ARMED.store(true, Ordering::SeqCst);
}

/// Stop recording and return the log in event order.
pub fn take() -> Vec<Ev> {
    ARMED.store(false, Ordering::SeqCst);
    std::mem::take(&mut *LOG.lock().unwrap_or_else(|e| e.into_inner()))
}

fn name(s: Stream, k: Kind) -> (&'static str, &'static str) {
    (
        match s {
            Stream::T => "T",
            Stream::C => "C",
            Stream::Mark => "M",
        },
        match k {
            Kind::Absorb => "A",
            Kind::Squeeze => "S",
            Kind::LayerEnd => "E",
        },
    )
}

/// One trace line: `stream <TAB> kind <TAB> layer <TAB> tag`.
pub fn line(e: &Ev) -> String {
    let (s, k) = name(e.stream, e.kind);
    format!("{s}\t{k}\t{}\t{}", e.layer, String::from_utf8_lossy(&e.tag))
}

/// Parse a trace file written under `ZKML_A14_TRACE`; `Err` names the bad line.
pub fn parse(text: &str) -> Result<Vec<Ev>, String> {
    let mut out = Vec::new();
    for (i, l) in text.lines().enumerate() {
        let f: Vec<&str> = l.splitn(4, '\t').collect();
        let bad = || format!("trace line {}: {l:?}", i + 1);
        if f.len() != 4 {
            return Err(bad());
        }
        let stream = match f[0] {
            "T" => Stream::T,
            "C" => Stream::C,
            "M" => Stream::Mark,
            _ => return Err(bad()),
        };
        let kind = match f[1] {
            "A" => Kind::Absorb,
            "S" => Kind::Squeeze,
            "E" => Kind::LayerEnd,
            _ => return Err(bad()),
        };
        let layer = f[2].parse::<u32>().map_err(|_| bad())?;
        out.push(Ev { stream, kind, tag: f[3].as_bytes().to_vec(), layer });
    }
    Ok(out)
}

fn note_ev(e: Ev) {
    if ARMED.load(Ordering::Relaxed) {
        LOG.lock().unwrap_or_else(|x| x.into_inner()).push(e.clone());
    }
    if let Some(f) = file() {
        let mut w = f.lock().unwrap_or_else(|x| x.into_inner());
        let _ = writeln!(w, "{}", line(&e));
    }
}

/// A hook call: `stream` ran `kind` under `tag`.
pub fn note(stream: Stream, kind: Kind, tag: &[u8]) {
    if !ARMED.load(Ordering::Relaxed) && file().is_none() {
        return;
    }
    note_ev(Ev { stream, kind, tag: tag.to_vec(), layer: 0 });
}

/// The end of the layer opening in `v_finish`.
pub fn layer_end(layer: u32) {
    if !ARMED.load(Ordering::Relaxed) && file().is_none() {
        return;
    }
    note_ev(Ev { stream: Stream::Mark, kind: Kind::LayerEnd, tag: b"layer_end".to_vec(), layer });
}
