use std::cell::RefCell;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawSpan {
    pub start: usize,
    pub len: usize,
    /// Scope names from outermost to innermost, joined with `/`.
    pub scope: String,
}

#[derive(Default)]
struct Rec {
    armed: bool,
    base: usize,
    stack: Vec<String>,
    spans: Vec<RawSpan>,
}

thread_local! {
    static REC: RefCell<Rec> = RefCell::new(Rec::default());
}

/// Arm the recorder of this thread and clear any old spans.
pub fn start() {
    REC.with(|r| {
        let mut r = r.borrow_mut();
        *r = Rec { armed: true, ..Rec::default() };
    });
}

/// Disarm the recorder and hand back the spans in read order.
pub fn finish() -> Vec<RawSpan> {
    REC.with(|r| {
        let mut r = r.borrow_mut();
        r.armed = false;
        r.stack.clear();
        std::mem::take(&mut r.spans)
    })
}

/// Called by `Reader::take` (feature on only). `pos` is the reader-relative offset.
pub(crate) fn record(pos: usize, len: usize) {
    REC.with(|r| {
        let mut r = r.borrow_mut();
        // an empty read (an empty run) moves no byte: it has no span
        if !r.armed || len == 0 {
            return;
        }
        let scope = r.stack.join("/");
        let start = r.base + pos;
        r.spans.push(RawSpan { start, len, scope });
    });
}

/// Guard of one scope level. Dropping it pops the level.
pub struct ScopeGuard(bool);

/// Open a scope level named `name` (a type name or a field label). A no-op when the
/// recorder is not armed.
pub fn scope(name: &str) -> ScopeGuard {
    REC.with(|r| {
        let mut r = r.borrow_mut();
        if r.armed {
            r.stack.push(name.to_string());
            ScopeGuard(true)
        } else {
            ScopeGuard(false)
        }
    })
}

impl Drop for ScopeGuard {
    fn drop(&mut self) {
        if self.0 {
            REC.with(|r| {
                r.borrow_mut().stack.pop();
            });
        }
    }
}

/// Guard that sets the absolute offset of the next sub-slice reader.
pub struct BaseGuard(usize);

/// Set the base offset added to every reader-relative position until the guard drops.
pub fn base(offset: usize) -> BaseGuard {
    REC.with(|r| {
        let mut r = r.borrow_mut();
        let old = r.base;
        r.base = offset;
        BaseGuard(old)
    })
}

impl Drop for BaseGuard {
    fn drop(&mut self) {
        let old = self.0;
        REC.with(|r| r.borrow_mut().base = old);
    }
}

/// Fiat-Shamir log of 1 verify (B.4 of the CC-51 advice), in order: every `GF(p^3)` squeeze of
/// the verifier's chains (tag [`FS_SQUEEZE`]) and each value a compare site notes (tag = the
/// site). Process-wide (a verify may squeeze on pool threads). A `PUBLIC_FS` span must
/// match its tagged entries, or it is `FsNotDerived`.
static FS_ARMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static FS_LOG: std::sync::Mutex<Vec<FsEntry>> = std::sync::Mutex::new(Vec::new());

/// 1 entry of the FS log: its tag and the canonical limbs (coordinate 0 first).
pub type FsEntry = (&'static str, [u64; 3]);

/// Tag of a transcript squeeze.
pub const FS_SQUEEZE: &str = "squeeze";

/// Arm the FS log and clear it.
pub fn fs_start() {
    FS_LOG.lock().unwrap_or_else(|e| e.into_inner()).clear();
    FS_ARMED.store(true, std::sync::atomic::Ordering::SeqCst);
}

/// True while the FS log is armed (a cheap check before a note).
pub fn fs_armed() -> bool {
    FS_ARMED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Log 1 squeezed challenge. Only the transcripts call it.
pub fn fs_squeeze(c: [u64; 3]) {
    fs_note_at(FS_SQUEEZE, c);
}

/// Log 1 value that the compare site `site` computes from public inputs (never a wire value).
pub fn fs_note_at(site: &'static str, c: [u64; 3]) {
    if fs_armed() {
        FS_LOG.lock().unwrap_or_else(|e| e.into_inner()).push((site, c));
    }
}

/// Disarm the FS log and hand back its entries in log order.
pub fn fs_finish() -> Vec<FsEntry> {
    FS_ARMED.store(false, std::sync::atomic::Ordering::SeqCst);
    std::mem::take(&mut *FS_LOG.lock().unwrap_or_else(|e| e.into_inner()))
}
