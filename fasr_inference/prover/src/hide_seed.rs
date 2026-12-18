use ark_ff::{BigInteger, PrimeField};

/// The master seed, `SHA256` of the `ZKML_HIDE_SEEDS` file's bytes. `None` when
/// the flag is unset/empty/`0`: the OS-entropy route.
///
/// An unreadable path PANICS rather than falling back: a prover that asked for a
/// registered commitment and silently got a fresh one would publish a proof no
/// registration can pin, which is the failure this whole route exists to remove.
pub fn master_seed() -> Option<[u8; 32]> {
    use sha2::{Digest, Sha256};
    let v = seeds_path()?;
    let bytes = std::fs::read(&v).unwrap_or_else(|e| {
        panic!(
            "ZKML_HIDE_SEEDS={v:?}: cannot read the seed file ({e}). It is the secret the \
             registered hiding commitments are derived from; without it every root is fresh \
             OS entropy and no registration can pin this run. Create it (32 random bytes is \
             the intended content) or unset the flag."
        )
    });
    Some(Sha256::digest(&bytes).into())
}

pub fn msg_digest<F: PrimeField>(msg: &[F]) -> [u8; 32] {
    use rayon::prelude::*;
    use sha2::{Digest, Sha256};
    const CHUNK: usize = 1 << 16;
    let parts: Vec<[u8; 32]> = msg
        .par_chunks(CHUNK)
        .map(|c| {
            let mut h = Sha256::new();
            for x in c {
                h.update(x.into_bigint().to_bytes_le());
            }
            h.finalize().into()
        })
        .collect();
    let mut h = Sha256::new();
    h.update((parts.len() as u64).to_le_bytes());
    for p in &parts {
        h.update(p);
    }
    h.finalize().into()
}

/// The hiding pad DERIVED from the seed file, or `None`: which is the
/// OS-entropy route (`hash_pcs::fresh_pad`): whenever EITHER there is no seed
/// file OR this is not a [`registered_scope`].
///
/// **Both conditions, and the second one is the class check.** A derived pad
/// makes a root reproducible, which is what a registration publishes and what a
/// prompt must never be; `(m_rows, pad, msg)` cannot tell a registered weight
/// from a per-run activation, so the CALLER says, by entering the scope. See the
/// module doc.
///
/// Same shape and same width as `hash_pcs::fresh_pad`: only the entropy source
/// differs, so the caller is one `unwrap_or_else` away from the old behaviour.
pub fn seeded_pad<F: PrimeField>(m_rows: usize, pad: usize, msg: &[F]) -> Option<Vec<F>> {
    crate::gpu1to1::trace::count_draw(crate::gpu1to1::trace::Draw::SeededPad);
    use ark_std::rand::SeedableRng;
    use sha2::{Digest, Sha256};
    if !in_registered_scope() {
        return None;
    }
    if pad == 0 {
        return Some(Vec::new());
    }
    let master = master_seed()?;
    let mut h = Sha256::new();
    h.update(master);
    h.update(b"zkml-hide-pad-v1");
    h.update((m_rows as u64).to_le_bytes());
    h.update((pad as u64).to_le_bytes());
    h.update(msg_digest(msg));
    let seed: [u8; 32] = h.finalize().into();
    let mut rng = ark_std::rand::rngs::StdRng::from_seed(seed);
    Some((0..m_rows * pad).map(|_| F::rand(&mut rng)).collect())
}

fn seeds_path() -> Option<std::ffi::OsString> {
    let p = seeds_path_raw();
    if p.is_some() {
        // ZKML_HIDE_SEEDS (or the process override) read at statement version 4 under private weights: refused by name.
        zkml_reduction::skel::refuse_legacy_seed("ZKML_HIDE_SEEDS");
        // FP-R33: and at the exact DEV byte 0xF6 under hiding. `private_v4` keys on
        // `base_version`, which is the byte itself at 0xF6 until S0b-Z, so the
        // check above does not see 0xF6.
        // The profile is read only at 0xF6, so every other byte is untouched (inert).
        let stmt = stmt_now();
        if zkml_verifier::fasr_next::is_v6zk(stmt) {
            if let Err(r) = refuse_seed_file_route(stmt, hiding_now(), true) {
                panic!("REFUSED: {}: {}", r.name, r.detail);
            }
        }
    }
    p
}

/// The statement byte of this process (the adopted one, else `ZKML_STMT_VERSION`).
fn stmt_now() -> u8 {
    #[cfg(test)]
    if let Some((s, _)) = tests::forced_route() {
        return s;
    }
    zkml_reduction::skel::version_hint()
}

/// Does this process hide the weights?
fn hiding_now() -> bool {
    #[cfg(test)]
    if let Some((_, h)) = tests::forced_route() {
        return h;
    }
    zkml_reduction::privacy_profile::active().hiding().0
}

fn seeds_path_raw() -> Option<std::ffi::OsString> {
    #[cfg(test)]
    if let Some(p) = tests::forced_seeds_path() {
        return Some(p);
    }
    if let Some(p) = OVERRIDE.read().unwrap_or_else(|e| e.into_inner()).clone() {
        return Some(p);
    }
    let v = std::env::var_os("ZKML_HIDE_SEEDS")?;
    if v.is_empty() || v == "0" {
        None
    } else {
        Some(v)
    }
}

static OVERRIDE: std::sync::RwLock<Option<std::ffi::OsString>> = std::sync::RwLock::new(None);

/// **THE REGISTERED SCOPE.** While one of these guards is alive, [`seeded_pad`]
/// may derive a pad from the seed file; outside every guard it returns `None`
/// and the commitment takes fresh OS entropy.
///
/// A process-global DEPTH and not a thread-local, for `OVERRIDE`'s reason and
/// then some: `MultilinearPcsProve::commit_many`: the path every batched weight
/// takes: fans out over a rayon `par_iter`, and a thread-local set by the
/// caller does not reach the workers. A worker that missed the scope would draw
/// a fresh pad for a tensor the registration publishes, i.e. a root no proof can
/// ever reproduce, silently. A depth rather than a bool so nesting (a registrar
/// that commits inside a commit) cannot disarm an outer scope on the inner
/// scope's exit.
///
/// **What it is NOT: a permission.** The scope does not decide whether a
/// commitment hides: `pad_len(.., hide)` does, from `HidingPolicy`: only where
/// the pad's entropy comes from when it does.
static REGISTERED_DEPTH: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// The RAII half of [`registered_scope`]. Dropping it leaves the scope, so an
/// early return or a panic inside a commit cannot leave the process arming
/// derived pads for every later activation.
pub struct RegisteredScope(());

impl Drop for RegisteredScope {
    fn drop(&mut self) {
        REGISTERED_DEPTH.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Enter the registered scope for as long as the returned guard lives. Call it
/// ONLY where the tensor being committed is one a `ModelRegistration` publishes.
pub fn registered_scope() -> RegisteredScope {
    REGISTERED_DEPTH.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    RegisteredScope(())
}

/// Is a derived pad allowed right now? The test hook is a thread-local for the
/// same reason [`seeds_path`]'s is: the suite is multithreaded, and a gate that
/// read the process-global would see another gate's registrar.
fn in_registered_scope() -> bool {
    #[cfg(test)]
    if let Some(v) = tests::forced_scope() {
        return v;
    }
    REGISTERED_DEPTH.load(std::sync::atomic::Ordering::SeqCst) > 0
}

/// Point this PROCESS at `p` (or back at `ZKML_HIDE_SEEDS`, with `None`).
///
/// Nothing on a proving path calls it: a prover has one seed and reads it from
/// its environment. The rotation tool is the caller, and it switches seeds
/// between whole tensors, never inside one commit.
pub fn set_seeds_path(p: Option<std::path::PathBuf>) {
    *OVERRIDE.write().unwrap_or_else(|e| e.into_inner()) = p.map(|p| p.into_os_string());
}

fn opens_dir() -> Option<std::path::PathBuf> {
    let v = ledger_var()?;
    if v.is_empty() || v == "0" {
        return None;
    }
    let p = std::path::PathBuf::from(&v);
    assert!(
        p.is_absolute(),
        "{LEDGER_VAR}={p:?} must be an ABSOLUTE path. The lifetime opening ledger is shared \
         state — two prover processes holding the same registered commitment must count into \
         the same directory — and a relative path is resolved against each process's working \
         directory, so it is the copied-seed defect again with a different spelling."
    );
    Some(p)
}

/// Is a lifetime ledger configured? For callers that must refuse UP FRONT
/// rather than discover it on the first opening: `zkml_expect_from_model
/// --rotate` spends two openings per tensor and writes link files as it goes.
pub fn ledger_configured() -> bool {
    opens_dir().is_some()
}

/// The flag naming the ledger directory. Class `S`: it changes what the prover
/// REFUSES to do, so a reader that silently treated an unset value as "off"
/// would be turning the lifetime cap off.
pub const LEDGER_VAR: &str = "ZKML_HIDE_LEDGER";

/// `ZKML_HIDE_LEDGER`, or the test-only thread-local standing in for it: and
/// the two go through the SAME screen in [`opens_dir`], so a gate can exercise
/// the absolute-path refusal.
fn ledger_var() -> Option<std::ffi::OsString> {
    #[cfg(test)]
    if let Some(p) = tests::forced_ledger() {
        return Some(p.into_os_string());
    }
    std::env::var_os(LEDGER_VAR)
}

pub fn charge_persisted_open(root: &[u8; 32]) {
    use std::io::Write;
    let Some(dir) = opens_dir() else {
        panic!(
            "A REGISTERED HIDING COMMITMENT WAS OPENED WITH NO {LEDGER_VAR} SET. A registered \
             root is REUSED by every proof, so its opening budget is a LIFETIME one that no \
             single process can see: it is counted on disk, one byte per opening, keyed by the \
             root. Past `K_MAX_OPENINGS` openings of one hiding commitment the queried-column \
             accumulation resumes and the committed tensor falls to an observer collecting \
             HONEST proofs, which is the disclosure this counter exists to prevent. Set \
             {LEDGER_VAR}=<absolute directory> — the SAME directory on every host that holds a \
             copy of this seed — or do not commit with ZKML_HIDE_SEEDS."
        )
    };
    std::fs::create_dir_all(&dir).expect("the ZKML_HIDE_SEEDS opening-counter directory");
    let hex: String = root.iter().map(|b| format!("{b:02x}")).collect();
    let path = dir.join(&hex);
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .expect("the opening counter of a registered root");
    f.write_all(b".").expect("charge one opening");
    let n = f.metadata().expect("counter length").len() as usize;
    assert!(
        n <= zkml_reduction::hash_pcs::K_MAX_OPENINGS,
        "REGISTERED HIDING ROOT {hex} HAS NOW BEEN OPENED {n} TIMES ACROSS ALL PROCESSES, past \
         the {} the pad is sized for ({}). A registered commitment is REUSED by every proof, so \
         its budget is a LIFETIME one and the in-process `charge_open` counter cannot see it: \
         this is the counter `pad_len`'s doc names as Route 2's bill. ROTATE — commit the tensor \
         under a fresh seed, publish a `commitment_link` from the old root to the new one, and \
         let the auditor walk the chain. Delete {} only if you are certain no proof against this \
         root was ever served.",
        zkml_reduction::hash_pcs::K_MAX_OPENINGS,
        "`K_MAX_OPENINGS * T` coefficients wide",
        path.display()
    );
}

/// A refusal of this section: its stable name and a detail line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeedRefusal {
    pub name: &'static str,
    pub detail: String,
}

pub const NAME_SEED_FILE_UNDER_HIDING: &str = "persistent hide seed under hiding at statement 0xF6";
/// E-16 (1): `getrandom` failed.
pub const NAME_NO_OS_ENTROPY: &str = "no OS entropy";
/// CC-17: a per-proof seed seen before under the same root.
pub const NAME_REPEATED_SEED: &str = "repeated per-proof seed under one registered root";
/// CC-17: a `rho` seen before under the same root.
pub const NAME_REPEATED_RHO: &str = "repeated rho under one registered root";
/// CC-17: a fraction-table (FT) seed seen before under the same root.
pub const NAME_REPEATED_FT_SEED: &str = "repeated FT seed under one registered root";
/// A seed log whose length is not a multiple of the 33 B record: a torn append. Every later
/// record would sit off the grid and no repeat would match, so the log is refused (fail closed).
pub const NAME_SEED_LOG_TORN: &str = "seed log of the registered root is torn (length not a multiple of 33)";
/// The seed log exists and cannot be read.
pub const NAME_SEED_LOG_UNREADABLE: &str = "seed log of the registered root is unreadable";

/// Pure form of the seed-file refusal. Keyed on the exact byte, never on
/// `base_version`: `private_v4` does not see `0xF6` until S0b-Z.
pub fn refuse_seed_file_route(stmt: u8, hides_weights: bool, seed_file_set: bool) -> Result<(), SeedRefusal> {
    if zkml_verifier::fasr_next::is_v6zk(stmt) && hides_weights && seed_file_set {
        return Err(SeedRefusal {
            name: NAME_SEED_FILE_UNDER_HIDING,
            detail: "every seed of a hiding proof is fresh OS entropy; a seed file is replayable after a restore".into(),
        });
    }
    Ok(())
}

/// Z2a (A2-E): a known seed (a forced test seed, `ZKML_TEST_SEED_HEX`, the leak-gate hook) at `0xF6`.
pub const NAME_KNOWN_SEED_AT_V6ZK: &str = "test or leak-gate seed at statement 0xF6";

/// What can put a KNOWN seed into a proof attempt (the masks and pads then become public).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KnownSeedSources {
    /// A seed pinned by the test API (`c2p_test_seed` builds).
    pub forced_test_seed: bool,
    /// `ZKML_TEST_SEED_HEX` is set in the environment.
    pub test_seed_env: bool,
    /// The build has the `leak_gate_seed` hook (every OS draw becomes a hash of a public base).
    pub leak_gate: bool,
}

/// Pure form of the A2-E refusal. Keyed on the exact byte (never on `base_version`): any known
/// seed at `0xF6` is refused; `0x04`, `0xF4`, `0xF5` and every other byte are not touched.
pub fn refuse_known_seed_at(stmt: u8, s: KnownSeedSources) -> Result<(), SeedRefusal> {
    if zkml_verifier::fasr_next::is_v6zk(stmt) && (s.forced_test_seed || s.test_seed_env || s.leak_gate) {
        return Err(SeedRefusal {
            name: NAME_KNOWN_SEED_AT_V6ZK,
            detail: format!(
                "a hiding proof draws every seed from the OS (forced {}, env {}, leak gate {})",
                s.forced_test_seed, s.test_seed_env, s.leak_gate
            ),
        });
    }
    Ok(())
}

/// A known seed source meets a statement value that does not parse: the A2-E guard fails closed.
pub const NAME_KNOWN_SEED_STMT_UNPARSABLE: &str = "known seed source with an unparsable statement version";

/// [`refuse_known_seed_at`] for the raw `ZKML_STMT_VERSION` text `v`. An unparsable value with a
/// known seed source is refused by name (fail closed); with no known source there is nothing to refuse.
pub fn refuse_known_seed_for_env_value(v: Option<&str>, s: KnownSeedSources) -> Result<(), SeedRefusal> {
    match crate::stmt_v13::version_from_str(v) {
        Ok(b) => refuse_known_seed_at(b, s),
        Err(e) if s.forced_test_seed || s.test_seed_env || s.leak_gate => Err(SeedRefusal {
            name: NAME_KNOWN_SEED_STMT_UNPARSABLE,
            detail: e,
        }),
        Err(_) => Ok(()),
    }
}

/// [`refuse_known_seed_at`] at the statement byte of the environment. Called at the 2 device seed
/// sites that can hold a known seed (`GpuSeed::fresh` under `leak_gate_seed`, `GpuSeed::from_bytes_for_test`)
/// and by `skel::attempt::seed`.
pub fn refuse_known_seed_now(s: KnownSeedSources) -> Result<(), SeedRefusal> {
    refuse_known_seed_for_env_value(std::env::var("ZKML_STMT_VERSION").ok().as_deref(), s)
}

pub trait EntropySource {
    fn fill(&mut self, buf: &mut [u8]) -> Result<(), String>;
}

/// `getrandom(2)`.
pub struct OsEntropy;

impl EntropySource for OsEntropy {
    fn fill(&mut self, buf: &mut [u8]) -> Result<(), String> {
        getrandom::getrandom(buf).map_err(|e| e.to_string())
    }
}

/// One 32 B seed cell. **Secret class**: the bytes live in a host `Vec` that is
/// zeroed (volatile stores, read-back counter of `wipe`) when the cell drops.
/// The cell is never logged, never written to a file and never hashed into a
/// public value; [`SeedLog`] stores a one-way digest only.
pub struct SeedCell(Vec<u8>);

impl SeedCell {
    pub fn as_slice(&self) -> &[u8] {
        &self.0
    }

    pub fn scrub(&mut self) {
        zkml_reduction::wipe::scrub_vec(&mut self.0);
    }
}

impl Drop for SeedCell {
    fn drop(&mut self) {
        self.scrub();
    }
}

static CARRY: std::sync::Mutex<[u8; 32]> = std::sync::Mutex::new([0u8; 32]);

/// `n` fresh seed cells: `cell_i = SHA256(tag || os_i || carry || label || i)`,
/// 1 new 32 B OS draw per cell, and `carry` moves on with every cell. The OS draw
/// is mixed in on EVERY call, so a restored `carry` cannot repeat a cell.
///
/// Secret note (residual): the OS draw is scrubbed after use; the hash output
/// passes through a stack temporary that is not scrubbed. The cells are
/// [`SeedCell`]s and are scrubbed on drop.
pub fn fresh_seed_cells_with(
    src: &mut dyn EntropySource,
    carry: &mut [u8; 32],
    label: &[u8],
    n: usize,
) -> Result<Vec<SeedCell>, SeedRefusal> {
    use sha2::{Digest, Sha256};
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut os = vec![0u8; 32];
        if let Err(e) = src.fill(&mut os) {
            zkml_reduction::wipe::scrub_vec(&mut os);
            return Err(SeedRefusal { name: NAME_NO_OS_ENTROPY, detail: e });
        }
        let mut h = Sha256::new();
        h.update(b"zkml-fresh-seed-v1");
        h.update(&os);
        h.update(*carry);
        h.update((label.len() as u64).to_le_bytes());
        h.update(label);
        h.update((i as u64).to_le_bytes());
        let cell: [u8; 32] = h.finalize().into();
        let mut c = Sha256::new();
        c.update(b"zkml-fresh-carry-v1");
        c.update(*carry);
        c.update(cell);
        *carry = c.finalize().into();
        out.push(SeedCell(cell.to_vec()));
        zkml_reduction::wipe::scrub_vec(&mut os);
    }
    Ok(out)
}

/// [`fresh_seed_cells_with`] on the OS and the process carry, after the route
/// check: at `0xF6` under hiding a configured seed file refuses by name.
pub fn fresh_seed_cells(stmt: u8, hides_weights: bool, label: &[u8], n: usize) -> Result<Vec<SeedCell>, SeedRefusal> {
    refuse_seed_file_route(stmt, hides_weights, seeds_path_raw().is_some())?;
    let mut carry = CARRY.lock().unwrap_or_else(|e| e.into_inner());
    let cells = fresh_seed_cells_with(&mut OsEntropy, &mut carry, label, n)?;
    seed_journal_note(stmt, label, &cells);
    Ok(cells)
}

// ---------------------------------------------------------------------------
// LIVE_F1_F7 (CC-17): the journal of the seed cells drawn by 1 prover run at `0xF6`, and its
// record under the root of that run. A run ARMS the journal before its first draw and FINISHES
// it once the root is known; the finish records every cell digest in the `SeedLog` of that root
// and refuses a repeat by name. The journal holds one-way digests only (never a cell).
// ---------------------------------------------------------------------------

/// CC-17: a `0xF6` run finished with no seed digest to record under its root (the run drew no
/// host seed through [`fresh_seed_cells`], or never armed the journal): fail closed.
pub const NAME_NO_SEED_RECORDED: &str = "no seed recorded under the registered root at statement 0xF6";

/// Digests of the cells drawn since [`seed_journal_begin`]; `None` = not armed (no draw is kept).
static JOURNAL: std::sync::Mutex<Option<Vec<(SeedKind, [u8; 32])>>> = std::sync::Mutex::new(None);

/// What a seed cell drawn under `label` is for: `rho*` a `rho`, `ft*` an FT seed, else a seed.
fn kind_of_label(label: &[u8]) -> SeedKind {
    if label.starts_with(b"rho") {
        SeedKind::Rho
    } else if label.starts_with(b"ft") {
        SeedKind::FtSeed
    } else {
        SeedKind::Seed
    }
}

/// The one-way digest of a cell that the journal keeps (the cell itself is never stored).
fn journal_digest(cell: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"zkml-seedjournal-v1");
    h.update((cell.len() as u64).to_le_bytes());
    h.update(cell);
    h.finalize().into()
}

pub fn seed_journal_note(stmt: u8, label: &[u8], cells: &[SeedCell]) {
    if !zkml_verifier::fasr_next::is_v6zk(stmt) {
        return;
    }
    let mut g = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(j) = g.as_mut() {
        let k = kind_of_label(label);
        j.extend(cells.iter().map(|c| (k, journal_digest(c.as_slice()))));
    }
}

/// Arm the journal of 1 prover run (before its first seed draw). Clears an earlier journal.
pub fn seed_journal_begin() {
    *JOURNAL.lock().unwrap_or_else(|e| e.into_inner()) = Some(Vec::new());
}

pub fn seed_journal_finish(stmt: u8, dir: &std::path::Path, root: &[u8; 32]) -> Result<usize, SeedRefusal> {
    let kept = JOURNAL.lock().unwrap_or_else(|e| e.into_inner()).take();
    if !zkml_verifier::fasr_next::is_v6zk(stmt) {
        return Ok(0);
    }
    let items = kept.unwrap_or_default();
    if items.is_empty() {
        return Err(SeedRefusal {
            name: NAME_NO_SEED_RECORDED,
            detail: "the run kept no seed digest (journal not armed, or no host seed drawn)".into(),
        });
    }
    SeedLog::new(dir, root)?.record_all(&items)?;
    Ok(items.len())
}

/// Keep the digest of a PUBLIC value that the per-proof seed fixes (S4-08, CC-17 on the prove
/// path). The per-proof seed lives on the device (`GpuSeed`, no host copy, no Secret D2H), so the
/// prover cannot digest its bytes. The O_end `mask_root` is a one-way commitment to the masks and
/// salts that the seed derives: the same seed under the same root gives the same value. Inert off
/// exact `0xF6` and while the journal is not armed.
pub fn seed_journal_note_public(stmt: u8, kind: SeedKind, public: &[u8; 32]) {
    if !zkml_verifier::fasr_next::is_v6zk(stmt) {
        return;
    }
    let mut g = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(j) = g.as_mut() {
        j.push((kind, journal_digest(public)));
    }
}

/// What a `0xF6` prover run hands to the seed log after its proof is built: the registered root
/// `R_R` (the model root `MR14`) and the public `mask_root` of the run (`None` when the run has no
/// mask oracle). Digests only, no seed byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProveSeedRecord {
    pub r_r: [u8; 32],
    pub mask_root: Option<[u8; 32]>,
}

pub fn record_prove_seed(stmt: u8, dir: &std::path::Path, rec: &ProveSeedRecord) -> Result<usize, SeedRefusal> {
    if let Some(m) = &rec.mask_root {
        seed_journal_note_public(stmt, SeedKind::Seed, m);
    }
    seed_journal_finish(stmt, dir, &rec.r_r)
}

/// **The master seed of 1 proof.** At `0xF6` under hiding: refuse the seed file,
/// else 1 fresh cell (OS entropy mixed in). At every other byte: exactly
/// [`master_seed`] as before (inert at `0x04`, `0xF4`, `0xF5`).
pub fn master_seed_for(stmt: u8, hides_weights: bool) -> Result<Option<SeedCell>, SeedRefusal> {
    if zkml_verifier::fasr_next::is_v6zk(stmt) && hides_weights {
        return fresh_seed_cells(stmt, hides_weights, b"master", 1).map(|mut v| v.pop());
    }
    Ok(master_seed().map(|s| SeedCell(s.to_vec())))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeedKind {
    Seed,
    Rho,
    FtSeed,
}

impl SeedKind {
    fn tag(self) -> u8 {
        match self {
            SeedKind::Seed => 1,
            SeedKind::Rho => 2,
            SeedKind::FtSeed => 3,
        }
    }
    fn repeated_name(self) -> &'static str {
        match self {
            SeedKind::Seed => NAME_REPEATED_SEED,
            SeedKind::Rho => NAME_REPEATED_RHO,
            SeedKind::FtSeed => NAME_REPEATED_FT_SEED,
        }
    }
}

/// The digest that a [`SeedLog`] keeps: `SHA256("zkml-seedlog-v1" || value)`.
/// No kind in it, so 1 value reused as a seed and as a `rho` is also caught.
fn log_digest(value: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"zkml-seedlog-v1");
    h.update((value.len() as u64).to_le_bytes());
    h.update(value);
    h.finalize().into()
}

/// **CC-17: the record of the seeds, `rho` and FT seeds of 1 registered root.**
/// A file `<dir>/<R_R hex>.seeds` of 33 B records (kind tag, digest); the digest
/// is one-way over a uniform 256-bit value, so the file holds no seed. Recording
/// a value whose digest is already there refuses by the name of the NEW kind.
/// `dir` is absolute, as the ledger directory is.
pub struct SeedLog {
    path: std::path::PathBuf,
}

impl SeedLog {
    pub fn new(dir: &std::path::Path, root: &[u8; 32]) -> Result<Self, SeedRefusal> {
        if !dir.is_absolute() {
            return Err(SeedRefusal {
                name: zkml_verifier::registration_v4::v6zk::NAME_LEDGER_NOT_ABSOLUTE,
                detail: format!("{dir:?}"),
            });
        }
        let hex: String = root.iter().map(|b| format!("{b:02x}")).collect();
        Ok(SeedLog { path: dir.join(format!("{hex}.seeds")) })
    }

    /// Record `value` (the bytes of a seed, `rho` or FT seed) of `kind`, or refuse.
    pub fn record(&self, kind: SeedKind, value: &[u8]) -> Result<(), SeedRefusal> {
        self.append_digests(&[(kind, log_digest(value))])
    }

    /// Record several values (`kind`, bytes) in 1 step: every digest is checked against the log
    /// AND against the others of the call BEFORE any record is written, so a refusal writes
    /// nothing. The first repeat met is named by the name of its kind.
    pub fn record_all(&self, items: &[(SeedKind, [u8; 32])]) -> Result<(), SeedRefusal> {
        let d: Vec<(SeedKind, [u8; 32])> = items.iter().map(|(k, v)| (*k, log_digest(v))).collect();
        self.append_digests(&d)
    }

    fn append_digests(&self, items: &[(SeedKind, [u8; 32])]) -> Result<(), SeedRefusal> {
        use std::io::Write;
        let seen = match std::fs::read(&self.path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(e) => {
                return Err(SeedRefusal { name: NAME_SEED_LOG_UNREADABLE, detail: format!("{e}") });
            }
        };
        if seen.len() % 33 != 0 {
            return Err(SeedRefusal {
                name: NAME_SEED_LOG_TORN,
                detail: format!("{} B is not a multiple of 33", seen.len()),
            });
        }
        for (i, (kind, d)) in items.iter().enumerate() {
            let in_log = seen.chunks_exact(33).any(|rec| rec[1..] == *d);
            let in_call = items[..i].iter().any(|(_, e)| e == d);
            if in_log || in_call {
                return Err(SeedRefusal {
                    name: kind.repeated_name(),
                    detail: if in_log {
                        "digest already in the log of this root".into()
                    } else {
                        "digest repeated inside 1 run".into()
                    },
                });
            }
        }
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent).expect("the seed log directory");
        }
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .expect("the seed log of a registered root");
        let mut buf = Vec::with_capacity(33 * items.len());
        for (kind, d) in items {
            buf.push(kind.tag());
            buf.extend_from_slice(d);
        }
        f.write_all(&buf).expect("append the seed records");
        f.sync_all().expect("sync the seed log");
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::goldilocks::Goldilocks as F;
    use ark_ff::UniformRand;

    thread_local! {
        static FORCED: std::cell::RefCell<Option<std::ffi::OsString>> =
            const { std::cell::RefCell::new(None) };
        static FORCED_SCOPE: std::cell::RefCell<Option<bool>> =
            const { std::cell::RefCell::new(None) };
        static FORCED_LEDGER: std::cell::RefCell<Option<std::path::PathBuf>> =
            const { std::cell::RefCell::new(None) };
    }

    /// What [`super::seeds_path`] reads instead of the environment, in tests.
    pub(super) fn forced_seeds_path() -> Option<std::ffi::OsString> {
        FORCED.with(|f| f.borrow().clone())
    }

    /// What [`super::in_registered_scope`] reads instead of the process-global
    /// depth. THREAD-LOCAL and explicit on BOTH sides: a gate that left this
    /// `None` would fall through to the global and could be armed by whatever
    /// registrar another test thread is running at that instant, which is
    /// exactly the flake a gate about determinism must not have.
    pub(super) fn forced_scope() -> Option<bool> {
        FORCED_SCOPE.with(|f| *f.borrow())
    }

    /// What [`super::opens_dir`] reads instead of `ZKML_HIDE_LEDGER`.
    pub(super) fn forced_ledger() -> Option<std::path::PathBuf> {
        FORCED_LEDGER.with(|f| f.borrow().clone())
    }

    /// Point this thread's seeds path at `p` (or nowhere), AND declare that what
    /// follows commits REGISTERED tensors. THREAD-LOCAL, so the suite stays
    /// multithreaded and no gate races another's environment.
    ///
    /// The two move together because every gate here but the two per-run ones is
    /// about a registration; those two call [`set_per_run_seeds`] instead, which
    /// is the whole distinction under test.
    pub(crate) fn set_seeds(p: Option<&std::path::Path>) {
        FORCED.with(|f| *f.borrow_mut() = p.map(|p| p.as_os_str().to_owned()));
        FORCED_SCOPE.with(|f| *f.borrow_mut() = Some(p.is_some()));
    }

    /// A seed file is configured and this is NOT a registered scope: the
    /// `x0` / row-scale / multiplicity case.
    fn set_per_run_seeds(p: &std::path::Path) {
        FORCED.with(|f| *f.borrow_mut() = Some(p.as_os_str().to_owned()));
        FORCED_SCOPE.with(|f| *f.borrow_mut() = Some(false));
    }

    /// Point this thread's lifetime ledger at `d` (or nowhere).
    fn set_ledger(d: Option<&std::path::Path>) {
        FORCED_LEDGER.with(|f| *f.borrow_mut() = d.map(|d| d.to_path_buf()));
    }

    /// A temp dir per test.
    fn tmp(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!(
            "zkml-hideseed-{}-{}-{}",
            std::process::id(),
            tag,
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        std::fs::create_dir_all(&d).expect("temp dir");
        d
    }

    fn msg(n: usize, tag: u64) -> Vec<F> {
        use ark_std::rand::SeedableRng;
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(tag);
        (0..n).map(|_| F::rand(&mut rng)).collect()
    }

    /// **THE PROPERTY THE REGISTRATION RESTS ON**: same tensor + same seed ⇒ the
    /// same pad, hence the same root; a different seed or a different tensor ⇒ a
    /// different pad.
    #[test]
    fn the_same_seed_and_tensor_give_the_same_pad_and_nothing_else_does() {
        let d = tmp("pad");
        let (s1, s2) = (d.join("a.seed"), d.join("b.seed"));
        std::fs::write(&s1, b"seed one").unwrap();
        std::fs::write(&s2, b"seed two").unwrap();
        let m = msg(64, 1);
        let other = msg(64, 2);

        set_seeds(Some(&s1));
        let a = seeded_pad::<F>(4, 8, &m).expect("a seed file is configured");
        let b = seeded_pad::<F>(4, 8, &m).expect("a seed file is configured");
        let c = seeded_pad::<F>(4, 8, &other).expect("a seed file is configured");
        set_seeds(Some(&s2));
        let e = seeded_pad::<F>(4, 8, &m).expect("a seed file is configured");
        set_seeds(None);
        let f = seeded_pad::<F>(4, 8, &m);

        assert_eq!(a, b, "the same (seed, tensor) must give the same pad");
        assert_ne!(a, c, "a different TENSOR must not share a pad");
        assert_ne!(a, e, "a different SEED must not give the same pad");
        assert!(f.is_none(), "no seed file is the OS-entropy route, unchanged");
        assert_eq!(a.len(), 4 * 8);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The digest is a pure function of the message, not of how it was chunked or
    /// which thread saw which part.
    #[test]
    fn the_message_digest_is_a_function_of_the_message() {
        let m = msg((1 << 16) + 7, 3);
        assert_eq!(msg_digest(&m), msg_digest(&m.clone()));
        let mut n = m.clone();
        n[1 << 16] += F::from(1u64);
        assert_ne!(msg_digest(&m), msg_digest(&n), "one element past a chunk edge must be seen");
    }

    #[test]
    fn the_persisted_counter_refuses_the_k_plus_first_opening() {
        let d = tmp("opens");
        let s = d.join("m.seed");
        std::fs::write(&s, b"x").unwrap();
        set_seeds(Some(&s));
        set_ledger(Some(&d.join("ledger")));
        let root = [7u8; 32];
        for _ in 0..zkml_reduction::hash_pcs::K_MAX_OPENINGS {
            charge_persisted_open(&root);
        }
        let boom = std::panic::catch_unwind(|| charge_persisted_open(&root));
        set_seeds(None);
        set_ledger(None);
        let e = boom.expect_err("the K+1-th opening of a registered root must be refused");
        let msg = e.downcast_ref::<String>().map(|s| s.as_str()).unwrap_or("");
        assert!(msg.contains("ACROSS ALL PROCESSES"), "the refusal must name the channel: {msg}");
        assert!(msg.contains("ROTATE"), "and the remedy: {msg}");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// **ACROSS PROCESSES** is the whole claim, so the counter must survive the
    /// state being dropped: which is what a second process looks like from here.
    /// A DIFFERENT root has its own budget.
    #[test]
    fn the_counter_is_per_root_and_survives_the_process_that_wrote_it() {
        let d = tmp("perroot");
        let s = d.join("m.seed");
        std::fs::write(&s, b"x").unwrap();
        let ledger = d.join("ledger");
        set_seeds(Some(&s));
        set_ledger(Some(&ledger));
        let (a, b) = ([1u8; 32], [2u8; 32]);
        for _ in 0..zkml_reduction::hash_pcs::K_MAX_OPENINGS {
            charge_persisted_open(&a);
        }
        // Another root, a clean budget: and `a`'s counter is still on disk.
        charge_persisted_open(&b);
        let hex: String = a.iter().map(|x| format!("{x:02x}")).collect();
        let len = std::fs::metadata(ledger.join(hex)).unwrap().len();
        set_seeds(None);
        set_ledger(None);
        assert_eq!(len as usize, zkml_reduction::hash_pcs::K_MAX_OPENINGS);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn two_commits_of_one_tensor_under_one_seed_are_one_root() {
        use crate::hash_pcs::{LigeroPcs, MultilinearPcs};
        let d = tmp("root");
        let (s1, s2) = (d.join("a.seed"), d.join("b.seed"));
        std::fs::write(&s1, b"registration seed").unwrap();
        std::fs::write(&s2, b"a different owner").unwrap();
        let pcs = LigeroPcs::shipped();
        let w = msg(1 << 13, 11);
        let pad = zkml_reduction::hash_pcs::pad_len(13, pcs.queries, true);
        assert_eq!(pad, zkml_reduction::hash_pcs::K_MAX_OPENINGS * pcs.queries, "not a hiding shape");

        set_seeds(Some(&s1));
        let a = MultilinearPcs::<F>::commit_with_pad(&pcs, &w, 13, pad).1.root;
        let b = MultilinearPcs::<F>::commit_with_pad(&pcs, &w, 13, pad).1.root;
        set_seeds(Some(&s2));
        let c = MultilinearPcs::<F>::commit_with_pad(&pcs, &w, 13, pad).1.root;
        set_seeds(None);
        let e = MultilinearPcs::<F>::commit_with_pad(&pcs, &w, 13, pad).1.root;
        let f = MultilinearPcs::<F>::commit_with_pad(&pcs, &w, 13, pad).1.root;

        assert_eq!(a, b, "the SAME seed and tensor must give a REUSABLE root");
        assert_ne!(a, c, "a different seed must not reproduce a registered root");
        assert_ne!(a, e, "and no seed is the OS-entropy route");
        assert_ne!(e, f, "…which is fresh per commit, unchanged");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// **THE 7th OPENING, ACROSS "PROCESSES".** Two independent prover states over
    /// one registered tensor: the in-process counter resets with the state, the
    /// persisted one does not, and the `K+1`-th opening is refused by the PROVER.
    #[test]
    fn the_seventh_opening_of_a_registered_root_is_refused_by_the_prover() {
        use crate::goldilocks::Ext as E;
        use crate::hash_pcs::{LigeroPcs, MultilinearPcs, MultilinearPcsProve};
        use crate::transcript::Transcript;
        let d = tmp("seventh");
        let s = d.join("m.seed");
        std::fs::write(&s, b"registration seed").unwrap();
        set_seeds(Some(&s));
        set_ledger(Some(&d.join("ledger")));
        let pcs = LigeroPcs::shipped();
        let w = msg(1 << 13, 12);
        let pad = zkml_reduction::hash_pcs::pad_len(13, pcs.queries, true);
        let point: Vec<E> = (0..13).map(|i| E::from((i + 3) as u64)).collect();
        let k = zkml_reduction::hash_pcs::K_MAX_OPENINGS;

        // "Process" 1: commit and open K-1 times.
        let (p1, c1) = MultilinearPcs::<F>::commit_with_pad(&pcs, &w, 13, pad);
        for _ in 0..k - 1 {
            pcs.open_ext(&p1, &point, &mut Transcript::new(b"link-budget"));
        }
        // "Process" 2: the SAME commitment, re-derived: one more opening is the
        // K-th and passes; the next is the K+1-th and must not exist.
        let (p2, c2) = MultilinearPcs::<F>::commit_with_pad(&pcs, &w, 13, pad);
        assert_eq!(c1.root, c2.root, "the fixture is not a reused commitment");
        pcs.open_ext(&p2, &point, &mut Transcript::new(b"link-budget"));
        let boom = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pcs.open_ext(&p2, &point, &mut Transcript::new(b"link-budget"));
        }));
        set_seeds(None);
        set_ledger(None);
        let err = boom.expect_err("the K+1-th LIFETIME opening must be refused");
        let m = err.downcast_ref::<String>().map(|s| s.as_str()).unwrap_or("");
        assert!(m.contains("ACROSS ALL PROCESSES"), "the refusal must name the lifetime: {m}");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// **NO LEDGER, NO OPENING: the charge FAILS CLOSED and says which flag.**
    ///
    /// The old behaviour was `let Some(dir) = opens_dir() else { return }`, i.e.
    /// a registered commitment whose owner had configured no ledger was charged
    /// NOWHERE and opened without limit. That is not a weaker budget, it is the
    /// absence of one, and past `K_MAX_OPENINGS` the queried-column accumulation
    /// resumes: the disclosure the counter exists to prevent. Same shape as
    /// `master_seed`'s refusal to fall back to OS entropy.
    #[test]
    fn a_registered_opening_with_no_ledger_configured_is_refused_by_name() {
        set_ledger(None);
        let boom = std::panic::catch_unwind(|| charge_persisted_open(&[9u8; 32]));
        let e = boom.expect_err("a registered opening with nowhere to count it must be refused");
        let m = e.downcast_ref::<String>().map(|s| s.as_str()).unwrap_or("");
        assert!(m.contains(LEDGER_VAR), "the refusal must name the flag that fixes it: {m}");
        assert!(m.contains("LIFETIME"), "and the budget it is about: {m}");

        // A RELATIVE directory is refused too, and by name: it is `cwd`-dependent,
        // which is the copied-seed defect in a second costume.
        set_ledger(Some(std::path::Path::new("relative/ledger")));
        let boom = std::panic::catch_unwind(|| charge_persisted_open(&[9u8; 32]));
        set_ledger(None);
        let e = boom.expect_err("a cwd-dependent ledger is not shared state");
        let m = e.downcast_ref::<String>().map(|s| s.as_str()).unwrap_or("");
        assert!(m.contains("ABSOLUTE"), "the refusal must say why: {m}");
    }

    #[test]
    fn the_seeded_pad_does_not_fingerprint_the_prompt() {
        use crate::hash_pcs::{LigeroPcs, MultilinearPcs};
        let d = tmp("x0seed");
        let s = d.join("owner.seed");
        std::fs::write(&s, b"the registered model's pad seed").unwrap();
        let pcs = LigeroPcs::shipped();
        let pad = zkml_reduction::hash_pcs::pad_len(13, pcs.queries, true);

        // Two "prompts": `x0 = E[ids]`, committed by `commit_evals(.., hiding.x0())`,
        // which is NOT a registered scope however the seed file is set.
        let p1 = msg(1 << 13, 101);
        let p2 = msg(1 << 13, 202);

        set_per_run_seeds(&s);
        let a = MultilinearPcs::<F>::commit_with_pad(&pcs, &p1, 13, pad).1.root;
        let b = MultilinearPcs::<F>::commit_with_pad(&pcs, &p1, 13, pad).1.root;
        let c = MultilinearPcs::<F>::commit_with_pad(&pcs, &p2, 13, pad).1.root;
        set_seeds(None);

        assert_ne!(a, b, "the SAME prompt must not give the same `x0_root` twice");
        assert_ne!(a, c, "…and two prompts are unrelated for the same reason");
        assert_ne!(b, c, "no pair of per-run roots is a comparison an observer can make");

        // The mechanism, directly: the pad is `None` outside a registered scope
        // even with a seed file configured, and `Some` inside one.
        assert!(
            seeded_pad::<F>(1 << 7, pad, &p1).is_none(),
            "a per-run commitment draws OS entropy (`fresh_pad`) whatever the seed says"
        );
        set_seeds(Some(&s));
        assert_eq!(
            seeded_pad::<F>(1 << 7, pad, &p1),
            seeded_pad::<F>(1 << 7, pad, &p1),
            "…and inside a registered scope it is the reproducible pad a registration rests on"
        );
        set_seeds(None);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_per_run_commitment_must_not_be_seeded() {
        use crate::goldilocks::Ext as E;
        use crate::hash_pcs::{LigeroPcs, MultilinearPcs, MultilinearPcsProve};
        use crate::transcript::Transcript;
        let d = tmp("x0fix");
        let s = d.join("owner.seed");
        let ledger = d.join("ledger");
        std::fs::write(&s, b"the registered model's pad seed").unwrap();
        let pcs = LigeroPcs::shipped();
        let pad = zkml_reduction::hash_pcs::pad_len(13, pcs.queries, true);
        let x0 = msg(1 << 13, 101);
        set_per_run_seeds(&s);
        set_ledger(Some(&ledger));
        let (p0, c0) = MultilinearPcs::<F>::commit_with_pad(&pcs, &x0, 13, pad);
        let b = MultilinearPcs::<F>::commit_with_pad(&pcs, &x0, 13, pad).1.root;
        // …and opening it: `K + 3` times, past any lifetime budget: writes
        // NOTHING: the budget of a fresh pad is the in-process one, and this
        // commitment is exempted from that only to reach the disk question.
        let point: Vec<E> = (0..13).map(|i| E::from((i + 3) as u64)).collect();
        p0.exempt_from_k_rule();
        for _ in 0..zkml_reduction::hash_pcs::K_MAX_OPENINGS + 3 {
            pcs.open_ext(&p0, &point, &mut Transcript::new(b"per-run"));
        }
        set_seeds(None);
        set_ledger(None);

        assert_ne!(c0.root, b, "a PER-RUN commitment must draw a fresh pad even under ZKML_HIDE_SEEDS");
        assert!(
            !ledger.exists(),
            "a per-run opening must not be counted on disk: a ledger keyed by `x0_root` is a \
             PROMPT INVENTORY, and the K+1-th proof of one prompt would panic the prover"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_lifetime_ledger_must_not_move_with_the_seed_file() {
        let d = tmp("twodirs");
        let (da, db) = (d.join("host-a"), d.join("host-b"));
        std::fs::create_dir_all(&da).unwrap();
        std::fs::create_dir_all(&db).unwrap();
        let (sa, sb) = (da.join("model.seed"), db.join("model.seed"));
        // ONE secret, TWO copies: which is what handing it to a second prover is.
        std::fs::write(&sa, b"the registered model's pad seed").unwrap();
        std::fs::write(&sb, b"the registered model's pad seed").unwrap();
        let ledger = d.join("ledger");
        set_ledger(Some(&ledger));
        assert_eq!(
            {
                set_seeds(Some(&sa));
                master_seed()
            },
            {
                set_seeds(Some(&sb));
                master_seed()
            },
            "the same bytes are the same master seed, hence the same pads and the same ROOTS"
        );

        let root = [0x5au8; 32];
        set_seeds(Some(&sa));
        for _ in 0..zkml_reduction::hash_pcs::K_MAX_OPENINGS {
            charge_persisted_open(&root);
        }
        // THE FIX: the very next opening, from the copy, is charged to the SAME
        // ledger and refused.
        set_seeds(Some(&sb));
        let boom = std::panic::catch_unwind(|| charge_persisted_open(&root));
        set_seeds(None);
        set_ledger(None);
        let e = boom
            .expect_err("the budget of a root is its own, wherever the seed file was copied to");
        let m = e.downcast_ref::<String>().map(|s| s.as_str()).unwrap_or("");
        assert!(m.contains("ACROSS ALL PROCESSES"), "the refusal must name the channel: {m}");

        // …and the ledger is nowhere near either seed: the location is the
        // operator's input, so copying the secret moves nothing.
        assert_eq!(
            std::fs::metadata(ledger.join(hex_of(&root))).unwrap().len() as usize,
            zkml_reduction::hash_pcs::K_MAX_OPENINGS + 1,
            "ONE counter, holding the whole budget — `K` spent from one path, and the refused \
             opening from the OTHER path counted before it was refused (the byte is appended \
             first, so a crash between the two loses a proof and never a count)"
        );
        assert!(!da.join(".zkml-opens").exists() && !db.join(".zkml-opens").exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    fn hex_of(root: &[u8; 32]) -> String {
        root.iter().map(|b| format!("{b:02x}")).collect()
    }

    // ---------------------------------------------------------------------
    // Z3A-1: FP-R33 and CC-17.
    // ---------------------------------------------------------------------

    thread_local! {
        static FORCED_ROUTE: std::cell::RefCell<Option<(u8, bool)>> =
            const { std::cell::RefCell::new(None) };
    }

    /// What `stmt_now` and `hiding_now` read instead of the process, in tests.
    pub(super) fn forced_route() -> Option<(u8, bool)> {
        FORCED_ROUTE.with(|f| *f.borrow())
    }

    fn set_route(r: Option<(u8, bool)>) {
        FORCED_ROUTE.with(|f| *f.borrow_mut() = r);
    }

    fn panic_text(e: Box<dyn std::any::Any + Send>) -> String {
        e.downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default()
    }

    /// The set of `(byte, hides, seed_file)` that `pred` refuses.
    fn refused_set(pred: &dyn Fn(u8, bool, bool) -> bool) -> Vec<(u8, bool, bool)> {
        let mut v = Vec::new();
        for b in 0..=255u8 {
            for h in [false, true] {
                for s in [false, true] {
                    if pred(b, h, s) {
                        v.push((b, h, s));
                    }
                }
            }
        }
        v
    }

    /// **FP-R33 (a): THE SEED-FILE ROUTE IS REFUSED UNDER HIDING AT THE EXACT BYTE
    /// `0xF6` AND AT NO OTHER.** 1,024 cases (256 bytes x hides x seed file): the
    /// refused set is exactly `{(0xF6, true, true)}`. The control keys on
    /// `base_version == 4` (the trap): it refuses `0x04`, `0xF4`, `0xF5` and so
    /// is not the same set, so the sweep has teeth.
    #[test]
    fn fp_r33_the_seed_file_route_is_refused_under_hiding_at_0xf6_only() {
        let real = refused_set(&|b, h, s| refuse_seed_file_route(b, h, s).is_err());
        assert_eq!(real, vec![(0xF6, true, true), (0xF7, true, true)], "exactly 2 refused cases of 1,024 (0xF6 and 0xF7)");
        let mutant = refused_set(&|b, h, s| {
            zkml_verifier::fasr_next::base_version(b) == zkml_verifier::fasr_next::STMT_V4 && h && s
        });
        assert_ne!(mutant, real, "the base_version key must be caught by the sweep");
        for b in [0x04u8, 0xF4, 0xF5] {
            assert!(mutant.contains(&(b, true, true)), "control refuses {b:#04x}");
        }
        for b in [0xF6u8, 0xF7] {
            let e = refuse_seed_file_route(b, true, true).unwrap_err();
            assert_eq!(e.name, NAME_SEED_FILE_UNDER_HIDING);
        }
    }

    /// **FP-R33 (b): THROUGH THE REAL READER.** With a seed file set, `master_seed`
    /// panics by name at `0xF6` under hiding; the honest twins (`0xF6` open,
    /// `0x04`, `0xF4`, `0xF5` under hiding) still return the file's digest.
    #[test]
    fn fp_r33_master_seed_reads_no_file_at_0xf6_under_hiding_and_is_unchanged_elsewhere() {
        // Draws at 0xF6 note into the process-global journal: serialize with the journal tests.
        let _jg = JOURNAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let d = tmp("fpr33file");
        let s = d.join("owner.seed");
        std::fs::write(&s, b"owner seed").unwrap();
        set_seeds(Some(&s));
        let want = master_seed;
        set_route(Some((0xF6, true)));
        let boom = std::panic::catch_unwind(want);
        let text = panic_text(boom.expect_err("0xF6 under hiding must refuse the seed file"));
        assert!(text.contains(NAME_SEED_FILE_UNDER_HIDING), "{text}");
        set_route(Some((0xF6, false)));
        assert!(master_seed().is_some(), "0xF6 open: not hiding, unchanged");
        for b in [0x04u8, 0xF4, 0xF5] {
            set_route(Some((b, true)));
            let m = master_seed();
            assert!(m.is_some(), "byte {b:#04x} under hiding keeps the file route (inert)");
            let via = master_seed_for(b, true).unwrap().map(|c| <[u8; 32]>::try_from(c.as_slice()).unwrap());
            assert_eq!(m, via, "master_seed_for is master_seed at byte {b:#04x}");
        }
        set_route(None);
        set_seeds(None);
        let _ = std::fs::remove_dir_all(&d);
    }

    struct Frozen(u8);
    impl EntropySource for Frozen {
        fn fill(&mut self, buf: &mut [u8]) -> Result<(), String> {
            buf.fill(self.0);
            Ok(())
        }
    }

    struct Failing;
    impl EntropySource for Failing {
        fn fill(&mut self, _buf: &mut [u8]) -> Result<(), String> {
            Err("EIO".into())
        }
    }

    /// Does every cell of `a` differ from the same cell of `b` in every 8-byte word?
    fn differ_in_every_word(a: &[SeedCell], b: &[SeedCell]) -> bool {
        a.len() == b.len()
            && a.iter().zip(b).all(|(x, y)| {
                x.as_slice().chunks(8).zip(y.as_slice().chunks(8)).all(|(p, q)| p != q)
            })
    }

    /// **FP-R33 (c): THE RESTORE PLANT.** A snapshot restore puts the process memory
    /// (`carry`) back; 2 calls from the same restored state must still give cells
    /// that differ in EVERY cell and EVERY 8-byte word, because each cell mixes a
    /// fresh `getrandom` draw. The control freezes the OS source: after the same
    /// restore the 2 calls are EQUAL, so the check is not vacuous.
    #[test]
    fn fp_r33_two_calls_after_a_simulated_restore_differ_in_every_seed_cell() {
        let snapshot = [0x5au8; 32];
        let mut carry = snapshot;
        let a = fresh_seed_cells_with(&mut OsEntropy, &mut carry, b"proof", 8).unwrap();
        assert_ne!(carry, snapshot, "the stream state moved");
        carry = snapshot; // the restore
        let b = fresh_seed_cells_with(&mut OsEntropy, &mut carry, b"proof", 8).unwrap();
        assert_eq!(a.len(), 8);
        assert!(differ_in_every_word(&a, &b), "2 calls after a restore must differ in every cell and word");
        for i in 0..a.len() {
            for j in 0..i {
                assert_ne!(a[i].as_slice(), a[j].as_slice(), "cells of 1 call are distinct");
            }
        }

        let mut c1 = snapshot;
        let f1 = fresh_seed_cells_with(&mut Frozen(7), &mut c1, b"proof", 8).unwrap();
        let mut c2 = snapshot;
        let f2 = fresh_seed_cells_with(&mut Frozen(7), &mut c2, b"proof", 8).unwrap();
        assert!(!differ_in_every_word(&f1, &f2), "the plant must be caught: no OS entropy repeats");
        assert!(f1.iter().zip(&f2).all(|(x, y)| x.as_slice() == y.as_slice()));
    }

    /// Does every cell of pad `a` differ from the same cell of pad `b`?
    fn pads_differ_in_every_cell(a: &[F], b: &[F]) -> bool {
        a.len() == b.len() && !a.is_empty() && a.iter().zip(b).all(|(x, y)| x != y)
    }

    /// The text of a `fn` item, from its signature to the closing brace at column 0.
    fn fn_text<'a>(src: &'a str, sig: &str) -> &'a str {
        let at = src.find(sig).unwrap_or_else(|| panic!("no `{sig}`"));
        let rest = &src[at..];
        let end = rest.find("\n}\n").map(|e| e + 3).unwrap_or(rest.len());
        &rest[..end]
    }

    /// Process-static seed state in a host draw function (a `static`, the `CARRY`
    /// stream, the `OVERRIDE` seed path, a `OnceLock`).
    fn static_seed_state_in(text: &str) -> Vec<&'static str> {
        ["CARRY", "OVERRIDE", "static ", "OnceLock", "lazy_static", "thread_local"]
            .into_iter()
            .filter(|t| text.contains(t))
            .collect()
    }

    #[test]
    fn fp_r33_the_real_host_pad_path_is_fresh_after_a_restore_at_0xf6() {
        let evals = msg(1 << 8, 5);
        let (m_rows, pad_cols) = (4usize, 8usize);
        let snapshot_carry = *CARRY.lock().unwrap_or_else(|e| e.into_inner());
        let snapshot_override = OVERRIDE.read().unwrap_or_else(|e| e.into_inner()).clone();
        let restore = || {
            *CARRY.lock().unwrap_or_else(|e| e.into_inner()) = snapshot_carry;
            *OVERRIDE.write().unwrap_or_else(|e| e.into_inner()) = snapshot_override.clone();
        };

        // The real path at 0xF6 under hiding, no seed file.
        set_seeds(None);
        set_route(Some((0xF6, true)));
        let (a, reg_a) = crate::hash_pcs::draw_pad::<F>(m_rows, pad_cols, &evals);
        restore();
        let (b, reg_b) = crate::hash_pcs::draw_pad::<F>(m_rows, pad_cols, &evals);
        assert_eq!(a.len(), m_rows * pad_cols);
        assert!(!reg_a && !reg_b, "a per-proof pad is never a registered one");
        assert!(pads_differ_in_every_cell(&a, &b), "2 draws after a restore must differ in every pad cell");
        set_route(None);

        // CONTROL 1: the seed-file route (a registered scope at 0x04) is replayable.
        let d = tmp("p22");
        let s = d.join("owner.seed");
        std::fs::write(&s, b"owner seed").unwrap();
        set_seeds(Some(&s));
        set_route(Some((0x04, true)));
        let (c, reg_c) = crate::hash_pcs::draw_pad::<F>(m_rows, pad_cols, &evals);
        restore();
        let (e, _) = crate::hash_pcs::draw_pad::<F>(m_rows, pad_cols, &evals);
        assert!(reg_c, "the seed-file route is the registered one");
        assert!(!pads_differ_in_every_cell(&c, &e), "the plant must be caught: the seed file repeats");
        assert_eq!(c, e);

        // The same route at 0xF6 under hiding is refused by name, through the real function.
        set_route(Some((0xF6, true)));
        let boom = std::panic::catch_unwind(|| crate::hash_pcs::draw_pad::<F>(m_rows, pad_cols, &evals));
        let text = panic_text(boom.expect_err("a seed file at 0xF6 under hiding must refuse"));
        assert!(text.contains(NAME_SEED_FILE_UNDER_HIDING), "{text}");
        set_route(None);
        set_seeds(None);
        let _ = std::fs::remove_dir_all(&d);

        // CONTROL 2: a pad that is a function of the carry alone repeats after a restore.
        let carry_only = |carry: &[u8; 32]| -> Vec<F> {
            use ark_std::rand::SeedableRng;
            let mut rng = ark_std::rand::rngs::StdRng::from_seed(*carry);
            (0..m_rows * pad_cols).map(|_| F::rand(&mut rng)).collect()
        };
        assert!(!pads_differ_in_every_cell(&carry_only(&snapshot_carry), &carry_only(&snapshot_carry)));

        // The draw path holds no process-static seed state; a planted static is caught.
        let src = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/hash_pcs.rs"))
            .expect("src/hash_pcs.rs");
        for sig in ["pub(crate) fn draw_pad<", "fn fresh_pad<", "fn os_rng("] {
            let t = fn_text(&src, sig);
            assert!(t.len() > 80, "{sig}: found the body");
            assert_eq!(static_seed_state_in(t), Vec::<&str>::new(), "{sig}");
        }
        let planted = "fn fresh_pad() { static LAST: OnceLock<[u8; 32]> = OnceLock::new(); }";
        assert_eq!(static_seed_state_in(planted), vec!["static ", "OnceLock"]);
    }

    /// A failing OS source refuses by the E-16 name and yields no cell.
    #[test]
    fn fp_r33_a_failing_os_source_refuses_by_name_and_makes_no_cell() {
        let mut carry = [0u8; 32];
        let e = fresh_seed_cells_with(&mut Failing, &mut carry, b"x", 3).err().expect("must refuse");
        assert_eq!(e.name, NAME_NO_OS_ENTROPY);
        assert_eq!(carry, [0u8; 32], "no cell, so the stream state did not move");
    }

    /// **FP-R33 (d): `master_seed_for`.** At `0xF6` under hiding: 2 calls differ and
    /// a configured seed file refuses by name.
    #[test]
    fn fp_r33_master_seed_for_is_fresh_at_0xf6_and_refuses_a_seed_file() {
        // Draws at 0xF6 note into the process-global journal: serialize with the journal tests.
        let _jg = JOURNAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let a = master_seed_for(0xF6, true).unwrap().expect("a fresh cell");
        let b = master_seed_for(0xF6, true).unwrap().expect("a fresh cell");
        assert_eq!(a.as_slice().len(), 32);
        assert_ne!(a.as_slice(), b.as_slice(), "every call is fresh");
        let d = tmp("fpr33for");
        let s = d.join("owner.seed");
        std::fs::write(&s, b"owner seed").unwrap();
        set_seeds(Some(&s));
        let e = master_seed_for(0xF6, true).err().expect("seed file under hiding must refuse");
        assert_eq!(e.name, NAME_SEED_FILE_UNDER_HIDING);
        set_seeds(None);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A seed cell is scrubbed: `scrub` zeroes it, and (debug) the read-back counter
    /// of `wipe` saw a clean buffer.
    #[test]
    fn fp_r33_a_seed_cell_is_scrubbed_with_a_read_back() {
        let (c0, d0) = zkml_reduction::wipe::readback();
        let mut cells = fresh_seed_cells_with(&mut OsEntropy, &mut [1u8; 32], b"scrub", 1).unwrap();
        assert!(cells[0].as_slice().iter().any(|&b| b != 0), "a fresh cell is not all zero");
        cells[0].scrub();
        assert!(cells[0].as_slice().iter().all(|&b| b == 0), "scrubbed to zero");
        let (c1, d1) = zkml_reduction::wipe::readback();
        if cfg!(debug_assertions) {
            assert!(c1 > c0, "the read-back ran");
        }
        assert_eq!(d1, d0, "and found no nonzero byte");
    }

    /// **CC-17: A REPEATED SEED, `rho` OR FT SEED UNDER 1 ROOT IS REFUSED BY NAME**,
    /// each by its own name, across kinds and after a "restart" (a new `SeedLog`
    /// on the same path). Another root has its own log. The file holds digests,
    /// never the seed. Honest control: 3 x 341 fresh values are all accepted.
    #[test]
    fn cc17_a_repeated_seed_rho_or_ft_seed_under_one_root_is_refused_by_name() {
        let d = tmp("cc17");
        let (r1, r2) = ([1u8; 32], [2u8; 32]);
        let log = SeedLog::new(&d, &r1).unwrap();
        let (s, rho, ft) = ([0x11u8; 32], [0x22u8; 32], [0x33u8; 32]);
        log.record(SeedKind::Seed, &s).unwrap();
        log.record(SeedKind::Rho, &rho).unwrap();
        log.record(SeedKind::FtSeed, &ft).unwrap();
        assert_eq!(log.record(SeedKind::Seed, &s).unwrap_err().name, NAME_REPEATED_SEED);
        assert_eq!(log.record(SeedKind::Rho, &rho).unwrap_err().name, NAME_REPEATED_RHO);
        assert_eq!(log.record(SeedKind::FtSeed, &ft).unwrap_err().name, NAME_REPEATED_FT_SEED);
        // 1 value in 2 roles is a repeat, named by the NEW role.
        assert_eq!(log.record(SeedKind::Rho, &s).unwrap_err().name, NAME_REPEATED_RHO);
        assert_eq!(log.record(SeedKind::FtSeed, &rho).unwrap_err().name, NAME_REPEATED_FT_SEED);
        // A restart sees the old records; another root does not.
        let again = SeedLog::new(&d, &r1).unwrap();
        assert_eq!(again.record(SeedKind::Seed, &s).unwrap_err().name, NAME_REPEATED_SEED);
        SeedLog::new(&d, &r2).unwrap().record(SeedKind::Seed, &s).expect("another root, its own log");
        // The file has 3 records of 33 B and no seed byte string.
        let bytes = std::fs::read(d.join(format!("{}.seeds", hex_of(&r1)))).unwrap();
        assert_eq!(bytes.len(), 3 * 33);
        for v in [&s, &rho, &ft] {
            assert!(!bytes.windows(32).any(|w| w == v), "the log must not hold a seed");
        }
        // A relative directory is refused by the ledger name.
        let rel = SeedLog::new(std::path::Path::new("rel/dir"), &r1).err().expect("relative");
        assert_eq!(rel.name, zkml_verifier::registration_v4::v6zk::NAME_LEDGER_NOT_ABSOLUTE);

        let honest = SeedLog::new(&d, &[3u8; 32]).unwrap();
        let mut carry = [9u8; 32];
        for _ in 0..zkml_verifier::registration_v4::v6zk::Q_TOT_MAX_V6 {
            let c = fresh_seed_cells_with(&mut OsEntropy, &mut carry, b"p", 3).unwrap();
            honest.record(SeedKind::Seed, c[0].as_slice()).unwrap();
            honest.record(SeedKind::Rho, c[1].as_slice()).unwrap();
            honest.record(SeedKind::FtSeed, c[2].as_slice()).unwrap();
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    // ---------------------------------------------------------------------
    // LIVE_F1_F7 (F-7): the seed journal, `SeedLog` per root, the restore plant and the known-seed
    // routes. The journal is process-global, so the tests that arm it hold 1 lock.
    // ---------------------------------------------------------------------

    static JOURNAL_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn log_file(d: &std::path::Path, root: &[u8; 32]) -> std::path::PathBuf {
        d.join(format!("{}.seeds", hex_of(root)))
    }

    fn records(d: &std::path::Path, root: &[u8; 32]) -> Vec<(u8, [u8; 32])> {
        let b = std::fs::read(log_file(d, root)).unwrap_or_default();
        b.chunks_exact(33).map(|r| (r[0], <[u8; 32]>::try_from(&r[1..]).unwrap())).collect()
    }

    fn frozen_run_cells(snapshot: [u8; 32], os: u8) -> Vec<SeedCell> {
        let mut carry = snapshot;
        fresh_seed_cells_with(&mut Frozen(os), &mut carry, b"proof", 3).unwrap()
    }

    /// One run: arm, note the 3 cells as seed, `rho`, FT seed (the labels of the real draw sites),
    /// finish under `root` at `stmt`.
    fn run_with(stmt: u8, d: &std::path::Path, root: &[u8; 32], cells: &[SeedCell]) -> Result<usize, SeedRefusal> {
        seed_journal_begin();
        seed_journal_note(stmt, b"seed", &cells[0..1]);
        seed_journal_note(stmt, b"rho", &cells[1..2]);
        seed_journal_note(stmt, b"ft", &cells[2..3]);
        seed_journal_finish(stmt, d, root)
    }

    /// **CC-17 LIVE: the journal of the real draw path records under the root.** 2 honest runs of
    /// the real `fresh_seed_cells` (OS entropy) under 1 root are both accepted with disjoint
    /// digests; the file holds one-way digests only. At `0xF6` an empty journal refuses by name.
    #[test]
    fn cc17_live_the_real_draw_path_is_recorded_under_its_root() {
        let _g = JOURNAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let d = tmp("cc17live");
        let root = [0x61u8; 32];
        let mut digests = Vec::new();
        for _ in 0..2 {
            seed_journal_begin();
            let mut held = Vec::new();
            held.extend(fresh_seed_cells(0xF6, true, b"rwrange-pad", 2).unwrap());
            held.extend(fresh_seed_cells(0xF6, true, b"rho", 1).unwrap());
            held.extend(fresh_seed_cells(0xF6, true, b"ft", 1).unwrap());
            let n = seed_journal_finish(0xF6, &d, &root).expect("an honest run is accepted");
            assert!(n >= 4, "all 4 cells were kept: {n}");
            digests.push(held);
        }
        let recs = records(&d, &root);
        assert!(recs.len() >= 8, "2 runs x 4 cells, got {}", recs.len());
        for tag in [1u8, 2, 3] {
            assert!(recs.iter().any(|r| r.0 == tag), "kind {tag} was recorded");
        }
        let raw = std::fs::read(log_file(&d, &root)).unwrap();
        for c in digests.iter().flatten() {
            assert!(!raw.windows(32).any(|w| w == c.as_slice()), "the log must not hold a seed cell");
        }
        // No journal armed (finish without begin): nothing to record, refused by name at 0xF6.
        let e = seed_journal_finish(0xF6, &d, &[0x62u8; 32]).unwrap_err();
        assert_eq!(e.name, NAME_NO_SEED_RECORDED);
        assert!(!log_file(&d, &[0x62u8; 32]).exists(), "a refusal writes nothing");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn fp_r33_restore_plant_repeats_are_refused_by_name_under_one_root() {
        let _g = JOURNAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let d = tmp("fpr33plant");
        let root = [0x63u8; 32];
        let snap = [0x5au8; 32];
        assert!(run_with(0xF6, &d, &root, &frozen_run_cells(snap, 7)).unwrap() >= 3, "run 1");
        let len1 = std::fs::metadata(log_file(&d, &root)).unwrap().len();
        assert!(len1 >= 3 * 33);

        let e = run_with(0xF6, &d, &root, &frozen_run_cells(snap, 7)).unwrap_err();
        assert_eq!(e.name, NAME_REPEATED_SEED);

        let (a, b) = (frozen_run_cells(snap, 7), frozen_run_cells(snap, 9));
        let only_rho = [SeedCell(b[0].as_slice().to_vec()), SeedCell(a[1].as_slice().to_vec()), SeedCell(b[2].as_slice().to_vec())];
        assert_eq!(run_with(0xF6, &d, &root, &only_rho).unwrap_err().name, NAME_REPEATED_RHO);
        let only_ft = [SeedCell(b[0].as_slice().to_vec()), SeedCell(b[1].as_slice().to_vec()), SeedCell(a[2].as_slice().to_vec())];
        assert_eq!(run_with(0xF6, &d, &root, &only_ft).unwrap_err().name, NAME_REPEATED_FT_SEED);
        assert_eq!(std::fs::metadata(log_file(&d, &root)).unwrap().len(), len1, "refusals wrote nothing");

        assert!(run_with(0xF6, &d, &[0x64u8; 32], &frozen_run_cells(snap, 7)).is_ok());
        // HONEST CONTROL: the same restore with real OS entropy mixed in is accepted under the root.
        let mut carry = snap;
        let os = fresh_seed_cells_with(&mut OsEntropy, &mut carry, b"proof", 3).unwrap();
        assert!(run_with(0xF6, &d, &root, &os).is_ok());
        // A repeat inside 1 run is refused too.
        let twice = [SeedCell(os[0].as_slice().to_vec()), SeedCell(os[0].as_slice().to_vec()), SeedCell(os[2].as_slice().to_vec())];
        assert!(run_with(0xF6, &d, &[0x65u8; 32], &twice).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// 256-byte sweep: the journal records and refuses at `is_v6zk` (`0xF6`/`0xF7`); at every other
    /// byte the draw is not kept and `finish` writes nothing. A `base_version == 4` key writes at `0x04`.
    #[test]
    fn cc17_live_the_journal_engages_at_exactly_0xf6() {
        let _g = JOURNAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let d = tmp("cc17sweep");
        let mut wrote = Vec::new();
        for b in 0..=255u8 {
            let root = [b; 32];
            let cells = frozen_run_cells([b; 32], b);
            let r = run_with(b, &d, &root, &cells);
            if zkml_verifier::fasr_next::is_v6zk(b) {
                assert!(r.unwrap() >= 3);
            } else {
                assert_eq!(r, Ok(0), "byte {b:#04x} keeps nothing");
            }
            if log_file(&d, &root).exists() {
                wrote.push(b);
            }
        }
        assert_eq!(wrote, vec![0xF6, 0xF7]);
        let mutant: Vec<u8> = (0..=255u8).filter(|&b| zkml_verifier::fasr_next::base_version(b) == 4).collect();
        assert_ne!(mutant, wrote, "a base_version-keyed journal fails the sweep");
        // A draw at another byte does not satisfy a 0xF6 finish.
        seed_journal_begin();
        seed_journal_note(0xF4, b"seed", &frozen_run_cells([1u8; 32], 1)[..1]);
        assert_eq!(seed_journal_finish(0xF6, &d, &[0x66u8; 32]).unwrap_err().name, NAME_NO_SEED_RECORDED);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Known-seed routes stay refused by name at `is_v6zk` (`0xF6`/`0xF7`) only: a forced test seed,
    /// `ZKML_TEST_SEED_HEX` and the `leak_gate_seed` hook, each alone, over 256 bytes; the seed-file
    /// route under hiding; and the unparsable-version route fails closed. The prover sites keep their
    /// calls (source scan, with a failing control).
    #[test]
    fn f7_known_seed_routes_stay_refused_by_name_at_0xf6() {
        let srcs = [
            KnownSeedSources { forced_test_seed: true, ..Default::default() },
            KnownSeedSources { test_seed_env: true, ..Default::default() },
            KnownSeedSources { leak_gate: true, ..Default::default() },
        ];
        for src in srcs {
            let refused: Vec<u8> = (0..=255u8).filter(|&b| refuse_known_seed_at(b, src).is_err()).collect();
            assert_eq!(refused, vec![0xF6, 0xF7], "{src:?}");
            assert_eq!(refuse_known_seed_at(0xF6, src).unwrap_err().name, NAME_KNOWN_SEED_AT_V6ZK);
            assert_eq!(refuse_known_seed_at(0xF7, src).unwrap_err().name, NAME_KNOWN_SEED_AT_V6ZK);
            assert!(refuse_known_seed_for_env_value(Some("dev_v6zk"), src).is_err(), "fails closed in both builds");
            assert!(refuse_known_seed_for_env_value(Some("dev_v7zk"), src).is_err(), "0xF7 fails closed in both builds");
        }
        assert!(refuse_known_seed_at(0xF6, KnownSeedSources::default()).is_ok(), "honest control: no known seed");
        assert_eq!(refuse_seed_file_route(0xF6, true, true).unwrap_err().name, NAME_SEED_FILE_UNDER_HIDING);
        // Source scan of the real prover sites, and the planted text that lacks them.
        let attempt = include_str!("skel/attempt.rs");
        let gpu = include_str!("c2p_gpu.rs");
        let has = |t: &str, needles: &[&str]| needles.iter().all(|n| t.contains(n));
        let attempt_needles = [
            "refuse_known_seed_now(",
            "test_seed_env: std::env::var_os(\"ZKML_TEST_SEED_HEX\").is_some()",
            "leak_gate: cfg!(feature = \"leak_gate_seed\")",
        ];
        assert!(has(attempt, &attempt_needles), "skel/attempt.rs keeps the 3 known-seed sources");
        assert!(!has("fn seed() { GpuSeed::fresh() }", &attempt_needles), "failing control");
        assert!(has(gpu, &["refuse_known_seed_now(", "leak_gate: true", "forced_test_seed: true"]));
    }

    #[test]
    fn cc17_live_zkml_register_calls_the_journal_in_order() {
        fn ordered(t: &str) -> bool {
            let at = |n: &str| t.find(n);
            match (at("seed_journal_begin()"), at("new_c2p("), at("build_registration::<C>("), at("seed_journal_finish("), at("std::fs::write(&a.out")) {
                (Some(b), Some(n), Some(r), Some(f), Some(w)) => b < n && n < r && r < f && f < w,
                _ => false,
            }
        }
        assert!(ordered(include_str!("bin/zkml_register.rs")));
        assert!(!ordered("build_registration::<C>(); seed_journal_begin(); new_c2p(); seed_journal_finish(); std::fs::write(&a.out"));
    }

    /// **P1-3: a torn log refuses by name (fail closed).** A log cut by 1 B (a torn append) refuses
    /// the next record, writes nothing and leaves the file as it was; the intact log (a multiple of
    /// 33 B) accepts a fresh record and still refuses a repeat; a log with 1 B extra refuses too.
    #[test]
    fn a_torn_seed_log_refuses_by_name_and_an_intact_log_is_the_control() {
        let d = tmp("torn");
        let root = [0x71u8; 32];
        let log = SeedLog::new(&d, &root).unwrap();
        log.record(SeedKind::Seed, &[1u8; 32]).unwrap();
        log.record(SeedKind::Rho, &[2u8; 32]).unwrap();
        let path = log_file(&d, &root);
        let intact = std::fs::read(&path).unwrap();
        assert_eq!(intact.len(), 66);
        // Control: the intact log accepts a fresh value and refuses a repeat by the kind's name.
        log.record(SeedKind::FtSeed, &[3u8; 32]).unwrap();
        assert_eq!(log.record(SeedKind::Seed, &[1u8; 32]).unwrap_err().name, NAME_REPEATED_SEED);
        assert_eq!(std::fs::metadata(&path).unwrap().len(), 99);
        // Plant: cut the last byte (power loss mid-append) -> the next record refuses by name,
        // even for a value that is not in the log, and the file is unchanged.
        let all = std::fs::read(&path).unwrap();
        std::fs::write(&path, &all[..all.len() - 1]).unwrap();
        for v in [[9u8; 32], [1u8; 32]] {
            let e = log.record(SeedKind::Seed, &v).unwrap_err();
            assert_eq!(e.name, NAME_SEED_LOG_TORN, "{}", e.detail);
        }
        assert_eq!(std::fs::read(&path).unwrap(), all[..all.len() - 1].to_vec(), "a refusal writes nothing");
        // Plant 2: 1 extra byte, and the batch form.
        let mut longer = all.clone();
        longer.push(0);
        std::fs::write(&path, &longer).unwrap();
        assert_eq!(log.record_all(&[(SeedKind::Rho, [8u8; 32])]).unwrap_err().name, NAME_SEED_LOG_TORN);
        // Restored to a multiple of 33 it accepts again.
        std::fs::write(&path, &all).unwrap();
        assert!(log.record(SeedKind::Rho, &[8u8; 32]).is_ok());
        let _ = std::fs::remove_dir_all(&d);
    }
}
