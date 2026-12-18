use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};

use super::v6zk::Refusal;
use super::wrange::sha256;

/// CC-03 gate string (the ledger gate of the row).
pub const NAME_REG_KEY_REPEATED: &str = "registration opening repeated for k_R";
/// The lock file could not be made or read for a reason other than "exists".
pub const NAME_REG_KEY_LOCK_IO: &str = "registration key lock could not be made";
/// Optional host custody registry directory override (must be an absolute path).
pub const ENV_KEY_REGISTRY_DIR: &str = "FASR_KEY_REGISTRY_DIR";

const DOMAIN: &[u8] = b"FASR-V6ZK-KR-FP-v1";

pub fn key_fingerprint(key: &[u8; 32]) -> [u8; 32] {
    let mut b = DOMAIN.to_vec();
    b.extend_from_slice(key);
    sha256(&b)
}

/// The path lock beside the key file: `<key_file>.reg_used`.
pub fn path_lock_of(key_file: &Path) -> PathBuf {
    let mut s = key_file.as_os_str().to_owned();
    s.push(".reg_used");
    PathBuf::from(s)
}

/// The fingerprint lock in the directory of the key file.
pub fn fp_lock_of(key_file: &Path, fp: &[u8; 32]) -> PathBuf {
    let hex: String = fp[..16].iter().map(|b| format!("{b:02x}")).collect();
    let dir = key_file.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    dir.join(format!(".kR_{hex}.reg_used"))
}

/// The host custody-registry fingerprint lock for `k_R` (full 32 B digest, distinct from `.kR_*`).
pub fn registry_fp_lock_of(registry_dir: &Path, fp: &[u8; 32]) -> PathBuf {
    let hex: String = fp.iter().map(|b| format!("{b:02x}")).collect();
    registry_dir.join(format!("kR_{hex}.reg_used"))
}

/// Resolve the default shared host custody-registry directory.
/// Precedence: `FASR_KEY_REGISTRY_DIR` (if set, must be absolute; fails closed if empty/relative),
/// then `XDG_STATE_HOME/fasr/reg_key_registry` (if absolute), then
/// `HOME/.local/state/fasr/reg_key_registry` (if absolute). Fails closed if none is absolute.
pub fn default_key_registry_dir() -> Result<PathBuf, Refusal> {
    if let Some(v) = std::env::var_os(ENV_KEY_REGISTRY_DIR) {
        let p = PathBuf::from(v);
        if p.as_os_str().is_empty() || !p.is_absolute() {
            return Err(Refusal {
                name: NAME_REG_KEY_LOCK_IO,
                site: "Registration",
                detail: format!("{ENV_KEY_REGISTRY_DIR} must be a non-empty absolute path: {p:?}"),
            });
        }
        return Ok(p);
    }
    if let Some(v) = std::env::var_os("XDG_STATE_HOME") {
        let p = PathBuf::from(v);
        if p.is_absolute() {
            return Ok(p.join("fasr").join("reg_key_registry"));
        }
    }
    if let Some(v) = std::env::var_os("HOME") {
        let p = PathBuf::from(v);
        if p.is_absolute() {
            return Ok(p.join(".local").join("state").join("fasr").join("reg_key_registry"));
        }
    }
    Err(Refusal {
        name: NAME_REG_KEY_LOCK_IO,
        site: "Registration",
        detail: format!("no absolute custody registry dir (set --key-registry or {ENV_KEY_REGISTRY_DIR})"),
    })
}

fn read_key(key_file: &Path) -> Option<[u8; 32]> {
    let b = std::fs::read(key_file).ok()?;
    b.as_slice().try_into().ok()
}

fn lock_body(fp: Option<&[u8; 32]>) -> Vec<u8> {
    let hex = fp.map(|f| f.iter().map(|b| format!("{b:02x}")).collect::<String>()).unwrap_or_default();
    format!("registration opening claimed; key digest {hex}\n").into_bytes()
}

fn create_excl(p: &Path, body: &[u8]) -> Result<(), Refusal> {
    match OpenOptions::new().write(true).create_new(true).open(p) {
        Ok(mut f) => f
            .write_all(body)
            .and_then(|_| f.sync_all())
            .map_err(|e| Refusal { name: NAME_REG_KEY_LOCK_IO, site: "Registration", detail: format!("{p:?}: {e}") }),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Err(Refusal {
            name: NAME_REG_KEY_REPEATED,
            site: "Registration",
            detail: format!("{p:?} exists"),
        }),
        Err(e) => Err(Refusal { name: NAME_REG_KEY_LOCK_IO, site: "Registration", detail: format!("{p:?}: {e}") }),
    }
}

/// The claim on 1 key. Dropped without [`KeyLock::commit`], it removes the files it made.
#[derive(Debug)]
pub struct KeyLock {
    made: Vec<PathBuf>,
    registry_dir: Option<PathBuf>,
    committed: bool,
}

impl KeyLock {
    /// Claim the path lock, and the fingerprint lock if the key file already holds a key.
    /// `Err(NAME_REG_KEY_REPEATED)` if either exists. Atomic per file; a 2nd file that fails
    /// removes the 1st.
    pub fn claim(key_file: &Path) -> Result<KeyLock, Refusal> {
        let mut me = KeyLock { made: Vec::new(), registry_dir: None, committed: false };
        let fp = read_key(key_file).map(|k| key_fingerprint(&k));
        let p = path_lock_of(key_file);
        create_excl(&p, &lock_body(fp.as_ref()))?;
        me.made.push(p);
        if let Some(fp) = fp.as_ref() {
            let fpl = fp_lock_of(key_file, fp);
            create_excl(&fpl, &lock_body(Some(fp)))?;
            me.made.push(fpl);
        }
        Ok(me)
    }

    /// Attach a shared host custody-registry directory to this lock (must be absolute).
    /// Creates `registry_dir` if absent, and if `key_file` already holds 32 B, atomically claims
    /// the cross-directory fingerprint lock `registry_fp_lock_of(registry_dir, &fp)` immediately.
    /// When `key_file` does not exist yet, [`KeyLock::seal_fp`] claims the registry lock as soon
    /// as the key file is created.
    pub fn attach_registry(&mut self, registry_dir: &Path, key_file: &Path) -> Result<(), Refusal> {
        if !registry_dir.is_absolute() {
            return Err(Refusal {
                name: NAME_REG_KEY_LOCK_IO,
                site: "Registration",
                detail: format!("custody registry dir must be absolute: {registry_dir:?}"),
            });
        }
        std::fs::create_dir_all(registry_dir).map_err(|e| Refusal {
            name: NAME_REG_KEY_LOCK_IO,
            site: "Registration",
            detail: format!("create registry dir {registry_dir:?}: {e}"),
        })?;
        self.registry_dir = Some(registry_dir.to_path_buf());
        if let Some(k) = read_key(key_file) {
            let fp = key_fingerprint(&k);
            let rp = registry_fp_lock_of(registry_dir, &fp);
            if !self.made.contains(&rp) {
                create_excl(&rp, &lock_body(Some(&fp)))?;
                self.made.push(rp);
            }
        }
        Ok(())
    }

    /// Claim the local path/fingerprint locks AND attach a shared host custody-registry directory.
    /// If the registry lock already exists (e.g. a copy of `k_R` in another directory), returns
    /// `Err(NAME_REG_KEY_REPEATED)` and drops any local lock files created by this call.
    pub fn claim_with_registry(key_file: &Path, registry_dir: &Path) -> Result<KeyLock, Refusal> {
        let mut me = Self::claim(key_file)?;
        me.attach_registry(registry_dir, key_file)?;
        Ok(me)
    }

    /// Add the local fingerprint lock (and the shared registry fingerprint lock when attached)
    /// once the key file exists (a key made by this run). Idempotent for locks this value made;
    /// `Err(NAME_REG_KEY_REPEATED)` if another claim holds either lock.
    pub fn seal_fp(&mut self, key_file: &Path) -> Result<(), Refusal> {
        let Some(k) = read_key(key_file) else {
            return Err(Refusal { name: NAME_REG_KEY_LOCK_IO, site: "Registration", detail: "key file is not 32 B".into() });
        };
        let fp = key_fingerprint(&k);
        let body = lock_body(Some(&fp));
        let p = fp_lock_of(key_file, &fp);
        if !self.made.contains(&p) {
            create_excl(&p, &body)?;
            self.made.push(p);
        }
        if let Some(reg_dir) = self.registry_dir.clone() {
            let rp = registry_fp_lock_of(&reg_dir, &fp);
            if !self.made.contains(&rp) {
                create_excl(&rp, &body)?;
                self.made.push(rp);
            }
        }
        Ok(())
    }

    /// The registration charge begins: the files stay on disk from here, whatever happens next.
    pub fn commit(&mut self) {
        self.committed = true;
    }

    /// The files this value made.
    pub fn files(&self) -> &[PathBuf] {
        &self.made
    }
}

impl Drop for KeyLock {
    fn drop(&mut self) {
        if !self.committed {
            for p in &self.made {
                let _ = std::fs::remove_file(p);
            }
        }
    }
}
