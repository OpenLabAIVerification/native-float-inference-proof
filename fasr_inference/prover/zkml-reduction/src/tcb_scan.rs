use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------
// workspace enumeration
// ---------------------------------------------------------------------------

/// One workspace crate: its name, its root directory, and its manifest text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CrateInfo {
    pub name: String,
    pub dir: PathBuf,
    pub manifest: String,
}

impl CrateInfo {
    pub fn src(&self) -> PathBuf {
        self.dir.join("src")
    }

    pub fn source_dirs(&self) -> Vec<PathBuf> {
        ["src", "tests", "examples", "benches"]
            .iter()
            .map(|d| self.dir.join(d))
            .filter(|p| p.is_dir())
            .collect()
    }

    /// Every `.rs` file Cargo compiles for this crate, including `build.rs`.
    pub fn rust_files(&self) -> Vec<PathBuf> {
        let mut out: Vec<PathBuf> = self.source_dirs().iter().flat_map(|d| rust_files(d)).collect();
        let b = self.dir.join("build.rs");
        if b.is_file() {
            out.push(b);
        }
        out.sort();
        out
    }

    /// Declared dependency names, by section, in EVERY section form.
    pub fn dependencies(&self) -> Vec<(String, String)> {
        declared_dependencies(&self.manifest)
    }

    /// Does this crate declare a `[[bin]]` with the given name?
    pub fn declares_bin(&self, bin: &str) -> bool {
        let mut in_bin = false;
        for line in self.manifest.lines() {
            let l = line.trim();
            if l.starts_with('[') {
                in_bin = l == "[[bin]]";
                continue;
            }
            if in_bin && l.starts_with("name") {
                if let Some(v) = l.split('=').nth(1) {
                    if v.trim().trim_matches('"') == bin {
                        return true;
                    }
                }
            }
        }
        false
    }
}

/// The workspace root: the nearest ancestor of THIS crate whose manifest carries
/// a `[workspace]` table. Resolved from `CARGO_MANIFEST_DIR` of `zkml-reduction`,
/// so it is the same answer whichever crate's test process calls it.
pub fn workspace_root() -> PathBuf {
    let mut d = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    loop {
        let m = d.join("Cargo.toml");
        if let Ok(t) = std::fs::read_to_string(&m) {
            if t.lines().any(|l| l.trim() == "[workspace]") {
                return d;
            }
        }
        assert!(d.pop(), "no ancestor of {:?} carries a [workspace] table", env!("CARGO_MANIFEST_DIR"));
    }
}

fn read(p: &Path) -> String {
    std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// `name = "..."` from the manifest's `[package]` table.
fn package_name(manifest: &str) -> Option<String> {
    let mut in_pkg = false;
    for line in manifest.lines() {
        let l = line.trim();
        if l.starts_with('[') {
            in_pkg = l == "[package]";
            continue;
        }
        if in_pkg && l.starts_with("name") {
            if let Some(v) = l.split('=').nth(1) {
                return Some(v.trim().trim_matches('"').to_string());
            }
        }
    }
    None
}

/// The `members` array of the `[workspace]` table, single- or multi-line.
fn workspace_members(manifest: &str) -> Vec<String> {
    let Some(ws) = manifest.find("[workspace]") else { return Vec::new() };
    let rest = &manifest[ws..];
    // The next section header ends the table.
    let end = rest[1..].find("\n[").map(|i| i + 1).unwrap_or(rest.len());
    let table = &rest[..end];
    let Some(m) = table.find("members") else { return Vec::new() };
    let after = &table[m..];
    let Some(open) = after.find('[') else { return Vec::new() };
    let Some(close) = after[open..].find(']') else { return Vec::new() };
    let arr = &after[open + 1..open + close];
    arr.split(',')
        .map(|s| s.trim().trim_matches('"').to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

/// **Every crate in the workspace, from the manifest.** The root package first
/// (it is a member implicitly), then `[workspace] members` in declaration order.
pub fn workspace_crates() -> Vec<CrateInfo> {
    let root = workspace_root();
    let ws_manifest = read(&root.join("Cargo.toml"));
    let mut out = Vec::new();
    if let Some(name) = package_name(&ws_manifest) {
        out.push(CrateInfo { name, dir: root.clone(), manifest: ws_manifest.clone() });
    }
    for m in workspace_members(&ws_manifest) {
        let dir = root.join(&m);
        let manifest = read(&dir.join("Cargo.toml"));
        let name = package_name(&manifest).unwrap_or(m);
        out.push(CrateInfo { name, dir, manifest });
    }
    out
}

/// The PROVER: the workspace root package. Named here once so no gate has to
/// spell it, and so the answer moves with the manifest rather than with a
/// literal.
pub fn prover_crate() -> CrateInfo {
    let root = workspace_root();
    workspace_crates()
        .into_iter()
        .find(|c| c.dir == root)
        .expect("the workspace root manifest must declare a [package]")
}

/// Workspace crates this crate names in ANY dependency section.
fn workspace_edges(c: &CrateInfo, all: &[CrateInfo]) -> Vec<String> {
    let names: Vec<&str> = all.iter().map(|x| x.name.as_str()).collect();
    c.dependencies()
        .into_iter()
        .map(|(_, n)| n)
        .filter(|n| names.contains(&n.as_str()))
        .collect()
}

pub fn tcb_crates() -> Vec<CrateInfo> {
    let all = workspace_crates();
    let prover = prover_crate();
    all.iter()
        .filter(|c| c.name != prover.name && !reaches(c, &prover.name, &all))
        .cloned()
        .collect()
}

/// **THE SCAN SET: every workspace crate that is not the prover.**
///
/// Purely an enumeration: it makes no claim about what those crates depend on,
/// and so it can never SHRINK because of the very defect a gate is looking for.
/// That separation is deliberate: [`tcb_crates`] is the graph-derived CLAIM that
/// each of these is prover-free, and
/// [`tests::the_tcb_set_is_derived_and_not_a_hardcoded_pair`] asserts the two
/// sets are equal. A dev-dependency on the prover therefore fails the equality
/// while every source scan keeps its full coverage.
pub fn non_prover_crates() -> Vec<CrateInfo> {
    let prover = prover_crate();
    workspace_crates().into_iter().filter(|c| c.name != prover.name).collect()
}

fn reaches(from: &CrateInfo, target: &str, all: &[CrateInfo]) -> bool {
    let mut seen: Vec<String> = vec![from.name.clone()];
    let mut stack: Vec<String> = workspace_edges(from, all);
    while let Some(n) = stack.pop() {
        if n == target {
            return true;
        }
        if seen.contains(&n) {
            continue;
        }
        seen.push(n.clone());
        if let Some(c) = all.iter().find(|c| c.name == n) {
            stack.extend(workspace_edges(c, all));
        }
    }
    false
}

// ---------------------------------------------------------------------------
// manifest parsing: the bug that let the two original boundary gates through
// ---------------------------------------------------------------------------

pub fn declared_dependencies(manifest: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut section = String::new();
    for line in manifest.lines() {
        let l = line.trim();
        if let Some(hdr) = l.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            let parts = split_toml_header(hdr.trim());
            let is_dep =
                |p: &str| p == "dependencies" || p == "dev-dependencies" || p == "build-dependencies";
            if let Some(last) = parts.last() {
                if is_dep(last) {
                    section = last.clone();
                    continue;
                }
                if parts.len() >= 2 && is_dep(&parts[parts.len() - 2]) {
                    out.push((parts[parts.len() - 2].clone(), last.clone()));
                    section = String::new();
                    continue;
                }
            }
            section = String::new();
            continue;
        }
        if section.is_empty() || l.is_empty() || l.starts_with('#') {
            continue;
        }
        let name = l.split(['=', ' ']).next().unwrap_or("").trim();
        if !name.is_empty() {
            out.push((section.clone(), name.trim_matches('"').to_string()));
        }
    }
    out
}

/// Split `target."cfg(unix)".dev-dependencies` on `.`, respecting quotes.
fn split_toml_header(hdr: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut in_q = false;
    for c in hdr.chars() {
        match c {
            '"' => in_q = !in_q,
            '.' if !in_q => {
                parts.push(cur.trim().to_string());
                cur.clear();
            }
            _ => cur.push(c),
        }
    }
    parts.push(cur.trim().to_string());
    parts.retain(|p| !p.is_empty());
    parts
}

// ---------------------------------------------------------------------------
// file enumeration
// ---------------------------------------------------------------------------

/// RECURSIVE. A flat `read_dir` is how `src/bin/zkml_verify_file.rs`: the one
/// file whose whole purpose is to construct no prover object: stayed invisible
/// to the gate that bans prover objects.
pub fn rust_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "rs") {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

/// Comments, string literals and character literals replaced by spaces, with
/// every byte offset and every newline preserved.
///
/// Brace counting on this copy cannot be fooled by a `"{"` in a format string, a
/// `}` in a prose comment, or a `#[cfg(test)]` quoted inside a doc example: all
/// three occur in this tree, and all three would otherwise decide where a test
/// module ends.
fn blank_literals_and_comments(src: &str) -> Vec<u8> {
    let b = src.as_bytes();
    let n = b.len();
    let mut out = b.to_vec();
    let wipe = |out: &mut Vec<u8>, from: usize, to: usize| {
        for k in from..to.min(n) {
            if b[k] != b'\n' {
                out[k] = b' ';
            }
        }
    };
    let mut i = 0usize;
    while i < n {
        // line comment (doc comments included: they are comments)
        if b[i] == b'/' && i + 1 < n && b[i + 1] == b'/' {
            let mut j = i;
            while j < n && b[j] != b'\n' {
                j += 1;
            }
            wipe(&mut out, i, j);
            i = j;
            continue;
        }
        // block comment, NESTING (Rust's do)
        if b[i] == b'/' && i + 1 < n && b[i + 1] == b'*' {
            let mut depth = 0usize;
            let mut j = i;
            while j < n {
                if b[j] == b'/' && j + 1 < n && b[j + 1] == b'*' {
                    depth += 1;
                    j += 2;
                    continue;
                }
                if b[j] == b'*' && j + 1 < n && b[j + 1] == b'/' {
                    depth -= 1;
                    j += 2;
                    if depth == 0 {
                        break;
                    }
                    continue;
                }
                j += 1;
            }
            wipe(&mut out, i, j);
            i = j;
            continue;
        }
        // string-ish literal: an optional `b` and/or `r` prefix, then `#*"`.
        // A leading `b`/`r` that is really an identifier character falls through
        // because the `"` never arrives.
        {
            let mut p = i;
            if b[p] == b'b' {
                p += 1;
            }
            let raw = p < n && b[p] == b'r';
            if raw {
                p += 1;
            }
            let mut hashes = 0usize;
            if raw {
                while p < n && b[p] == b'#' {
                    hashes += 1;
                    p += 1;
                }
            }
            if p < n && b[p] == b'"' {
                let mut j = p + 1;
                let end = loop {
                    if j >= n {
                        break n;
                    }
                    if !raw && b[j] == b'\\' {
                        j += 2;
                        continue;
                    }
                    let closes = b[j] == b'"'
                        && (!raw
                            || (n - (j + 1) >= hashes
                                && b[j + 1..j + 1 + hashes].iter().all(|c| *c == b'#')));
                    if closes {
                        break j + 1 + if raw { hashes } else { 0 };
                    }
                    j += 1;
                };
                wipe(&mut out, i, end);
                i = end;
                continue;
            }
        }
        // char literal: NOT a lifetime, which never closes its quote.
        if b[i] == b'\'' {
            let end = if i + 2 < n && b[i + 1] == b'\\' {
                let mut j = i + 2;
                while j < n && b[j] != b'\'' && b[j] != b'\n' {
                    j += 1;
                }
                (j < n && b[j] == b'\'').then_some(j + 1)
            } else if i + 2 < n && b[i + 2] == b'\'' {
                Some(i + 3)
            } else {
                None
            };
            if let Some(e) = end {
                wipe(&mut out, i, e);
                i = e;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// A source file whose FIRST non-blank, non-comment line is the inner attribute
/// `#![cfg(test)]`: the repo's marker for "this whole file is a test module that
/// lives beside its parent" (see [`production_half`]). Comments and blank lines
/// before it are allowed so a file can keep its `//!` header.
pub fn is_test_only_file(src: &str) -> bool {
    src.lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with("//"))
        .is_some_and(|l| l == "#![cfg(test)]")
}

pub fn production_half(src: &str) -> String {
    const ATTR: &[u8] = b"#[cfg(test)]";
    if is_test_only_file(src) {
        // Same line count, every line empty: a hit's line number stays the file's.
        return src.split('\n').map(|_| "").collect::<Vec<_>>().join("\n");
    }
    let masked = blank_literals_and_comments(src);
    let mut lines: Vec<&str> = src.split('\n').collect();
    let mut offs = Vec::with_capacity(lines.len());
    {
        let mut o = 0usize;
        for l in &lines {
            offs.push(o);
            o += l.len() + 1;
        }
    }
    let mut i = 0usize;
    while i < lines.len() {
        let indent = lines[i].len() - lines[i].trim_start().len();
        let at = offs[i] + indent;
        // The attribute must be REAL: inside a comment or a string the masked
        // copy reads as spaces here.
        if !masked[at..].starts_with(ATTR) {
            i += 1;
            continue;
        }
        // `depth` is the `{}` balance (the item's own body); `nest` is the
        // `(){}[]` balance, which is what tells a COMMA that belongs to this
        // item from one inside its type, argument list or initialiser.
        let (mut depth, mut nest, mut opened) = (0i32, 0i32, false);
        // The first `,` at `nest == 0`: where a comma-terminated item ends.
        let mut comma: Option<usize> = None;
        let mut k = at + ATTR.len();
        let end = loop {
            if k >= masked.len() {
                // No terminator at all. Prefer the comma if we saw one;
                // otherwise fall back to the old behaviour (blank to EOF),
                // which is right for a genuinely unterminated file.
                break comma.unwrap_or(masked.len());
            }
            match masked[k] {
                b'(' | b'[' => nest += 1,
                b')' | b']' => {
                    nest -= 1;
                    if nest < 0 {
                        // We have walked out of the item's PARENT: this is a
                        // comma-terminated item (a fn parameter, here) whose
                        // comma we either took or never had. Stop before the
                        // closer; never run past it.
                        break comma.unwrap_or(k.saturating_sub(1));
                    }
                }
                b'{' => {
                    depth += 1;
                    nest += 1;
                    opened = true;
                }
                b'}' => {
                    depth -= 1;
                    nest -= 1;
                    if nest < 0 {
                        break comma.unwrap_or(k.saturating_sub(1));
                    }
                    if opened && depth == 0 {
                        break k;
                    }
                }

                b';' if nest == 0 && !opened => break k,
                b',' if nest == 0 => {
                    comma.get_or_insert(k);
                }
                _ => {}
            }
            k += 1;
        };
        let mut j = i;
        while j + 1 < lines.len() && offs[j + 1] <= end {
            j += 1;
        }
        for l in lines.iter_mut().take(j + 1).skip(i) {
            *l = "";
        }
        i = j + 1;
    }
    lines.join("\n")
}

// ---------------------------------------------------------------------------
// the scan, with its floor welded on
// ---------------------------------------------------------------------------

/// Which half of each file a scan reads.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Half {
    /// The whole file. Use when the property is "this text does not appear here".
    Whole,
    /// The file with every `#[cfg(test)]`-gated item blanked out: see
    /// [`production_half`], and note that it is NOT a prefix. Use when the
    /// property is about what runs in production.
    Production,
}

pub struct Controls<'a> {
    /// Lines the predicate MUST flag. At least one is required.
    pub must_flag: &'a [&'a str],
    /// Lines the predicate must NOT flag. Optional, but this is what catches a
    /// predicate that has degenerated into "true".
    pub must_pass: &'a [&'a str],
}

/// **THE ONE EXEMPTION MARKER.** A line carrying it is skipped by EVERY scan in
/// this substrate.
///
/// It exists because these gates now live inside the crate they police, so a
/// gate's own positive control: the synthetic offending line it must be shown
/// to catch: is itself an offending line in a scanned file. The alternatives
/// were worse: exempting the gate module wholesale puts a blind spot in exactly
/// the file that decides what the scan sees, and assembling every control from
/// string fragments makes the controls unreadable, which is the one thing a
/// control must not be.
///
/// The marker is not a licence. Every occurrence is counted and pinned by
/// [`tests::the_scan_exemptions_are_pinned`], so adding one is a visible diff in
/// a file a reviewer is already reading.
pub const EXEMPT: &str = "TCB-SCAN-EXEMPT";

/// One offending line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hit {
    pub file: PathBuf,
    pub line: usize,
    pub text: String,
}

impl std::fmt::Display for Hit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}:{}: {}", self.file.display(), self.line, self.text.trim())
    }
}

pub fn scan_crate_sources(
    what: &str,
    crates: &[CrateInfo],
    half: Half,
    controls: Controls<'_>,
    pred: &dyn Fn(&Path, &str) -> bool,
) -> Vec<Hit> {
    assert!(
        !crates.is_empty(),
        "{what}: the scan was handed no crates. The crate set is derived from the workspace \
         manifest, so an empty set means the manifest parse failed — not that there is nothing \
         to check."
    );

    // (4) first, so a broken predicate is reported as a broken predicate and not
    //     as a clean tree.
    let probe = Path::new("<synthetic-control>");
    assert!(
        !controls.must_flag.is_empty(),
        "{what}: a scan must carry at least one synthetic line its predicate is required to \
         flag. Silence from a scan with no positive control is not evidence."
    );
    for c in controls.must_flag {
        assert!(
            pred(probe, c),
            "{what}: the predicate did NOT flag its own positive control {c:?}. This scan \
             matches nothing, so its silence over the real tree means nothing."
        );
    }
    for c in controls.must_pass {
        assert!(
            !pred(probe, c),
            "{what}: the predicate flagged its negative control {c:?}, so it is over-broad and \
             its verdict on the real tree is not informative either."
        );
    }

    let mut hits = Vec::new();
    let mut lines_read = 0usize;
    let mut empty: Vec<&str> = Vec::new();
    for c in crates {
        let files = c.rust_files();
        if files.is_empty() {
            empty.push(&c.name);
            continue;
        }
        for f in files {
            let src = read(&f);
            let production;
            let text = match half {
                Half::Whole => src.as_str(),
                Half::Production => {
                    production = production_half(&src);
                    production.as_str()
                }
            };
            for (n, line) in text.lines().enumerate() {
                lines_read += 1;
                if line.contains(EXEMPT) {
                    continue;
                }
                if pred(&f, line) {
                    hits.push(Hit { file: f.clone(), line: n + 1, text: line.to_string() });
                }
            }
        }
    }
    assert!(
        empty.is_empty(),
        "{what}: workspace crate(s) {empty:?} contributed ZERO source files to the scan. That \
         is the shape of every silent-vacuity defect this substrate exists to end: the gate \
         still passes, and it is no longer looking at the subject."
    );
    assert!(lines_read > 0, "{what}: the scan read no lines at all");
    hits
}

/// [`scan_crate_sources`] with the offences rendered and asserted empty.
pub fn assert_no_offence(
    what: &str,
    crates: &[CrateInfo],
    half: Half,
    controls: Controls<'_>,
    explanation: &str,
    pred: &dyn Fn(&Path, &str) -> bool,
) {
    let hits = scan_crate_sources(what, crates, half, controls, pred);
    assert!(
        hits.is_empty(),
        "{what}: {explanation}\n{}",
        hits.iter().map(|h| h.to_string()).collect::<Vec<_>>().join("\n")
    );
}

/// A code line with `//` comments dropped: the module docs NAME the banned
/// types in order to say the crate cannot hold them.
pub fn is_comment(line: &str) -> bool {
    line.trim_start().starts_with("//")
}

// ---------------------------------------------------------------------------
// the names the auditor's crates may not spell
// ---------------------------------------------------------------------------

/// The prover types the auditor's crates must not name, and the prover CRATE
/// itself.
///
/// **Assembled at runtime, on purpose.** These gates now live INSIDE the crate
/// they police, so a source literal `"GpuPipeline"` here would make this file its
/// own first offender. The alternative: exempting this file from the scan ,
/// would put a blind spot in exactly the file that decides what the scan sees.
/// Splitting the literals keeps the gate subject to its own rule.
pub fn banned_prover_names() -> Vec<String> {
    [
        ["Gpu", "Pipeline"].concat(),
        ["Device", "Resident"].concat(),
        ["Ligero", "ProverState"].concat(),
        ["Layer", "Capture"].concat(),
        ["Mlp", "HalfWitness"].concat(),
        ["zkml", "_proto"].concat(),
        ["zkml", "-proto"].concat(),
    ]
    .to_vec()
}
