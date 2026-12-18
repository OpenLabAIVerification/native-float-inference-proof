/// A tree part: leaves of `leaf_bytes` at depth `depth`, indices `>> shift`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tree {
    pub depth: u32,
    pub shift: u32,
    pub leaf_bytes: u64,
    pub indices: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub name: String,
    pub offset: u64,
    pub length: u64,
    pub tree: Option<Tree>,
}

#[derive(Clone, Debug)]
pub struct ParseMap {
    file: String,
    size: u64,
    parts: Vec<Part>,
}

impl ParseMap {
    /// `size` is the whole buffer the reader was built on.
    pub fn new(file: &str, size: usize) -> Self {
        ParseMap { file: file.to_string(), size: size as u64, parts: Vec::new() }
    }

    /// Record the part the reader consumed between `remaining_before` and
    /// `remaining_after`. Refuses a part that starts away from the end of
    /// the last one (a gap or an overlap).
    pub fn part(&mut self, name: &str, remaining_before: usize, remaining_after: usize, tree: Option<Tree>) -> Result<(), String> {
        if !name.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-/".contains(&b)) {
            return Err(format!("part name {name:?} not plain"));
        }
        if remaining_after > remaining_before || remaining_before as u64 > self.size {
            return Err(format!("part {name}: cursor moved backwards"));
        }
        let offset = self.size - remaining_before as u64;
        if offset != self.end() {
            return Err(format!("part {name}: starts at {offset}, last part ended at {}", self.end()));
        }
        self.parts.push(Part { name: name.to_string(), offset, length: (remaining_before - remaining_after) as u64, tree });
        Ok(())
    }

    fn end(&self) -> u64 {
        self.parts.last().map_or(0, |p| p.offset + p.length)
    }

    /// Every byte belongs to a part.
    pub fn finish(&self) -> Result<(), String> {
        if self.end() == self.size { Ok(()) } else { Err(format!("parts end at {}, file has {} bytes", self.end(), self.size)) }
    }

    pub fn parts(&self) -> &[Part] {
        &self.parts
    }

    /// The JSON of `pg4_len.py` (`size` is the reader's buffer length).
    pub fn to_json(&self) -> String {
        let mut s = format!("{{\"file\": \"{}\", \"size\": {}, \"parts\": [", self.file.replace('\\', "/").replace('"', ""), self.size);
        for (i, p) in self.parts.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            s.push_str(&format!("{{\"name\": \"{}\", \"offset\": {}, \"length\": {}", p.name, p.offset, p.length));
            if let Some(t) = &p.tree {
                let ix: Vec<String> = t.indices.iter().map(|x| x.to_string()).collect();
                s.push_str(&format!(
                    ", \"tree\": {{\"depth\": {}, \"shift\": {}, \"leaf_bytes\": {}, \"indices\": [{}]}}",
                    t.depth, t.shift, t.leaf_bytes, ix.join(", ")
                ));
            }
            s.push('}');
        }
        s.push_str("]}");
        s
    }

    /// Write the JSON to `path` (tests and the verifier binary under the
    /// test-only feature).
    pub fn write(&self, path: &std::path::Path) -> std::io::Result<()> {
        std::fs::write(path, self.to_json())
    }
}
