pub const N_WORDS: usize = 64;
pub const A_BASE: u8 = 0;
pub const M_BASE: u8 = 28;
pub const H_BASE: u8 = 60;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScalarId(pub u8);

impl ScalarId {
    pub const fn a(i: u8) -> ScalarId {
        ScalarId(A_BASE + i)
    }
    pub const fn m(i: u8) -> ScalarId {
        ScalarId(M_BASE + i)
    }
    pub const fn h(i: u8) -> ScalarId {
        ScalarId(H_BASE + i)
    }
    /// Byte offset of the word in the device array.
    pub const fn byte_off(self) -> usize {
        8 * self.0 as usize
    }
    pub fn in_a(self) -> bool {
        self.0 < M_BASE
    }
    pub fn in_m(self) -> bool {
        (M_BASE..H_BASE).contains(&self.0)
    }
}

/// Host copy after the layer-end read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScalarWords(pub [u64; N_WORDS]);

impl Default for ScalarWords {
    fn default() -> Self {
        ScalarWords([0; N_WORDS])
    }
}

impl ScalarWords {
    pub fn get(&self, id: ScalarId) -> u64 {
        self.0[id.0 as usize]
    }
}
