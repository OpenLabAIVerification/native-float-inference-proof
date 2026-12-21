/// Why a Pedersen opening failed. Re-exported by `zkml_proto::pcs`, which is
/// where every one of these is constructed.
#[derive(Debug, PartialEq, Eq)]
pub enum PcsError {
    CommitmentMismatch,
    EvalMismatch,
}
