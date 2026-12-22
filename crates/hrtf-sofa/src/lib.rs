pub mod processing;
pub mod writer;

pub use processing::{
    compute_dtfs, compute_hrirs, default_causal_shift, reference_hrtfs, DtfPhase, HrirData,
    HrtfData, ReferenceMode, ReferenceSource, SofaError,
};
pub use writer::{write_hrir_sofa, write_hrtf_sofa};

pub fn sofa_conventions_version() -> &'static str {
    "2.1"
}
