use crate::processing::{HrirData, HrtfData, SofaError};
use hrtf_core::grid::cartesian_to_sofa_spherical;
use hrtf_core::types::Vec3;
use std::path::Path;

fn write_common_metadata(
    file: &mut netcdf::FileMut,
    convention: &str,
    data_type: &str,
    title: &str,
    source_positions_xyz: &[Vec3],
    receiver_positions_xyz: &[Vec3],
) -> Result<(), SofaError> {
    let m_len = source_positions_xyz.len();
    let r_len = receiver_positions_xyz.len();

    file.add_dimension("I", 1)?;
    file.add_dimension("C", 3)?;
    file.add_dimension("R", r_len)?;
    file.add_dimension("E", 1)?;
    file.add_dimension("M", m_len)?;

    file.add_attribute("Conventions", "SOFA")?;
    file.add_attribute("Version", "2.1")?;
    file.add_attribute("SOFAConventions", convention)?;
    file.add_attribute("SOFAConventionsVersion", "1.0")?;
    file.add_attribute("APIName", "gpu-hrtf")?;
    file.add_attribute("APIVersion", env!("CARGO_PKG_VERSION"))?;
    file.add_attribute("ApplicationName", "gpu-hrtf")?;
    file.add_attribute("ApplicationVersion", env!("CARGO_PKG_VERSION"))?;
    file.add_attribute("AuthorContact", "")?;
    file.add_attribute("Comment", "")?;
    file.add_attribute("DataType", data_type)?;
    file.add_attribute("History", "numerically simulated data")?;
    file.add_attribute("License", "No license provided")?;
    file.add_attribute("ListenerShortName", "")?;
    file.add_attribute("Organization", "")?;
    file.add_attribute("References", "")?;
    file.add_attribute("RoomType", "free field")?;
    file.add_attribute("Origin", "")?;
    file.add_attribute("Title", title)?;
    file.add_attribute("DatabaseName", "")?;

    let mut listener_pos = file.add_variable::<f64>("ListenerPosition", &["I", "C"])?;
    listener_pos.put_attribute("Type", "cartesian")?;
    listener_pos.put_attribute("Units", "metre")?;
    listener_pos.put_values(&[0.0_f64, 0.0, 0.0], ..)?;

    let mut listener_up = file.add_variable::<f64>("ListenerUp", &["I", "C"])?;
    listener_up.put_attribute("Type", "cartesian")?;
    listener_up.put_attribute("Units", "metre")?;
    listener_up.put_values(&[0.0_f64, 0.0, 1.0], ..)?;

    let mut listener_view = file.add_variable::<f64>("ListenerView", &["I", "C"])?;
    listener_view.put_attribute("Type", "cartesian")?;
    listener_view.put_attribute("Units", "metre")?;
    listener_view.put_values(&[1.0_f64, 0.0, 0.0], ..)?;

    let mut recv_flat = Vec::with_capacity(r_len * 3);
    for p in receiver_positions_xyz {
        recv_flat.push(p.x);
        recv_flat.push(p.y);
        recv_flat.push(p.z);
    }
    let mut recv_pos = file.add_variable::<f64>("ReceiverPosition", &["R", "C", "I"])?;
    recv_pos.put_attribute("Type", "cartesian")?;
    recv_pos.put_attribute("Units", "metre")?;
    recv_pos.put_values(&recv_flat, ..)?;

    let mut src_flat = Vec::with_capacity(m_len * 3);
    for &p in source_positions_xyz {
        let sph = cartesian_to_sofa_spherical(p);
        src_flat.push(sph[0]);
        src_flat.push(sph[1]);
        src_flat.push(sph[2]);
    }
    let mut src_pos = file.add_variable::<f64>("SourcePosition", &["M", "C"])?;
    src_pos.put_attribute("Type", "spherical")?;
    src_pos.put_attribute("Units", "degree, degree, metre")?;
    src_pos.put_values(&src_flat, ..)?;

    let mut emit_pos = file.add_variable::<f64>("EmitterPosition", &["E", "C", "I"])?;
    emit_pos.put_attribute("Type", "cartesian")?;
    emit_pos.put_attribute("Units", "metre")?;
    emit_pos.put_values(&[0.0_f64, 0.0, 0.0], ..)?;

    Ok(())
}

pub fn write_hrtf_sofa(path: &Path, hrtf: &HrtfData) -> Result<(), SofaError> {
    hrtf.validate()?;
    let convention = if hrtf.num_receivers() == 2 {
        "SimpleFreeFieldHRTF"
    } else {
        "GeneralTF"
    };

    let mut file = netcdf::create(path)?;
    write_common_metadata(
        &mut file,
        convention,
        "TF",
        &hrtf.title,
        &hrtf.source_positions_xyz,
        &hrtf.receiver_positions_xyz,
    )?;

    file.add_dimension("N", hrtf.num_frequencies())?;
    let mut n_var = file.add_variable::<f64>("N", &["N"])?;
    n_var.put_attribute("LongName", "frequency")?;
    n_var.put_attribute("Units", "hertz")?;
    n_var.put_values(&hrtf.frequencies, ..)?;

    let real: Vec<f64> = hrtf.data.iter().map(|c| c.re).collect();
    let imag: Vec<f64> = hrtf.data.iter().map(|c| c.im).collect();

    let mut real_var = file.add_variable::<f64>("Data.Real", &["M", "R", "N"])?;
    real_var.put_values(&real, ..)?;

    let mut imag_var = file.add_variable::<f64>("Data.Imag", &["M", "R", "N"])?;
    imag_var.put_values(&imag, ..)?;

    Ok(())
}

pub fn write_hrir_sofa(path: &Path, hrir: &HrirData) -> Result<(), SofaError> {
    let expected = hrir.num_measurements() * hrir.num_receivers() * hrir.num_samples;
    if hrir.ir.len() != expected || expected == 0 {
        return Err(SofaError::InvalidData("Invalid HRIR dimensions".into()));
    }
    let convention = if hrir.num_receivers() == 2 {
        "SimpleFreeFieldHRIR"
    } else {
        "GeneralFIR"
    };

    let mut file = netcdf::create(path)?;
    write_common_metadata(
        &mut file,
        convention,
        "FIR",
        &hrir.title,
        &hrir.source_positions_xyz,
        &hrir.receiver_positions_xyz,
    )?;

    file.add_dimension("N", hrir.num_samples)?;

    let mut ir_var = file.add_variable::<f64>("Data.IR", &["M", "R", "N"])?;
    ir_var.put_values(&hrir.ir, ..)?;

    let mut fs_var = file.add_variable::<f64>("Data.SamplingRate", &["I"])?;
    fs_var.put_attribute("Units", "hertz")?;
    fs_var.put_values(&[hrir.sampling_rate], ..)?;

    let delays = vec![0.0_f64; hrir.num_receivers()];
    let mut delay_var = file.add_variable::<f64>("Data.Delay", &["I", "R"])?;
    delay_var.put_values(&delays, ..)?;

    Ok(())
}
