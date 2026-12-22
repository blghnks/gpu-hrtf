use hrtf_core::bem::{
    burton_miller_beta, incident_wave_rhs, regular_integrals, singular_integrals,
};
use hrtf_core::quadrature::Subelement;
use hrtf_core::types::{AcousticMedium, BoundaryCondition, IncidentField, Mesh};
use num_complex::Complex64;
use rayon::prelude::*;

pub fn build_rhs(
    mesh: &Mesh,
    bcs: &[BoundaryCondition],
    incident: &IncidentField,
    medium: AcousticMedium,
    frequency: f64,
) -> Vec<Complex64> {
    let n = mesh.elements.len();
    let k = medium.wavenumber(frequency);
    let rpfact = medium.pressure_factor(frequency);
    let beta = burton_miller_beta(k);
    let inv_i_rpfact = Complex64::new(0.0, -1.0 / rpfact);

    let active_sources: Vec<(usize, BoundaryCondition)> = bcs
        .iter()
        .enumerate()
        .filter_map(|(j, &bc)| {
            let active = match bc {
                BoundaryCondition::Velocity(v) => v.norm_sqr() > 1e-28,
                BoundaryCondition::Admittance { velocity, .. } => velocity.norm_sqr() > 1e-28,
                BoundaryCondition::Pressure(p) => p.norm_sqr() > 1e-28,
            };
            active.then_some((j, bc))
        })
        .collect();

    (0..n)
        .into_par_iter()
        .map_init(
            || Vec::<Subelement>::with_capacity(32),
            |subs, i| {
                let ei = &mesh.elements[i];
                let mut rhs_i = match bcs[i] {
                    BoundaryCondition::Velocity(v) => v * beta * 0.5,
                    BoundaryCondition::Admittance { velocity, .. } => velocity * beta * 0.5,
                    BoundaryCondition::Pressure(p) => (p * inv_i_rpfact) * 0.5,
                };

                if !incident.is_empty() {
                    rhs_i += incident_wave_rhs(ei.centroid, ei.normal, k, rpfact, beta, incident);
                }

                for &(j, bc_j) in &active_sources {
                    let ints = if i == j {
                        singular_integrals(ei, k)
                    } else {
                        regular_integrals(ei.centroid, ei.normal, &mesh.elements[j], k, subs)
                    };
                    match bc_j {
                        BoundaryCondition::Velocity(v)
                        | BoundaryCondition::Admittance { velocity: v, .. } => {
                            rhs_i += (ints.g + ints.h_prime * beta) * v;
                        }
                        BoundaryCondition::Pressure(p) => {
                            let phi_bc = p * inv_i_rpfact;
                            rhs_i -= (ints.h + ints.e * beta) * phi_bc;
                        }
                    }
                }

                rhs_i
            },
        )
        .collect()
}
