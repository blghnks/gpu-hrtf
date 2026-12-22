use crate::types::{Vec3, PI};

#[derive(Debug, Clone, Copy)]
pub struct GaussPoint2D {
    pub s: f64,
    pub t: f64,
    pub w: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct Subelement {
    pub s0: f64,
    pub t0: f64,
    pub scale: f64,
    pub order: usize,
}

pub const TRI_VERTICES_S: [f64; 6] = [1.0, 0.0, 0.0, 0.5, 0.0, 0.5];
pub const TRI_VERTICES_T: [f64; 6] = [0.0, 1.0, 0.0, 0.5, 0.5, 0.0];

pub const TRI_GAUSS_1: [GaussPoint2D; 1] = [GaussPoint2D {
    s: 1.0 / 3.0,
    t: 1.0 / 3.0,
    w: 0.5,
}];

pub const TRI_GAUSS_4: [GaussPoint2D; 4] = [
    GaussPoint2D {
        s: 1.0 / 3.0,
        t: 1.0 / 3.0,
        w: -27.0 / 96.0,
    },
    GaussPoint2D {
        s: 0.2,
        t: 0.2,
        w: 25.0 / 96.0,
    },
    GaussPoint2D {
        s: 0.6,
        t: 0.2,
        w: 25.0 / 96.0,
    },
    GaussPoint2D {
        s: 0.2,
        t: 0.6,
        w: 25.0 / 96.0,
    },
];

pub const TRI_GAUSS_7: [GaussPoint2D; 7] = [
    GaussPoint2D {
        s: 0.1012865073235,
        t: 0.1012865073235,
        w: 0.1259391805448 / 2.0,
    },
    GaussPoint2D {
        s: 0.7974269853531,
        t: 0.1012865073235,
        w: 0.1259391805448 / 2.0,
    },
    GaussPoint2D {
        s: 0.1012865073235,
        t: 0.7974269853531,
        w: 0.1259391805448 / 2.0,
    },
    GaussPoint2D {
        s: 0.4701420641051,
        t: 0.0597158717898,
        w: 0.1323941527885 / 2.0,
    },
    GaussPoint2D {
        s: 0.4701420641051,
        t: 0.4701420641051,
        w: 0.1323941527885 / 2.0,
    },
    GaussPoint2D {
        s: 0.0597158717898,
        t: 0.4701420641051,
        w: 0.1323941527885 / 2.0,
    },
    GaussPoint2D {
        s: 1.0 / 3.0,
        t: 1.0 / 3.0,
        w: 0.225 / 2.0,
    },
];

pub const TRI_GAUSS_13: [GaussPoint2D; 13] = [
    GaussPoint2D {
        s: 0.0651301029022,
        t: 0.0651301029022,
        w: 0.0533472356088 / 2.0,
    },
    GaussPoint2D {
        s: 0.8697397941956,
        t: 0.0651301029022,
        w: 0.0533472356088 / 2.0,
    },
    GaussPoint2D {
        s: 0.0651301029022,
        t: 0.8697397941956,
        w: 0.0533472356088 / 2.0,
    },
    GaussPoint2D {
        s: 0.3128654960049,
        t: 0.0486903154253,
        w: 0.0771137608903 / 2.0,
    },
    GaussPoint2D {
        s: 0.6384441885698,
        t: 0.3128654960049,
        w: 0.0771137608903 / 2.0,
    },
    GaussPoint2D {
        s: 0.0486903154253,
        t: 0.6384441885698,
        w: 0.0771137608903 / 2.0,
    },
    GaussPoint2D {
        s: 0.6384441885698,
        t: 0.0486903154253,
        w: 0.0771137608903 / 2.0,
    },
    GaussPoint2D {
        s: 0.3128654960049,
        t: 0.6384441885698,
        w: 0.0771137608903 / 2.0,
    },
    GaussPoint2D {
        s: 0.0486903154253,
        t: 0.3128654960049,
        w: 0.0771137608903 / 2.0,
    },
    GaussPoint2D {
        s: 0.2603459660790,
        t: 0.2603459660790,
        w: 0.1756152574332 / 2.0,
    },
    GaussPoint2D {
        s: 0.4793080678419,
        t: 0.2603459660790,
        w: 0.1756152574332 / 2.0,
    },
    GaussPoint2D {
        s: 0.2603459660790,
        t: 0.4793080678419,
        w: 0.1756152574332 / 2.0,
    },
    GaussPoint2D {
        s: 1.0 / 3.0,
        t: 1.0 / 3.0,
        w: -0.1495700444677 / 2.0,
    },
];

pub const GAUSS_1D_3_X: [f64; 3] = [-0.7745966692414834, 0.0, 0.7745966692414834];
pub const GAUSS_1D_3_W: [f64; 3] = [0.5555555555555556, 0.8888888888888888, 0.5555555555555556];

pub const GAUSS_1D_4_X: [f64; 4] = [
    -0.8611363115940526,
    -0.3399810435848563,
    0.3399810435848563,
    0.8611363115940526,
];
pub const GAUSS_1D_4_W: [f64; 4] = [
    0.3478548451374538,
    0.6521451548625461,
    0.6521451548625461,
    0.3478548451374538,
];

#[inline]
pub fn triangle_gauss_rule(order: usize) -> &'static [GaussPoint2D] {
    match order {
        1 => &TRI_GAUSS_1,
        2 => &TRI_GAUSS_4,
        3 => &TRI_GAUSS_7,
        _ => &TRI_GAUSS_13,
    }
}

pub fn gauss_legendre_1d(n: usize) -> (Vec<f64>, Vec<f64>) {
    assert!(n >= 1);
    let mut nodes = vec![0.0; n];
    let mut weights = vec![0.0; n];
    let m = n.div_ceil(2);
    for i in 0..m {
        let mut z = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        for _ in 0..32 {
            let mut p0 = 1.0;
            let mut p1 = z;
            for k in 2..=n {
                let kf = k as f64;
                let pk = ((2.0 * kf - 1.0) * z * p1 - (kf - 1.0) * p0) / kf;
                p0 = p1;
                p1 = pk;
            }
            let dp = (n as f64) * (z * p1 - p0) / (z * z - 1.0);
            let dz = p1 / dp;
            z -= dz;
            if dz.abs() < 1e-15 {
                break;
            }
        }
        let mut p0 = 1.0;
        let mut p1 = z;
        for k in 2..=n {
            let kf = k as f64;
            let pk = ((2.0 * kf - 1.0) * z * p1 - (kf - 1.0) * p0) / kf;
            p0 = p1;
            p1 = pk;
        }
        let dp = (n as f64) * (z * p1 - p0) / (z * z - 1.0);
        let w = 2.0 / ((1.0 - z * z) * dp * dp);
        nodes[i] = -z;
        nodes[n - 1 - i] = z;
        weights[i] = w;
        weights[n - 1 - i] = w;
    }
    (nodes, weights)
}

#[inline]
pub fn triangle_point(v: &[Vec3; 3], s: f64, t: f64) -> Vec3 {
    let w = 1.0 - s - t;
    Vec3::new(
        s * v[0].x + t * v[1].x + w * v[2].x,
        s * v[0].y + t * v[1].y + w * v[2].y,
        s * v[0].z + t * v[1].z + w * v[2].z,
    )
}

#[inline]
fn select_gauss_order(ratdis: f64) -> usize {
    let x = 0.5 / ratdis;
    const ACCU: f64 = 1e-3;
    for m in 2..=6 {
        let mf = m as f64;
        let p_g = x.powi((2 * m + 1) as i32);
        let err_g = 32.0 * p_g;
        let err_h = 64.0 * (2.0 * mf + 1.0) * p_g * x;
        let err_e = 128.0 * (mf + 1.0) * (2.0 * mf + 1.0) * p_g * x * x;
        if err_g < ACCU && err_h < ACCU && err_e < ACCU {
            return m;
        }
    }
    6
}

pub fn generate_subelements(
    source_point: Vec3,
    verts: &[Vec3; 3],
    area: f64,
    out: &mut Vec<Subelement>,
) {
    out.clear();
    const TOLF: f64 = 1.3;
    const MAX_SUBS: usize = 220;

    let mut current: Vec<([f64; 3], [f64; 3])> = Vec::with_capacity(16);
    let mut next: Vec<([f64; 3], [f64; 3])> = Vec::with_capacity(64);
    current.push(([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]));

    let mut scale = 1.0_f64;

    while !current.is_empty() {
        next.clear();
        let sub_area_sqrt = (area * scale * scale).sqrt();

        for &(xs, ts) in &current {
            let sc = (xs[0] + xs[1] + xs[2]) / 3.0;
            let tc = (ts[0] + ts[1] + ts[2]) / 3.0;
            let center = triangle_point(verts, sc, tc);
            let dist = (center - source_point).norm();
            let ratdis = dist / sub_area_sqrt;

            if ratdis < TOLF && out.len() + next.len() + 4 < MAX_SUBS && scale > 1.0 / 64.0 {
                let m01_s = 0.5 * (xs[0] + xs[1]);
                let m01_t = 0.5 * (ts[0] + ts[1]);
                let m12_s = 0.5 * (xs[1] + xs[2]);
                let m12_t = 0.5 * (ts[1] + ts[2]);
                let m20_s = 0.5 * (xs[2] + xs[0]);
                let m20_t = 0.5 * (ts[2] + ts[0]);

                next.push(([xs[0], m01_s, m20_s], [ts[0], m01_t, m20_t]));
                next.push(([xs[1], m12_s, m01_s], [ts[1], m12_t, m01_t]));
                next.push(([xs[2], m20_s, m12_s], [ts[2], m20_t, m12_t]));
                next.push(([m01_s, m12_s, m20_s], [m01_t, m12_t, m20_t]));
            } else {
                let mut jr = 0;
                let mut dxi = 0.0;
                for j in 0..3 {
                    let dx = sc - xs[j];
                    let dt = tc - ts[j];
                    if (dx - dt).abs() < 1e-8 {
                        jr = j;
                        dxi = dx;
                        break;
                    }
                }
                let signed_scale = if dxi >= 0.0 { scale } else { -scale };
                let order = select_gauss_order(ratdis.max(1e-6));
                out.push(Subelement {
                    s0: xs[jr],
                    t0: ts[jr],
                    scale: signed_scale,
                    order,
                });
            }
        }

        std::mem::swap(&mut current, &mut next);
        scale *= 0.5;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gauss_legendre_integrates_polynomials() {
        for n in [1, 2, 3, 4, 8, 16, 32] {
            let (x, w) = gauss_legendre_1d(n);
            let sum_w: f64 = w.iter().sum();
            assert!((sum_w - 2.0).abs() < 1e-14);
            let deg = (2 * n - 2) as i32;
            let approx: f64 = x
                .iter()
                .zip(w.iter())
                .map(|(&xi, &wi)| wi * xi.powi(deg))
                .sum();
            let exact = 2.0 / (deg as f64 + 1.0);
            assert!((approx - exact).abs() < 1e-13, "n={n}: {approx} vs {exact}");
        }
    }

    #[test]
    fn triangle_rules_sum_to_half() {
        for rule in [
            &TRI_GAUSS_1[..],
            &TRI_GAUSS_4[..],
            &TRI_GAUSS_7[..],
            &TRI_GAUSS_13[..],
        ] {
            let sum: f64 = rule.iter().map(|p| p.w).sum();
            assert!((sum - 0.5).abs() < 1e-12);
        }
    }
}
