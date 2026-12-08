//! Canonical CalculiX / Abaqus 3D continuum element node/edge/face tables,
//! exact isoparametric shape functions & derivatives, Gauss quadrature rules,
//! and exact Jacobian / volume / surface-facet quadrature helpers.
//!
//! This module is the single source of truth shared by `forma-fea` meshing (`#27`),
//! the pure-Rust `Screening Solver` (`#28`), and the CalculiX `.inp` exporter & linter (`#29`).

use crate::element_mesh::{ElementKind, FacetKind};
use forma_cae::vec3::{add3, cross3, dot3, norm3, scale3, sub3};

// ============================================================================
// Canonical CalculiX / Abaqus Element Topology Tables (0-based local indices)
// ============================================================================

/// `C3D10` mid-edge node corner pairs for local nodes `4..10` (CalculiX nodes `5..10`):
/// - `4` (CCX 5): edge `(0, 1)`
/// - `5` (CCX 6): edge `(1, 2)`
/// - `6` (CCX 7): edge `(2, 0)`
/// - `7` (CCX 8): edge `(0, 3)`
/// - `8` (CCX 9): edge `(1, 3)`
/// - `9` (CCX 10): edge `(2, 3)`
pub const C3D10_EDGE_CORNERS: [(usize, usize); 6] =
    [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)];

/// `C3D4` exterior faces paired with their 1-based CalculiX face ID (`S1..S4`).
///
/// Each corner triple is ordered **outward-CCW** (so `(x1 - x0) x (x2 - x0)` points outward):
/// - `S1` (opposite node 3): outward `[0, 2, 1]` (CalculiX inward `1-2-3`)
/// - `S2` (opposite node 2): outward `[0, 1, 3]` (CalculiX inward `1-4-2`)
/// - `S3` (opposite node 0): outward `[1, 2, 3]` (CalculiX inward `2-4-3`)
/// - `S4` (opposite node 1): outward `[2, 0, 3]` (CalculiX inward `3-4-1`)
pub const C3D4_OUTWARD_FACES: [([usize; 3], u8); 4] = [
    ([0, 2, 1], 1),
    ([0, 1, 3], 2),
    ([1, 2, 3], 3),
    ([2, 0, 3], 4),
];

/// `C3D10` exterior 6-node quadratic triangles (`[c0, c1, c2, m01, m12, m20]`, outward-CCW)
/// paired with their 1-based CalculiX face ID (`S1..S4`).
pub const C3D10_OUTWARD_FACES: [([usize; 6], u8); 4] = [
    ([0, 2, 1, 6, 5, 4], 1),
    ([0, 1, 3, 4, 8, 7], 2),
    ([1, 2, 3, 5, 9, 8], 3),
    ([2, 0, 3, 6, 7, 9], 4),
];

/// `C3D20` mid-edge node corner pairs for local nodes `8..20` (CalculiX nodes `9..20`):
/// - Bottom face (`zeta = -1`): `8:(0,1)`, `9:(1,2)`, `10:(2,3)`, `11:(3,0)`
/// - Top face (`zeta = +1`):    `12:(4,5)`, `13:(5,6)`, `14:(6,7)`, `15:(7,4)`
/// - Vertical pillars:          `16:(0,4)`, `17:(1,5)`, `18:(2,6)`, `19:(3,7)`
pub const C3D20_EDGE_CORNERS: [(usize, usize); 12] = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];

/// `C3D8` exterior 4-node quads (outward-CCW) paired with 1-based CalculiX face ID (`S1..S6`):
/// - `S1` (`zeta = -1`, bottom): outward `[0, 3, 2, 1]` (CalculiX inward `1-2-3-4`)
/// - `S2` (`zeta = +1`, top):    outward `[4, 5, 6, 7]` (CalculiX inward `5-8-7-6`)
/// - `S3` (`eta  = -1`, front):  outward `[0, 1, 5, 4]` (CalculiX inward `1-5-6-2`)
/// - `S4` (`xi   = +1`, right):  outward `[1, 2, 6, 5]` (CalculiX inward `2-6-7-3`)
/// - `S5` (`eta  = +1`, back):   outward `[2, 3, 7, 6]` (CalculiX inward `3-7-8-4`)
/// - `S6` (`xi   = -1`, left):   outward `[3, 0, 4, 7]` (CalculiX inward `4-8-5-1`)
pub const C3D8_OUTWARD_FACES: [([usize; 4], u8); 6] = [
    ([0, 3, 2, 1], 1),
    ([4, 5, 6, 7], 2),
    ([0, 1, 5, 4], 3),
    ([1, 2, 6, 5], 4),
    ([2, 3, 7, 6], 5),
    ([3, 0, 4, 7], 6),
];

/// `C3D20` exterior 8-node quadratic quads (`[c0, c1, c2, c3, m01, m12, m23, m30]`, outward-CCW)
/// paired with their 1-based CalculiX face ID (`S1..S6`).
pub const C3D20_OUTWARD_FACES: [([usize; 8], u8); 6] = [
    ([0, 3, 2, 1, 11, 10, 9, 8], 1),
    ([4, 5, 6, 7, 12, 13, 14, 15], 2),
    ([0, 1, 5, 4, 8, 17, 12, 16], 3),
    ([1, 2, 6, 5, 9, 18, 13, 17], 4),
    ([2, 3, 7, 6, 10, 19, 14, 18], 5),
    ([3, 0, 4, 7, 11, 16, 15, 19], 6),
];

/// Natural coordinates `(xi, eta, zeta)` of the 8 corners of `C3D8` / `C3D20`.
pub const HEX_CORNER_NAT: [[f64; 3]; 8] = [
    [-1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0],
    [1.0, 1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0],
    [1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0],
];

/// Natural coordinates `(r, s, t)` of the 10 nodes of `C3D10`.
pub const C3D10_NODE_NAT: [[f64; 3]; 10] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.5, 0.0, 0.0],
    [0.5, 0.5, 0.0],
    [0.0, 0.5, 0.0],
    [0.0, 0.0, 0.5],
    [0.5, 0.0, 0.5],
    [0.0, 0.5, 0.5],
];

// ============================================================================
// Gauss Quadrature Rules
// ============================================================================

/// 4-point Hammer Gauss quadrature on the reference tetrahedron (`r, s, t >= 0`, `r+s+t <= 1`).
/// Exact for polynomials up to degree 2 (standard CalculiX `C3D10` rule; sum of weights = `1/6`).
pub const TET_GAUSS_4: [([f64; 3], f64); 4] = [
    ([0.138_196_601_125_010_5, 0.138_196_601_125_010_5, 0.138_196_601_125_010_5], 1.0 / 24.0),
    ([0.585_410_196_624_968_5, 0.138_196_601_125_010_5, 0.138_196_601_125_010_5], 1.0 / 24.0),
    ([0.138_196_601_125_010_5, 0.585_410_196_624_968_5, 0.138_196_601_125_010_5], 1.0 / 24.0),
    ([0.138_196_601_125_010_5, 0.138_196_601_125_010_5, 0.585_410_196_624_968_5], 1.0 / 24.0),
];

/// 1D 2-point Gauss-Legendre rule on `[-1, 1]`.
pub const GAUSS_1D_2: [(f64, f64); 2] = [
    (-0.577_350_269_189_625_7, 1.0),
    (0.577_350_269_189_625_7, 1.0),
];

/// 1D 3-point Gauss-Legendre rule on `[-1, 1]` (exact up to degree 5, standard for `C3D20`).
pub const GAUSS_1D_3: [(f64, f64); 3] = [
    (-0.774_596_669_241_483_4, 5.0 / 9.0),
    (0.0, 8.0 / 9.0),
    (0.774_596_669_241_483_4, 5.0 / 9.0),
];

/// 3-point Gauss rule on the reference triangle (`u, v >= 0`, `u+v <= 1`; sum of weights = `1/2`).
pub const TRI_GAUSS_3: [([f64; 2], f64); 3] = [
    ([1.0 / 6.0, 1.0 / 6.0], 1.0 / 6.0),
    ([2.0 / 3.0, 1.0 / 6.0], 1.0 / 6.0),
    ([1.0 / 6.0, 2.0 / 3.0], 1.0 / 6.0),
];

// ============================================================================
// Shape Functions & Natural-Coordinate Derivatives
// ============================================================================

/// Constant natural-coordinate derivatives `[dN/dr, dN/ds, dN/dt]` for 4-node `C3D4`.
pub const fn c3d4_shape_derivs() -> [[f64; 3]; 4] {
    [
        [-1.0, -1.0, -1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
}

/// Evaluate 10-node quadratic tetrahedron (`C3D10`) shape functions `N` and natural
/// derivatives `[dN/dr, dN/ds, dN/dt]` at `(r, s, t)`.
pub fn c3d10_shape_and_derivs(r: f64, s: f64, t: f64) -> ([f64; 10], [[f64; 3]; 10]) {
    let l0 = 1.0 - r - s - t;
    let l1 = r;
    let l2 = s;
    let l3 = t;

    let n = [
        l0 * (2.0 * l0 - 1.0),
        l1 * (2.0 * l1 - 1.0),
        l2 * (2.0 * l2 - 1.0),
        l3 * (2.0 * l3 - 1.0),
        4.0 * l0 * l1,
        4.0 * l1 * l2,
        4.0 * l2 * l0,
        4.0 * l0 * l3,
        4.0 * l1 * l3,
        4.0 * l2 * l3,
    ];

    let d0 = -(4.0 * l0 - 1.0);
    let dn = [
        [d0, d0, d0],
        [4.0 * l1 - 1.0, 0.0, 0.0],
        [0.0, 4.0 * l2 - 1.0, 0.0],
        [0.0, 0.0, 4.0 * l3 - 1.0],
        [4.0 * (l0 - l1), -4.0 * l1, -4.0 * l1],
        [4.0 * l2, 4.0 * l1, 0.0],
        [-4.0 * l2, 4.0 * (l0 - l2), -4.0 * l2],
        [-4.0 * l3, -4.0 * l3, 4.0 * (l0 - l3)],
        [4.0 * l3, 0.0, 4.0 * l1],
        [0.0, 4.0 * l3, 4.0 * l2],
    ];

    (n, dn)
}

/// Evaluate 8-node linear hexahedron (`C3D8`) shape functions `N` and natural
/// derivatives `[dN/dxi, dN/deta, dN/dzeta]` at `(xi, eta, zeta) in [-1, 1]^3`.
pub fn c3d8_shape_and_derivs(xi: f64, eta: f64, zeta: f64) -> ([f64; 8], [[f64; 3]; 8]) {
    let mut n = [0.0; 8];
    let mut dn = [[0.0; 3]; 8];
    for i in 0..8 {
        let [si, ei, zi] = HEX_CORNER_NAT[i];
        let a = 1.0 + si * xi;
        let b = 1.0 + ei * eta;
        let c = 1.0 + zi * zeta;
        n[i] = 0.125 * a * b * c;
        dn[i] = [0.125 * si * b * c, 0.125 * ei * a * c, 0.125 * zi * a * b];
    }
    (n, dn)
}

/// Evaluate 20-node quadratic serendipity hexahedron (`C3D20`) shape functions `N` and natural
/// derivatives `[dN/dxi, dN/deta, dN/dzeta]` at `(xi, eta, zeta) in [-1, 1]^3`
/// using exact CalculiX / Abaqus node ordering.
pub fn c3d20_shape_and_derivs(xi: f64, eta: f64, zeta: f64) -> ([f64; 20], [[f64; 3]; 20]) {
    let mut n = [0.0; 20];
    let mut dn = [[0.0; 3]; 20];

    // 8 corner nodes (0..8)
    for i in 0..8 {
        let [si, ei, zi] = HEX_CORNER_NAT[i];
        let a = 1.0 + si * xi;
        let b = 1.0 + ei * eta;
        let c = 1.0 + zi * zeta;
        let s = si * xi + ei * eta + zi * zeta - 2.0;
        n[i] = 0.125 * a * b * c * s;
        dn[i] = [
            0.125 * si * b * c * (2.0 * si * xi + ei * eta + zi * zeta - 1.0),
            0.125 * ei * a * c * (si * xi + 2.0 * ei * eta + zi * zeta - 1.0),
            0.125 * zi * a * b * (si * xi + ei * eta + 2.0 * zi * zeta - 1.0),
        ];
    }

    // 4 mid-edge nodes along xi (xi_i = 0): 8, 10, 12, 14
    let xi_mids: [(usize, f64, f64); 4] = [
        (8, -1.0, -1.0),
        (10, 1.0, -1.0),
        (12, -1.0, 1.0),
        (14, 1.0, 1.0),
    ];
    let one_m_xi2 = 1.0 - xi * xi;
    for (idx, ei, zi) in xi_mids {
        let b = 1.0 + ei * eta;
        let c = 1.0 + zi * zeta;
        n[idx] = 0.25 * one_m_xi2 * b * c;
        dn[idx] = [-0.5 * xi * b * c, 0.25 * ei * one_m_xi2 * c, 0.25 * zi * one_m_xi2 * b];
    }

    // 4 mid-edge nodes along eta (eta_i = 0): 9, 11, 13, 15
    let eta_mids: [(usize, f64, f64); 4] = [
        (9, 1.0, -1.0),
        (11, -1.0, -1.0),
        (13, 1.0, 1.0),
        (15, -1.0, 1.0),
    ];
    let one_m_eta2 = 1.0 - eta * eta;
    for (idx, si, zi) in eta_mids {
        let a = 1.0 + si * xi;
        let c = 1.0 + zi * zeta;
        n[idx] = 0.25 * a * one_m_eta2 * c;
        dn[idx] = [0.25 * si * one_m_eta2 * c, -0.5 * eta * a * c, 0.25 * zi * a * one_m_eta2];
    }

    // 4 mid-edge nodes along zeta (zeta_i = 0): 16, 17, 18, 19
    let zeta_mids: [(usize, f64, f64); 4] = [
        (16, -1.0, -1.0),
        (17, 1.0, -1.0),
        (18, 1.0, 1.0),
        (19, -1.0, 1.0),
    ];
    let one_m_zeta2 = 1.0 - zeta * zeta;
    for (idx, si, ei) in zeta_mids {
        let a = 1.0 + si * xi;
        let b = 1.0 + ei * eta;
        n[idx] = 0.25 * a * b * one_m_zeta2;
        dn[idx] = [0.25 * si * b * one_m_zeta2, 0.25 * ei * a * one_m_zeta2, -0.5 * zeta * a * b];
    }

    (n, dn)
}

// ============================================================================
// Jacobians & Element Volumes
// ============================================================================

#[inline]
fn jacobian_det_from_derivs(coords: &[[f64; 3]], dn: &[[f64; 3]]) -> f64 {
    let mut dx_dxi = [0.0; 3];
    let mut dx_deta = [0.0; 3];
    let mut dx_dzeta = [0.0; 3];
    for (p, g) in coords.iter().zip(dn.iter()) {
        dx_dxi[0] += g[0] * p[0];
        dx_dxi[1] += g[0] * p[1];
        dx_dxi[2] += g[0] * p[2];
        dx_deta[0] += g[1] * p[0];
        dx_deta[1] += g[1] * p[1];
        dx_deta[2] += g[1] * p[2];
        dx_dzeta[0] += g[2] * p[0];
        dx_dzeta[1] += g[2] * p[1];
        dx_dzeta[2] += g[2] * p[2];
    }
    dot3(cross3(dx_dxi, dx_deta), dx_dzeta)
}

/// Exact Jacobian determinant (`6 * signed_volume`) of a 4-node linear tetrahedron (`C3D4`).
#[inline]
pub fn c3d4_jacobian_det(coords: &[[f64; 3]; 4]) -> f64 {
    dot3(
        cross3(sub3(coords[1], coords[0]), sub3(coords[2], coords[0])),
        sub3(coords[3], coords[0]),
    )
}

/// Exact Jacobian determinant of a 10-node quadratic tetrahedron (`C3D10`) at natural `(r, s, t)`.
#[inline]
pub fn c3d10_jacobian_det(coords: &[[f64; 3]; 10], rst: [f64; 3]) -> f64 {
    let (_, dn) = c3d10_shape_and_derivs(rst[0], rst[1], rst[2]);
    jacobian_det_from_derivs(coords, &dn)
}

/// Exact Jacobian determinant of an 8-node linear hexahedron (`C3D8`) at `(xi, eta, zeta)`.
#[inline]
pub fn c3d8_jacobian_det(coords: &[[f64; 3]; 8], xi_eta_zeta: [f64; 3]) -> f64 {
    let (_, dn) = c3d8_shape_and_derivs(xi_eta_zeta[0], xi_eta_zeta[1], xi_eta_zeta[2]);
    jacobian_det_from_derivs(coords, &dn)
}

/// Exact Jacobian determinant of a 20-node quadratic hexahedron (`C3D20`) at `(xi, eta, zeta)`.
#[inline]
pub fn c3d20_jacobian_det(coords: &[[f64; 3]; 20], xi_eta_zeta: [f64; 3]) -> f64 {
    let (_, dn) = c3d20_shape_and_derivs(xi_eta_zeta[0], xi_eta_zeta[1], xi_eta_zeta[2]);
    jacobian_det_from_derivs(coords, &dn)
}

/// Evaluate `(min_gauss_jac, max_gauss_jac, integrated_volume_m3)` for any supported [`ElementKind`].
///
/// For quadratic elements (`C3D10`, `C3D20`), `min_gauss_jac` checks both the element's Gauss
/// integration points AND corner vertices so curved-edge inversions are always detected.
pub fn element_jacobian_stats(
    kind: ElementKind,
    nodes: &[[f64; 3]],
    elem: &[usize],
) -> (f64, f64, f64) {
    match kind {
        ElementKind::C3D4 => {
            let coords = [
                nodes[elem[0]],
                nodes[elem[1]],
                nodes[elem[2]],
                nodes[elem[3]],
            ];
            let j = c3d4_jacobian_det(&coords);
            (j, j, j / 6.0)
        }
        ElementKind::C3D10 => {
            let mut coords = [[0.0; 3]; 10];
            for (k, &ni) in elem.iter().enumerate().take(10) {
                coords[k] = nodes[ni];
            }
            let mut min_j = f64::INFINITY;
            let mut max_j = f64::NEG_INFINITY;
            let mut vol = 0.0_f64;
            for &(rst, w) in &TET_GAUSS_4 {
                let j = c3d10_jacobian_det(&coords, rst);
                min_j = min_j.min(j);
                max_j = max_j.max(j);
                vol += w * j;
            }
            // Also guard corner vertices against sharp quadratic boundary fold-overs.
            for &corner_rst in &C3D10_NODE_NAT[..4] {
                let j = c3d10_jacobian_det(&coords, corner_rst);
                min_j = min_j.min(j);
                max_j = max_j.max(j);
            }
            (min_j, max_j, vol)
        }
        ElementKind::C3D8 => {
            let mut coords = [[0.0; 3]; 8];
            for (k, &ni) in elem.iter().enumerate().take(8) {
                coords[k] = nodes[ni];
            }
            let mut min_j = f64::INFINITY;
            let mut max_j = f64::NEG_INFINITY;
            let mut vol = 0.0_f64;
            for &(xi, wx) in &GAUSS_1D_2 {
                for &(eta, wy) in &GAUSS_1D_2 {
                    for &(zeta, wz) in &GAUSS_1D_2 {
                        let j = c3d8_jacobian_det(&coords, [xi, eta, zeta]);
                        min_j = min_j.min(j);
                        max_j = max_j.max(j);
                        vol += wx * wy * wz * j;
                    }
                }
            }
            (min_j, max_j, vol)
        }
        ElementKind::C3D20 => {
            let mut coords = [[0.0; 3]; 20];
            for (k, &ni) in elem.iter().enumerate().take(20) {
                coords[k] = nodes[ni];
            }
            let mut min_j = f64::INFINITY;
            let mut max_j = f64::NEG_INFINITY;
            let mut vol = 0.0_f64;
            for &(xi, wx) in &GAUSS_1D_3 {
                for &(eta, wy) in &GAUSS_1D_3 {
                    for &(zeta, wz) in &GAUSS_1D_3 {
                        let j = c3d20_jacobian_det(&coords, [xi, eta, zeta]);
                        min_j = min_j.min(j);
                        max_j = max_j.max(j);
                        vol += wx * wy * wz * j;
                    }
                }
            }
            // Guard corners as well for strongly curved C3D20 boundaries.
            for &corner_nat in &HEX_CORNER_NAT {
                let j = c3d20_jacobian_det(&coords, corner_nat);
                min_j = min_j.min(j);
                max_j = max_j.max(j);
            }
            (min_j, max_j, vol)
        }
    }
}

// ============================================================================
// Surface Facet Quadrature (Tri3, Tri6, Quad4, Quad8)
// ============================================================================

/// Evaluate 6-node quadratic triangle (`Tri6`: `[c0, c1, c2, m01, m12, m20]`) shape functions
/// and natural derivatives `[dN/du, dN/dv]` at `(u, v)`.
pub fn tri6_shape_and_derivs(u: f64, v: f64) -> ([f64; 6], [[f64; 2]; 6]) {
    let l0 = 1.0 - u - v;
    let l1 = u;
    let l2 = v;
    let n = [
        l0 * (2.0 * l0 - 1.0),
        l1 * (2.0 * l1 - 1.0),
        l2 * (2.0 * l2 - 1.0),
        4.0 * l0 * l1,
        4.0 * l1 * l2,
        4.0 * l2 * l0,
    ];
    let d0 = -(4.0 * l0 - 1.0);
    let dn = [
        [d0, d0],
        [4.0 * l1 - 1.0, 0.0],
        [0.0, 4.0 * l2 - 1.0],
        [4.0 * (l0 - l1), -4.0 * l1],
        [4.0 * l2, 4.0 * l1],
        [-4.0 * l2, 4.0 * (l0 - l2)],
    ];
    (n, dn)
}

/// Evaluate 4-node linear quad (`Quad4`: `[c0, c1, c2, c3]`) shape functions and derivatives.
pub fn quad4_shape_and_derivs(xi: f64, eta: f64) -> ([f64; 4], [[f64; 2]; 4]) {
    let nat = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    let mut n = [0.0; 4];
    let mut dn = [[0.0; 2]; 4];
    for i in 0..4 {
        let [si, ei] = nat[i];
        n[i] = 0.25 * (1.0 + si * xi) * (1.0 + ei * eta);
        dn[i] = [0.25 * si * (1.0 + ei * eta), 0.25 * ei * (1.0 + si * xi)];
    }
    (n, dn)
}

/// Evaluate 8-node serendipity quad (`Quad8`: `[c0, c1, c2, c3, m01, m12, m23, m30]`) shape
/// functions and derivatives on `[-1, 1]^2`.
pub fn quad8_shape_and_derivs(xi: f64, eta: f64) -> ([f64; 8], [[f64; 2]; 8]) {
    let corners = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    let mut n = [0.0; 8];
    let mut dn = [[0.0; 2]; 8];
    for i in 0..4 {
        let [si, ei] = corners[i];
        let a = 1.0 + si * xi;
        let b = 1.0 + ei * eta;
        n[i] = 0.25 * a * b * (si * xi + ei * eta - 1.0);
        dn[i] = [
            0.25 * si * b * (2.0 * si * xi + ei * eta),
            0.25 * ei * a * (si * xi + 2.0 * ei * eta),
        ];
    }
    // 4: (0, -1), 5: (+1, 0), 6: (0, +1), 7: (-1, 0)
    let omx2 = 1.0 - xi * xi;
    let omy2 = 1.0 - eta * eta;
    n[4] = 0.5 * omx2 * (1.0 - eta);
    dn[4] = [-xi * (1.0 - eta), -0.5 * omx2];
    n[5] = 0.5 * (1.0 + xi) * omy2;
    dn[5] = [0.5 * omy2, -eta * (1.0 + xi)];
    n[6] = 0.5 * omx2 * (1.0 + eta);
    dn[6] = [-xi * (1.0 + eta), 0.5 * omx2];
    n[7] = 0.5 * (1.0 - xi) * omy2;
    dn[7] = [-0.5 * omy2, -eta * (1.0 - xi)];
    (n, dn)
}

/// Integrate exact `(area_m2, unit_outward_normal, centroid)` for any [`FacetKind`].
pub fn facet_area_normal_centroid(
    kind: FacetKind,
    nodes: &[[f64; 3]],
    f_nodes: &[usize],
) -> (f64, [f64; 3], [f64; 3]) {
    match kind {
        FacetKind::Tri3 => {
            let a = nodes[f_nodes[0]];
            let b = nodes[f_nodes[1]];
            let c = nodes[f_nodes[2]];
            let cr = cross3(sub3(b, a), sub3(c, a));
            let len = norm3(cr);
            let area = 0.5 * len;
            let normal = if len > 1e-18 {
                scale3(cr, 1.0 / len)
            } else {
                [0.0, 0.0, 1.0]
            };
            let centroid = scale3(add3(add3(a, b), c), 1.0 / 3.0);
            (area, normal, centroid)
        }
        FacetKind::Tri6 => {
            let mut area = 0.0;
            let mut n_sum = [0.0; 3];
            let mut c_sum = [0.0; 3];
            for &([u, v], w) in &TRI_GAUSS_3 {
                let (n, dn) = tri6_shape_and_derivs(u, v);
                let mut pos = [0.0; 3];
                let mut tu = [0.0; 3];
                let mut tv = [0.0; 3];
                for k in 0..6 {
                    let p = nodes[f_nodes[k]];
                    pos = add3(pos, scale3(p, n[k]));
                    tu = add3(tu, scale3(p, dn[k][0]));
                    tv = add3(tv, scale3(p, dn[k][1]));
                }
                let cr = cross3(tu, tv);
                let j = norm3(cr);
                let da = w * j;
                area += da;
                n_sum = add3(n_sum, scale3(cr, w));
                c_sum = add3(c_sum, scale3(pos, da));
            }
            let n_len = norm3(n_sum);
            let normal = if n_len > 1e-18 {
                scale3(n_sum, 1.0 / n_len)
            } else {
                [0.0, 0.0, 1.0]
            };
            let centroid = if area > 1e-18 {
                scale3(c_sum, 1.0 / area)
            } else {
                nodes[f_nodes[0]]
            };
            (area, normal, centroid)
        }
        FacetKind::Quad4 => {
            let mut area = 0.0;
            let mut n_sum = [0.0; 3];
            let mut c_sum = [0.0; 3];
            for &(xi, wx) in &GAUSS_1D_2 {
                for &(eta, wy) in &GAUSS_1D_2 {
                    let w = wx * wy;
                    let (n, dn) = quad4_shape_and_derivs(xi, eta);
                    let mut pos = [0.0; 3];
                    let mut t1 = [0.0; 3];
                    let mut t2 = [0.0; 3];
                    for k in 0..4 {
                        let p = nodes[f_nodes[k]];
                        pos = add3(pos, scale3(p, n[k]));
                        t1 = add3(t1, scale3(p, dn[k][0]));
                        t2 = add3(t2, scale3(p, dn[k][1]));
                    }
                    let cr = cross3(t1, t2);
                    let da = w * norm3(cr);
                    area += da;
                    n_sum = add3(n_sum, scale3(cr, w));
                    c_sum = add3(c_sum, scale3(pos, da));
                }
            }
            let n_len = norm3(n_sum);
            let normal = if n_len > 1e-18 {
                scale3(n_sum, 1.0 / n_len)
            } else {
                [0.0, 0.0, 1.0]
            };
            let centroid = if area > 1e-18 {
                scale3(c_sum, 1.0 / area)
            } else {
                nodes[f_nodes[0]]
            };
            (area, normal, centroid)
        }
        FacetKind::Quad8 => {
            let mut area = 0.0;
            let mut n_sum = [0.0; 3];
            let mut c_sum = [0.0; 3];
            for &(xi, wx) in &GAUSS_1D_3 {
                for &(eta, wy) in &GAUSS_1D_3 {
                    let w = wx * wy;
                    let (n, dn) = quad8_shape_and_derivs(xi, eta);
                    let mut pos = [0.0; 3];
                    let mut t1 = [0.0; 3];
                    let mut t2 = [0.0; 3];
                    for k in 0..8 {
                        let p = nodes[f_nodes[k]];
                        pos = add3(pos, scale3(p, n[k]));
                        t1 = add3(t1, scale3(p, dn[k][0]));
                        t2 = add3(t2, scale3(p, dn[k][1]));
                    }
                    let cr = cross3(t1, t2);
                    let da = w * norm3(cr);
                    area += da;
                    n_sum = add3(n_sum, scale3(cr, w));
                    c_sum = add3(c_sum, scale3(pos, da));
                }
            }
            let n_len = norm3(n_sum);
            let normal = if n_len > 1e-18 {
                scale3(n_sum, 1.0 / n_len)
            } else {
                [0.0, 0.0, 1.0]
            };
            let centroid = if area > 1e-18 {
                scale3(c_sum, 1.0 / area)
            } else {
                nodes[f_nodes[0]]
            };
            (area, normal, centroid)
        }
    }
}
