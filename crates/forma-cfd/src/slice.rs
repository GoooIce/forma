//! 2D cross-section field contour/heatmap sampler and headless SVG/PNG renderer.
//!
//! Samples cell-centered 3D CFD fields (`|U|`, `u`, `v`, `w`, `p`, `T`) from a canonical
//! [`VolumeMesh`] onto an axis-aligned `XY`, `XZ`, or `YZ` slice plane, preserving empty
//! background outside non-rectangular geometries, and renders smooth Viridis/Turbo false-color
//! heatmaps with colorbars and min/max annotations in both SVG and PNG.

use crate::case_spec::{ChartSpec, SlicePlane};
use crate::charts::validate_dimensions;
use crate::error::{CfdError, Result};
use crate::post::{FieldData, FieldQuantity};
use crate::volume_mesh::VolumeMesh;
pub use forma_cae::colormap::{sample_colormap, Colormap};
use forma_cae::slice::{
    convex_hull_ccw, plane_axes, point_in_convex_ccw, polygon_area_2d, push_unique_2d,
    render_slice_grid_2d_png, render_slice_grid_2d_svg, resolve_grid_dims, SliceGrid2D,
    SliceRenderOptions,
};
use serde::{Deserialize, Serialize};

/// Configuration for 2D field-slice sampling and SVG/PNG heatmap rendering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SliceOptions {
    pub plane: SlicePlane,
    /// Coordinate along the normal axis (Z for XY, Y for XZ, X for YZ). `None` uses domain midpoint.
    #[serde(default)]
    pub offset: Option<f64>,
    pub quantity: FieldQuantity,
    #[serde(default)]
    pub title: Option<String>,
    pub width: usize,
    pub height: usize,
    /// Horizontal sample resolution (`0` = automatic proportional resolution).
    #[serde(default)]
    pub grid_nx: usize,
    /// Vertical sample resolution (`0` = automatic proportional resolution).
    #[serde(default)]
    pub grid_ny: usize,
    #[serde(default)]
    pub colormap: Colormap,
    /// Smooth local neighbor IDW interpolation inside the fluid domain (`false` = flat per-cell).
    #[serde(default = "default_true")]
    pub smooth: bool,
    /// Optional explicit color-scale clamp `(min, max)`. `None` uses sampled slice min/max.
    #[serde(default)]
    pub value_range: Option<(f64, f64)>,
}

fn default_true() -> bool {
    true
}

impl Default for SliceOptions {
    fn default() -> Self {
        Self {
            plane: SlicePlane::Xy,
            offset: None,
            quantity: FieldQuantity::VelocityMagnitude,
            title: None,
            width: 800,
            height: 500,
            grid_nx: 0,
            grid_ny: 0,
            colormap: Colormap::Viridis,
            smooth: true,
            value_range: None,
        }
    }
}

impl SliceOptions {
    /// Construct slice options directly from a [`ChartSpec`] declared in a `CaseSpec`.
    pub fn from_chart_spec(spec: &ChartSpec) -> Result<Self> {
        let plane = spec.plane.ok_or_else(|| {
            CfdError::PostProcess(format!(
                "slice chart '{}' is missing required plane (xy, xz, or yz)",
                spec.name
            ))
        })?;
        let quantity = match spec.field.as_deref() {
            Some(name) => FieldQuantity::from_name(name)?,
            None => FieldQuantity::VelocityMagnitude,
        };
        Ok(Self {
            plane,
            offset: spec.offset,
            quantity,
            title: Some(spec.name.clone()),
            width: spec.width,
            height: spec.height,
            ..Self::default()
        })
    }
}

/// Sampled 2D cross-section field grid on an `XY`, `XZ`, or `YZ` slice plane.
///
/// `values` is stored in row-major order (`iy * nx + ix`), where `iy = 0` corresponds to
/// `v_bounds.0` and `iy = ny - 1` corresponds to `v_bounds.1`. Entries outside the mesh geometry
/// are `None`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SliceGrid {
    pub plane: SlicePlane,
    pub offset: f64,
    pub quantity: FieldQuantity,
    pub u_label: String,
    pub v_label: String,
    pub u_bounds: (f64, f64),
    pub v_bounds: (f64, f64),
    pub nx: usize,
    pub ny: usize,
    pub values: Vec<Option<f64>>,
    pub min_value: f64,
    pub max_value: f64,
    pub covered_samples: usize,
    pub intersected_cells: usize,
}

struct CellSlicePoly {
    cell_idx: usize,
    poly: Vec<[f64; 2]>,
    u_min: f64,
    u_max: f64,
    v_min: f64,
    v_max: f64,
}

/// Sample a cell-centered 3D [`FieldData`] quantity from `mesh` onto the requested 2D slice plane.
pub fn sample_field_slice(
    mesh: &VolumeMesh,
    field: &FieldData,
    opts: &SliceOptions,
) -> Result<SliceGrid> {
    if mesh.n_cells == 0 || mesh.points.is_empty() {
        return Err(CfdError::PostProcess(
            "cannot sample slice from an empty VolumeMesh".into(),
        ));
    }
    field.validate_len(mesh.n_cells)?;
    let cell_vals = field.scalar_values(opts.quantity)?;

    let (u_axis, v_axis, n_axis, u_lbl, v_lbl, n_name) = plane_axes(opts.plane);
    let (bb_min, bb_max) = mesh.aabb();
    let n_lo = bb_min[n_axis];
    let n_hi = bb_max[n_axis];
    let n_span = (n_hi - n_lo).abs();
    let offset = opts.offset.unwrap_or(0.5 * (n_lo + n_hi));

    if !offset.is_finite() {
        return Err(CfdError::PostProcess(format!(
            "slice offset along {n_name} must be finite, got {offset}"
        )));
    }
    let plane_tol = 1e-6 * n_span.max(1.0);
    if offset < n_lo - plane_tol || offset > n_hi + plane_tol {
        return Err(CfdError::PostProcess(format!(
            "slice offset {n_name}={offset:.6} lies outside mesh bounds [{n_lo:.6}, {n_hi:.6}]"
        )));
    }

    let u_lo = bb_min[u_axis];
    let u_hi = bb_max[u_axis];
    let v_lo = bb_min[v_axis];
    let v_hi = bb_max[v_axis];
    let u_span = (u_hi - u_lo).abs();
    let v_span = (v_hi - v_lo).abs();
    if u_span <= 1e-15 || v_span <= 1e-15 {
        return Err(CfdError::PostProcess(
            "mesh cross-section has degenerate 2D bounding extent".into(),
        ));
    }

    let dup_eps = 1e-9 * u_span.max(v_span).max(1.0);
    let edge_eps = 1e-9 * n_span.max(1.0);

    // Intersect every cell whose normal-axis span straddles `offset`.
    let mut cell_slices: Vec<CellSlicePoly> = Vec::new();
    let mut is_intersected = vec![false; mesh.n_cells];

    for (c, intersected_flag) in is_intersected.iter_mut().enumerate().take(mesh.n_cells) {
        let cf = &mesh.cell_faces[c];
        if cf.is_empty() {
            continue;
        }
        let mut c_n_min = f64::INFINITY;
        let mut c_n_max = f64::NEG_INFINITY;
        for &fi in cf {
            for &vi in &mesh.faces[fi] {
                let nc = mesh.points[vi][n_axis];
                c_n_min = c_n_min.min(nc);
                c_n_max = c_n_max.max(nc);
            }
        }
        if offset < c_n_min - edge_eps || offset > c_n_max + edge_eps {
            continue;
        }

        let mut pts_2d: Vec<[f64; 2]> = Vec::new();
        for &fi in cf {
            let verts = &mesh.faces[fi];
            let k = verts.len();
            for i in 0..k {
                let pa = mesh.points[verts[i]];
                let pb = mesh.points[verts[(i + 1) % k]];
                let da = pa[n_axis] - offset;
                let db = pb[n_axis] - offset;
                if da.abs() <= edge_eps {
                    push_unique_2d(&mut pts_2d, [pa[u_axis], pa[v_axis]], dup_eps);
                }
                if db.abs() <= edge_eps {
                    push_unique_2d(&mut pts_2d, [pb[u_axis], pb[v_axis]], dup_eps);
                }
                if (da < -edge_eps && db > edge_eps) || (da > edge_eps && db < -edge_eps) {
                    let t = da / (da - db);
                    let pu = pa[u_axis] + t * (pb[u_axis] - pa[u_axis]);
                    let pv = pa[v_axis] + t * (pb[v_axis] - pa[v_axis]);
                    push_unique_2d(&mut pts_2d, [pu, pv], dup_eps);
                }
            }
        }

        let hull = convex_hull_ccw(&mut pts_2d);
        if hull.len() >= 3 && polygon_area_2d(&hull) > 1e-18 * u_span * v_span {
            let mut pu_min = f64::INFINITY;
            let mut pu_max = f64::NEG_INFINITY;
            let mut pv_min = f64::INFINITY;
            let mut pv_max = f64::NEG_INFINITY;
            for &[pu, pv] in &hull {
                pu_min = pu_min.min(pu);
                pu_max = pu_max.max(pu);
                pv_min = pv_min.min(pv);
                pv_max = pv_max.max(pv);
            }
            *intersected_flag = true;
            cell_slices.push(CellSlicePoly {
                cell_idx: c,
                poly: hull,
                u_min: pu_min,
                u_max: pu_max,
                v_min: pv_min,
                v_max: pv_max,
            });
        }
    }

    if cell_slices.is_empty() {
        return Err(CfdError::PostProcess(format!(
            "slice plane {n_name}={offset:.6} intersected 0 cells"
        )));
    }

    // Build 2D acceleration bins over [u_lo..u_hi] x [v_lo..v_hi].
    const BIN_N: usize = 32;
    let mut bins: Vec<Vec<usize>> = vec![Vec::new(); BIN_N * BIN_N];
    for (si, cs) in cell_slices.iter().enumerate() {
        let bx0 = (((cs.u_min - u_lo) / u_span) * (BIN_N as f64))
            .floor()
            .clamp(0.0, (BIN_N - 1) as f64) as usize;
        let bx1 = (((cs.u_max - u_lo) / u_span) * (BIN_N as f64))
            .floor()
            .clamp(0.0, (BIN_N - 1) as f64) as usize;
        let by0 = (((cs.v_min - v_lo) / v_span) * (BIN_N as f64))
            .floor()
            .clamp(0.0, (BIN_N - 1) as f64) as usize;
        let by1 = (((cs.v_max - v_lo) / v_span) * (BIN_N as f64))
            .floor()
            .clamp(0.0, (BIN_N - 1) as f64) as usize;
        for by in by0..=by1 {
            for bx in bx0..=bx1 {
                bins[by * BIN_N + bx].push(si);
            }
        }
    }

    // Determine sampling grid resolution.
    let (nx, ny) = resolve_grid_dims(opts.grid_nx, opts.grid_ny, u_span, v_span);
    let poly_eps = 1e-9 * u_span.max(v_span);

    let mut values: Vec<Option<f64>> = vec![None; nx * ny];
    let mut min_val = f64::INFINITY;
    let mut max_val = f64::NEG_INFINITY;
    let mut covered = 0usize;
    let mut hits: Vec<usize> = Vec::with_capacity(4);
    let mut candidates: Vec<usize> = Vec::with_capacity(16);

    for iy in 0..ny {
        let pv = v_lo + ((iy as f64) + 0.5) / (ny as f64) * v_span;
        let by = (((pv - v_lo) / v_span) * (BIN_N as f64))
            .floor()
            .clamp(0.0, (BIN_N - 1) as f64) as usize;
        for ix in 0..nx {
            let pu = u_lo + ((ix as f64) + 0.5) / (nx as f64) * u_span;
            let bx = (((pu - u_lo) / u_span) * (BIN_N as f64))
                .floor()
                .clamp(0.0, (BIN_N - 1) as f64) as usize;

            hits.clear();
            for &si in &bins[by * BIN_N + bx] {
                let cs = &cell_slices[si];
                if pu >= cs.u_min - poly_eps
                    && pu <= cs.u_max + poly_eps
                    && pv >= cs.v_min - poly_eps
                    && pv <= cs.v_max + poly_eps
                    && point_in_convex_ccw(pu, pv, &cs.poly, poly_eps)
                {
                    hits.push(cs.cell_idx);
                }
            }
            if hits.is_empty() {
                continue;
            }

            let val = if !opts.smooth {
                let mut sum = 0.0;
                let mut cnt = 0usize;
                for &c in &hits {
                    let v = cell_vals[c];
                    if v.is_finite() {
                        sum += v;
                        cnt += 1;
                    }
                }
                if cnt == 0 {
                    continue;
                }
                sum / (cnt as f64)
            } else {
                // Local topological neighbor IDW over hit cell(s) and their face-adjacent slice cells.
                let mut pt3 = [0.0; 3];
                pt3[u_axis] = pu;
                pt3[v_axis] = pv;
                pt3[n_axis] = offset;

                candidates.clear();
                for &c in &hits {
                    if !candidates.contains(&c) {
                        candidates.push(c);
                    }
                    for &fi in &mesh.cell_faces[c] {
                        if fi < mesh.neighbour.len() {
                            let nb = if mesh.owner[fi] == c {
                                mesh.neighbour[fi]
                            } else {
                                mesh.owner[fi]
                            };
                            if is_intersected[nb] && !candidates.contains(&nb) {
                                candidates.push(nb);
                            }
                        }
                    }
                }

                let mut w_sum = 0.0;
                let mut v_sum = 0.0;
                let mut exact = None;
                for &c in &candidates {
                    let v = cell_vals[c];
                    if !v.is_finite() {
                        continue;
                    }
                    let cc = mesh.cell_centroids[c];
                    let dx = pt3[0] - cc[0];
                    let dy = pt3[1] - cc[1];
                    let dz = pt3[2] - cc[2];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 <= 1e-24 {
                        exact = Some(v);
                        break;
                    }
                    let w = 1.0 / d2;
                    w_sum += w;
                    v_sum += w * v;
                }
                match exact {
                    Some(ev) => ev,
                    None if w_sum > 0.0 => v_sum / w_sum,
                    None => continue,
                }
            };

            values[iy * nx + ix] = Some(val);
            min_val = min_val.min(val);
            max_val = max_val.max(val);
            covered += 1;
        }
    }

    if covered == 0 || !min_val.is_finite() || !max_val.is_finite() {
        return Err(CfdError::PostProcess(format!(
            "slice plane {n_name}={offset:.6} produced 0 valid field samples"
        )));
    }

    Ok(SliceGrid {
        plane: opts.plane,
        offset,
        quantity: opts.quantity,
        u_label: u_lbl.into(),
        v_label: v_lbl.into(),
        u_bounds: (u_lo, u_hi),
        v_bounds: (v_lo, v_hi),
        nx,
        ny,
        values,
        min_value: min_val,
        max_value: max_val,
        covered_samples: covered,
        intersected_cells: cell_slices.len(),
    })
}

/// Sample and render a 2D field-slice contour heatmap directly to deterministic vector SVG.
pub fn render_field_slice_svg(
    mesh: &VolumeMesh,
    field: &FieldData,
    opts: &SliceOptions,
) -> Result<String> {
    validate_dimensions(opts.width, opts.height)?;
    let grid = sample_field_slice(mesh, field, opts)?;
    render_slice_grid_svg(&grid, opts)
}

/// Sample and render a 2D field-slice contour heatmap directly to deterministic RGBA PNG bytes.
pub fn render_field_slice_png(
    mesh: &VolumeMesh,
    field: &FieldData,
    opts: &SliceOptions,
) -> Result<Vec<u8>> {
    validate_dimensions(opts.width, opts.height)?;
    let grid = sample_field_slice(mesh, field, opts)?;
    render_slice_grid_png(&grid, opts)
}

fn to_slice_grid_2d(grid: &SliceGrid) -> SliceGrid2D {
    SliceGrid2D {
        plane: grid.plane,
        offset: grid.offset,
        quantity_label: grid.quantity.label().to_string(),
        quantity_short_name: grid.quantity.short_name().to_string(),
        u_label: grid.u_label.clone(),
        v_label: grid.v_label.clone(),
        u_bounds: grid.u_bounds,
        v_bounds: grid.v_bounds,
        nx: grid.nx,
        ny: grid.ny,
        values: grid.values.clone(),
        min_value: grid.min_value,
        max_value: grid.max_value,
        covered_samples: grid.covered_samples,
        intersected_cells: grid.intersected_cells,
    }
}

fn to_render_options(opts: &SliceOptions) -> SliceRenderOptions {
    SliceRenderOptions {
        title: opts.title.clone(),
        width: opts.width,
        height: opts.height,
        colormap: opts.colormap,
        value_range: opts.value_range,
    }
}

/// Render a pre-sampled [`SliceGrid`] to deterministic vector SVG with colorbar and annotations.
pub fn render_slice_grid_svg(grid: &SliceGrid, opts: &SliceOptions) -> Result<String> {
    let g2d = to_slice_grid_2d(grid);
    let ropts = to_render_options(opts);
    render_slice_grid_2d_svg(&g2d, &ropts).map_err(CfdError::from)
}

/// Render a pre-sampled [`SliceGrid`] to deterministic RGBA PNG bytes with colorbar and annotations.
pub fn render_slice_grid_png(grid: &SliceGrid, opts: &SliceOptions) -> Result<Vec<u8>> {
    let g2d = to_slice_grid_2d(grid);
    let ropts = to_render_options(opts);
    render_slice_grid_2d_png(&g2d, &ropts).map_err(CfdError::from)
}
