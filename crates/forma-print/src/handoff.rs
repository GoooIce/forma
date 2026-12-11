//! Versioned print-to-FEA handoff manifest (`forma.print-handoff.v1`).
//!
//! Emitted alongside an oriented mesh by `forma-print orient --out <mesh> --handoff <manifest.json>`
//! and MCP `print_prep` (`out` + `handoff_out`).
//!
//! ## `mesh_path` resolution rule
//!
//! - When the oriented mesh and manifest share a filesystem root and at least one
//!   common ancestor directory (or when the manifest sits directly in the root),
//!   `mesh_path` is emitted as a POSIX `/`-separated relative path from the
//!   manifest's parent directory (for example `"oriented.stl"`, `"meshes/part.stl"`,
//!   or `"../meshes/part.stl"`).
//! - Otherwise (for example across Windows drive letters or disjoint top-level trees),
//!   `mesh_path` is emitted as a normalized absolute path (falling back to the raw
//!   written path only if the current working directory cannot be determined).
//! - Downstream consumers resolve `mesh_path` deterministically via
//!   [`PrintHandoffManifest::resolve_mesh_path`]: if `Path::new(&manifest.mesh_path).is_absolute()`,
//!   use it directly; otherwise join it onto the manifest file's parent directory
//!   (treating an empty parent as `"."`).

use crate::orient::OrientResult;
use forma_core::instancing::mat3_to_quat;
use serde::{Deserialize, Serialize};
use std::path::{Component, Path, PathBuf};

/// Versioned schema identifier for the `forma-print` handoff manifest.
pub const PRINT_HANDOFF_SCHEMA_V1: &str = "forma.print-handoff.v1";

/// Physical coordinate unit declared for oriented print meshes and manifest bounding boxes.
pub const PRINT_HANDOFF_UNITS_MM: &str = "mm";

/// Resulting layer-stacking build axis in post-orientation coordinates.
///
/// `forma-print orient` aligns the winning bed normal (`down_direction`) to `-Z`
/// and places the build bed at `Z = 0`, so layers always stack along `+Z`.
pub const PRINT_HANDOFF_AXIS_Z: &str = "z";

/// Orientation transform applied by `forma-print orient` from the input frame to the
/// build-plate frame (where `print_axis = "z"` and `Z = 0` is the build bed).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HandoffRotation {
    /// Whether the winning orientation rotated the part relative to its input pose.
    pub rotated_from_input: bool,
    /// Candidate generator that produced the winning orientation.
    pub source: String,
    /// Unit vector in the pre-orientation input frame aligned to `-Z` (build bed down).
    pub down_direction: [f64; 3],
    /// Post-alignment yaw rotation around `+Z` in degrees.
    pub z_yaw_deg: f64,
    /// Euler XYZ rotation angles in degrees (`R = Rz(rz) * Ry(ry) * Rx(rx)`).
    pub euler_xyz_deg: [f64; 3],
    /// Canonical unit quaternion `[x, y, z, w]` (`w >= 0`) equivalent to `matrix`.
    pub quaternion_xyzw: [f64; 4],
    /// Row-major proper 3x3 rotation matrix (`det = +1`) applied to input vertices.
    pub matrix: [[f64; 3]; 3],
}

/// Compact DFM printability summary for the oriented mesh.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HandoffPrintability {
    pub printable: bool,
    /// Percentage of total exterior surface area exceeding the overhang threshold (`0..=100`).
    pub overhang_area_pct: f64,
    pub floating_islands: usize,
    pub bbox_min_mm: [f64; 3],
    pub bbox_max_mm: [f64; 3],
    pub size_mm: [f64; 3],
}

/// Standardized `forma.print-handoff.v1` JSON manifest linking an oriented mesh
/// produced by `forma-print` to downstream structural verification in `forma-fea`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrintHandoffManifest {
    pub schema: String,
    pub units: String,
    pub mesh_path: String,
    pub print_axis: String,
    pub printer_id: String,
    pub material_id: String,
    pub rotation: HandoffRotation,
    pub printability: HandoffPrintability,
}

impl PrintHandoffManifest {
    /// Construct a `forma.print-handoff.v1` manifest from an [`OrientResult`] and
    /// the written oriented mesh / target manifest paths.
    pub fn from_orient_result(
        orient_res: &OrientResult,
        printer_id: &str,
        material_id: &str,
        mesh_path: &Path,
        manifest_path: &Path,
    ) -> Self {
        let best = &orient_res.best;
        let stats = &orient_res.report.stats;

        let quat_raw = mat3_to_quat(&best.rotation_matrix);
        let quaternion_xyzw = [
            clean_quat_component(quat_raw[0]),
            clean_quat_component(quat_raw[1]),
            clean_quat_component(quat_raw[2]),
            clean_quat_component(quat_raw[3]),
        ];

        let matrix = [
            [
                clean_neg_zero(best.rotation_matrix[0][0]),
                clean_neg_zero(best.rotation_matrix[0][1]),
                clean_neg_zero(best.rotation_matrix[0][2]),
            ],
            [
                clean_neg_zero(best.rotation_matrix[1][0]),
                clean_neg_zero(best.rotation_matrix[1][1]),
                clean_neg_zero(best.rotation_matrix[1][2]),
            ],
            [
                clean_neg_zero(best.rotation_matrix[2][0]),
                clean_neg_zero(best.rotation_matrix[2][1]),
                clean_neg_zero(best.rotation_matrix[2][2]),
            ],
        ];

        let overhang_area_pct = if stats.surface_area_mm2.is_finite()
            && stats.surface_area_mm2 > 1e-12
            && stats.overhang_area_mm2.is_finite()
        {
            clean_neg_zero((100.0 * stats.overhang_area_mm2 / stats.surface_area_mm2).clamp(0.0, 100.0))
        } else {
            0.0
        };

        Self {
            schema: PRINT_HANDOFF_SCHEMA_V1.to_string(),
            units: PRINT_HANDOFF_UNITS_MM.to_string(),
            mesh_path: compute_manifest_mesh_path(mesh_path, manifest_path),
            print_axis: PRINT_HANDOFF_AXIS_Z.to_string(),
            printer_id: printer_id.to_string(),
            material_id: material_id.to_string(),
            rotation: HandoffRotation {
                rotated_from_input: orient_res.rotated_from_input,
                source: best.source.clone(),
                down_direction: clean_vec3_zero(best.down_direction),
                z_yaw_deg: clean_neg_zero(best.z_yaw_deg),
                euler_xyz_deg: clean_vec3_zero(best.rotation_deg),
                quaternion_xyzw,
                matrix,
            },
            printability: HandoffPrintability {
                printable: orient_res.report.printable,
                overhang_area_pct,
                floating_islands: stats.floating_island_count,
                bbox_min_mm: clean_vec3_zero(stats.bbox_min_mm),
                bbox_max_mm: clean_vec3_zero(stats.bbox_max_mm),
                size_mm: clean_vec3_zero(stats.size_mm),
            },
        }
    }

    /// Resolve `self.mesh_path` relative to `manifest_path`'s parent directory
    /// (or directly if `self.mesh_path` is absolute).
    pub fn resolve_mesh_path(&self, manifest_path: &Path) -> PathBuf {
        let mesh = Path::new(&self.mesh_path);
        if mesh.is_absolute() {
            return mesh.to_path_buf();
        }
        match manifest_path.parent() {
            Some(dir) if !dir.as_os_str().is_empty() => dir.join(mesh),
            _ => mesh.to_path_buf(),
        }
    }
}

#[inline]
fn clean_neg_zero(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

#[inline]
fn clean_vec3_zero(v: [f64; 3]) -> [f64; 3] {
    [clean_neg_zero(v[0]), clean_neg_zero(v[1]), clean_neg_zero(v[2])]
}

#[inline]
fn clean_quat_component(v: f64) -> f64 {
    if v.abs() < 1e-12 {
        0.0
    } else {
        v
    }
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                let can_pop = matches!(out.components().next_back(), Some(Component::Normal(_)));
                if can_pop {
                    out.pop();
                } else if !matches!(
                    out.components().next_back(),
                    Some(Component::RootDir | Component::Prefix(_))
                ) {
                    out.push(comp);
                }
            }
            other => out.push(other),
        }
    }
    out
}

fn parent_or_dot(path: &Path) -> &Path {
    match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    }
}

fn to_lexical_abs(path: &Path, cwd: Option<&Path>) -> Option<PathBuf> {
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        cwd?.join(path)
    };
    Some(normalize_lexical(&joined))
}

fn relativize_abs_paths(mesh_abs: &Path, manifest_dir_abs: &Path) -> Option<String> {
    let mesh_comps: Vec<Component<'_>> = mesh_abs.components().collect();
    let dir_comps: Vec<Component<'_>> = manifest_dir_abs.components().collect();

    let root_prefix_len = |comps: &[Component<'_>]| -> usize {
        comps
            .iter()
            .take_while(|c| matches!(c, Component::Prefix(_) | Component::RootDir))
            .count()
    };
    let mesh_root = root_prefix_len(&mesh_comps);
    let dir_root = root_prefix_len(&dir_comps);
    if mesh_root == 0 || mesh_root != dir_root || mesh_comps[..mesh_root] != dir_comps[..dir_root] {
        return None;
    }

    let mut common = mesh_root;
    while common < mesh_comps.len()
        && common < dir_comps.len()
        && mesh_comps[common] == dir_comps[common]
    {
        common += 1;
    }

    // Relativize only when both paths share at least one directory below root,
    // or when the manifest sits directly in the root directory (zero `..` hops).
    if common == mesh_root && dir_comps.len() > dir_root {
        return None;
    }

    let mut segments: Vec<String> = Vec::new();
    for _ in common..dir_comps.len() {
        segments.push("..".to_string());
    }
    for comp in &mesh_comps[common..] {
        match comp {
            Component::Normal(os) => {
                segments.push(os.to_str()?.to_string());
            }
            _ => return None,
        }
    }
    if segments.is_empty() {
        return None;
    }
    Some(segments.join("/"))
}

/// Compute the deterministic `mesh_path` recorded in a handoff manifest for `mesh_path`
/// relative to `manifest_path`'s directory when both share a common ancestor directory.
pub fn compute_manifest_mesh_path(mesh_path: &Path, manifest_path: &Path) -> String {
    let cwd = std::env::current_dir().ok();

    if let (Some(mesh_name), Ok(mesh_parent), Ok(manifest_parent)) = (
        mesh_path.file_name(),
        std::fs::canonicalize(parent_or_dot(mesh_path)),
        std::fs::canonicalize(parent_or_dot(manifest_path)),
    ) {
        let mesh_canon = mesh_parent.join(mesh_name);
        if let Some(rel) = relativize_abs_paths(&mesh_canon, &manifest_parent) {
            return rel;
        }
    }

    if let (Some(mesh_abs), Some(manifest_dir_abs)) = (
        to_lexical_abs(mesh_path, cwd.as_deref()),
        to_lexical_abs(parent_or_dot(manifest_path), cwd.as_deref()),
    ) {
        if let Some(rel) = relativize_abs_paths(&mesh_abs, &manifest_dir_abs) {
            return rel;
        }
        return mesh_abs.to_string_lossy().into_owned();
    }

    mesh_path.to_string_lossy().into_owned()
}

/// Return `true` if `a` and `b` resolve to the same target file path.
pub fn paths_refer_to_same_file(a: &Path, b: &Path) -> bool {
    if let (Some(an), Some(bn), Ok(ap), Ok(bp)) = (
        a.file_name(),
        b.file_name(),
        std::fs::canonicalize(parent_or_dot(a)),
        std::fs::canonicalize(parent_or_dot(b)),
    ) {
        return ap.join(an) == bp.join(bn);
    }
    let cwd = std::env::current_dir().ok();
    match (
        to_lexical_abs(a, cwd.as_deref()),
        to_lexical_abs(b, cwd.as_deref()),
    ) {
        (Some(aa), Some(bb)) => aa == bb,
        _ => a == b,
    }
}

/// Validate that an optional handoff manifest target pairs with a distinct oriented mesh output path.
pub fn validate_handoff_target(
    out_path: Option<&str>,
    handoff_path: Option<&str>,
    out_label: &str,
    handoff_label: &str,
) -> std::result::Result<(), String> {
    let Some(handoff_str) = handoff_path else {
        return Ok(());
    };
    if handoff_str.trim().is_empty() {
        return Err(format!("{handoff_label} requires a non-empty path"));
    }
    let Some(out_str) = out_path.filter(|p| !p.trim().is_empty()) else {
        return Err(format!(
            "{handoff_label} requires {out_label} so the handoff manifest references a written oriented mesh"
        ));
    };
    if paths_refer_to_same_file(Path::new(out_str), Path::new(handoff_str)) {
        return Err(format!(
            "{handoff_label} must differ from {out_label} so the oriented mesh is not overwritten"
        ));
    }
    Ok(())
}

/// Build, serialize, and write a `forma.print-handoff.v1` JSON manifest alongside an oriented mesh.
pub fn write_orient_handoff(
    orient_res: &OrientResult,
    printer_id: &str,
    material_id: &str,
    mesh_path: &Path,
    manifest_path: &Path,
) -> crate::Result<PrintHandoffManifest> {
    let manifest = PrintHandoffManifest::from_orient_result(
        orient_res,
        printer_id,
        material_id,
        mesh_path,
        manifest_path,
    );
    let json = serde_json::to_string_pretty(&manifest)
        .map_err(|e| crate::PrintError::Export(format!("handoff json serialization failed: {e}")))?;
    std::fs::write(manifest_path, json)?;
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::{
        compute_manifest_mesh_path, paths_refer_to_same_file, validate_handoff_target,
        write_orient_handoff, PrintHandoffManifest, PRINT_HANDOFF_AXIS_Z, PRINT_HANDOFF_SCHEMA_V1,
        PRINT_HANDOFF_UNITS_MM,
    };
    use crate::dfm::DfmOptions;
    use crate::orient::auto_orient;
    use crate::profiles::{get_material, get_printer};
    use forma_core::math::Vec3;
    use forma_core::primitives::make_box;
    use std::path::{Path, PathBuf};

    fn abs_path(rel: &str) -> PathBuf {
        #[cfg(windows)]
        let mut p = PathBuf::from(r"C:\");
        #[cfg(not(windows))]
        let mut p = PathBuf::from("/");
        for seg in rel.split('/').filter(|s| !s.is_empty()) {
            p.push(seg);
        }
        p
    }

    #[test]
    fn test_compute_and_resolve_manifest_mesh_path_rules() {
        // Same directory -> bare filename
        let same = compute_manifest_mesh_path(
            &abs_path("work/run/oriented.stl"),
            &abs_path("work/run/handoff.json"),
        );
        assert_eq!(same, "oriented.stl");

        // Mesh in child subdir -> relative forward-slash path
        let sub = compute_manifest_mesh_path(
            &abs_path("work/run/meshes/part.stl"),
            &abs_path("work/run/handoff.json"),
        );
        assert_eq!(sub, "meshes/part.stl");

        // Mesh in sibling subdir -> ../ traversal
        let sib = compute_manifest_mesh_path(
            &abs_path("work/run/meshes/part.stl"),
            &abs_path("work/run/manifests/handoff.json"),
        );
        assert_eq!(sib, "../meshes/part.stl");

        // Disjoint top-level directories -> normalized absolute path (not fragile ../../..)
        let disjoint_mesh = abs_path("opt/meshes/part.stl");
        let disjoint = compute_manifest_mesh_path(
            &disjoint_mesh,
            &abs_path("var/work/handoff.json"),
        );
        assert_eq!(disjoint, disjoint_mesh.to_string_lossy());

        // Root-level manifest -> direct relative filename
        let at_root = compute_manifest_mesh_path(
            &abs_path("oriented.stl"),
            &abs_path("handoff.json"),
        );
        assert_eq!(at_root, "oriented.stl");

        // Same-file detection with lexical normalization
        assert!(paths_refer_to_same_file(
            &abs_path("work/run/./part.stl"),
            &abs_path("work/run/sub/../part.stl")
        ));
        assert!(!paths_refer_to_same_file(
            &abs_path("work/run/part.stl"),
            &abs_path("work/run/handoff.json")
        ));
    }

    #[test]
    fn test_manifest_roundtrip_identity_and_resolve_mesh_path() {
        let mut flat = make_box(40.0, 30.0, 20.0, 1);
        flat.translate(Vec3::new(0.0, 0.0, 10.0));
        let printer = get_printer("bambu_p1s").expect("bambu_p1s profile");
        let material = get_material("PLA").expect("PLA profile");
        let res = auto_orient(&flat, printer, material, &DfmOptions::default())
            .expect("auto_orient flat box");

        let mesh_abs = abs_path("work/run/meshes/flat.stl");
        let manifest_abs = abs_path("work/run/manifests/handoff.json");
        let manifest = PrintHandoffManifest::from_orient_result(
            &res,
            printer.id,
            material.id,
            &mesh_abs,
            &manifest_abs,
        );
        assert_eq!(manifest.schema, PRINT_HANDOFF_SCHEMA_V1);
        assert_eq!(manifest.units, PRINT_HANDOFF_UNITS_MM);
        assert_eq!(manifest.print_axis, PRINT_HANDOFF_AXIS_Z);
        assert_eq!(manifest.mesh_path, "../meshes/flat.stl");
        assert!(!manifest.rotation.rotated_from_input);
        assert_eq!(manifest.rotation.quaternion_xyzw, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(
            manifest.rotation.matrix,
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        );
        assert!(manifest.printability.printable);
        assert_eq!(manifest.printability.floating_islands, 0);
        assert!(manifest.printability.overhang_area_pct.abs() < 1e-9);

        let serialized = serde_json::to_string_pretty(&manifest).expect("serialize manifest");
        let parsed: PrintHandoffManifest =
            serde_json::from_str(&serialized).expect("deserialize manifest");
        assert_eq!(parsed, manifest);

        // Relative resolution with directory parent
        assert_eq!(
            parsed.resolve_mesh_path(&manifest_abs),
            abs_path("work/run/manifests").join("../meshes/flat.stl")
        );

        // Bare-filename manifest resolution (parent is empty "")
        let mut bare = parsed;
        bare.mesh_path = "flat.stl".to_string();
        assert_eq!(
            bare.resolve_mesh_path(Path::new("handoff.json")),
            PathBuf::from("flat.stl")
        );

        // Absolute mesh_path ignores manifest directory
        let abs_flat = abs_path("opt/meshes/flat.stl");
        bare.mesh_path = abs_flat.to_string_lossy().into_owned();
        assert_eq!(
            bare.resolve_mesh_path(&abs_path("var/work/handoff.json")),
            abs_flat
        );
    }

    #[test]
    fn test_validate_handoff_target_and_write_orient_handoff() {
        assert!(validate_handoff_target(None, None, "--out", "--handoff").is_ok());
        assert!(
            validate_handoff_target(Some("part.stl"), Some("handoff.json"), "--out", "--handoff")
                .is_ok()
        );
        let no_out = validate_handoff_target(None, Some("handoff.json"), "--out", "--handoff")
            .expect_err("missing out must fail");
        assert!(no_out.contains("--handoff") && no_out.contains("--out"));

        let same = validate_handoff_target(Some("part.stl"), Some("./part.stl"), "'out'", "'handoff_out'")
            .expect_err("same path must fail");
        assert!(same.contains("'handoff_out'") && same.contains("'out'"));

        let mut flat = make_box(20.0, 20.0, 10.0, 1);
        flat.translate(Vec3::new(0.0, 0.0, 5.0));
        let printer = get_printer("bambu_p1s").expect("bambu_p1s profile");
        let material = get_material("PLA").expect("PLA profile");
        let res = auto_orient(&flat, printer, material, &DfmOptions::default())
            .expect("auto_orient flat box");

        let dir = std::env::temp_dir().join(format!(
            "forma_print_write_handoff_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let mesh_path = dir.join("oriented.stl");
        let manifest_path = dir.join("handoff.json");
        let manifest = write_orient_handoff(&res, printer.id, material.id, &mesh_path, &manifest_path)
            .expect("write_orient_handoff");
        assert_eq!(manifest.mesh_path, "oriented.stl");
        let read_back: PrintHandoffManifest = serde_json::from_str(
            &std::fs::read_to_string(&manifest_path).expect("read manifest"),
        )
        .expect("parse written manifest");
        assert_eq!(read_back, manifest);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
