//! Perceptual false-color palettes shared by 2D slices and 3D field heatmaps.

use serde::{Deserialize, Serialize};

/// Perceptual false-color palette for CAE contour heatmaps and 3D field overlays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Colormap {
    #[default]
    Viridis,
    Turbo,
}

const VIRIDIS_STOPS: [[u8; 3]; 9] = [
    [68, 1, 84],
    [72, 40, 120],
    [62, 73, 137],
    [49, 104, 142],
    [38, 130, 142],
    [31, 158, 137],
    [53, 183, 121],
    [110, 206, 88],
    [253, 231, 37],
];

const TURBO_STOPS: [[u8; 3]; 9] = [
    [48, 18, 59],
    [70, 98, 215],
    [54, 170, 249],
    [26, 228, 182],
    [114, 254, 94],
    [200, 239, 52],
    [250, 186, 57],
    [246, 107, 25],
    [122, 4, 3],
];

/// Evaluate a smooth RGBA false-color stop for normalized `t` in `[0.0, 1.0]`.
pub fn sample_colormap(t: f64, cmap: Colormap) -> [u8; 4] {
    let stops = match cmap {
        Colormap::Viridis => &VIRIDIS_STOPS,
        Colormap::Turbo => &TURBO_STOPS,
    };
    let tc = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.5 };
    let scaled = tc * ((stops.len() - 1) as f64);
    let idx = (scaled.floor() as usize).min(stops.len() - 2);
    let frac = scaled - (idx as f64);
    let a = stops[idx];
    let b = stops[idx + 1];
    let lerp = |ca: u8, cb: u8| -> u8 {
        ((ca as f64) + frac * ((cb as f64) - (ca as f64)))
            .round()
            .clamp(0.0, 255.0) as u8
    };
    [lerp(a[0], b[0]), lerp(a[1], b[1]), lerp(a[2], b[2]), 255]
}

/// Format an RGBA byte quad as a lowercase `#rrggbb` SVG hex color string.
pub fn rgba_to_hex(c: [u8; 4]) -> String {
    format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
}
