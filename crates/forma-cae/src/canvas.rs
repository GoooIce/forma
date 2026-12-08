//! Pure-Rust zero-dependency RGBA software canvas, built-in 5x7 ASCII bitmap font,
//! RFC 1950/1951 PNG encoder, and shared SVG/axis formatting helpers for headless CAE charts.

use crate::error::{CaeError, Result};
use serde::{Deserialize, Serialize};

pub const MIN_CHART_DIM: usize = 64;
pub const MAX_CHART_DIM: usize = 8192;

/// Series color palette (colorblind-friendly high-contrast engineering colors).
pub const PALETTE: [([u8; 4], &str); 8] = [
    ([37, 99, 235, 255], "#2563eb"),  // blue
    ([5, 150, 105, 255], "#059669"),  // emerald
    ([8, 145, 178, 255], "#0891b2"),  // cyan
    ([124, 58, 237, 255], "#7c3aed"), // violet
    ([220, 38, 38, 255], "#dc2626"),  // red
    ([217, 119, 6, 255], "#d97706"),  // amber
    ([219, 39, 119, 255], "#db2777"), // pink
    ([71, 85, 105, 255], "#475569"),  // slate
];

pub const BG_COLOR: [u8; 4] = [252, 253, 255, 255];
pub const PLOT_BG_COLOR: [u8; 4] = [255, 255, 255, 255];
pub const GRID_COLOR: [u8; 4] = [226, 232, 240, 255];
pub const AXIS_COLOR: [u8; 4] = [71, 85, 105, 255];
pub const TEXT_COLOR: [u8; 4] = [15, 23, 42, 255];
pub const MUTED_TEXT_COLOR: [u8; 4] = [71, 85, 105, 255];
pub const TOL_COLOR: [u8; 4] = [180, 83, 9, 255];

/// Shared visual configuration for headless SVG and PNG CAE charts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChartOptions {
    pub title: String,
    pub width: usize,
    pub height: usize,
    #[serde(default)]
    pub x_label: Option<String>,
    #[serde(default)]
    pub y_label: Option<String>,
    #[serde(default = "default_true")]
    pub show_grid: bool,
    #[serde(default = "default_true")]
    pub show_legend: bool,
    #[serde(default)]
    pub tolerance_line: Option<f64>,
}

fn default_true() -> bool {
    true
}

impl Default for ChartOptions {
    fn default() -> Self {
        Self {
            title: "CAE Chart".into(),
            width: 800,
            height: 500,
            x_label: None,
            y_label: None,
            show_grid: true,
            show_legend: true,
            tolerance_line: None,
        }
    }
}

/// Validate requested chart pixel dimensions.
pub fn validate_dimensions(width: usize, height: usize) -> Result<()> {
    if !(MIN_CHART_DIM..=MAX_CHART_DIM).contains(&width)
        || !(MIN_CHART_DIM..=MAX_CHART_DIM).contains(&height)
    {
        return Err(CaeError::PostProcess(format!(
            "chart dimensions must be within {MIN_CHART_DIM}..={MAX_CHART_DIM}, got {width}x{height}"
        )));
    }
    Ok(())
}

/// Escape XML special characters for safe SVG text elements.
pub fn escape_xml(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Format an axis tick value cleanly without trailing zeros.
pub fn format_tick(val: f64) -> String {
    if !val.is_finite() {
        return "0".into();
    }
    if val.abs() < 1e-15 {
        return "0".into();
    }
    let av = val.abs();
    if !(1e-3..1e5).contains(&av) {
        return format!("{val:.1e}");
    }
    let mut s = if av >= 100.0 {
        format!("{val:.1}")
    } else if av >= 1.0 {
        format!("{val:.2}")
    } else if av >= 0.01 {
        format!("{val:.3}")
    } else {
        format!("{val:.4}")
    };
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    if s == "-0" {
        "0".into()
    } else {
        s
    }
}

/// Compute rounded engineering axis tick locations spanning `[min_v, max_v]`.
pub fn nice_ticks(min_v: f64, max_v: f64, target_count: usize) -> (f64, f64, Vec<f64>) {
    let count = target_count.max(2);
    let mut lo = min_v;
    let mut hi = max_v;
    if !lo.is_finite() || !hi.is_finite() {
        return (0.0, 1.0, vec![0.0, 0.5, 1.0]);
    }
    if (hi - lo).abs() <= 1e-15 * lo.abs().max(1.0) {
        let pad = if lo.abs() > 1e-12 { lo.abs() * 0.1 } else { 1.0 };
        lo -= pad;
        hi += pad;
    }
    let range = hi - lo;
    let rough_step = range / (count as f64);
    let mag = 10.0_f64.powf(rough_step.log10().floor());
    let norm = rough_step / mag;
    let step = if norm <= 1.5 {
        1.0 * mag
    } else if norm <= 3.0 {
        2.0 * mag
    } else if norm <= 7.0 {
        5.0 * mag
    } else {
        10.0 * mag
    };

    let nice_lo = (lo / step).floor() * step;
    let nice_hi = (hi / step).ceil() * step;
    let mut ticks = Vec::new();
    let mut k = 0usize;
    while k < 32 {
        let v = nice_lo + (k as f64) * step;
        if v > nice_hi + step * 1e-6 {
            break;
        }
        let clean = if v.abs() < step * 1e-9 { 0.0 } else { v };
        ticks.push(clean);
        k += 1;
    }
    if ticks.len() < 2 {
        ticks = vec![nice_lo, nice_hi];
    }
    (nice_lo, nice_hi, ticks)
}

/// Deterministic 8-bit RGBA software rasterizer with built-in 5x7 ASCII font.
#[derive(Debug, Clone)]
pub struct RgbaCanvas {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}

impl RgbaCanvas {
    pub fn new(width: usize, height: usize, bg: [u8; 4]) -> Self {
        let mut pixels = vec![0u8; width * height * 4];
        for px in pixels.chunks_exact_mut(4) {
            px.copy_from_slice(&bg);
        }
        Self {
            width,
            height,
            pixels,
        }
    }

    #[inline]
    pub fn set_pixel(&mut self, x: i32, y: i32, color: [u8; 4]) {
        if x < 0 || y < 0 || (x as usize) >= self.width || (y as usize) >= self.height {
            return;
        }
        let off = ((y as usize) * self.width + (x as usize)) * 4;
        let a = color[3] as u32;
        if a == 255 {
            self.pixels[off..off + 4].copy_from_slice(&color);
        } else if a > 0 {
            let inv = 255 - a;
            self.pixels[off] = ((color[0] as u32 * a + self.pixels[off] as u32 * inv) / 255) as u8;
            self.pixels[off + 1] =
                ((color[1] as u32 * a + self.pixels[off + 1] as u32 * inv) / 255) as u8;
            self.pixels[off + 2] =
                ((color[2] as u32 * a + self.pixels[off + 2] as u32 * inv) / 255) as u8;
            self.pixels[off + 3] = 255;
        }
    }

    pub fn fill_rect(&mut self, x: i32, y: i32, w: i32, h: i32, color: [u8; 4]) {
        if w <= 0 || h <= 0 {
            return;
        }
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x + w).min(self.width as i32);
        let y1 = (y + h).min(self.height as i32);
        for py in y0..y1 {
            for px in x0..x1 {
                self.set_pixel(px, py, color);
            }
        }
    }

    pub fn stroke_rect(&mut self, x: i32, y: i32, w: i32, h: i32, color: [u8; 4]) {
        if w <= 0 || h <= 0 {
            return;
        }
        self.fill_rect(x, y, w, 1, color);
        self.fill_rect(x, y + h - 1, w, 1, color);
        self.fill_rect(x, y, 1, h, color);
        self.fill_rect(x + w - 1, y, 1, h, color);
    }

    pub fn fill_circle(&mut self, cx: i32, cy: i32, r: i32, color: [u8; 4]) {
        let r2 = r * r;
        for dy in -r..=r {
            for dx in -r..=r {
                if dx * dx + dy * dy <= r2 {
                    self.set_pixel(cx + dx, cy + dy, color);
                }
            }
        }
    }

    pub fn draw_line(
        &mut self,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        thickness: i32,
        color: [u8; 4],
    ) {
        let dx = x1 - x0;
        let dy = y1 - y0;
        let steps = dx.abs().max(dy.abs()).ceil().max(1.0) as i32;
        let rad = (thickness - 1).max(0) / 2;
        for s in 0..=steps {
            let t = (s as f64) / (steps as f64);
            let cx = (x0 + dx * t).round() as i32;
            let cy = (y0 + dy * t).round() as i32;
            if rad == 0 {
                self.set_pixel(cx, cy, color);
            } else {
                for oy in -rad..=rad {
                    for ox in -rad..=rad {
                        self.set_pixel(cx + ox, cy + oy, color);
                    }
                }
            }
        }
    }

    pub fn draw_dashed_line(
        &mut self,
        p0: (f64, f64),
        p1: (f64, f64),
        thickness: i32,
        dash: (f64, f64),
        color: [u8; 4],
    ) {
        let (x0, y0) = p0;
        let (x1, y1) = p1;
        let (dash_len, gap_len) = dash;
        let dx = x1 - x0;
        let dy = y1 - y0;
        let dist = (dx * dx + dy * dy).sqrt();
        if dist <= 1e-6 {
            return;
        }
        let ux = dx / dist;
        let uy = dy / dist;
        let cycle = (dash_len + gap_len).max(1.0);
        let mut pos = 0.0;
        while pos < dist {
            let end = (pos + dash_len).min(dist);
            self.draw_line(
                x0 + ux * pos,
                y0 + uy * pos,
                x0 + ux * end,
                y0 + uy * end,
                thickness,
                color,
            );
            pos += cycle;
        }
    }

    pub fn draw_text(&mut self, x: i32, y: i32, text: &str, scale: i32, color: [u8; 4]) {
        let s = scale.max(1);
        let mut cursor_x = x;
        for ch in text.chars() {
            let glyph = glyph_5x7(ch);
            for (row_idx, &bits) in glyph.iter().enumerate() {
                for col in 0..5 {
                    if (bits >> (4 - col)) & 1 != 0 {
                        self.fill_rect(
                            cursor_x + col * s,
                            y + (row_idx as i32) * s,
                            s,
                            s,
                            color,
                        );
                    }
                }
            }
            cursor_x += 6 * s;
        }
    }

    pub fn draw_text_right(
        &mut self,
        right_x: i32,
        y: i32,
        text: &str,
        scale: i32,
        color: [u8; 4],
    ) {
        let s = scale.max(1);
        let w = (text.chars().count() as i32) * 6 * s - s;
        self.draw_text(right_x - w, y, text, s, color);
    }

    pub fn draw_text_center(
        &mut self,
        center_x: i32,
        y: i32,
        text: &str,
        scale: i32,
        color: [u8; 4],
    ) {
        let s = scale.max(1);
        let w = (text.chars().count() as i32) * 6 * s - s;
        self.draw_text(center_x - w / 2, y, text, s, color);
    }

    pub fn draw_text_vertical(
        &mut self,
        x: i32,
        center_y: i32,
        text: &str,
        scale: i32,
        color: [u8; 4],
    ) {
        let s = scale.max(1);
        let total_len = (text.chars().count() as i32) * 6 * s - s;
        let mut cursor_y = center_y + total_len / 2;
        for ch in text.chars() {
            let glyph = glyph_5x7(ch);
            for (row_idx, &bits) in glyph.iter().enumerate() {
                for col in 0..5 {
                    if (bits >> (4 - col)) & 1 != 0 {
                        self.fill_rect(
                            x + (row_idx as i32) * s,
                            cursor_y - col * s,
                            s,
                            s,
                            color,
                        );
                    }
                }
            }
            cursor_y -= 6 * s;
        }
    }

    pub fn encode_png(&self) -> Vec<u8> {
        encode_rgba_png_unchecked(self.width as u32, self.height as u32, &self.pixels)
    }
}

/// Built-in 5x7 ASCII bitmap font (each row is 5 bits, MSB on the left).
pub fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x11, 0x0A, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        ';' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x08],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        '>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        '&' => [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D],
        '*' => [0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '?' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04],
        '^' => [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00],
        ' ' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        _ => [0x00, 0x0E, 0x0A, 0x0A, 0x0E, 0x00, 0x00],
    }
}

/// Encode an 8-bit RGBA pixel buffer (`width * height * 4` bytes) into a valid PNG byte stream.
pub fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>> {
    if width == 0 || height == 0 {
        return Err(CaeError::PostProcess(
            "PNG width and height must both be > 0".into(),
        ));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| CaeError::PostProcess("PNG buffer size overflow".into()))?;
    if rgba.len() != expected {
        return Err(CaeError::PostProcess(format!(
            "RGBA buffer length ({}) != width*height*4 ({expected})",
            rgba.len()
        )));
    }
    Ok(encode_rgba_png_unchecked(width, height, rgba))
}

const fn rev_bits(val: u32, n: u8) -> u16 {
    let mut rev = 0u32;
    let mut i = 0u8;
    while i < n {
        if (val >> (n - 1 - i)) & 1 != 0 {
            rev |= 1 << i;
        }
        i += 1;
    }
    rev as u16
}

const FIXED_LIT_LUT: [(u16, u8); 288] = {
    let mut t = [(0u16, 0u8); 288];
    let mut s = 0usize;
    while s < 288 {
        let (code, bits) = if s <= 143 {
            (0x30 + s as u32, 8u8)
        } else if s <= 255 {
            (0x190 + (s - 144) as u32, 9u8)
        } else if s <= 279 {
            ((s - 256) as u32, 7u8)
        } else {
            (0xC0 + (s - 280) as u32, 8u8)
        };
        t[s] = (rev_bits(code, bits), bits);
        s += 1;
    }
    t
};

const FIXED_DIST5_LUT: [u16; 32] = {
    let mut t = [0u16; 32];
    let mut d = 0usize;
    while d < 32 {
        t[d] = rev_bits(d as u32, 5);
        d += 1;
    }
    t
};

const FIXED_LEN_LUT: [(u16, u8, u8); 259] = {
    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    let mut t = [(0u16, 0u8, 0u8); 259];
    let mut len = 3usize;
    while len <= 258 {
        let mut li = 0usize;
        while li + 1 < 29 && (LEN_BASE[li + 1] as usize) <= len {
            li += 1;
        }
        t[len] = (
            257 + li as u16,
            LEN_EXTRA[li],
            (len - LEN_BASE[li] as usize) as u8,
        );
        len += 1;
    }
    t
};

#[inline]
fn dist_code_fast(dist: usize) -> (u32, u8, u32) {
    let d = (dist - 1) as u32;
    if d < 4 {
        (d, 0, 0)
    } else {
        let msb = 31 - d.leading_zeros();
        let extra = (msb - 1) as u8;
        let code = (msb << 1) + ((d >> extra) & 1);
        let rem = d & ((1u32 << extra) - 1);
        (code, extra, rem)
    }
}

struct BitWriter {
    out: Vec<u8>,
    bitbuf: u64,
    bitcnt: u8,
}

impl BitWriter {
    fn new(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            bitbuf: 0,
            bitcnt: 0,
        }
    }

    #[inline]
    fn write_bits_lsb(&mut self, val: u32, n: u8) {
        self.bitbuf |= (val as u64) << self.bitcnt;
        self.bitcnt += n;
        if self.bitcnt >= 32 {
            self.out.extend_from_slice(&(self.bitbuf as u32).to_le_bytes());
            self.bitbuf >>= 32;
            self.bitcnt -= 32;
        }
    }

    #[inline]
    fn write_bits_msb(&mut self, val: u32, n: u8) {
        if n == 5 && val < 32 {
            self.write_bits_lsb(FIXED_DIST5_LUT[val as usize] as u32, 5);
        } else {
            self.write_bits_lsb(rev_bits(val, n) as u32, n);
        }
    }

    #[inline]
    fn write_fixed_lit(&mut self, sym: u16) {
        let (code, bits) = FIXED_LIT_LUT[sym as usize];
        self.write_bits_lsb(code as u32, bits);
    }

    #[inline]
    fn write_match(&mut self, len: usize, dist: usize) {
        let (sym, l_extra, l_rem) = FIXED_LEN_LUT[len];
        self.write_fixed_lit(sym);
        if l_extra > 0 {
            self.write_bits_lsb(l_rem as u32, l_extra);
        }
        let (di, d_extra, d_rem) = dist_code_fast(dist);
        self.write_bits_msb(di, 5);
        if d_extra > 0 {
            self.write_bits_lsb(d_rem, d_extra);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        while self.bitcnt >= 8 {
            self.out.push((self.bitbuf & 0xFF) as u8);
            self.bitbuf >>= 8;
            self.bitcnt -= 8;
        }
        if self.bitcnt > 0 {
            self.out.push((self.bitbuf & 0xFF) as u8);
        }
        self.out
    }
}

fn encode_rgba_png_unchecked(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    let row_len = (w as usize) * 4;
    let stride = 1 + row_len;
    let check_stride = stride <= 32768;

    let mut cur_row = vec![0u8; stride];
    let mut prev_row = vec![0u8; stride];

    let mut bw = BitWriter::new((h as usize) * stride / 8 + 64);
    bw.out.push(0x78);
    bw.out.push(0x01);
    bw.write_bits_lsb(1, 1);
    bw.write_bits_lsb(1, 2);

    const ADLER_MOD: u32 = 65521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;

    for y in 0..(h as usize) {
        cur_row[0] = 1u8;
        let src_row = &rgba[y * row_len..(y + 1) * row_len];
        cur_row[1..5].copy_from_slice(&src_row[0..4]);
        for ((d, &cur), &left) in cur_row[5..]
            .iter_mut()
            .zip(&src_row[4..])
            .zip(&src_row[..row_len - 4])
        {
            *d = cur.wrapping_sub(left);
        }

        for chunk in cur_row.chunks(5552) {
            for &b in chunk {
                s1 += b as u32;
                s2 += s1;
            }
            s1 %= ADLER_MOD;
            s2 %= ADLER_MOD;
        }

        let has_prev = y > 0 && check_stride;
        let mut i = 0usize;
        while i < stride {
            let b0 = cur_row[i];
            let max_len = (stride - i).min(258);
            if max_len >= 3 {
                if i >= 1 && b0 == cur_row[i - 1] && b0 == cur_row[i + 1] && b0 == cur_row[i + 2] {
                    let mut l = 3usize;
                    while l < max_len && cur_row[i + l] == b0 {
                        l += 1;
                    }
                    bw.write_match(l, 1);
                    i += l;
                    continue;
                }
                if has_prev
                    && prev_row[i] == b0
                    && prev_row[i + 1] == cur_row[i + 1]
                    && prev_row[i + 2] == cur_row[i + 2]
                {
                    let mut l = 3usize;
                    while l < max_len && cur_row[i + l] == prev_row[i + l] {
                        l += 1;
                    }
                    bw.write_match(l, stride);
                    i += l;
                    continue;
                }
            }
            bw.write_fixed_lit(b0 as u16);
            i += 1;
        }
        std::mem::swap(&mut prev_row, &mut cur_row);
    }

    bw.write_fixed_lit(256);
    let mut zlib = bw.finish();
    let adler = (s2 << 16) | s1;
    zlib.extend_from_slice(&adler.to_be_bytes());

    let mut png = Vec::with_capacity(zlib.len() + 64);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 6;
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    write_png_chunk(&mut png, b"IHDR", &ihdr);
    write_png_chunk(&mut png, b"IDAT", &zlib);
    write_png_chunk(&mut png, b"IEND", &[]);
    png
}

const fn make_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            if c & 1 != 0 {
                c = 0xEDB8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

const CRC32_TABLE: [u32; 256] = make_crc32_table();

fn crc32(tag: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in tag.iter().chain(data.iter()) {
        crc = CRC32_TABLE[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

fn write_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(data);
    let crc = crc32(tag, data);
    out.extend_from_slice(&crc.to_be_bytes());
}
