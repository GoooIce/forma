//! Shared 3D Euclidean vector primitives operating on `[f64; 3]` in SI metres.

/// Component-wise vector sum `a + b`.
#[inline]
pub fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// Component-wise vector difference `a - b`.
#[inline]
pub fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Scalar multiplication `s * a`.
#[inline]
pub fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// Vector negation `-a`.
#[inline]
pub fn neg3(a: [f64; 3]) -> [f64; 3] {
    [-a[0], -a[1], -a[2]]
}

/// Euclidean dot product `a . b`.
#[inline]
pub fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Right-handed 3D cross product `a x b`.
#[inline]
pub fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Squared Euclidean norm `|a|^2`.
#[inline]
pub fn norm_sq3(a: [f64; 3]) -> f64 {
    dot3(a, a)
}

/// Euclidean norm `|a|`.
#[inline]
pub fn norm3(a: [f64; 3]) -> f64 {
    norm_sq3(a).sqrt()
}

/// Squared Euclidean distance `|a - b|^2`.
#[inline]
pub fn dist_sq3(a: [f64; 3], b: [f64; 3]) -> f64 {
    norm_sq3(sub3(a, b))
}

/// Euclidean distance `|a - b|`.
#[inline]
pub fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    dist_sq3(a, b).sqrt()
}

/// Unit vector in the direction of `a`, or `[0.0; 3]` if `|a|` is zero or non-finite.
#[inline]
pub fn normalize3(a: [f64; 3]) -> [f64; 3] {
    let len = norm3(a);
    if len > 0.0 && len.is_finite() {
        scale3(a, 1.0 / len)
    } else {
        [0.0; 3]
    }
}

/// Returns `true` when all three coordinates are finite.
#[inline]
pub fn is_finite3(a: [f64; 3]) -> bool {
    a[0].is_finite() && a[1].is_finite() && a[2].is_finite()
}
