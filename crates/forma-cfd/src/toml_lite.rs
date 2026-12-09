//! Pure-Rust zero-dependency TOML subset parser delegated to `forma-cae`.

use crate::error::{CfdError, Result};
use serde::de::DeserializeOwned;
use serde_json::Value;

/// Parse a TOML document into a `serde_json::Value` (root is always a JSON object).
pub fn parse_toml(input: &str) -> Result<Value> {
    forma_cae::toml_lite::parse_toml(input).map_err(CfdError::from)
}

/// Deserialize any `serde::Deserialize` type from a TOML string.
pub fn from_toml_str<T: DeserializeOwned>(input: &str) -> Result<T> {
    forma_cae::toml_lite::from_toml_str(input).map_err(CfdError::from)
}
