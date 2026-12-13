//! Coordinate arithmetic shared by the action decoders.
//!
//! Each function reproduces one expression of the Python reference. Values that the reference
//! holds in a float32 array are kept in `f32`; values that are Python floats are `f64`. The
//! operation order is unchanged, so the results agree bit for bit, not approximately.

use crate::DecisioningError;

/// Stop-loss or take-profit management mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManagementMode {
    Fixed,
    Breakeven,
    Trailing,
}

impl ManagementMode {
    /// Canonical lowercase name used in the Python reference.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::Breakeven => "breakeven",
            Self::Trailing => "trailing",
        }
    }

    /// Parses a configured mode name. Only the three stop modes are accepted here.
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "fixed" => Some(Self::Fixed),
            "breakeven" => Some(Self::Breakeven),
            "trailing" => Some(Self::Trailing),
            _ => None,
        }
    }

    /// Mode for a unit-interval value: `min(2, int(unit * 3))`, after clamping to `[0, 1]`.
    pub fn from_unit(unit: f64) -> Self {
        let clamped = unit.clamp(0.0, 1.0);
        match ((clamped * 3.0) as usize).min(2) {
            0 => Self::Fixed,
            1 => Self::Breakeven,
            _ => Self::Trailing,
        }
    }
}

/// Take-profit mode: either the legacy risk-reward sentinel or a managed mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TpMode {
    Rr,
    Managed(ManagementMode),
}

impl TpMode {
    /// Canonical name; the legacy sentinel is `rr`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rr => "rr",
            Self::Managed(mode) => mode.as_str(),
        }
    }

    /// Parses a configured take-profit mode name.
    pub fn parse(text: &str) -> Option<Self> {
        if text == "rr" {
            Some(Self::Rr)
        } else {
            ManagementMode::parse(text).map(Self::Managed)
        }
    }
}

/// Exit selection between structural levels and the 21-period EMA.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExitMode {
    Structural,
    Ema21,
}

impl ExitMode {
    /// Canonical name used in the Python reference.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Structural => "structural",
            Self::Ema21 => "ema_21",
        }
    }
}

/// Checks the width, then finiteness, of an action vector (the environment's order).
pub fn check_action(action: &[f32], expected_width: usize) -> Result<(), DecisioningError> {
    if action.len() != expected_width {
        return Err(DecisioningError::WidthMismatch {
            expected: expected_width,
            found: action.len(),
        });
    }
    match action.iter().position(|value| !value.is_finite()) {
        Some(index) => Err(DecisioningError::NonFiniteAction { index }),
        None => Ok(()),
    }
}

/// Checks the width and finiteness of a strict-decoder vector and that every value lies in
/// `[-1, 1]`.
pub fn check_strict_signed(values: &[f64], expected_width: usize) -> Result<(), DecisioningError> {
    if values.len() != expected_width {
        return Err(DecisioningError::WidthMismatch {
            expected: expected_width,
            found: values.len(),
        });
    }
    for (index, value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(DecisioningError::NonFiniteAction { index });
        }
        if !(-1.0..=1.0).contains(value) {
            return Err(DecisioningError::OutOfRange { index });
        }
    }
    Ok(())
}

/// Clips a finite action value to `[-1, 1]`, as the environment does before decoding.
pub fn clip_signed(value: f32) -> f32 {
    value.clamp(-1.0, 1.0)
}

/// Unit-interval value of a clipped signed value, in float32 (the environment's `u` array).
pub fn unit_f32(clipped: f32) -> f32 {
    0.5 * (clipped + 1.0)
}

/// Unit-interval value of a signed value, in float64 (a Python float in the reference).
pub fn unit_f64(signed: f64) -> f64 {
    0.5 * (signed + 1.0)
}

/// Decodes a management mode. Inside the deferral band the default applies and the choice is
/// not explicit. The band test is `abs(unit - 0.5) < threshold`.
pub fn decode_management_mode(
    unit: f64,
    default: ManagementMode,
    defer_threshold: f64,
) -> (ManagementMode, bool) {
    let clamped = unit.clamp(0.0, 1.0);
    if (clamped - 0.5).abs() < defer_threshold {
        (default, false)
    } else {
        (ManagementMode::from_unit(clamped), true)
    }
}

/// Decodes a take-profit mode with the same deferral rule, returning the configured default
/// (which may be the `rr` sentinel) when deferred.
pub fn decode_tp_mode(unit: f64, default: TpMode, defer_threshold: f64) -> (TpMode, bool) {
    let clamped = unit.clamp(0.0, 1.0);
    if (clamped - 0.5).abs() < defer_threshold {
        (default, false)
    } else {
        (TpMode::Managed(ManagementMode::from_unit(clamped)), true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_maps_the_signed_interval_onto_zero_one() {
        assert_eq!(unit_f64(-1.0), 0.0);
        assert_eq!(unit_f64(0.0), 0.5);
        assert_eq!(unit_f64(1.0), 1.0);
        assert_eq!(unit_f32(-1.0), 0.0);
        assert_eq!(unit_f32(1.0), 1.0);
    }

    #[test]
    fn management_thirds_are_fixed_breakeven_trailing() {
        assert_eq!(ManagementMode::from_unit(0.0), ManagementMode::Fixed);
        assert_eq!(ManagementMode::from_unit(0.34), ManagementMode::Breakeven);
        assert_eq!(ManagementMode::from_unit(0.7), ManagementMode::Trailing);
        assert_eq!(ManagementMode::from_unit(1.0), ManagementMode::Trailing);
    }

    #[test]
    fn deferral_band_returns_the_default_and_is_not_explicit() {
        assert_eq!(
            decode_management_mode(0.5, ManagementMode::Breakeven, 0.1),
            (ManagementMode::Breakeven, false)
        );
        assert_eq!(
            decode_management_mode(0.95, ManagementMode::Breakeven, 0.1),
            (ManagementMode::Trailing, true)
        );
        assert_eq!(decode_tp_mode(0.5, TpMode::Rr, 0.1), (TpMode::Rr, false));
    }

    #[test]
    fn finite_check_reports_the_first_bad_index_after_width() {
        assert_eq!(
            check_action(&[0.0, f32::NAN], 2),
            Err(DecisioningError::NonFiniteAction { index: 1 })
        );
        assert_eq!(
            check_action(&[0.0], 2),
            Err(DecisioningError::WidthMismatch {
                expected: 2,
                found: 1
            })
        );
    }

    #[test]
    fn strict_check_refuses_out_of_range_values() {
        assert_eq!(
            check_strict_signed(&[0.0, 1.5], 2),
            Err(DecisioningError::OutOfRange { index: 1 })
        );
    }
}
