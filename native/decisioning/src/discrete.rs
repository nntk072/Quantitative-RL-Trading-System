//! Categorical action menu of the legacy 20-action trading interface (`discrete-trading-v1`).

use crate::DecisioningError;

/// Version identifier of the categorical trading menu.
pub const DISCRETE_TRADING_SCHEMA_VERSION: &str = "discrete-trading-v1";

const NAMES: [&str; 20] = [
    "hold",
    "enter_long_risk_low_rr_low",
    "enter_long_risk_low_rr_mid",
    "enter_long_risk_low_rr_high",
    "enter_long_risk_mid_rr_low",
    "enter_long_risk_mid_rr_mid",
    "enter_long_risk_mid_rr_high",
    "enter_long_risk_high_rr_low",
    "enter_long_risk_high_rr_mid",
    "enter_long_risk_high_rr_high",
    "enter_short_risk_low_rr_low",
    "enter_short_risk_low_rr_mid",
    "enter_short_risk_low_rr_high",
    "enter_short_risk_mid_rr_low",
    "enter_short_risk_mid_rr_mid",
    "enter_short_risk_mid_rr_high",
    "enter_short_risk_high_rr_low",
    "enter_short_risk_high_rr_mid",
    "enter_short_risk_high_rr_high",
    "exit",
];

/// The categorical menu. Its names and order are the contract; index zero is `hold`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiscreteSchema;

impl DiscreteSchema {
    /// Number of categorical choices.
    pub const fn width(self) -> usize {
        NAMES.len()
    }

    /// Ordered category names.
    pub const fn names(self) -> &'static [&'static str] {
        &NAMES
    }

    /// Stable key for this menu.
    pub const fn key(self) -> &'static str {
        "discrete-20"
    }

    /// Name of a category. Indices outside `0..20` are refused.
    pub fn name_of(self, index: i64) -> Result<&'static str, DecisioningError> {
        usize::try_from(index)
            .ok()
            .and_then(|value| NAMES.get(value).copied())
            .ok_or(DecisioningError::UnknownDiscreteAction(index))
    }
}

/// Decoded legacy discrete choice.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiscreteChoice {
    /// `1` for a long entry, `-1` for a short entry, `0` for hold or exit.
    pub direction: i64,
    pub risk_frac: f64,
    pub rr_ratio: f64,
}

/// Three levels across a range: low, midpoint, high (computed as the reference computes them).
fn levels(range: (f64, f64)) -> [f64; 3] {
    [range.0, (range.0 + range.1) / 2.0, range.1]
}

/// Decodes one categorical index with the environment's risk and reward ranges.
///
/// Indices `1..=9` are long entries, `10..=18` short entries; each block walks three risk levels
/// by three reward levels. Index `0` (hold) and `19` (exit) take the low levels with no direction.
/// Indices outside the menu are refused. The Python reference maps them to hold; that fail-open
/// behaviour is deliberately not reproduced.
pub fn decode_action(
    index: i64,
    risk_frac_range: (f64, f64),
    rr_ratio_range: (f64, f64),
) -> Result<DiscreteChoice, DecisioningError> {
    if !(0..DiscreteSchema.width() as i64).contains(&index) {
        return Err(DecisioningError::UnknownDiscreteAction(index));
    }
    let risk = levels(risk_frac_range);
    let rr = levels(rr_ratio_range);
    let (direction, offset) = match index {
        1..=9 => (1, index - 1),
        10..=18 => (-1, index - 10),
        _ => (0, 0),
    };
    let (risk_index, rr_index) = ((offset / 3) as usize, (offset % 3) as usize);
    Ok(DiscreteChoice {
        direction,
        risk_frac: risk[risk_index],
        rr_ratio: rr[rr_index],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn menu_has_twenty_named_choices_with_hold_first_and_exit_last() {
        let schema = DiscreteSchema;
        assert_eq!(schema.width(), 20);
        assert_eq!(schema.name_of(0), Ok("hold"));
        assert_eq!(schema.name_of(19), Ok("exit"));
    }

    #[test]
    fn decoding_walks_risk_then_reward_levels_and_refuses_out_of_menu() {
        let risk = (0.005, 0.02);
        let rr = (1.5, 5.0);
        // Index 1 is the first long entry: low risk, low reward.
        assert_eq!(
            decode_action(1, risk, rr),
            Ok(DiscreteChoice {
                direction: 1,
                risk_frac: 0.005,
                rr_ratio: 1.5
            })
        );
        // Index 9 is the last long entry: high risk, high reward.
        assert_eq!(decode_action(9, risk, rr).unwrap().rr_ratio, 5.0);
        // Index 10 is the first short entry.
        assert_eq!(decode_action(10, risk, rr).unwrap().direction, -1);
        assert_eq!(decode_action(19, risk, rr).unwrap().direction, 0);
        assert_eq!(
            decode_action(20, risk, rr),
            Err(DecisioningError::UnknownDiscreteAction(20))
        );
        assert_eq!(
            decode_action(-1, risk, rr),
            Err(DecisioningError::UnknownDiscreteAction(-1))
        );
    }

    #[test]
    fn out_of_menu_indices_are_refused() {
        assert_eq!(
            DiscreteSchema.name_of(20),
            Err(DecisioningError::UnknownDiscreteAction(20))
        );
        assert_eq!(
            DiscreteSchema.name_of(-1),
            Err(DecisioningError::UnknownDiscreteAction(-1))
        );
    }
}
