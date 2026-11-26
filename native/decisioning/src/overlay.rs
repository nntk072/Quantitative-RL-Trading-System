//! Continuous strategy-overlay action schema (`overlay-action-v2`) and its coordinate decoder.
//!
//! The decoder covers the coordinate arithmetic of `ActionRuntime._decode_strategy_action`:
//! stop anchor, risk fraction, target selections, simplex logits, exit, stop and take-profit
//! modes. The direction and intensity gating depends on strategy context and feature rows, so
//! it is not part of this crate; the Python reference remains the authority for it.

use crate::coordinates::{
    check_action, clip_signed, decode_management_mode, decode_tp_mode, unit_f32, ExitMode,
    ManagementMode, TpMode,
};
use crate::DecisioningError;

/// Version identifier of the overlay coordinate contract.
pub const OVERLAY_ACTION_VERSION: &str = "overlay-action-v2";

/// Flags that select which coordinates an overlay schema carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct OverlayFlags {
    pub has_direction: bool,
    pub has_sl_mode: bool,
    pub has_tp_mode: bool,
    pub has_multi_tp: bool,
    pub has_simplex: bool,
}

/// Positions of the optional and required coordinates in the action vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Slots {
    stop: Option<usize>,
    risk: Option<usize>,
    target: Option<usize>,
    tp1: Option<usize>,
    tp2: Option<usize>,
    tp3: Option<usize>,
    sl_mode: Option<usize>,
    tp_mode: Option<usize>,
    z1: Option<usize>,
    z2: Option<usize>,
    exit: Option<usize>,
}

/// Ordered overlay action layout for one flag combination.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverlaySchema {
    flags: OverlayFlags,
    names: Vec<&'static str>,
    slots: Slots,
}

impl OverlaySchema {
    /// Builds the layout in canonical coordinate order. Simplex requires multi-target.
    pub fn new(flags: OverlayFlags) -> Result<Self, DecisioningError> {
        if flags.has_simplex && !flags.has_multi_tp {
            return Err(DecisioningError::UnsupportedFlags(
                "simplex fractions require multi-TP targets",
            ));
        }
        let mut names: Vec<&'static str> = Vec::new();
        if flags.has_direction {
            names.push("direction");
        }
        names.extend(["intensity", "stop", "risk"]);
        if flags.has_multi_tp {
            names.extend(["tp1_sel", "tp2_sel", "tp3_sel"]);
        } else {
            names.push("target");
        }
        if flags.has_sl_mode {
            names.push("sl_mode");
        }
        if flags.has_tp_mode {
            names.push("tp_mode");
        }
        if flags.has_simplex {
            names.extend(["z1", "z2"]);
        }
        names.push("exit");
        let slots = slots_of(&names);
        Ok(Self {
            flags,
            names,
            slots,
        })
    }

    /// Flags this layout was built from.
    pub fn flags(&self) -> OverlayFlags {
        self.flags
    }

    /// Ordered coordinate names.
    pub fn names(&self) -> &[&'static str] {
        &self.names
    }

    /// Number of coordinates.
    pub fn width(&self) -> usize {
        self.names.len()
    }

    /// Stable key. The ten canonical flag combinations keep their historical names; any other
    /// combination is keyed by its flag bits.
    pub fn key(&self) -> String {
        let f = self.flags;
        let canonical = match (
            f.has_direction,
            f.has_sl_mode,
            f.has_tp_mode,
            f.has_multi_tp,
            f.has_simplex,
        ) {
            (false, false, false, false, false) => Some("5"),
            (true, false, false, false, false) => Some("6_dir"),
            (false, true, false, false, false) => Some("6_sl"),
            (false, false, true, false, false) => Some("6_tp"),
            (true, true, false, false, false) => Some("7"),
            (true, false, true, false, false) => Some("7_tp"),
            (true, true, true, false, false) => Some("8"),
            (true, true, true, true, false) => Some("10"),
            (false, true, true, true, true) => Some("11"),
            (true, true, true, true, true) => Some("12"),
            _ => None,
        };
        match canonical {
            Some(key) => key.to_owned(),
            None => format!(
                "v2:{}{}{}{}{}",
                u8::from(f.has_direction),
                u8::from(f.has_sl_mode),
                u8::from(f.has_tp_mode),
                u8::from(f.has_multi_tp),
                u8::from(f.has_simplex)
            ),
        }
    }

    /// Canonical identity text: version, key, width and ordered names, newline separated.
    pub fn canonical(&self) -> String {
        format!(
            "{OVERLAY_ACTION_VERSION}\n{}\n{}\n{}",
            self.key(),
            self.width(),
            self.names.join(",")
        )
    }
}

fn slots_of(names: &[&'static str]) -> Slots {
    let find = |wanted: &str| names.iter().position(|name| *name == wanted);
    Slots {
        stop: find("stop"),
        risk: find("risk"),
        target: find("target"),
        tp1: find("tp1_sel"),
        tp2: find("tp2_sel"),
        tp3: find("tp3_sel"),
        sl_mode: find("sl_mode"),
        tp_mode: find("tp_mode"),
        z1: find("z1"),
        z2: find("z2"),
        exit: find("exit"),
    }
}

/// Environment parameters that the overlay decoder reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverlayParams {
    /// Risk fraction range `(low, high)`.
    pub risk_frac_range: (f64, f64),
    /// Whether the EMA exit coordinate is honoured.
    pub allow_ema_exit: bool,
    /// Stop mode used when the schema has no stop-mode coordinate.
    pub config_sl_mode: ManagementMode,
    /// Stop mode used when the policy defers its choice.
    pub default_sl_mode: ManagementMode,
    /// Configured take-profit mode.
    pub config_tp_mode: TpMode,
    /// Whether the agent may select the take-profit mode.
    pub allow_agent_tp_mode: bool,
    /// Half-width of the stop-mode deferral band.
    pub sl_mode_defer_threshold: f64,
    /// Half-width of the take-profit-mode deferral band.
    pub tp_mode_defer_threshold: f64,
}

/// Decoded overlay coordinates, in the environment's `_selected_*` convention.
#[derive(Debug, Clone, PartialEq)]
pub struct OverlayChoice {
    pub stop_anchor_fraction: f64,
    pub risk_frac: f64,
    /// Equal to the take-profit fraction (`tp3` with multi-target, `target` otherwise).
    pub rr_ratio: f64,
    pub target_fraction: f64,
    /// Target selections; `[-1, -1, -1]` when the schema is not multi-target.
    pub target_selections: [f64; 3],
    /// Simplex logits; `(0, 0)` when the schema has no simplex coordinates.
    pub simplex_logits: (f64, f64),
    /// Exit mode. `None` when the exit coordinate is not honoured, in which case the
    /// reference keeps its previous value and this decoder cannot reproduce it.
    pub exit_mode: Option<ExitMode>,
    pub sl_mode: ManagementMode,
    pub sl_mode_explicit: bool,
    pub tp_mode: TpMode,
    pub tp_mode_explicit: bool,
}

/// Decodes one overlay action. Width and finiteness are checked first; finite values outside
/// `[-1, 1]` are clipped, as the environment does.
pub fn decode_overlay(
    schema: &OverlaySchema,
    action: &[f32],
    params: &OverlayParams,
) -> Result<OverlayChoice, DecisioningError> {
    check_action(action, schema.width())?;
    let slots = schema.slots;
    let required = |slot: Option<usize>| slot.ok_or(DecisioningError::InvalidParameter("slot"));
    let unit = |index: usize| unit_f32(clip_signed(action[index]));

    let stop = required(slots.stop)?;
    let stop_anchor_fraction = (f64::from(clip_signed(action[stop])) + 1.0).clamp(0.0, 2.0);

    let risk = required(slots.risk)?;
    let (r_lo, r_hi) = params.risk_frac_range;
    let risk_frac = r_lo + f64::from(unit(risk)) * (r_hi - r_lo);

    let (target_selections, target_fraction) = if schema.flags.has_multi_tp {
        let tp1 = unit(required(slots.tp1)?);
        let tp2 = unit(required(slots.tp2)?);
        let tp3 = unit(required(slots.tp3)?);
        (
            [f64::from(tp1), f64::from(tp2), f64::from(tp3)],
            f64::from(tp3),
        )
    } else {
        let target = f64::from(unit(required(slots.target)?));
        ([-1.0, -1.0, -1.0], target)
    };

    let simplex_logits = match (slots.z1, slots.z2) {
        (Some(z1), Some(z2)) => (f64::from(unit(z1)), f64::from(unit(z2))),
        _ => (0.0, 0.0),
    };

    let exit_mode = if params.allow_ema_exit {
        let exit = required(slots.exit)?;
        Some(if f64::from(unit(exit)) >= 0.5 {
            ExitMode::Ema21
        } else {
            ExitMode::Structural
        })
    } else {
        None
    };

    let (sl_mode, sl_mode_explicit) = match slots.sl_mode {
        Some(index) => decode_management_mode(
            f64::from(unit(index)),
            params.default_sl_mode,
            params.sl_mode_defer_threshold,
        ),
        None => (params.config_sl_mode, false),
    };

    let (tp_mode, tp_mode_explicit) = match slots.tp_mode {
        Some(index) => decode_tp_mode(
            f64::from(unit(index)),
            params.config_tp_mode,
            params.tp_mode_defer_threshold,
        ),
        None if params.allow_agent_tp_mode => (params.config_tp_mode, false),
        None => (TpMode::Rr, false),
    };

    // The direction coordinate and the intensity gate depend on strategy context and are not
    // decoded here; see the module documentation.

    Ok(OverlayChoice {
        stop_anchor_fraction,
        risk_frac,
        rr_ratio: target_fraction,
        target_fraction,
        target_selections,
        simplex_logits,
        exit_mode,
        sl_mode,
        sl_mode_explicit,
        tp_mode,
        tp_mode_explicit,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flags(direction: bool, sl: bool, tp: bool, multi: bool, simplex: bool) -> OverlayFlags {
        OverlayFlags {
            has_direction: direction,
            has_sl_mode: sl,
            has_tp_mode: tp,
            has_multi_tp: multi,
            has_simplex: simplex,
        }
    }

    #[test]
    fn simplex_without_multi_target_is_refused() {
        assert!(OverlaySchema::new(flags(false, false, false, false, true)).is_err());
    }

    #[test]
    fn canonical_keys_and_layout_match_the_reference_examples() {
        let five = OverlaySchema::new(OverlayFlags::default()).unwrap();
        assert_eq!(five.key(), "5");
        assert_eq!(
            five.names(),
            &["intensity", "stop", "risk", "target", "exit"]
        );
        let twelve = OverlaySchema::new(flags(true, true, true, true, true)).unwrap();
        assert_eq!(twelve.key(), "12");
        assert_eq!(twelve.width(), 12);
        let other = OverlaySchema::new(flags(true, false, true, true, false)).unwrap();
        assert_eq!(other.key(), "v2:10110");
    }

    #[test]
    fn wrong_width_and_non_finite_values_fail_closed() {
        let schema = OverlaySchema::new(OverlayFlags::default()).unwrap();
        let params = OverlayParams {
            risk_frac_range: (0.005, 0.02),
            allow_ema_exit: true,
            config_sl_mode: ManagementMode::Fixed,
            default_sl_mode: ManagementMode::Fixed,
            config_tp_mode: TpMode::Rr,
            allow_agent_tp_mode: false,
            sl_mode_defer_threshold: 0.1,
            tp_mode_defer_threshold: 0.1,
        };
        assert!(matches!(
            decode_overlay(&schema, &[0.0; 4], &params),
            Err(DecisioningError::WidthMismatch {
                expected: 5,
                found: 4
            })
        ));
        assert!(matches!(
            decode_overlay(&schema, &[0.0, f32::INFINITY, 0.0, 0.0, 0.0], &params),
            Err(DecisioningError::NonFiniteAction { index: 1 })
        ));
    }
}
