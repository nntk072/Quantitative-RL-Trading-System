//! Continuous strategy-overlay action schema (`overlay-action-v2`) and its coordinate decoder.
//!
//! The decoder covers the coordinate arithmetic of `ActionRuntime._decode_strategy_action`:
//! stop anchor, risk fraction, target selections, simplex logits, exit, stop and take-profit
//! modes. The direction and intensity gate ([`gate_direction`]) is a pure function of the
//! already-decoded unit values, the feature-row presence and the strategy's context direction.
//! The context itself comes from the strategy and is passed in, so no strategy runs here.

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

    // The direction coordinate and the intensity gate depend on strategy context; they are
    // decided by `gate_direction` from the same unit values once the context is known.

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

/// Entry-gate parameters that `ActionRuntime._decode_strategy_action` reads from the environment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DirectionGate {
    /// Hold when the intensity unit is below this value. Zero or less disables the gate.
    pub entry_intensity_threshold: f64,
    /// Half-width of the agent's neutral band on the direction unit (floored at `1e-6`).
    pub direction_override_threshold: f64,
}

/// Per-bar inputs of the gate. Unit values are the float32 `u` array of the reference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GateInput {
    /// Whether the schema carries a direction coordinate (`has_direction`).
    pub direction_offset: bool,
    /// Whether a feature row exists for the bar. Without one the decision is hold.
    pub has_feature_row: bool,
    /// Unit value of the intensity coordinate.
    pub intensity_unit: f32,
    /// Unit value of the direction coordinate; read only when `direction_offset` is set.
    pub direction_unit: f32,
    /// Strategy context direction. Only `1` and `-1` are tradeable; anything else means none.
    pub context_direction: i64,
}

/// Why the gate chose its discrete action. The variants mirror the reference diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateReason {
    /// No feature row exists for the bar (`feat_row is None`).
    NoFeatureRow,
    /// The intensity is below the entry threshold (`hold_low_intensity`).
    LowIntensity,
    /// The decision is hold without a usable context (`hold_no_context`).
    NoContext,
    /// The gate produced a long, short or hold decision from the context or the agent's side.
    Decided,
}

/// Discrete outcome: `1` long, `-1` short, `0` hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GateOutcome {
    pub discrete_action: i64,
    pub reason: GateReason,
}

/// Decides the discrete entry action of an overlay bar.
///
/// Order of decisions, as in the reference: missing feature row, then intensity, then the
/// direction. With a direction coordinate the agent overrides the context only when its
/// conviction `direction_unit - 0.5` is wider than the override threshold; otherwise the context
/// stands. Without one the context is taken when it is `1` or `-1`.
///
/// Non-finite gate thresholds or unit values are refused: the reference would compare them as
/// false and silently decide, which is a fail-open path this boundary does not reproduce.
pub fn gate_direction(
    gate: DirectionGate,
    input: GateInput,
) -> Result<GateOutcome, DecisioningError> {
    if !gate.entry_intensity_threshold.is_finite() || !gate.direction_override_threshold.is_finite()
    {
        return Err(DecisioningError::InvalidParameter(
            "gate thresholds must be finite",
        ));
    }
    if !input.has_feature_row {
        return Ok(GateOutcome {
            discrete_action: 0,
            reason: GateReason::NoFeatureRow,
        });
    }
    if !input.intensity_unit.is_finite() || !input.direction_unit.is_finite() {
        return Err(DecisioningError::InvalidParameter(
            "gate unit values must be finite",
        ));
    }
    let intensity = f64::from(input.intensity_unit);
    if gate.entry_intensity_threshold > 0.0 && intensity < gate.entry_intensity_threshold {
        return Ok(GateOutcome {
            discrete_action: 0,
            reason: GateReason::LowIntensity,
        });
    }
    let context_valid = input.context_direction == 1 || input.context_direction == -1;
    let context_side = if context_valid {
        input.context_direction
    } else {
        0
    };
    let discrete_action = if input.direction_offset {
        let conviction = f64::from(input.direction_unit) - 0.5;
        if conviction.abs() < gate.direction_override_threshold.max(1e-6) {
            context_side
        } else if conviction > 0.0 {
            1
        } else {
            -1
        }
    } else {
        context_side
    };
    let reason = if discrete_action == 0 && !context_valid {
        GateReason::NoContext
    } else {
        GateReason::Decided
    };
    Ok(GateOutcome {
        discrete_action,
        reason,
    })
}

#[cfg(test)]
mod gate_tests {
    use super::*;

    const GATE: DirectionGate = DirectionGate {
        entry_intensity_threshold: 0.4,
        direction_override_threshold: 0.1,
    };

    fn input(
        direction_offset: bool,
        has_row: bool,
        intensity: f32,
        direction: f32,
        ctx: i64,
    ) -> GateInput {
        GateInput {
            direction_offset,
            has_feature_row: has_row,
            intensity_unit: intensity,
            direction_unit: direction,
            context_direction: ctx,
        }
    }

    #[test]
    fn missing_feature_row_holds_before_anything_else() {
        let out = gate_direction(GATE, input(true, false, 0.9, 0.99, 1)).unwrap();
        assert_eq!(
            out,
            GateOutcome {
                discrete_action: 0,
                reason: GateReason::NoFeatureRow
            }
        );
    }

    #[test]
    fn intensity_below_threshold_holds_and_threshold_zero_disables_the_gate() {
        let held = gate_direction(GATE, input(false, true, 0.39, 0.5, 1)).unwrap();
        assert_eq!(held.reason, GateReason::LowIntensity);
        assert_eq!(held.discrete_action, 0);
        let open = gate_direction(GATE, input(false, true, 0.4, 0.5, 1)).unwrap();
        assert_eq!(open.discrete_action, 1);
        let disabled = DirectionGate {
            entry_intensity_threshold: 0.0,
            ..GATE
        };
        assert_eq!(
            gate_direction(disabled, input(false, true, 0.0, 0.5, -1))
                .unwrap()
                .discrete_action,
            -1
        );
    }

    #[test]
    fn without_direction_the_context_is_taken_only_when_tradeable() {
        let long = gate_direction(GATE, input(false, true, 0.9, 0.0, 1)).unwrap();
        assert_eq!(
            (long.discrete_action, long.reason),
            (1, GateReason::Decided)
        );
        let none = gate_direction(GATE, input(false, true, 0.9, 0.0, 0)).unwrap();
        assert_eq!(
            (none.discrete_action, none.reason),
            (0, GateReason::NoContext)
        );
        let odd = gate_direction(GATE, input(false, true, 0.9, 0.0, 2)).unwrap();
        assert_eq!(odd.reason, GateReason::NoContext);
    }

    #[test]
    fn agent_conviction_overrides_the_context_only_outside_the_neutral_band() {
        // Neutral band is |u - 0.5| < 0.1: the context stands.
        let neutral = gate_direction(GATE, input(true, true, 0.9, 0.55, -1)).unwrap();
        assert_eq!(neutral.discrete_action, -1);
        // Wide positive conviction overrides a short context.
        let long = gate_direction(GATE, input(true, true, 0.9, 0.7, -1)).unwrap();
        assert_eq!(long.discrete_action, 1);
        // Wide negative conviction overrides a long context.
        let short = gate_direction(GATE, input(true, true, 0.9, 0.2, 1)).unwrap();
        assert_eq!(short.discrete_action, -1);
        // Neutral with no usable context is a no-context hold.
        let silent = gate_direction(GATE, input(true, true, 0.9, 0.5, 0)).unwrap();
        assert_eq!(
            (silent.discrete_action, silent.reason),
            (0, GateReason::NoContext)
        );
    }

    #[test]
    fn override_threshold_is_floored_at_one_millionth() {
        let tiny = DirectionGate {
            direction_override_threshold: 0.0,
            ..GATE
        };
        // An exact neutral unit has zero conviction, which is inside the floored band.
        assert_eq!(
            gate_direction(tiny, input(true, true, 0.9, 0.5, 1))
                .unwrap()
                .discrete_action,
            1
        );
        // A conviction of 1e-7 is inside the floored band, so the missing context holds.
        let inside = gate_direction(tiny, input(true, true, 0.9, 0.500_000_1, 0)).unwrap();
        assert_eq!(
            (inside.discrete_action, inside.reason),
            (0, GateReason::NoContext)
        );
        // A conviction of 1e-3 is outside the floored band and overrides the context.
        assert_eq!(
            gate_direction(tiny, input(true, true, 0.9, 0.501, 0))
                .unwrap()
                .discrete_action,
            1
        );
    }

    #[test]
    fn non_finite_inputs_are_refused_not_decided() {
        assert!(gate_direction(
            DirectionGate {
                entry_intensity_threshold: f64::NAN,
                ..GATE
            },
            input(false, true, 0.9, 0.5, 1)
        )
        .is_err());
        assert!(gate_direction(GATE, input(true, true, f32::NAN, 0.5, 1)).is_err());
        assert!(gate_direction(GATE, input(true, true, 0.9, f32::INFINITY, 1)).is_err());
        // A missing row needs no finite units: the reference never reads them.
        assert!(gate_direction(GATE, input(true, false, f32::NAN, f32::NAN, 1)).is_ok());
    }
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
