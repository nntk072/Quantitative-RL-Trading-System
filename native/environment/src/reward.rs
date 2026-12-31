//! Reward formulas of the transition (NATIVE-ENVIRONMENT).
//!
//! Formulas mirror `simulation/environment/rewards.py`: `EquityLogGrowthReward`,
//! `EquityDeltaReward`, `DSRReward` (without the daily-loss band) and `fit_reward_parts`.
//! A breach transition returns the breach penalty before any formula is evaluated; the DSR moments
//! are not updated by a breach, as in the Python class.
//!
//! Parts are the named components of the reward. Only the components the formula produces are
//! listed; Python also lists zero-valued keys, which carry no information and are not reproduced.

use crate::spec::{
    DsrSpec, EquityLogGrowthDrawdownSpec, PnlSpec, RewardSpec, SweepBase, SweepComposite,
};

/// Weight of each band penalty in the DSR reward (`_soft_band_penalty` default).
const DSR_BAND_WEIGHT: f64 = 0.5;

/// Named reward components of one transition, summing to the clipped reward.
pub type Parts = Vec<(&'static str, f64)>;

/// Episode-local state of `EquityLogGrowthDrawdownReward`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct EquityLogGrowthDrawdownState {
    peak_drawdown_pct: f64,
    daily_drawdown_pct: f64,
    daily_room_use: f64,
    max_loss_room_use: f64,
    daily_room_session: Option<i64>,
    entry_session: Option<i64>,
    entry_count_seen: usize,
}

/// Mutable reward state of one episode: the DSR moments and the band flags.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RewardState {
    /// EMA of the normalised return.
    a: f64,
    /// EMA of the squared normalised return.
    b: f64,
    inside_soft_daily: bool,
    inside_soft_year: bool,
    inside_soft_trailing: bool,
    /// The sweep-confirmation track (`SweepConfirmationReward`), reset with the episode.
    sweep: SweepTrack,
    /// Episode-local state for `EquityLogGrowthDrawdownReward`.
    log_dd: EquityLogGrowthDrawdownState,
}

/// Account quantities a reward may read, in account currency and fractions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RewardInputs {
    /// Equity change over the transition.
    pub step_pnl: f64,
    /// Equity at the start of the transition.
    pub before: f64,
    /// Equity at the end of the transition.
    pub after: f64,
    /// Initial balance in account currency.
    pub initial: f64,
    /// Loss from the initial balance, zero when above it.
    pub loss_from_initial: f64,
    /// Trailing drawdown from the running peak as a fraction of the peak.
    pub trailing_dd: f64,
    /// Canonical daily loss at the end of the transition: the anchor minus equity, floored at zero.
    pub daily_loss: f64,
    /// Hard daily-loss limit in account currency. None disables the daily band.
    pub daily_loss_limit: Option<f64>,
    /// Start of the daily soft band in account currency. None or zero uses `0.8 * daily_loss_limit`.
    pub soft_daily_loss_limit: Option<f64>,
    /// Net realized close P&L of this transition in account currency, after fees. None when no
    /// position closed.
    pub realized_close_pnl: Option<f64>,
    /// The open trade's planned risk in account currency (`planned_risk_usd`), for the R-multiple. None when no
    /// trade is open or it has no initial stop.
    pub planned_risk_usd: Option<f64>,
    /// The per-bar sweep inputs, for the sweep composite. None when the composite has no bar inputs.
    pub sweep: Option<SweepBar>,
    /// Hard maximum-loss limit in account currency, if configured.
    pub max_loss_limit: Option<f64>,
    /// Daily drawdown percentage (`daily_loss / session_start_equity * 100`).
    pub daily_drawdown_pct: f64,
    /// Current session/day id for session-scoped room & entry-friction counters.
    pub session_id: Option<i64>,
    /// Entries opened so far in the current session, including any opened this step.
    pub session_entry_count: usize,
    /// Whether this transition triggered a hard risk breach.
    pub hard_breach: bool,
}

/// Reward and its parts for one transition that did not breach. The caller guarantees positive
/// endpoints for the log-growth formula; a breach is handled by [`breach_reward`].
pub fn transition_reward(
    spec: &RewardSpec,
    state: &mut RewardState,
    inputs: &RewardInputs,
) -> (f64, Parts) {
    match *spec {
        RewardSpec::EquityLogGrowth { scale } => {
            let reward = scale * (inputs.after.ln() - inputs.before.ln());
            (reward, vec![("equity_growth", reward)])
        }
        RewardSpec::EquityLogGrowthDrawdown(dd) => {
            equity_log_growth_drawdown_reward(&dd, &mut state.log_dd, inputs)
        }
        RewardSpec::EquityDeltaR { fixed_risk_usd } => {
            let raw = inputs.step_pnl / fixed_risk_usd;
            (raw, vec![("pnl", raw)])
        }
        RewardSpec::Dsr(dsr) => dsr_reward(&dsr, state, inputs),
        RewardSpec::Pnl(pnl) => pnl_reward(&pnl, state, inputs),
        RewardSpec::RMultiple(pnl) => {
            // Realized R: the close P&L over the planned risk. A transition without a close scores no R.
            let realized = match (inputs.realized_close_pnl, inputs.planned_risk_usd) {
                (Some(close), Some(risk)) if risk > 0.0 => close / risk,
                _ => 0.0,
            };
            band_reward(&pnl, state, inputs, realized)
        }
        // The survival outcome is set by the caller at the path's boundary (breach or completion).
        RewardSpec::Survival => (0.0, vec![("survival", 0.0)]),
        RewardSpec::Sweep(composite) => sweep_composite(&composite, state, inputs),
    }
}

fn room_potential(use_fraction: f64, start: f64, end: f64) -> f64 {
    let excess = (use_fraction - start).max(0.0) / (end - start);
    excess * excess
}

fn room_penalty(
    weight: f64,
    used: f64,
    limit: Option<f64>,
    previous_use: f64,
    start: f64,
    end: f64,
) -> (f64, f64) {
    if weight <= 0.0 {
        return (0.0, 0.0);
    }
    let Some(lim) = limit.filter(|v| v.is_finite() && *v > 0.0) else {
        return (0.0, previous_use);
    };
    let use_frac = (used.max(0.0) / lim).min(1.0);
    let increase = room_potential(use_frac, start, end) - room_potential(previous_use, start, end);
    (-weight * increase.max(0.0), previous_use.max(use_frac))
}

fn equity_log_growth_drawdown_reward(
    spec: &EquityLogGrowthDrawdownSpec,
    state: &mut EquityLogGrowthDrawdownState,
    inputs: &RewardInputs,
) -> (f64, Parts) {
    let growth = if inputs.after > 0.0 {
        spec.scale * (inputs.after.ln() - inputs.before.ln())
    } else {
        0.0
    };
    let peak_dd = inputs.trailing_dd * 100.0;
    let daily_dd = inputs.daily_drawdown_pct;
    let peak_penalty = -spec.peak_drawdown_weight * (peak_dd - state.peak_drawdown_pct).max(0.0);
    let daily_penalty =
        -spec.daily_drawdown_weight * (daily_dd - state.daily_drawdown_pct).max(0.0);
    if inputs.session_id.is_some() && inputs.session_id != state.daily_room_session {
        state.daily_room_session = inputs.session_id;
        state.daily_room_use = 0.0;
    }
    let (daily_room, daily_use) = room_penalty(
        spec.daily_room_weight,
        inputs.daily_loss,
        inputs.daily_loss_limit,
        state.daily_room_use,
        spec.daily_room_start,
        spec.daily_room_end,
    );
    let (max_loss_room, max_loss_use) = room_penalty(
        spec.max_loss_room_weight,
        inputs.loss_from_initial,
        inputs.max_loss_limit,
        state.max_loss_room_use,
        spec.max_loss_room_start,
        spec.max_loss_room_end,
    );
    let mut entry_friction = 0.0;
    if spec.entry_friction_weight > 0.0 {
        if inputs.session_id != state.entry_session {
            state.entry_session = inputs.session_id;
            state.entry_count_seen = 0;
        }
        let count = inputs.session_entry_count;
        if count > state.entry_count_seen {
            for ordinal in (state.entry_count_seen + 1)..=count {
                let over = ordinal.saturating_sub(spec.entry_friction_free);
                entry_friction -= spec.entry_friction_weight * over as f64;
            }
            state.entry_count_seen = count;
        }
    }
    let realized_r_term = if spec.realized_r_weight > 0.0 {
        match (inputs.realized_close_pnl, inputs.planned_risk_usd) {
            (Some(close), Some(risk)) if risk > 0.0 && close.is_finite() => {
                spec.realized_r_weight * (close / risk)
            }
            _ => 0.0,
        }
    } else {
        0.0
    };
    let breach = if inputs.hard_breach {
        spec.breach_penalty
    } else {
        0.0
    };
    state.peak_drawdown_pct = peak_dd;
    state.daily_drawdown_pct = daily_dd;
    state.daily_room_use = daily_use;
    state.max_loss_room_use = max_loss_use;
    let raw = growth
        + peak_penalty
        + daily_penalty
        + daily_room
        + max_loss_room
        + entry_friction
        + realized_r_term
        + breach;
    let parts = vec![
        ("equity_growth", growth),
        ("peak_dd", peak_penalty),
        ("soft_daily", daily_penalty),
        ("daily_room", daily_room),
        ("max_loss_room", max_loss_room),
        ("entry_friction", entry_friction),
        ("realized_r", realized_r_term),
        ("breach", breach),
    ];
    (raw, parts)
}

/// Realized-PnL reward (`PnLReward` with `dsr_weight = 0`): the net realized close P&L over the
/// initial balance, plus the three once-per-band penalties. The step P&L is not scored, only closes.
fn pnl_reward(pnl: &PnlSpec, state: &mut RewardState, inputs: &RewardInputs) -> (f64, Parts) {
    let realized = inputs
        .realized_close_pnl
        .map_or(0.0, |close| close / inputs.initial);
    band_reward(pnl, state, inputs, realized)
}

/// The realized term plus the three once-per-band penalties, shared by the realized-PnL and R-multiple rewards.
fn band_reward(
    pnl: &PnlSpec,
    state: &mut RewardState,
    inputs: &RewardInputs,
    realized: f64,
) -> (f64, Parts) {
    // Python: soft = soft_daily_loss_limit when positive, else soft_loss_frac * max(equity, 1).
    // Without a hard daily limit the band is inert and its state is left untouched.
    let daily = inputs.daily_loss_limit.map_or(0.0, |hard| {
        let soft = match inputs.soft_daily_loss_limit {
            Some(soft) if soft > 0.0 => soft,
            _ => pnl.soft_loss_frac * inputs.after.max(1.0),
        };
        charge_band_weighted(
            &mut state.inside_soft_daily,
            inputs.daily_loss,
            Some(soft),
            hard,
            pnl.soft_band_weight,
        )
    });
    let soft_year = charge_band_weighted(
        &mut state.inside_soft_year,
        inputs.loss_from_initial,
        pnl.soft_max_loss_usd,
        pnl.max_loss_usd,
        pnl.soft_band_weight,
    );
    let soft_trailing = charge_band_weighted(
        &mut state.inside_soft_trailing,
        inputs.trailing_dd,
        pnl.soft_trailing_dd,
        pnl.trailing_dd_limit,
        pnl.soft_band_weight,
    );
    let raw = realized + daily + soft_year + soft_trailing;
    let clipped = raw.clamp(-10.0, 10.0);
    let named = vec![
        ("pnl", realized),
        ("soft_daily", daily),
        ("soft_year", soft_year),
        ("soft_trailing", soft_trailing),
    ];
    (clipped, fit_parts(named, raw, clipped))
}

/// The reward returned for a breach transition, with its single part.
pub fn breach_reward(penalty: f64) -> (f64, Parts) {
    (penalty, vec![("breach", penalty)])
}

fn dsr_reward(dsr: &DsrSpec, state: &mut RewardState, inputs: &RewardInputs) -> (f64, Parts) {
    let r = inputs.step_pnl / inputs.initial;
    let a_prev = state.a;
    let b_prev = state.b;
    state.a = a_prev + dsr.eta * (r - a_prev);
    state.b = b_prev + dsr.eta * (r * r - b_prev);

    let denom = state.b - state.a * state.a;
    let differential = if denom <= 1e-10 {
        0.0
    } else {
        (state.b * (r - a_prev) - 0.5 * state.a * (r * r - b_prev)) / denom.powf(1.5)
    };

    // Python: soft = soft_daily_loss_limit when positive, else 0.8 * daily_loss_limit. Without a hard
    // limit the band is empty and its state is left untouched, as the Python reward leaves it.
    let daily = inputs.daily_loss_limit.map(|hard| {
        let soft = match inputs.soft_daily_loss_limit {
            Some(soft) if soft > 0.0 => soft,
            _ => 0.8 * hard,
        };
        charge_band_once(
            &mut state.inside_soft_daily,
            inputs.daily_loss,
            Some(soft),
            hard,
        )
    });
    let soft_year = charge_band_once(
        &mut state.inside_soft_year,
        inputs.loss_from_initial,
        dsr.soft_max_loss_usd,
        dsr.max_loss_usd,
    );
    let soft_trailing = charge_band_once(
        &mut state.inside_soft_trailing,
        inputs.trailing_dd,
        dsr.soft_trailing_dd,
        dsr.trailing_dd_limit,
    );
    let raw = differential + daily.unwrap_or(0.0) + soft_year + soft_trailing;
    let clipped = raw.clamp(-10.0, 10.0);
    let mut named = vec![("dsr", differential)];
    if let Some(value) = daily {
        named.push(("soft_daily", value));
    }
    named.push(("soft_year", soft_year));
    named.push(("soft_trailing", soft_trailing));
    let parts = fit_parts(named, raw, clipped);
    (clipped, parts)
}

/// Penalises the transition that enters the band; later transitions inside it pay nothing.
/// Mirrors `_charge_band_once` at the DSR weight.
fn charge_band_once(inside: &mut bool, value: f64, soft: Option<f64>, hard: f64) -> f64 {
    charge_band_weighted(inside, value, soft, hard, DSR_BAND_WEIGHT)
}

/// Linear penalty in `(soft, hard]` at `weight`; zero below the soft start or when disabled.
/// Mirrors `_soft_band_penalty` with its `weight` argument.
fn band_penalty(value: f64, soft: Option<f64>, hard: f64, weight: f64) -> f64 {
    let soft_v = match soft {
        Some(soft) if soft > 0.0 => soft,
        _ => 0.0,
    };
    if soft_v <= 0.0 || hard <= soft_v || value <= soft_v {
        return 0.0;
    }
    let excess = (value - soft_v) / (hard - soft_v + 1e-9);
    weight * excess.clamp(0.0, 1.0)
}

/// Entry-only charge at `weight`. Mirrors `_charge_band_once`.
fn charge_band_weighted(
    inside: &mut bool,
    value: f64,
    soft: Option<f64>,
    hard: f64,
    weight: f64,
) -> f64 {
    let penalty = band_penalty(value, soft, hard, weight);
    let now_inside = penalty > 0.0;
    let entered = now_inside && !*inside;
    *inside = now_inside;
    if entered {
        -penalty
    } else {
        0.0
    }
}

/// Scales the parts so they sum to the clipped reward. Mirrors `fit_reward_parts`.
fn fit_parts(parts: Vec<(&'static str, f64)>, raw: f64, clipped: f64) -> Parts {
    if raw != 0.0 && clipped != raw {
        let scale = clipped / raw;
        parts
            .into_iter()
            .map(|(name, value)| (name, value * scale))
            .collect()
    } else {
        parts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The DSR-weight band penalty under the name the tests were written against.
    fn soft_band_penalty(value: f64, soft: Option<f64>, hard: f64) -> f64 {
        band_penalty(value, soft, hard, DSR_BAND_WEIGHT)
    }

    #[test]
    fn soft_band_is_zero_below_the_soft_start_and_disabled_without_it() {
        assert_eq!(soft_band_penalty(9.0, Some(10.0), 20.0), 0.0);
        assert_eq!(soft_band_penalty(50.0, None, 20.0), 0.0);
        assert_eq!(soft_band_penalty(50.0, Some(0.0), 20.0), 0.0);
        // Hard not above soft: the band is empty.
        assert_eq!(soft_band_penalty(50.0, Some(20.0), 20.0), 0.0);
    }

    #[test]
    fn soft_band_ramps_linearly_with_weight_one_half_and_saturates() {
        // Halfway between soft 10 and hard 20: excess 0.5, penalty 0.25.
        assert!((soft_band_penalty(15.0, Some(10.0), 20.0) - 0.25).abs() < 1e-6);
        assert!((soft_band_penalty(40.0, Some(10.0), 20.0) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn band_is_charged_once_on_entry_and_again_after_leaving() {
        let mut inside = false;
        let first = charge_band_once(&mut inside, 15.0, Some(10.0), 20.0);
        let stay = charge_band_once(&mut inside, 16.0, Some(10.0), 20.0);
        let leave = charge_band_once(&mut inside, 5.0, Some(10.0), 20.0);
        let reenter = charge_band_once(&mut inside, 15.0, Some(10.0), 20.0);
        assert!((first + 0.25).abs() < 1e-6, "entry pays the penalty");
        assert_eq!(stay, 0.0, "staying inside pays nothing");
        assert_eq!(leave, 0.0);
        assert!((reenter + 0.25).abs() < 1e-6, "re-entry pays again");
    }

    #[test]
    fn parts_are_scaled_to_the_clipped_reward_only_when_clipping_changes_it() {
        let scaled = fit_parts(vec![("a", 20.0), ("b", 10.0)], 30.0, 10.0);
        assert!((scaled[0].1 - 20.0 / 3.0).abs() < 1e-12);
        assert!((scaled[1].1 - 10.0 / 3.0).abs() < 1e-12);
        let unscaled = fit_parts(vec![("a", 2.0)], 2.0, 2.0);
        assert_eq!(unscaled, vec![("a", 2.0)]);
        let zero_raw = fit_parts(vec![("a", 0.0)], 0.0, 0.0);
        assert_eq!(zero_raw, vec![("a", 0.0)]);
    }

    #[test]
    fn pnl_reward_matches_the_python_pnl_reward_on_pinned_steps() {
        // Values from `PnLReward(soft_loss_frac=0.01, dsr_weight=0.0, breach_penalty=-1.0)` on
        // balance 100000 (scratch pin, 2026-12-04). The band state carries across the steps.
        let pnl = PnlSpec {
            soft_loss_frac: 0.01,
            soft_band_weight: 0.05,
            soft_max_loss_usd: Some(10_000.0),
            max_loss_usd: 10_000.0,
            soft_trailing_dd: Some(0.02),
            trailing_dd_limit: 0.05,
        };
        // (realized close, equity, daily loss, loss from initial, trailing dd, soft daily, unused)
        type PinnedStep = (Option<f64>, f64, f64, f64, f64, f64, f64);
        let steps: [PinnedStep; 5] = [
            // (realized close, equity, daily loss, loss from initial, trailing dd, soft daily, _)
            (None, 100_000.0, 0.0, 0.0, 0.0, 4_000.0, 0.0),
            (Some(250.0), 100_250.0, 0.0, 0.0, 0.0, 4_000.0, 0.0),
            (
                Some(-1_200.0),
                99_050.0,
                1_200.0,
                950.0,
                0.012,
                4_000.0,
                0.0,
            ),
            (None, 97_000.0, 3_000.0, 3_000.0, 0.03, 4_000.0, 0.0),
            (None, 96_000.0, 4_500.0, 4_000.0, 0.04, 4_000.0, 0.0),
        ];
        let expected = [
            0.0,
            0.0025,
            -0.012,
            -0.016_666_666_111_111_127,
            -0.024_999_999_999_975,
        ];
        let mut state = RewardState::default();
        for ((close, equity, daily, loss, trailing, soft_daily, _), want) in
            steps.iter().zip(expected)
        {
            let inputs = RewardInputs {
                planned_risk_usd: None,
                sweep: None,
                step_pnl: 0.0,
                before: equity - close.unwrap_or(0.0),
                after: *equity,
                initial: 100_000.0,
                loss_from_initial: *loss,
                trailing_dd: *trailing,
                daily_loss: *daily,
                daily_loss_limit: Some(5_000.0),
                soft_daily_loss_limit: Some(*soft_daily),
                realized_close_pnl: *close,
                max_loss_limit: None,
                daily_drawdown_pct: 0.0,
                session_id: None,
                session_entry_count: 0,
                hard_breach: false,
            };
            let (reward, _) = pnl_reward(&pnl, &mut state, &inputs);
            assert!(
                (reward - want).abs() < 1e-12,
                "reward {reward} vs Python {want}"
            );
        }
    }

    #[test]
    fn dsr_rewards_stay_within_the_clip_and_parts_sum_to_the_reward() {
        // Fixed sequence of step P&L in account currency on a balance of 100. The bound and the
        // sum are checked at every step, whether or not the raw value is clipped.
        let dsr = DsrSpec {
            eta: 0.3,
            soft_max_loss_usd: None,
            max_loss_usd: 1.0,
            soft_trailing_dd: None,
            trailing_dd_limit: 0.0,
        };
        let mut state = RewardState::default();
        for step_pnl in [0.5, -0.3, 2.0, 40.0, -35.0, 0.1, 0.0, 12.0] {
            let inputs = RewardInputs {
                planned_risk_usd: None,
                sweep: None,
                step_pnl,
                before: 100.0,
                after: 100.0 + step_pnl,
                initial: 100.0,
                loss_from_initial: 0.0,
                trailing_dd: 0.0,
                daily_loss: 0.0,
                daily_loss_limit: None,
                soft_daily_loss_limit: None,
                realized_close_pnl: None,
                max_loss_limit: None,
                daily_drawdown_pct: 0.0,
                session_id: None,
                session_entry_count: 0,
                hard_breach: false,
            };
            let (reward, parts) = dsr_reward(&dsr, &mut state, &inputs);
            assert!(
                (-10.0..=10.0).contains(&reward),
                "reward {reward} outside the clip"
            );
            let sum: f64 = parts.iter().map(|(_, v)| v).sum();
            assert!((sum - reward).abs() < 1e-9, "parts sum {sum} vs {reward}");
        }
    }
}

/// The sweep track: the previous price and the London and Asian sweep states of `SweepConfirmationReward`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SweepTrack {
    prev_price: Option<f64>,
    in_london_long: bool,
    in_london_short: bool,
    london_long_count: u32,
    london_short_count: u32,
    in_asian_long: bool,
    in_asian_short: bool,
    asian_long_count: u32,
    asian_short_count: u32,
}

/// The per-bar inputs of the sweep reward: the bar's close, the London and Asian levels (NaN when absent), and the
/// minutes since the session open.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SweepBar {
    pub price: f64,
    pub london_high: f64,
    pub london_low: f64,
    pub asian_high: f64,
    pub asian_low: f64,
    pub minutes_since_open: f64,
}

/// The sweep confirmation score C_t of `SweepConfirmationReward._compute_sweep_score`: +1 for a London level
/// swept and held, +0.5 for an Asian level, -0.5 for a false breakout, 0 otherwise.
fn sweep_score(track: &mut SweepTrack, hold: u32, bar: &SweepBar) -> f64 {
    let price = bar.price;
    let Some(prev) = track.prev_price else {
        return 0.0;
    };
    let (mut london_high, mut london_low) = (bar.london_high, bar.london_low);
    let (mut asian_high, mut asian_low) = (bar.asian_high, bar.asian_low);
    // A NaN level on either side disables that session's pair, as in the reference.
    if london_high.is_nan() || london_low.is_nan() {
        london_high = f64::NAN;
        london_low = f64::NAN;
    }
    if asian_high.is_nan() || asian_low.is_nan() {
        asian_high = f64::NAN;
        asian_low = f64::NAN;
    }
    // London sweeps take priority over Asian ones.
    if !london_high.is_nan() && price > london_high && prev <= london_high {
        track.in_london_long = true;
        track.london_long_count = 1;
        track.in_asian_long = false;
        track.asian_long_count = 0;
    } else if !london_low.is_nan() && price < london_low && prev >= london_low {
        track.in_london_short = true;
        track.london_short_count = 1;
        track.in_asian_short = false;
        track.asian_short_count = 0;
    }
    if track.in_london_long && !london_high.is_nan() {
        if price > london_high {
            track.london_long_count += 1;
            if track.london_long_count >= hold {
                return 1.0;
            }
        } else {
            track.in_london_long = false;
            track.london_long_count = 0;
            return -0.5;
        }
    }
    if track.in_london_short && !london_low.is_nan() {
        if price < london_low {
            track.london_short_count += 1;
            if track.london_short_count >= hold {
                return 1.0;
            }
        } else {
            track.in_london_short = false;
            track.london_short_count = 0;
            return -0.5;
        }
    }
    if !(track.in_london_long || track.in_london_short) {
        if !asian_high.is_nan() && price > asian_high && prev <= asian_high {
            track.in_asian_long = true;
            track.asian_long_count = 1;
        } else if !asian_low.is_nan() && price < asian_low && prev >= asian_low {
            track.in_asian_short = true;
            track.asian_short_count = 1;
        }
        if track.in_asian_long && !asian_high.is_nan() {
            if price > asian_high {
                track.asian_long_count += 1;
                if track.asian_long_count >= hold {
                    return 0.5;
                }
            } else {
                track.in_asian_long = false;
                track.asian_long_count = 0;
                return -0.5;
            }
        }
        if track.in_asian_short && !asian_low.is_nan() {
            if price < asian_low {
                track.asian_short_count += 1;
                if track.asian_short_count >= hold {
                    return 0.5;
                }
            } else {
                track.in_asian_short = false;
                track.asian_short_count = 0;
                return -0.5;
            }
        }
    }
    0.0
}

/// The sweep composite (`CompositeReward.__call__` with a `SweepConfirmationReward`): the base reward scaled by
/// `dsr_weight` and the sweep reward scaled by `sweep_weight`, where the sweep reward is the step P&L plus
/// `alpha * C_t - beta * T_t` (no cost: the reference is called with zero cost). Without bar inputs the base
/// reward stands alone, as in the reference fallback.
fn sweep_composite(
    spec: &SweepComposite,
    state: &mut RewardState,
    inputs: &RewardInputs,
) -> (f64, Parts) {
    let (base, base_parts) = match spec.base {
        SweepBase::Dsr(dsr) => dsr_reward(&dsr, state, inputs),
        SweepBase::Pnl(pnl) => pnl_reward(&pnl, state, inputs),
    };
    let Some(bar) = inputs.sweep else {
        return (base, base_parts);
    };
    let confirmation = sweep_score(&mut state.sweep, spec.hold_bars, &bar);
    state.sweep.prev_price = Some(bar.price);
    let decay = (bar.minutes_since_open - spec.decay_grace_min).clamp(0.0, spec.decay_horizon_min);
    let sweep = inputs.step_pnl + spec.alpha * confirmation - spec.beta * decay;
    let total = spec.dsr_weight * base + spec.sweep_weight * sweep;
    let mut parts: Parts = base_parts
        .into_iter()
        .map(|(name, value)| (name, spec.dsr_weight * value))
        .collect();
    match parts.iter_mut().find(|(name, _)| *name == "sweep") {
        Some(entry) => entry.1 += spec.sweep_weight * sweep,
        None => parts.push(("sweep", spec.sweep_weight * sweep)),
    }
    (total, parts)
}

/// The sweep composite on a breach transition: the base reward returns `penalty` without updating DSR moments,
/// and the sweep confirmation term is still evaluated and combined when bar inputs are present.
pub fn sweep_breach_reward(
    spec: &SweepComposite,
    state: &mut RewardState,
    inputs: &RewardInputs,
    penalty: f64,
) -> (f64, Parts) {
    let Some(bar) = inputs.sweep else {
        return breach_reward(penalty);
    };
    let confirmation = sweep_score(&mut state.sweep, spec.hold_bars, &bar);
    state.sweep.prev_price = Some(bar.price);
    let decay = (bar.minutes_since_open - spec.decay_grace_min).clamp(0.0, spec.decay_horizon_min);
    let sweep = inputs.step_pnl + spec.alpha * confirmation - spec.beta * decay;
    let total = spec.dsr_weight * penalty + spec.sweep_weight * sweep;
    let parts = vec![
        ("breach", spec.dsr_weight * penalty),
        ("sweep", spec.sweep_weight * sweep),
    ];
    (total, parts)
}
