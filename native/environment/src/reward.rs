//! Reward formulas of the transition (NATIVE-ENVIRONMENT).
//!
//! Formulas mirror `simulation/environment/rewards.py`: `EquityLogGrowthReward`,
//! `EquityDeltaReward`, `DSRReward` (without the daily-loss band) and `fit_reward_parts`.
//! A breach transition returns the breach penalty before any formula is evaluated; the DSR moments
//! are not updated by a breach, as in the Python class.
//!
//! Parts are the named components of the reward. Only the components the formula produces are
//! listed; Python also lists zero-valued keys, which carry no information and are not reproduced.

use crate::spec::{DsrSpec, RewardSpec};

/// Named reward components of one transition, summing to the clipped reward.
pub type Parts = Vec<(&'static str, f64)>;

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
        RewardSpec::EquityDeltaR { fixed_risk_usd } => {
            let raw = inputs.step_pnl / fixed_risk_usd;
            (raw, vec![("pnl", raw)])
        }
        RewardSpec::Dsr(dsr) => dsr_reward(&dsr, state, inputs),
    }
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

/// Linear penalty in `(soft, hard]` with weight one half; zero below the soft start or when the
/// band is disabled. Mirrors `_soft_band_penalty`.
fn soft_band_penalty(value: f64, soft: Option<f64>, hard: f64) -> f64 {
    let soft_v = match soft {
        Some(soft) if soft > 0.0 => soft,
        _ => 0.0,
    };
    if soft_v <= 0.0 || hard <= soft_v || value <= soft_v {
        return 0.0;
    }
    let excess = (value - soft_v) / (hard - soft_v + 1e-9);
    0.5 * excess.clamp(0.0, 1.0)
}

/// Penalises the transition that enters the band; later transitions inside it pay nothing.
/// Mirrors `_charge_band_once`.
fn charge_band_once(inside: &mut bool, value: f64, soft: Option<f64>, hard: f64) -> f64 {
    let penalty = soft_band_penalty(value, soft, hard);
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
                step_pnl,
                before: 100.0,
                after: 100.0 + step_pnl,
                initial: 100.0,
                loss_from_initial: 0.0,
                trailing_dd: 0.0,
                daily_loss: 0.0,
                daily_loss_limit: None,
                soft_daily_loss_limit: None,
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
