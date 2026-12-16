//! Trade-setup entries (NATIVE-ENVIRONMENT, D-71): the trade-setup action is decoded by the decisioning crate
//! (`trade_setup::decode_action`), the order is placed by `protective_menus::place_strategy_order` on the decision
//! bar's feature row and strategy snapshot, and the result is the stop, the target ladder with its lot fractions,
//! the agent's explicit modes, and the entry: a market entry at the next open, or a resting limit.
//!
//! The decoding and the placement are the decisioning crate's. This module maps their outputs to the kernel's
//! units: prices stay prices here, and the caller rounds them to ticks. The limit price follows
//! `limit_price_from_atr_offset` (`trading/orders/entry_execution.py`).

use qrl_decisioning::protective_menus::{
    place_strategy_order, place_strategy_order_with_stop_bands, MenuRow, OrderGeometry,
    OrderParams, SetupRef, StrategySnapshot, TpSelection,
};
use qrl_decisioning::trade_setup::{
    candidate, decode_action, EntryType, SetupStatus, TradeSetupParams, TradeSetupSchema,
};
use qrl_decisioning::{ExitMode, ManagementMode, TpMode};

use crate::exits::{SlMode, TradeModes};
use crate::EnvError;

/// The order-placement parameters that do not vary by bar.
#[derive(Debug, Clone, PartialEq)]
pub struct PlacementSpec {
    pub buffer_pts: f64,
    pub price_increment: Option<f64>,
    pub target_front_run_pts: f64,
    pub htf: Vec<String>,
    pub entry_timeframe_floor: String,
    pub standard_deviation_timeframes: Option<Vec<String>>,
    pub rr_bounds: Option<(f64, f64)>,
    pub allow_multi_tp: bool,
    pub allow_simplex: bool,
    pub ema_runner_fraction: f64,
    /// The point size of the instrument, for the limit price grid.
    pub point_size: f64,
    /// Require a quote strictly through a resting limit (`limit_order_require_trade_through`).
    pub require_trade_through: bool,
}

/// Allowed stop-distance interval ``[lo, hi)`` in price units.
pub type StopBand = (f64, Option<f64>);
/// Allowed stop-distance intervals for one candidate.
pub type CandidateStopBands = Vec<StopBand>;

/// The per-bar inputs of the placement at one decision bar.
#[derive(Debug, Clone, PartialEq)]
pub struct PlacementBar {
    /// The candidate-eligibility mask of the decision bar (`None` when the bar has no feature row).
    pub mask: Option<Vec<f32>>,
    pub menu: MenuRow,
    /// The strategy reads for a long and for a short: the direction is the agent's choice, so both are supplied.
    pub strategy_long: StrategySnapshot,
    pub strategy_short: StrategySnapshot,
    pub min_dist: f64,
    pub max_tp_distance: f64,
    /// The average true range of the decision bar, for the limit offset.
    pub atr: f64,
    /// Optional per-candidate allowed stop-distance intervals `[lo, hi)` in price units (`trade_pattern_filter`).
    pub stop_pattern_bands: Option<Vec<CandidateStopBands>>,
}

impl PlacementBar {
    /// The strategy reads of one direction: `direction > 0` is the long snapshot, any other value the short one.
    pub fn strategy(&self, direction: i64) -> &StrategySnapshot {
        if direction > 0 {
            &self.strategy_long
        } else {
            &self.strategy_short
        }
    }
}

/// Everything a trade-setup entry needs besides the action itself.
#[derive(Debug, Clone, PartialEq)]
pub struct TradeSetupInputs {
    pub schema: TradeSetupSchema,
    pub params: TradeSetupParams,
    pub placement: PlacementSpec,
    /// One entry per decision bar of the dataset.
    pub bars: Vec<PlacementBar>,
}

/// The resting limit of a trade-setup entry: its price, the ATR offset it was placed at, and its time to live.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LimitPlan {
    pub price: f64,
    pub ttl_bars: i64,
}

/// One target of the ladder: the level's price and its fraction of the entry size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LadderLeg {
    pub price: f64,
    pub fraction: f64,
}

/// The entry's stop reference (Python `entry_sl_ref_price`): the strategy's `sl_reference` value when the placed stop is
/// that candidate, as `_open_entry_position` records it (`placed.sl_ref == "sl_reference"`).
fn entry_reference(geometry: &OrderGeometry, strategy: &StrategySnapshot) -> Option<f64> {
    if geometry.sl_ref == "sl_reference" {
        strategy.entry_reference
    } else {
        None
    }
}

/// A placed entry: its direction, stop, ladder, modes, and market or limit execution.
#[derive(Debug, Clone, PartialEq)]
pub struct PlacedEntry {
    pub long: bool,
    pub risk_frac: f64,
    pub stop_price: f64,
    /// The stop reference level of the entry (Python `entry_sl_ref_price`): the strategy's `sl_reference` value when the
    /// chosen stop is that candidate (`placed.sl_ref == "sl_reference"`), otherwise `None`.
    pub entry_reference: Option<f64>,
    pub legs: Vec<LadderLeg>,
    /// The three take-profit slots `(tp1, tp2, tp3)` in price units.
    pub tp_slots: [Option<f64>; 3],
    pub modes: TradeModes,
    pub limit: Option<LimitPlan>,
}

/// The outcome of one trade-setup decision.
#[derive(Debug, Clone, PartialEq)]
pub enum Resolution {
    Hold,
    Entry(Box<PlacedEntry>),
    /// A limit entry whose geometry cannot be placed (no valid stop or target). Production still submits the limit: it
    /// rests, blocks new entries until its fill tick, and is refused there (`entry_rejected_at_limit_fill`). The
    /// geometry is evaluated at the decision, which is the same geometry the fill would use, so the refusal is known.
    RefusedLimit {
        long: bool,
        limit: LimitPlan,
    },
}

/// Limit price of a passive entry (`limit_price_from_atr_offset`): the decision close less `direction * atr *
/// offset`, rounded down on the grid for a long and up for a short.
pub fn limit_price(
    direction: i64,
    close: f64,
    atr: f64,
    offset_atr: f64,
    point_size: f64,
) -> Result<f64, EnvError> {
    let values = [close, atr, offset_atr, point_size];
    if values.iter().any(|value| !value.is_finite())
        || close <= 0.0
        || atr <= 0.0
        || offset_atr < 0.0
        || point_size <= 0.0
    {
        return Err(EnvError::InvalidAction(
            "limit price inputs must be finite and positive",
        ));
    }
    let raw = close - direction as f64 * atr * offset_atr;
    if raw <= 0.0 {
        return Err(EnvError::InvalidAction("limit price must remain positive"));
    }
    let ticks = raw / point_size;
    let rounded = if direction == 1 {
        (ticks + 1e-12).floor()
    } else {
        (ticks - 1e-12).ceil()
    };
    Ok(rounded * point_size)
}

/// The strategy entry of `strategy_actions`: the direction and the stop and target fractions are decoded by the
/// caller, and the order is placed on the decision bar's row by `place_strategy_order`. The entry is a market order
/// at the next open quote (`ask` for a long, `bid` for a short), with the exit mode the caller chose.
#[allow(clippy::too_many_arguments)]
pub fn resolve_strategy(
    inputs: &TradeSetupInputs,
    index: usize,
    direction: i64,
    sl_fraction: f64,
    tp_fraction: f64,
    ema_exit: bool,
    ask: f64,
    bid: f64,
) -> Result<Resolution, EnvError> {
    let bar = inputs.bars.get(index).ok_or(EnvError::InvalidAction(
        "no placement inputs for the decision bar",
    ))?;
    if direction != 1 && direction != -1 {
        return Ok(Resolution::Hold);
    }
    let long = direction == 1;
    let spec = &inputs.placement;
    let params = OrderParams {
        direction,
        entry_price: if long { ask } else { bid },
        min_dist: bar.min_dist,
        sl_fraction,
        tp_fraction,
        exit_mode: if ema_exit {
            "ema_21".to_string()
        } else {
            "structural".to_string()
        },
        buffer_pts: spec.buffer_pts,
        max_tp_distance: bar.max_tp_distance,
        rr_bounds: spec.rr_bounds,
        htf: spec.htf.clone(),
        entry_timeframe_floor: spec.entry_timeframe_floor.clone(),
        standard_deviation_timeframes: spec.standard_deviation_timeframes.clone(),
        tp_selections: None,
        tp_z: None,
        allow_multi_tp: spec.allow_multi_tp,
        allow_simplex: spec.allow_simplex,
        target_front_run_pts: spec.target_front_run_pts,
        price_increment: spec.price_increment,
        ema_runner_fraction: spec.ema_runner_fraction,
        trade_setup: None,
    };
    let geometry = place_strategy_order(bar.strategy(direction), &bar.menu, &params)
        .map_err(|_| EnvError::InvalidAction("the order could not be placed"))?;
    if geometry.rejected {
        return Ok(Resolution::Hold);
    }
    let Some(stop_price) = geometry.sl_price else {
        return Ok(Resolution::Hold);
    };
    let legs = ladder_legs(&geometry);
    let tp_slots = [geometry.tp1_price, geometry.tp2_price, geometry.tp3_price];
    let entry_reference = entry_reference(&geometry, bar.strategy(direction));
    Ok(Resolution::Entry(Box::new(PlacedEntry {
        long,
        risk_frac: 0.0,
        stop_price,
        entry_reference,
        legs,
        tp_slots,
        modes: TradeModes {
            sl: None,
            tp: None,
            ema_exit,
        },
        limit: None,
    })))
}

/// The target ladder of a placed order: each present target with its lot fraction, nearest first.
fn ladder_legs(geometry: &qrl_decisioning::protective_menus::OrderGeometry) -> Vec<LadderLeg> {
    let prices = [geometry.tp1_price, geometry.tp2_price, geometry.tp3_price];
    let mut fractions = geometry.tp_lot_fractions.iter();
    let mut legs = Vec::new();
    for price in prices.into_iter().flatten() {
        if let Some(&fraction) = fractions.next() {
            legs.push(LadderLeg { price, fraction });
        }
    }
    legs
}

fn management(mode: ManagementMode) -> SlMode {
    match mode {
        ManagementMode::Fixed => SlMode::Fixed,
        ManagementMode::Breakeven => SlMode::Breakeven,
        ManagementMode::Trailing => SlMode::Trailing,
    }
}

/// Resolves one trade-setup action on decision bar `index`. `ask` and `bid` are the next bar's open quote and
/// `close` the decision bar's close, all in price units.
pub fn resolve(
    inputs: &TradeSetupInputs,
    index: usize,
    raw: &[f32],
    ask: f64,
    bid: f64,
    close: f64,
) -> Result<Resolution, EnvError> {
    let bar = inputs.bars.get(index).ok_or(EnvError::InvalidAction(
        "no placement inputs for the decision bar",
    ))?;
    let choice = decode_action(&inputs.schema, raw, bar.mask.as_deref(), &inputs.params)
        .map_err(|_| EnvError::InvalidAction("trade-setup action could not be decoded"))?;
    if choice.status != SetupStatus::Active {
        return Ok(Resolution::Hold);
    }
    let long = choice.direction > 0;
    let definition = candidate(choice.candidate_id)
        .map_err(|_| EnvError::InvalidAction("trade-setup candidate is not in the catalog"))?;
    let (entry_price, limit) = match choice.entry.order_type {
        EntryType::Market => (if long { ask } else { bid }, None),
        EntryType::Limit => {
            let price = limit_price(
                choice.direction,
                close,
                bar.atr,
                choice.entry.limit_offset_atr,
                inputs.placement.point_size,
            )?;
            (
                price,
                Some(LimitPlan {
                    price,
                    ttl_bars: choice.entry.ttl_bars,
                }),
            )
        }
    };
    let spec = &inputs.placement;
    let setup = match (definition.idea, definition.timeframe) {
        (Some(idea), Some(timeframe)) => Some(SetupRef {
            idea: idea.to_string(),
            setup_timeframe: timeframe.to_string(),
        }),
        _ => None,
    };
    let tp_selections = spec.allow_multi_tp.then(|| {
        choice.target_selections.map(|value| {
            if value < 0.0 {
                TpSelection::Index(-1)
            } else {
                TpSelection::Fraction(value)
            }
        })
    });
    let params = OrderParams {
        direction: choice.direction,
        entry_price,
        min_dist: bar.min_dist,
        sl_fraction: choice.stop_anchor_fraction,
        tp_fraction: choice.target_fraction,
        exit_mode: match choice.exit_mode {
            ExitMode::Ema21 => "ema_21".to_string(),
            ExitMode::Structural => "structural".to_string(),
        },
        buffer_pts: spec.buffer_pts,
        max_tp_distance: bar.max_tp_distance,
        rr_bounds: spec.rr_bounds,
        htf: spec.htf.clone(),
        entry_timeframe_floor: spec.entry_timeframe_floor.clone(),
        standard_deviation_timeframes: spec.standard_deviation_timeframes.clone(),
        tp_selections,
        tp_z: (spec.allow_multi_tp && spec.allow_simplex).then_some(choice.simplex_logits),
        allow_multi_tp: spec.allow_multi_tp,
        allow_simplex: spec.allow_simplex,
        target_front_run_pts: spec.target_front_run_pts,
        price_increment: spec.price_increment,
        ema_runner_fraction: spec.ema_runner_fraction,
        trade_setup: setup,
    };
    let stop_bands = bar
        .stop_pattern_bands
        .as_ref()
        .and_then(|all| all.get(choice.candidate_id))
        .map(Vec::as_slice);
    let geometry = place_strategy_order_with_stop_bands(
        bar.strategy(choice.direction),
        &bar.menu,
        &params,
        stop_bands,
    )
    .map_err(|_| EnvError::InvalidAction("the order could not be placed"))?;
    // A refused limit still rests (see `Resolution::RefusedLimit`); a refused market entry is a hold.
    let refused = |limit: Option<LimitPlan>| match limit {
        Some(limit) => Resolution::RefusedLimit { long, limit },
        None => Resolution::Hold,
    };
    if geometry.rejected {
        return Ok(refused(limit));
    }
    let Some(stop_price) = geometry.sl_price else {
        return Ok(refused(limit));
    };
    let legs = ladder_legs(&geometry);
    let tp_slots = [geometry.tp1_price, geometry.tp2_price, geometry.tp3_price];
    let modes = TradeModes {
        sl: choice.sl_mode_explicit.then(|| management(choice.sl_mode)),
        tp: match choice.tp_mode {
            TpMode::Managed(mode) if choice.tp_mode_explicit => Some(management(mode)),
            _ => None,
        },
        ema_exit: choice.exit_mode == ExitMode::Ema21,
    };
    let entry_reference = entry_reference(&geometry, bar.strategy(choice.direction));
    Ok(Resolution::Entry(Box::new(PlacedEntry {
        long,
        risk_frac: choice.risk_frac,
        stop_price,
        entry_reference,
        legs,
        tp_slots,
        modes,
        limit,
    })))
}
