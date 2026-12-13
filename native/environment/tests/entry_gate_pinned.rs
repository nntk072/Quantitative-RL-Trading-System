//! NATIVE-ENVIRONMENT, scalar entry gates: replays every case of `tests/fixtures/parity/native/environment/entry_gate_v1.json`
//! (recorded from the real `ActionIntentRuntimeMixin._prepare_action_intent` by
//! `tests/integration/parity/entry_gate_fixture.py`) through `gate_discrete_action`, and checks the
//! direction, risk fraction, trigger, rejections in order, and trigger refusals against the Python run.
//!
//! The caller inputs are derived the way the Python code derives them: the machine gates only when it is
//! present and the actions are not trade-setup actions, the cap and cooldown conditions are the Python
//! comparisons, and the fill check reads the bar layout in the fixture.

use qrl_environment::entry_gate::{gate_discrete_action, FillCheck, GateInput, GateState, Reject};
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/environment/entry_gate_v1.json");

fn reject_from_name(name: &str) -> Reject {
    match name {
        "overnight_boundary" => Reject::OvernightBoundary,
        "open_blackout" => Reject::OpenBlackout,
        "session_cap" => Reject::SessionCap,
        "entry_cooldown" => Reject::EntryCooldown,
        "manipulation_unconfirmed" => Reject::ManipulationUnconfirmed,
        "entry_gate" => Reject::EntryGate,
        "premium_block" => Reject::PremiumBlock,
        "discount_block" => Reject::DiscountBlock,
        "entry_state_not_armed" => Reject::EntryStateNotArmed,
        "entry_pending" => Reject::EntryPending,
        other => panic!("unexpected rejection reason in the fixture: {other}"),
    }
}

fn machine_state(name: Option<&str>) -> Option<GateState> {
    match name? {
        "FLAT" => Some(GateState::Flat),
        "CANDIDATE" => Some(GateState::Candidate),
        "ARMED" => Some(GateState::Armed),
        "IN_POSITION" => Some(GateState::InPosition),
        other => panic!("unexpected machine state {other}"),
    }
}

#[test]
fn scalar_entry_gates_replay_the_real_prepare_action_intent() {
    let document: Value = serde_json::from_str(FIXTURE).expect("fixture is JSON");
    let as_i64s = |key: &str| -> Vec<i64> {
        document[key]
            .as_array()
            .expect("array")
            .iter()
            .map(|v| v.as_i64().expect("int"))
            .collect()
    };
    let ny_indices = as_i64s("ny_indices");
    let session_ids = as_i64s("session_ids");
    let n_bars = document["n_bars"].as_i64().expect("n_bars");
    let cases = document["cases"].as_array().expect("cases");

    let mut armed_triggers = 0usize;
    let mut strategy_refusals = 0usize;
    let mut fill_blocks = 0usize;
    for (index, case) in cases.iter().enumerate() {
        let input = &case["input"];
        let expected = &case["expected"];
        let flag = |key: &str| input[key].as_bool().expect("bool");
        let int = |key: &str| input[key].as_i64().expect("int");
        let session_id = int("session_id");
        let session_count = int("session_count");
        let max_entries = int("max_entries");
        let cooldown_bars = int("cooldown_bars");
        let step_idx = int("step_idx");
        let cooldown_until = int("cooldown_until");
        let trade_setup = flag("trade_setup_actions");
        let machine_name = input["machine"].as_str();
        // `entry_state_for_action`: the machine gates only when present and not trade-setup.
        let machine = if trade_setup {
            None
        } else {
            machine_state(machine_name)
        };
        let trigger_direction = input["trigger_direction"].as_i64().expect("trigger") as i8;
        let session_cap_reached = max_entries > 0 && session_count >= max_entries;
        let cooldown_active = cooldown_bars > 0 && step_idx < cooldown_until;
        let refusal = input["strategy_refusal"].as_str().map(reject_from_name);
        let session_ids_for_fill = flag("session_ids_present").then_some(session_ids.as_slice());
        let outcome = gate_discrete_action(
            GateInput {
                direction: input["decoded_direction"].as_i64().expect("direction") as i8,
                risk_frac: input["risk_frac"].as_f64().expect("risk"),
                strategy_actions: flag("strategy_actions"),
                trade_setup_actions: trade_setup,
                block_overnight: flag("block_overnight"),
                machine,
                action_requested: flag("action_requested"),
                pending: flag("pending"),
                boundary: flag("boundary"),
                open_blackout: flag("open_blackout"),
                session_cap_reached,
                cooldown_active,
                manipulation_locked: flag("manipulation_locked"),
                fill: FillCheck {
                    fill_idx: int("fill_idx"),
                    n_bars,
                    ny_indices: &ny_indices,
                    session_ids: session_ids_for_fill,
                    session_id,
                },
                strategy_refusal: refusal,
                news_blocked: false,
            },
            || Some(trigger_direction),
        );

        let want_rejects: Vec<Reject> = expected["rejects"]
            .as_array()
            .expect("rejects")
            .iter()
            .map(|v| reject_from_name(v.as_str().expect("reason")))
            .collect();
        let want_candidate = expected["candidate"].as_i64().map(|d| d as i8);
        assert_eq!(
            outcome.direction as i64,
            expected["direction"].as_i64().expect("direction"),
            "case {index}: direction"
        );
        assert_eq!(
            outcome.risk_frac,
            expected["risk_frac"].as_f64().expect("risk"),
            "case {index}: risk fraction"
        );
        assert_eq!(outcome.candidate, want_candidate, "case {index}: candidate");
        assert_eq!(
            outcome.trigger_requested,
            expected["trigger_requested"]
                .as_bool()
                .expect("trigger flag"),
            "case {index}: trigger requested"
        );
        assert_eq!(
            outcome.rejects, want_rejects,
            "case {index}: rejections in order"
        );
        assert_eq!(
            outcome.trigger_refused as i64,
            expected["trigger_refused"].as_i64().expect("refusals"),
            "case {index}: trigger refusals"
        );

        if outcome.trigger_requested {
            armed_triggers += 1;
        }
        if refusal.is_some() && expected["direction"].as_i64() == Some(0) {
            strategy_refusals += 1;
        }
        if flag("block_overnight") && want_rejects.contains(&Reject::OvernightBoundary) {
            fill_blocks += 1;
        }
    }

    // The fixture exercises every gate, so the pass is not vacuous.
    assert!(cases.len() >= 2000, "the fixture has its full case set");
    assert!(
        armed_triggers >= 50,
        "armed triggers are covered: {armed_triggers}"
    );
    assert!(
        strategy_refusals >= 10,
        "strategy refusals are covered: {strategy_refusals}"
    );
    assert!(
        fill_blocks >= 50,
        "overnight and fill refusals are covered: {fill_blocks}"
    );
}
