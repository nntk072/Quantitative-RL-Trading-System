//! PO3/IFVG legacy direction replay (NATIVE-ENVIRONMENT, D-42): every case of `tests/fixtures/parity/native/environment/po3_direction_v1.json`,
//! produced by the real `PO3IFVGStrategy` (legacy mode), must match `po3_direction`.

use qrl_environment::po3_direction::{po3_legacy_direction, po3_ready, Po3Flags};
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/environment/po3_direction_v1.json");

#[test]
fn po3_legacy_direction_matches_the_real_strategy_on_every_case() {
    let document: Value = serde_json::from_str(FIXTURE).expect("fixture is JSON");
    let cases = document["cases"].as_array().expect("cases");
    assert_eq!(
        cases.len(),
        8000,
        "4000 seeded rows at both price-retest settings"
    );
    let mut ready = 0usize;
    let mut nonzero = 0usize;
    for (index, case) in cases.iter().enumerate() {
        let flag = |name: &str| case["flags"][name].as_bool().expect("bool");
        let flags = Po3Flags {
            dist_after_ifvg: flag("dist_after_ifvg"),
            dist_long: flag("dist_long"),
            dist_short: flag("dist_short"),
            ifvg_bull_active: flag("ifvg_bull_active"),
            ifvg_bear_active: flag("ifvg_bear_active"),
            ob_bull_retest: flag("ob_bull_retest"),
            ob_bear_retest: flag("ob_bear_retest"),
            sd_long: flag("sd_long"),
            sd_short: flag("sd_short"),
            fvg_retest_bull: flag("fvg_retest_bull"),
            ifvg_retest_bull: flag("ifvg_retest_bull"),
            fvg_retest_bear: flag("fvg_retest_bear"),
            ifvg_retest_bear: flag("ifvg_retest_bear"),
            fvg_bull_active: flag("fvg_bull_active"),
            fvg_bear_active: flag("fvg_bear_active"),
        };
        let require = case["require_price_retest"].as_bool().expect("bool");
        let want_direction = case["expected_direction"].as_i64().expect("direction");
        assert_eq!(
            i64::from(po3_legacy_direction(flags, require)),
            want_direction,
            "case {index}: direction"
        );
        assert_eq!(
            po3_ready(flags, true),
            case["expected_po3_ready_long"].as_bool().expect("bool"),
            "case {index}: ready long"
        );
        assert_eq!(
            po3_ready(flags, false),
            case["expected_po3_ready_short"].as_bool().expect("bool"),
            "case {index}: ready short"
        );
        if po3_ready(flags, true) || po3_ready(flags, false) {
            ready += 1;
        }
        if want_direction != 0 {
            nonzero += 1;
        }
    }
    assert!(ready > 500, "readiness is covered: {ready}");
    assert!(nonzero > 1000, "non-flat directions are covered: {nonzero}");
}
