from __future__ import annotations

import csv
from pathlib import Path

import pytest
from scripts.research.analysis.features.build_feature_causality_matrix import (
    FIELDS,
    UNASSESSED,
    build_matrix,
)


def _write_candidate_census(census_dir: Path) -> None:
    census_dir.mkdir()
    candidates = census_dir / "candidate_summary.csv"
    identities = census_dir / "candidate_event_identity_summary.csv"
    with candidates.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "candidate_id",
                "feature_column",
                "support_status",
                "idea",
                "timeframe",
                "active_m1_rows",
            ),
        )
        writer.writeheader()
        for index in range(108):
            supported = index < 24
            idea = (
                ("standard_deviation", "po3", "ifvg_retest", "ifvg_unretested")[index % 4]
                if supported
                else ("fvg_retest", "ifvg_retest", "ifvg_unretested", "po3", "order_block")[
                    (index - 24) % 5
                ]
            )
            writer.writerow(
                {
                    "candidate_id": f"fixture-{index:03d}",
                    "feature_column": f"entry_idea_{idea}_{index:03d}",
                    "support_status": "supported" if supported else "unsupported",
                    "idea": idea,
                    "timeframe": "M1",
                    "active_m1_rows": 2 if supported else 0,
                }
            )
    with identities.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "candidate_id",
                "active_m1_rows",
                "identified_source_event_rows",
                "missing_source_event_time_rows",
                "distinct_source_event_ids",
                "identity_coverage_fraction",
                "identified_identity_episode_starts",
                "adjacent_active_identity_changes",
                "distinct_ids_reused_across_active_episodes",
            ),
        )
        writer.writeheader()
        for index in range(108):
            active = 2 if index < 24 else 0
            writer.writerow(
                {
                    "candidate_id": f"fixture-{index:03d}",
                    "active_m1_rows": active,
                    "identified_source_event_rows": active,
                    "missing_source_event_time_rows": 0,
                    "distinct_source_event_ids": int(bool(active)),
                    "identity_coverage_fraction": 1.0 if active else 0.0,
                    "identified_identity_episode_starts": active,
                    "adjacent_active_identity_changes": int(bool(active)),
                    "distinct_ids_reused_across_active_episodes": 0,
                }
            )


def test_feature_causality_matrix_requires_candidate_evidence(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="candidate census is required"):
        build_matrix(tmp_path / "missing-census")


def test_generated_matrix_lists_public_functions_and_all_setup_flags(tmp_path: Path) -> None:
    census_dir = tmp_path / "census"
    _write_candidate_census(census_dir)
    rows, summary = build_matrix(census_dir)

    function_rows = [
        row for row in rows if row["record_type"] == "public_feature_function_candidate"
    ]
    upstream_rows = [
        row for row in rows if row["record_type"] == "upstream_time_session_function_candidate"
    ]
    flag_rows = [row for row in rows if row["record_type"] == "setup_entry_idea_flag"]

    assert summary["schema_version"] == 2
    assert summary["public_feature_function_count"] == 189
    assert summary["upstream_time_session_function_count"] == 12
    assert summary["setup_entry_idea_flag_count"] == 108
    assert summary["supported_setup_entry_idea_flag_count"] == 24
    assert len(function_rows) == 189
    assert len(upstream_rows) == 12
    assert any(
        row["source_path"] == "market_data/transforms/sessions.py"
        and row["function"] == "session_reference_index"
        for row in upstream_rows
    )
    assert len(flag_rows) == 108
    assert len({row["feature_or_flag"] for row in flag_rows}) == 108
    assert all(set(row) == set(FIELDS) for row in rows)
    reviewed = {
        (row["source_path"], row["function"]): row
        for row in function_rows + upstream_rows
        if row["evidence_status"] != "metadata_review_required"
    }
    assert set(reviewed) == {
        ("features/context/entry_ideas.py", "build_entry_idea_features"),
        ("features/context/entry_ideas.py", "entry_idea_context"),
        ("features/context/liquidity.py", "detect_bos"),
        ("features/context/liquidity.py", "detect_liquidity_sweeps"),
        ("features/context/liquidity.py", "detect_liquidity_sweeps_retained"),
        ("features/context/liquidity.py", "detect_mss"),
        ("features/context/order_blocks.py", "build_order_block_features"),
        ("features/context/order_blocks.py", "build_order_block_features_with_event_ledger"),
        ("features/context/policy_market.py", "attach_policy_market_context"),
        ("features/context/policy_market.py", "build_policy_market_context"),
        ("features/context/premium_discount.py", "build_htf_pd_distance_features"),
        ("features/context/premium_discount.py", "build_pd_context_features"),
        ("features/context/premium_discount.py", "build_trader_context_features"),
        ("features/context/reachability.py", "attach_reachable_r"),
        ("features/context/reachability.py", "max_tp_distance"),
        ("features/context/reachability.py", "reachable_r_series"),
        ("features/context/reachability.py", "rr_reaches"),
        ("features/context/session_levels.py", "prev_ny_high_low"),
        ("features/context/session_levels.py", "previous_labeled_session_ohlc"),
        ("features/context/session_levels.py", "prior_period_high_low"),
        ("features/context/session_levels.py", "range_quadrants"),
        ("features/context/session_levels.py", "session_mask"),
        ("features/context/session_levels.py", "session_ohlc"),
        ("features/context/smt.py", "smt_divergence"),
        ("features/context/swing_retracement.py", "build_swing_retracement_features"),
        ("features/context/swing_retracement.py", "level_token"),
        ("features/context/trade_setup_candidates.py", "active_trade_setup_candidates"),
        ("features/context/trade_setup_candidates.py", "trade_setup_candidate_event_identities"),
        ("features/context/trade_setup_candidates.py", "trade_setup_candidate_event_time_fields"),
        ("features/context/trade_setup_candidates.py", "trade_setup_candidate_feature_columns"),
        ("features/context/trade_setup_candidates.py", "trade_setup_candidate_mask"),
        ("features/context/trade_setup_candidates.py", "trade_setup_event_identity_record"),
        ("features/context/trade_setup_candidates.py", "trade_setup_event_is_current"),
        ("features/input_view.py", "input_view_from_frame"),
        ("features/pipeline/block_node_store.py", "block_storage_key"),
        ("features/pipeline/block_node_store.py", "run_block_jobs"),
        ("features/pipeline/block_node_store.py", "source_digest"),
        ("features/pipeline/context_stage_nodes.py", "decision_close_column"),
        ("features/pipeline/context_stage_nodes.py", "entry_idea_flag_columns"),
        ("features/pipeline/context_stage_nodes.py", "htf_distance_columns"),
        ("features/pipeline/context_stage_nodes.py", "london_distance_columns"),
        ("features/pipeline/context_stage_nodes.py", "ltf_structure_columns"),
        ("features/pipeline/context_stage_nodes.py", "pd_context_columns"),
        ("features/pipeline/context_stage_nodes.py", "trader_context_columns"),
        ("features/pipeline/feature_build_inputs.py", "configured_feature_timeframes"),
        ("features/pipeline/feature_build_inputs.py", "feature_block_enabled"),
        ("features/pipeline/feature_build_inputs.py", "resample_market_pair"),
        ("features/pipeline/feature_build_inputs.py", "source_timeframe_training_mask"),
        ("features/pipeline/feature_build_inputs.py", "split_raw_fvg_features"),
        ("features/pipeline/feature_cache_identity.py", "feature_cache_content_hash"),
        ("features/pipeline/feature_cache_identity.py", "feature_cache_logical_path"),
        ("features/pipeline/feature_cache_identity.py", "feature_cache_path"),
        ("features/pipeline/feature_cache_identity.py", "feature_matrix_logical_hash"),
        ("features/pipeline/feature_cache_identity.py", "table_logical_hash"),
        ("features/pipeline/feature_graph.py", "assert_output_layout"),
        ("features/pipeline/feature_graph.py", "assert_train_only_fit"),
        ("features/pipeline/feature_graph.py", "implementation_hash"),
        ("features/pipeline/feature_matrix_builder.py", "build_features"),
        ("features/pipeline/feature_registry.py", "code_identity"),
        ("features/pipeline/feature_registry.py", "registry_nodes"),
        ("features/pipeline/feature_registry.py", "source_files"),
        ("features/pipeline/feature_registry.py", "technical_nodes"),
        ("features/pipeline/normalization.py", "apply_rolling_zscore_state"),
        ("features/pipeline/normalization.py", "fit_rolling_zscore_state"),
        ("features/pipeline/normalization.py", "rolling_zscore"),
        ("features/pipeline/opt_in_nodes.py", "candidate_geometry_families"),
        ("features/pipeline/opt_in_nodes.py", "candidate_geometry_nodes"),
        ("features/pipeline/opt_in_nodes.py", "decision_close_nodes"),
        ("features/pipeline/opt_in_nodes.py", "entry_idea_families"),
        ("features/pipeline/opt_in_nodes.py", "entry_idea_nodes"),
        ("features/pipeline/opt_in_nodes.py", "fvg_nodes"),
        ("features/pipeline/opt_in_nodes.py", "liquidity_nodes"),
        ("features/pipeline/opt_in_nodes.py", "ltf_structure_nodes"),
        ("features/pipeline/opt_in_nodes.py", "opt_in_nodes"),
        ("features/pipeline/opt_in_nodes.py", "opt_in_timeframes"),
        ("features/pipeline/opt_in_nodes.py", "order_block_nodes"),
        ("features/pipeline/opt_in_nodes.py", "pd_context_nodes"),
        ("features/pipeline/opt_in_nodes.py", "po3_full_nodes"),
        ("features/pipeline/opt_in_nodes.py", "po3_tag_nodes"),
        ("features/pipeline/opt_in_nodes.py", "session_nodes"),
        ("features/pipeline/opt_in_nodes.py", "smt_nodes"),
        ("features/pipeline/opt_in_nodes.py", "strategy_state_nodes"),
        ("features/pipeline/opt_in_nodes.py", "strategy_sweep_nodes"),
        ("features/pipeline/opt_in_nodes.py", "trader_context_nodes"),
        ("features/pipeline/po3_stage.py", "append_po3_state_features"),
        ("features/pipeline/po3_stage_nodes.py", "asian_range_columns"),
        ("features/pipeline/po3_stage_nodes.py", "build_ifvg_config"),
        ("features/pipeline/po3_stage_nodes.py", "build_po3_timeframe_state"),
        ("features/pipeline/po3_stage_nodes.py", "htf_sweep_nodes"),
        ("features/pipeline/po3_stage_nodes.py", "ifvg_params"),
        ("features/pipeline/po3_stage_nodes.py", "ifvg_stage"),
        ("features/pipeline/po3_stage_nodes.py", "mtf_state_block"),
        ("features/pipeline/po3_stage_nodes.py", "po3_full_columns"),
        ("features/pipeline/po3_stage_nodes.py", "po3_tag_columns"),
        ("features/pipeline/primary_family_nodes.py", "build_primary_families"),
        ("features/pipeline/schema.py", "select_legacy_obs_columns"),
        ("features/pipeline/schema.py", "select_obs_columns"),
        ("features/pipeline/session_context_features.py", "ensure_london_atr_distances"),
        ("features/pipeline/session_stage.py", "append_session_features"),
        ("features/pipeline/stage_nodes.py", "new_columns"),
        ("features/pipeline/stage_nodes.py", "select_columns"),
        ("features/pipeline/stage_nodes.py", "unprefix"),
        ("features/pipeline/structure_stage.py", "append_structure_features"),
        ("features/pipeline/structure_stage.py", "candidate_count"),
        ("features/pipeline/structure_stage.py", "htf_structure_block"),
        ("features/pipeline/structure_stage.py", "htf_structure_params"),
        ("features/pipeline/structure_stage.py", "htf_swing_distances"),
        ("features/pipeline/structure_stage.py", "m1_structure_block"),
        ("features/pipeline/structure_stage.py", "m1_structure_params"),
        ("features/pipeline/structure_stage.py", "observation_window"),
        ("features/pipeline/technical_node_store.py", "bars_source_hash"),
        ("features/pipeline/technical_node_store.py", "build_technical_blocks"),
        ("features/pipeline/technical_node_store.py", "check_workers"),
        ("features/pipeline/technical_node_store.py", "map_bounded"),
        ("features/pipeline/technical_node_store.py", "node_storage_key"),
        ("features/pipeline/timeframe_block_nodes.py", "entry_idea_job"),
        ("features/pipeline/timeframe_block_nodes.py", "fvg_job"),
        ("features/pipeline/timeframe_block_nodes.py", "htf_pd_distance_job"),
        ("features/pipeline/timeframe_block_nodes.py", "htf_structure_job"),
        ("features/pipeline/timeframe_block_nodes.py", "liquidity_jobs"),
        ("features/pipeline/timeframe_block_nodes.py", "m1_structure_job"),
        ("features/pipeline/timeframe_block_nodes.py", "order_block_job"),
        ("features/pipeline/timeframe_block_nodes.py", "smt_job"),
        ("features/pipeline/walkforward_feature_fitting.py", "build_walkforward_fold_features"),
        ("features/po3/entries.py", "build_po3_phase_features"),
        ("features/po3/fvg.py", "build_fvg_zone_features"),
        ("features/po3/fvg.py", "build_fvg_zone_features_with_event_ledger"),
        ("features/po3/fvg_detection.py", "detect_fvg"),
        ("features/po3/ifvg_detection.py", "detect_ifvg_confirmation"),
        ("features/po3/ifvg_detection.py", "detect_ifvg_confirmation_events"),
        ("features/po3/ifvg_state.py", "build_po3_ifvg_state"),
        ("features/po3/po3_phase_state.py", "align_ifvg_zone_timeframes"),
        ("features/po3/po3_phase_state.py", "build_distribution_after_ifvg"),
        ("features/po3/po3_phase_state.py", "build_ifvg_zone_features"),
        ("features/po3/po3_phase_state.py", "build_po3_state"),
        ("features/po3/setup_lifecycle.py", "build_po3_setup_lifecycle_ledger"),
        ("features/po3/trigger_rules.py", "detect_entry_trigger"),
        ("features/po3/trigger_rules.py", "detect_htf_fvg"),
        ("features/po3/trigger_rules.py", "detect_ltf_ifvg"),
        ("features/po3/trigger_rules.py", "detect_po3_entries"),
        ("features/po3/zones.py", "build_fvg_zones"),
        ("features/po3/zones.py", "build_fvg_zones_for_plot"),
        ("features/source_identity.py", "code_digest"),
        ("features/source_identity.py", "source_files"),
        ("features/technical/htf_sweeps.py", "detect_confirmed_htf_sweeps"),
        ("features/technical/indicators.py", "adx"),
        ("features/technical/indicators.py", "atr"),
        ("features/technical/indicators.py", "atr_normalized_price"),
        ("features/technical/indicators.py", "bollinger"),
        ("features/technical/indicators.py", "build_indicators"),
        ("features/technical/indicators.py", "ema"),
        ("features/technical/indicators.py", "ema_features"),
        ("features/technical/indicators.py", "macd"),
        ("features/technical/indicators.py", "ny_session_clock"),
        ("features/technical/indicators.py", "realized_vol"),
        ("features/technical/indicators.py", "returns"),
        ("features/technical/indicators.py", "rsi"),
        ("features/technical/indicators.py", "stochastic"),
        ("features/technical/indicators.py", "sweep_velocity"),
        ("features/technical/indicators.py", "technical_families"),
        ("features/technical/indicators.py", "technical_family_frame"),
        ("features/technical/indicators.py", "time_features"),
        ("features/technical/indicators.py", "volume_spike"),
        ("features/technical/indicators.py", "vwap_from_session"),
        ("features/technical/indicators.py", "vwap_level"),
        ("features/technical/indicators.py", "wick_ratio"),
        ("features/technical/streaming.py", "replay_after_correction"),
        ("features/technical/streaming.py", "time_features_at"),
        ("features/technical/streaming_atr.py", "atr_streaming"),
        ("features/technical/streaming_structure.py", "classify_structure_streaming"),
        ("features/technical/streaming_structure.py", "detect_bos_streaming"),
        ("features/technical/streaming_structure.py", "recent_unswept_swing_candidates_streaming"),
        ("features/technical/streaming_structure.py", "retained_swing_levels_streaming"),
        ("features/technical/streaming_structure.py", "swing_features_streaming"),
        ("features/technical/streaming_structure.py", "swing_history_streaming"),
        ("features/technical/streaming_sweeps.py", "liquidity_sweeps_retained_streaming"),
        ("features/technical/streaming_sweeps.py", "liquidity_sweeps_streaming"),
        ("features/technical/streaming_swings.py", "checked_swing_engine"),
        ("features/technical/streaming_swings.py", "run_streaming_swings"),
        ("features/technical/streaming_swings.py", "swing_frame"),
        ("features/technical/structure.py", "detect_session_levels"),
        ("features/technical/structure.py", "structure_levels"),
        ("features/technical/swings.py", "classify_structure"),
        ("features/technical/swings.py", "detect_pivots"),
        ("features/technical/swings.py", "detect_swings"),
        ("features/technical/swings.py", "recent_unswept_swing_candidates"),
        ("features/technical/swings.py", "retained_swing_levels"),
        ("features/technical/swings.py", "swing_features"),
        ("features/technical/swings.py", "swing_history"),
        ("market_data/transforms/align.py", "align_timeframes"),
        ("market_data/transforms/align.py", "join_symbols"),
        ("market_data/transforms/align.py", "timeframe_close_times"),
        ("market_data/transforms/resample.py", "build_all_timeframes"),
        ("market_data/transforms/resample.py", "resample"),
        ("market_data/transforms/session_schedule.py", "scheduled_session_close_map"),
        ("market_data/transforms/sessions.py", "add_session_id"),
        ("market_data/transforms/sessions.py", "add_session_labels"),
        ("market_data/transforms/sessions.py", "filter_session"),
        ("market_data/transforms/sessions.py", "get_session"),
        ("market_data/transforms/sessions.py", "ny_session_mask"),
        ("market_data/transforms/sessions.py", "session_reference_index"),
    }
    assert summary["reviewed_function_metadata_count"] == 201
    assert summary["unassessed_function_metadata_count"] == 0
    reachability_adapter = reviewed[("features/context/reachability.py", "attach_reachable_r")]
    assert "optional reachable_r_valid" in reachability_adapter["output_features"]
    assert "opt_in_validity_mask_tested" in reachability_adapter["evidence_status"]
    assert "selected historical configs do not enable it" in reachability_adapter["evidence_note"]
    for function_name in (
        "atr",
        "adx",
        "bollinger",
        "stochastic",
        "realized_vol",
        "atr_normalized_price",
        "build_indicators",
    ):
        assert (
            "source_and_assembled_prefix_tested"
            in reviewed[("features/technical/indicators.py", function_name)]["evidence_status"]
        )
    for source_path, function_name in (
        ("features/context/premium_discount.py", "build_htf_pd_distance_features"),
        ("features/po3/fvg_detection.py", "detect_fvg"),
        ("features/pipeline/po3_stage.py", "append_po3_state_features"),
    ):
        assert (
            "source_and_assembled_prefix_tested"
            in reviewed[(source_path, function_name)]["evidence_status"]
        )
    fold_contract = reviewed[
        (
            "features/pipeline/walkforward_feature_fitting.py",
            "build_walkforward_fold_features",
        )
    ]
    assert "source_fold_fit_and_selected_prefix_tested" in fold_contract["evidence_status"]
    assert "exhaustive per-family" in fold_contract["evidence_note"]
    trader_context_contract = reviewed[
        ("features/context/premium_discount.py", "build_trader_context_features")
    ]
    assert trader_context_contract["evidence_status"] == "source_and_composition_fixture_tested"
    assert "TestTraderContextComposition" in trader_context_contract["deterministic_fixture"]
    structure_class_contract = reviewed[("features/technical/swings.py", "classify_structure")]
    assert structure_class_contract["evidence_status"] == "source_and_direct_event_fixture_tested"
    assert (
        "test_classify_structure_labels_new_highs_and_lows"
        in structure_class_contract["deterministic_fixture"]
    )
    swing_history_contract = reviewed[("features/technical/swings.py", "swing_history")]
    assert swing_history_contract["evidence_status"] == "source_and_direct_history_fixture_tested"
    assert "test_swing_history_is_current_first" in swing_history_contract["deterministic_fixture"]
    mss_contract = reviewed[("features/context/liquidity.py", "detect_mss")]
    assert mss_contract["evidence_status"] == "source_and_direction_transition_fixture_tested"
    assert (
        "test_mss_marks_only_exact_changes_in_bos_direction"
        in mss_contract["deterministic_fixture"]
    )
    indicator_contracts = {
        row["function"]: row
        for row in function_rows
        if row["source_path"] == "features/technical/indicators.py"
    }
    assert (
        indicator_contracts["volume_spike"]["evidence_status"]
        == "source_and_pipeline_formula_tested; selected_real_market_profiles_passed"
    )
    assert (
        indicator_contracts["wick_ratio"]["evidence_status"]
        == "source_and_zero_range_formula_fixture_tested; selected_real_market_profiles_passed; legacy_upper_wick_name_retained"
    )
    assert summary["reviewed_setup_flag_output_availability_count"] == 108
    assert summary["unassessed_setup_flag_source_event_count"] == 0
    assert summary["reviewed_supported_setup_flag_source_event_count"] == 24
    assert summary["reviewed_inactive_setup_flag_source_event_count"] == 84
    assert summary["active_candidate_rows"] == 48
    assert summary["identified_source_event_rows"] == 48
    assert summary["missing_source_event_time_rows"] == 0
    assert summary["distinct_candidate_scoped_event_ids"] == 24
    assert summary["identified_identity_episode_starts"] == 48
    assert summary["adjacent_active_identity_changes"] == 24
    assert summary["distinct_ids_reused_across_active_episodes"] == 0
    assert summary["row_weighted_identity_coverage_fraction"] == 1.0
    assert summary["candidate_identity_lifecycle_semantics"] == (
        "tuple and active-mask descriptive counters; not logical market-event cardinality"
    )
    assert (
        summary["identified_identity_episode_starts"]
        >= summary["distinct_candidate_scoped_event_ids"]
    )
    assert (
        summary["adjacent_active_identity_changes"] <= summary["identified_identity_episode_starts"]
    )
    for field in (
        "identified_identity_episode_starts",
        "adjacent_active_identity_changes",
        "distinct_ids_reused_across_active_episodes",
    ):
        assert sum(int(row[field]) for row in flag_rows) == summary[field]
    assert summary["candidate_identity_summary_path"].endswith(
        "candidate_event_identity_summary.csv"
    )
    identity_contract = reviewed[
        ("features/context/trade_setup_candidates.py", "trade_setup_candidate_event_identities")
    ]
    assert (
        "selected_training_profile_identity_coverage_measured"
        in identity_contract["evidence_status"]
    )
    assert "same-side IFVG confirmation" in identity_contract["source_event_timestamp"]
    assert "not logical event cardinality" in identity_contract["evidence_note"]
    assert "candidate_event_identity_summary.csv" in identity_contract["evidence_artifact"]
    assert (
        "selected_real_market_prefix_profiles_passed"
        in reviewed[("market_data/transforms/align.py", "align_timeframes")]["evidence_status"]
    )
    assert (
        "selected_real_market_prefix_profiles_passed"
        in reviewed[("features/pipeline/normalization.py", "rolling_zscore")]["evidence_status"]
    )
    assert (
        "schedule_authority_unresolved"
        in reviewed[("market_data/transforms/align.py", "timeframe_close_times")]["evidence_status"]
    )
    assert (
        "feed_clock_and_staleness_unresolved"
        in reviewed[("market_data/transforms/align.py", "join_symbols")]["evidence_status"]
    )
    assert (
        "source_timezone_and_schedule_authority_unresolved"
        in reviewed[("features/context/session_levels.py", "session_mask")]["evidence_status"]
    )
    assert (
        "source_timezone_and_schedule_authority_unresolved"
        in reviewed[("features/context/session_levels.py", "previous_labeled_session_ohlc")][
            "evidence_status"
        ]
    )
    assert (
        "cross_symbol_clock_and_staleness_unresolved"
        in reviewed[("features/context/smt.py", "smt_divergence")]["evidence_status"]
    )
    assert (
        "completed_bar_and_source_clock_semantics_unresolved"
        in reviewed[("features/context/order_blocks.py", "build_order_block_features")][
            "evidence_status"
        ]
    )
    assert (
        "only London"
        in reviewed[("features/technical/indicators.py", "sweep_velocity")]["evidence_note"]
    )
    assert (
        "upper-wick"
        in reviewed[("features/technical/indicators.py", "wick_ratio")]["output_features"]
    )
    assert (
        "bin_completeness_and_close_authority_unresolved"
        in reviewed[("market_data/transforms/resample.py", "resample")]["evidence_status"]
    )
    assert all(
        row["evidence_status"] == "metadata_review_required"
        for row in function_rows + upstream_rows
        if (row["source_path"], row["function"]) not in reviewed
    )
    reviewed_flags = [
        row
        for row in flag_rows
        if row["evidence_status"] == "source_semantics_reviewed_feed_clock_unresolved"
    ]
    assert len(reviewed_flags) == 24
    assert all(row["source_event_timestamp"] != UNASSESSED for row in reviewed_flags)
    assert all(
        row["identity_measurement_status"] == "measured_all_active_rows_resolved"
        for row in reviewed_flags
    )
    assert all(row["identity_coverage_fraction"] == "1.0" for row in reviewed_flags)
    assert all("publication time" in row["evidence_note"] for row in reviewed_flags)
    assert all("event cardinality" in row["evidence_note"] for row in reviewed_flags)
    reviewed_inactive_flags = [
        row
        for row in flag_rows
        if row["evidence_status"]
        == "source_reviewed_inactive_by_selected_config_identity_limits_open"
    ]
    assert len(reviewed_inactive_flags) == 84
    assert all(row["source_event_timestamp"] != UNASSESSED for row in reviewed_inactive_flags)
    assert all(
        row["identity_measurement_status"] == "measured_no_active_rows"
        for row in reviewed_inactive_flags
    )
    for family, expected_phrase in (
        ("fvg_retest", "Same-row overlapping retests still collapse"),
        ("ifvg_retest", "overlapping same-side events"),
        ("ifvg_unretested", "later retest"),
        ("po3", "resolver keys the selected gap origin"),
        ("order_block", "multiple concurrent same-side blocks"),
    ):
        family_rows = [
            row
            for row in reviewed_inactive_flags
            if f"entry_idea_{family}_" in row["feature_or_flag"]
        ]
        assert family_rows
        assert all(expected_phrase in row["evidence_note"] for row in family_rows)
    assert all(row["effective_availability_timestamp"] != UNASSESSED for row in flag_rows)
    assert all(
        row["identity_measurement_status"] == "measured_no_active_rows"
        for row in reviewed_inactive_flags
    )
    assert all(row["fit_scope"] == "not_fitted" for row in flag_rows)
    assert summary["acceptance_status"].startswith("incomplete")
