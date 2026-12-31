"""Small filesystem contracts for Studio dataset inspection."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import yaml
from qrl.studio.coverage import inspect_coverage, verified_coverage_fit
from qrl.studio.governance import inspect_dataset_governance


class StudioDatasetTests(TestCase):
    def test_tick_quality_matches_csv_and_parquet(self) -> None:
        import pandas as pd

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            ticks = pd.DataFrame({"Bid": [10, 12, 0], "Ask": [11, 11, 1]})
            ticks.to_csv(root / "data/ticks.csv", index=False)
            ticks.to_parquet(root / "data/ticks.parquet", index=False)
            for path in ("data/ticks.csv", "data/ticks.parquet"):
                result = inspect_coverage(root, path, timeframe="ticks", data={})
                self.assertEqual(result["invalid_quotes"], 2)
                self.assertEqual(result["spread_mean"], 1)
                self.assertEqual(result["spread_max"], 1)

    def test_coverage_folds_source_and_fit_are_pinned(self) -> None:
        import pandas as pd

        from artifacts.identity import file_sha256
        from artifacts.invariants import InvariantViolationError

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            source = root / "data/bars.csv"
            pd.DataFrame(
                {
                    "time": pd.date_range("2025-01-02", periods=120, freq="min", tz="UTC"),
                    "open": 1,
                    "high": 2,
                    "low": 1,
                    "close": 2,
                    "volume": 4,
                }
            ).to_csv(source, index=False)
            source_sha = file_sha256(source)
            source.with_name(source.name + ".manifest.json").write_text(
                json.dumps({"sha256": source_sha, "source_kind": "native", "provider": "fixture"})
            )
            result = inspect_coverage(
                root,
                "data/bars.csv",
                timeframe="M1",
                data={
                    "tz": "UTC",
                    "split": {"train_start": "2025-01-02", "train_end": "2025-01-02"},
                },
                fold_contract={
                    "data_sha256": source_sha,
                    "n_splits": 2,
                    "purge_bars": 2,
                    "embargo_bars": 2,
                    "label_horizon": 1,
                },
            )
            self.assertEqual(result["source_kind"], "declared_native")
            self.assertEqual([fold["fold"] for fold in result["folds"]], [0, 1])
            run = root / "outputs/run"
            run.mkdir(parents=True)
            fit = run / "fit.json"
            fit.write_text(
                json.dumps(
                    {
                        "schema": "feature-normalization-v1",
                        "feature_cache_hash": "a" * 64,
                        "mode": "train_only",
                        "stages": {"matrix": {"as_of": "t"}},
                    }
                )
            )
            manifest = run / "run_manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "datasets": {"train_bars": {"sha256": source_sha}},
                        "feature_normalization": {"path": "fit.json", "sha256": file_sha256(fit)},
                    }
                )
            )
            manifest_sha = file_sha256(manifest)
            registry = root / "logs/studio/admissions.json"
            registry.parent.mkdir(parents=True)
            registry.write_text(
                json.dumps(
                    {
                        "schema_version": "studio-admissions-v1",
                        "result_runs": [
                            {"run": "outputs/run", "run_manifest_sha256": manifest_sha}
                        ],
                        "coverage_sources": [
                            {
                                "path": "data/bars.csv",
                                "sha256": source_sha,
                                "run": "outputs/run",
                                "run_manifest_sha256": manifest_sha,
                                "dataset_key": "train_bars",
                                "dataset_sha256": source_sha,
                            }
                        ],
                    }
                )
            )
            pinned = verified_coverage_fit(root, "data/bars.csv")
            self.assertEqual(pinned["status"], "manifest_pinned")
            self.assertEqual(pinned["stages"]["matrix"]["as_of"], "t")
            fit.write_text("{}")
            with self.assertRaises(InvariantViolationError):
                verified_coverage_fit(root, "data/bars.csv")

    def test_coverage_resolves_offsets_and_rejects_ambiguous_wall_time(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            (data / "offsets.csv").write_text(
                "time,open,high,low,close,volume\n"
                "2025-03-30T02:45:00+02:00,1,2,1,2,4\n"
                "2025-03-30T04:00:00+03:00,2,3,2,3,4\n"
                "2025-10-26 03:30:00,3,4,3,4,4\n"
            )
            result = inspect_coverage(
                root, "data/offsets.csv", timeframe="M15", data={"tz": "Europe/Helsinki"}
            )
            self.assertEqual(result["invalid_timestamps"], 1)
            self.assertEqual(result["start"], "2025-03-30 00:45:00+00:00")
            self.assertEqual(result["end"], "2025-03-30 01:00:00+00:00")
            self.assertEqual(result["raw_interval_gaps"], 0)

    def test_missing_config_and_overlapping_dates_are_not_ready(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                inspect_dataset_governance(root)
            config = root / "config/base/default.yaml"
            config.parent.mkdir(parents=True)
            config.write_text(
                yaml.safe_dump(
                    {
                        "data": {
                            "split": {
                                "train_start": "2024-01-01",
                                "train_end": "2024-12-31",
                                "test_start": "2024-12-01",
                                "test_end": "2025-01-01",
                            }
                        }
                    }
                )
            )
            result = inspect_dataset_governance(root)
            self.assertEqual(result["chronology_status"], "unknown_or_invalid")
            self.assertEqual(result["measured"]["coverage_status"], "unmeasured")

    def test_declared_timeline_and_unverified_files(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "config/base/default.yaml"
            config.parent.mkdir(parents=True)
            data = root / "data"
            data.mkdir()
            config.write_text(
                yaml.safe_dump(
                    {
                        "data": {
                            "raw_dir": "data",
                            "cache_dir": "cache",
                            "tz": "Europe/Helsinki",
                            "timestamp_clock": "europe_helsinki",
                            "bar_timestamp_convention": "open",
                            "feature_cache_mode": "read_only",
                            "split": {
                                "train_start": "2024-01-01",
                                "train_end": "2024-12-31",
                                "validation_start": "2025-01-01",
                                "validation_end": "2025-06-30",
                                "test_start": "2025-07-01",
                                "test_end": "2025-12-31",
                            },
                            "datasets": {
                                "training": {
                                    "raw_dir": "data",
                                    "m1_files": {"A": "a.csv", "B": "missing.csv", "C": "bad.csv"},
                                }
                            },
                        }
                    }
                )
            )
            (data / "a.csv").write_text("time,open\n")
            (data / "a.csv.manifest.json").write_text(json.dumps({"sha256": "a" * 64}))
            (data / "bad.csv").write_text("time,open\n")
            (data / "bad.csv.manifest.json").write_text("{")
            result = inspect_dataset_governance(root)
            self.assertEqual(result["declared"]["timezone"], "Europe/Helsinki")
            self.assertEqual(result["split_timeline"][1]["start"], "2025-01-01")
            files = {f["path"]: f for f in result["measured"]["files"]}
            self.assertEqual(files["data/missing.csv"]["status"], "missing")
            self.assertEqual(files["data/bad.csv"]["manifest_status"], "failed")
            self.assertEqual(files["data/a.csv"]["manifest_status"], "declared_unverified")
            self.assertEqual(result["measured"]["coverage_status"], "unmeasured")
            self.assertEqual(result["cache_status"]["mode"], "read_only")
            self.assertIn("feature_version", result["cache_status"])
            self.assertEqual(result["cache_status"]["identity_status"], "unverified")
