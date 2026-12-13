# Detector control fixtures

These fixtures prove that the available quality detectors accept a clean input
and identify a deliberately defective one. They are harness checks; they do
not certify the repository findings as defects or prove that a detector has
complete source coverage. The external tool tests skip when their optional
binary is absent. The advisory workflow installs the corresponding tools and
runs each fixture group.

| Control | Positive and negative evidence |
| --- | --- |
| Lint | `test_n01_ruff_clean_and_defective_controls` in `test_local_quality_self_validation.py` |
| Typing | `test_n02_mypy_clean_and_defective_controls` in `test_local_quality_self_validation.py` |
| Unsafe operation | `test_bandit_clean_and_unsafe_shell_fixtures` in `test_local_quality_detector_controls.py` |
| Unused function | `test_vulture_clean_and_unused_function_fixtures` in `test_local_quality_detector_controls.py` |
| Excessive complexity | `test_radon_and_xenon_clean_and_complexity_fixtures` in `test_local_quality_detector_controls.py` |
| Invalid workflow | `test_actionlint_clean_and_invalid_workflow_fixtures` in `test_local_quality_detector_controls.py` |
| Unsafe shell expansion | `test_shellcheck_clean_and_unsafe_quoting_fixtures` in `test_local_quality_detector_controls.py` |
| Synthetic credential | `test_gitleaks_clean_and_synthetic_credential_fixtures` in `test_local_quality_detector_controls.py` |
| Vulnerability report | `test_dependency_and_secret_reports_are_normalized` in `test_local_quality_normalization.py` |
| Uncovered branch | `test_changed_coverage_counts_branches_without_counting_exclusions` in `test_local_quality_impact.py` and the coverage ratchet fixtures in `test_coverage_report.py` |
| Mutation result integrity | Mutation score fixtures in `test_local_quality_normalization.py`; bounded mutation campaigns are recorded separately |
| Future-data leakage | The Semgrep negative-shift fixture and structural trace checks in `test_local_quality_product_oracles.py` |
| Accounting oracle | The risk-capacity product oracle in `test_local_quality_product_oracles.py` |
| Invalid generated input | Bounded byte-input product-oracle cases in `test_local_quality_product_oracles.py` |
| Numerical discrepancy | `test_trace_tolerances_never_hide_structural_mismatches` in `test_local_quality_product_oracles.py` |
| Tampered artifact | `test_n13_n14_manifest_tampering_and_incomplete_hosted_consolidation` in `test_local_quality_self_validation.py` |
| Performance regression | `test_n16_performance_repeated_samples_and_protocol_mismatch` in `test_local_quality_self_validation.py` |
| Missing receipt | `test_receipts_reject_partial_and_duplicate_evidence` in `test_local_quality_impact.py` |

The dependency fixture validates report normalization and redaction. Actual
vulnerability assessment still depends on scanner availability and database
freshness; a missing or stale database is reported as limited evidence. The
performance fixture validates comparison logic only and does not collect real
timing measurements. GPU and ROCm semantics require corresponding hardware.
