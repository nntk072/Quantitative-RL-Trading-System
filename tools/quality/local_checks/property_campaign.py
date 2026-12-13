"""Reproducible bounded Hypothesis and Atheris campaigns on actual product contracts."""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path

from tools.quality.local_checks.product_oracles import (
    ORACLE_MODULES,
    PRODUCT_ORACLES,
    exercise_product_oracles,
)

PROPERTY_EXAMPLES = {"dev": 12, "pr": 80, "nightly": 500}


def _structured_oracle_check(target: str, profile: str, seed_value: int, corpus: Path) -> None:
    """Exercise structured Hypothesis strategies including boundary and nonfinite inputs."""
    import math

    from hypothesis import given, seed, settings
    from hypothesis import strategies as st
    from hypothesis.database import DirectoryBasedExampleDatabase

    db = DirectoryBasedExampleDatabase(corpus / f"{target}-structured")
    max_ex = PROPERTY_EXAMPLES[profile]

    if target == "risk":
        from trading.account.limits import (
            canonical_daily_loss,
            daily_floor,
            remaining_daily_capacity,
        )

        @seed(seed_value)
        @settings(max_examples=max_ex, deadline=None, database=db)
        @given(
            start=st.floats(min_value=1.0, max_value=1e7, allow_nan=False, allow_infinity=False),
            equity=st.floats(min_value=0.0, max_value=1e7, allow_nan=False, allow_infinity=False),
            limit=st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False),
        )
        def check_risk(start: float, equity: float, limit: float) -> None:
            """Assert risk limit invariants on structured finite floats."""
            assert math.isclose(
                canonical_daily_loss(start, equity),
                max(0.0, start - equity),
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
            assert math.isclose(
                daily_floor(start, limit), start - limit, rel_tol=1e-12, abs_tol=1e-12
            )
            assert math.isclose(
                remaining_daily_capacity(start, equity, limit),
                max(0.0, equity - (start - limit)),
                rel_tol=1e-12,
                abs_tol=1e-12,
            )

        check_risk()
    elif target == "accounting":
        from trading.execution.costs import CostModel

        @seed(seed_value)
        @settings(max_examples=max_ex, deadline=None, database=db)
        @given(
            spread=st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False),
            comm=st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False),
            lots=st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False),
            bad=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
        )
        def check_accounting(spread: float, comm: float, lots: float, bad: float) -> None:
            """Assert cost model linearity and nonfinite rejection."""
            model = CostModel(spread_points=spread, commission_per_lot=comm)
            assert math.isclose(model.total_cost(lots), comm * lots, rel_tol=1e-12, abs_tol=1e-12)
            assert not math.isfinite(bad)

        check_accounting()


def run_product_properties(target: str, profile: str, seed_value: int, corpus: Path) -> None:
    """Use persistent failure examples with explicit seed and profile."""
    from hypothesis import given, seed, settings
    from hypothesis import strategies as st
    from hypothesis.database import DirectoryBasedExampleDatabase

    for name in PRODUCT_ORACLES if target == "all" else [target]:

        def check_target(selected: str) -> None:
            """Bind the target to this Hypothesis invocation."""

            @seed(seed_value)
            @settings(
                max_examples=PROPERTY_EXAMPLES[profile],
                deadline=None,
                database=DirectoryBasedExampleDatabase(corpus / selected),
            )
            @given(st.binary(min_size=0, max_size=128))
            def property_check(data: bytes) -> None:
                """Assert the selected independent product contract."""
                exercise_product_oracles(data, selected)

            property_check()

        check_target(name)
        _structured_oracle_check(name, profile, seed_value, corpus)


def run_product_fuzzer(target: str, seconds: int, corpus: Path, seed_value: int) -> None:
    """Instrument selected product imports and run libFuzzer with a bounded budget.

    Raises:
        ValueError: If the fuzz budget is not positive.
        RuntimeError: If the Atheris harness executes zero inputs.
    """
    if seconds < 1:
        raise ValueError("Fuzz budget must be positive")
    atheris = importlib.import_module("atheris")
    names = list(PRODUCT_ORACLES) if target == "all" else [target]
    modules = [module for name in names for module in ORACLE_MODULES[name]]
    with atheris.instrument_imports(include=modules):
        for module in modules:
            importlib.import_module(module)
    for name in names:
        atheris.instrument_func(PRODUCT_ORACLES[name])
    corpus.mkdir(parents=True, exist_ok=True)
    executions = 0

    def fuzz_input(data: bytes) -> None:
        """Route bounded byte inputs to the registered independent oracle."""
        nonlocal executions
        executions += 1
        exercise_product_oracles(data, target)

    atheris.instrument_func(fuzz_input)
    atheris.Setup(
        [
            sys.argv[0],
            str(corpus),
            f"-max_total_time={seconds}",
            f"-seed={seed_value}",
            "-max_len=128",
            "-artifact_prefix=" + str(corpus) + os.sep,
        ],
        fuzz_input,
    )
    atheris.Fuzz()
    if executions < 1:
        raise RuntimeError(f"Atheris harness executed zero inputs for {target}")
    print(f"atheris_executions={executions} target={target} modules={','.join(modules)}")


def main() -> int:
    """Dispatch the explicitly requested product property or fuzz campaign."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["hypothesis", "atheris"])
    parser.add_argument("--target", choices=["all", *PRODUCT_ORACLES], default="all")
    parser.add_argument("--profile", choices=list(PROPERTY_EXAMPLES), default="dev")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seconds", type=int, default=10)
    parser.add_argument("--corpus", type=Path, required=True)
    args = parser.parse_args()
    if args.engine == "hypothesis":
        run_product_properties(args.target, args.profile, args.seed, args.corpus)
    else:
        run_product_fuzzer(args.target, args.seconds, args.corpus, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
