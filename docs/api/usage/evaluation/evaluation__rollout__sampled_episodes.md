# Evaluation · `rollout.sampled_episodes`

This page contains 2 public callable records owned by `evaluation.rollout.sampled_episodes`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `evaluate_sampled_episodes`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.rollout.sampled_episodes`

**Purpose:** Run a policy through sampled-start episodes of one evaluation bundle.

**Exact API:** {py:obj}`evaluation.rollout.sampled_episodes.evaluate_sampled_episodes` · **Source:** [evaluation/rollout/sampled_episodes.py:58](../../../../evaluation/rollout/sampled_episodes.py#L58)

**Inputs and outputs:**

- **Args:**

  ```text
  model: Trained model or decision provider.
  spec: Evaluation spec of the stage window; its episodic settings are replaced here.
  n_episodes: Number of episodes to run; must be positive.
  base_seed: Episode ``i`` resets the environment with ``base_seed + i``, which draws its start.
  deterministic: Whether the policy acts deterministically.
  periods_per_year: Bars per year used to annualise ratios.
  eval_kwargs: Shared evaluation keyword arguments (the run's ``eval_common``).
  ```

- **Returns:**

  ```text
  One row per episode with the columns in ``EPISODE_COLUMNS``.
  ```

- **Raises:**

  ```text
  ValueError: If ``n_episodes`` is not positive.
  ```

**Observed usage:**

1. [test fixture: `test_episodes_use_distinct_reset_seeds_and_classify_how_they_end`](../../../../tests/unit/evaluation/test_sampled_episodes.py#L72)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        {"equity": [100.0, 90.0], "trades": [1, 2], "breach_events": [{"reason": "max_loss"}]},
    ]
    seen: list[Any] = []
    _install_fakes(monkeypatch, results, seen)

    frame = evaluate_sampled_episodes(
        object(),
        _spec(),
        n_episodes=3,
        base_seed=100,
        deterministic=True,
        periods_per_year=252,
        eval_kwargs={"observation_schema_version": "v"},
    )

    assert list(frame.columns) == list(EPISODE_COLUMNS)
    assert [call["execution_seed"] for call in seen] == [100, 101, 102]
    assert all(call["deterministic"] is True for call in seen)
    assert all(call["observation_schema_version"] == "v" for call in seen)
# … caller assertions omitted …
```

2. [test fixture: `test_nonpositive_episode_count_is_refused`](../../../../tests/unit/evaluation/test_sampled_episodes.py#L93)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_nonpositive_episode_count_is_refused() -> None:
    with pytest.raises(ValueError, match="n_episodes"):
        evaluate_sampled_episodes(
            object(),
            _spec(),
            n_episodes=0,
            base_seed=0,
            deterministic=True,
            periods_per_year=252,
            eval_kwargs={},
        )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `summarize_episodes`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.rollout.sampled_episodes`

**Purpose:** Summarize sampled-episode results.

**Exact API:** {py:obj}`evaluation.rollout.sampled_episodes.summarize_episodes` · **Source:** [evaluation/rollout/sampled_episodes.py:144](../../../../evaluation/rollout/sampled_episodes.py#L144)

**Inputs and outputs:**

- **Args:**

  ```text
  episodes: Frame returned by :func:`evaluate_sampled_episodes`.
  ```

- **Returns:**

  ```text
  JSON-ready mapping with the episode count, return quantiles, the share of positive and of
  breached episodes, and the mean trade count. Empty input gives a zero count only.
  ```

**Observed usage:**

1. [test fixture: `test_summary_reports_quantiles_and_shares`](../../../../tests/unit/evaluation/test_sampled_episodes.py#L114)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            "n_steps": [10, 20, 30, 40],
            "ended_by": ["breach", "data_end", "step_limit", "data_end"],
        }
    )

    summary = summarize_episodes(frame)

    assert summary["n_episodes"] == 4
    assert summary["mean_return_pct"] == pytest.approx(0.5)
    assert summary["median_return_pct"] == pytest.approx(0.5)
    assert summary["share_positive"] == pytest.approx(0.5)
# … caller assertions omitted …
```

2. [production caller: `main`](../../../../evaluation/reanalysis/checkpoint_reanalysis.py#L1261)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            "test_episode_end_reason": test_result.get("episode_end_reason"),
            "test_fail_time": (
                str(test_result["fail_time"]) if test_result.get("fail_time") is not None else None
            ),
            "test_episodes": (
                summarize_episodes(test_episodes) if test_episodes is not None else None
            ),
            "eval_checkpoint": ckpt_path.name,
            "eval_timestamp": datetime.now().isoformat(),
            "eval_ftmo": True,
            "eval_policy_action_mode": policy_action_mode,
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`
