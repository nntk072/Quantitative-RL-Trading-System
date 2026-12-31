from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd

from decisioning.observation_state import ENTRY_STATE_DIM, entry_state_one_hot
from decisioning.observations import (
    account_state_v2,
    normalized_account_vector,
    pad_observation_window,
    requires_normalized_account_observation,
)
from decisioning.trade_setup import NO_TRADE_ID, TRADE_SETUP_CATEGORY_COUNT
from simulation.entry_candidate_mask import (
    blocked_candidate_mask,
    orderable_candidate_mask,
    pattern_filtered_candidate_mask,
)

from ..mixin_base import RuntimeMixinBase, _price_increment_for
from .schema import (
    DEFAULT_HTF_WINDOWS,
    HTF_BRANCHES,
    _prepare_and_pad_closed_window,
    _prepare_closed_window_with_prefix_cache,
    _prepare_rolling_window_with_cache,
    prepare_observation_feature_channels,
    sanitize_observation_values,
)

_DEFAULT_CLOSED_WINDOW_HELPER = _prepare_closed_window_with_prefix_cache


class ObservationRuntimeMixin(RuntimeMixinBase):
    """Build policy observations and action masks from the current step state."""

    _session_seq_start_cache: tuple[Any, int, int, int] | None

    def _trade_setup_mask_for_step(self, step_idx: int | None = None) -> np.ndarray[Any, Any]:
        """Return the candidate mask the policy may choose from at one decision row.

        Bar-only eligibility (active setups and the trade-pattern filter) is cached
        by bar index. News/spike, entry cooldown and session cap are applied after
        the cache. Cooldown and session cap describe the current decision, so they
        apply only when ``step_idx`` is the current step. Hold is always available.

        Args:
            step_idx: Decision row index; defaults to the current step.

        Returns:
            Float32 mask with one entry per trade-setup candidate id.
        """
        index = int(self.step_idx if step_idx is None else step_idx)
        if bool(getattr(self, "native_candidate_observation", False)):
            from ..native_candidate_bridge import native_trade_setup_mask

            return blocked_candidate_mask(
                native_trade_setup_mask(self, index), blocked=self._entry_blocked_at(index)
            )
        return blocked_candidate_mask(
            self._trade_setup_bar_mask(index), blocked=self._entry_blocked_at(index)
        )

    def _trade_setup_bar_mask(self, index: int) -> np.ndarray[Any, Any]:
        """Return cached candidate eligibility from bar data alone.

        Args:
            index: Decision row index.

        Returns:
            Float32 mask with active setups, after the trade-pattern filter when enabled.
        """
        cache: tuple[Any, dict[int, np.ndarray[Any, Any]]] | None = getattr(
            self, "_trade_setup_mask_cache", None
        )
        if cache is None or cache[0] is not self._features_arr:
            cache = (self._features_arr, {})
            self._trade_setup_mask_cache = cache
        if index in cache[1]:
            return cache[1][index].copy()
        mask = np.zeros(TRADE_SETUP_CATEGORY_COUNT, dtype=np.float32)
        mask[NO_TRADE_ID] = 1.0
        if not self.trade_setup_actions or not 0 <= index < self._n_bars:
            return mask
        raw = self._features_arr[index, self._trade_setup_feature_indices]
        active = np.isfinite(raw) & (raw > 0.0)
        mask[self._trade_setup_candidate_ids[active]] = 1.0
        if self.trade_pattern_filter:
            mask = pattern_filtered_candidate_mask(
                mask,
                patterns=self.allowed_trade_patterns,
                time=self._pattern_times[index],
                h1_trend=float(self._pattern_h1_trend[index]),
            )
            if self.strategy_actions:
                row = self._feature_row_at(index)
                mask = orderable_candidate_mask(
                    mask,
                    patterns=self.allowed_trade_patterns,
                    time=self._pattern_times[index],
                    h1_trend=float(self._pattern_h1_trend[index]),
                    atr_m15=float(self._pattern_atr_m15[index]),
                    strategy=self.strategy,
                    feat_row=row,
                    entry_price=float(self._close_arr[index]),
                    min_dist=self._min_sl_distance(row),
                    buffer_pts=self.sl_buffer_pts,
                    max_tp_distance=(
                        float("nan")
                        if self._max_tp_dist is None
                        else float(self._max_tp_dist[index])
                    ),
                    rr_bounds=self.rr_ratio_range,
                    htf=self._target_timeframes,
                    price_increment=_price_increment_for(self),
                )
        cache[1][index] = mask
        return mask.copy()

    def _entry_blocked_at(self, index: int) -> bool:
        """Return whether every new entry is refused at this row, before the policy acts.

        Mirrors the order-time refusals: news/spike guard, open position, first bars, entry cooldown and
        per-session entry cap (trade-setup and strategy actions only).

        Args:
            index: Decision row index.

        Returns:
            True when no candidate can be entered at this row.
        """
        if not self.trade_setup_actions or not 0 <= index < self._n_bars:
            return False
        if index < self.entry_not_before_index:
            return True
        if self._news_spike_blocked(index):
            return True
        # shortcut: the native path resets before the Python episode sets step_idx, so no decision
        # is current and no cooldown, position or session cap can apply; upgrade if the kernel owns these blocks.
        if index != getattr(self, "step_idx", None):
            return False
        # One trade at a time: nothing new until the open one has closed.
        if getattr(self, "position", None) is not None:
            return True
        if not self.strategy_actions:
            return False
        session_id = int(self._session_ids_arr[index]) if self._session_ids_arr is not None else 0
        if self._in_open_blackout(session_id):
            return True
        if self.entry_cooldown_bars > 0 and self.step_idx < self._cooldown_until_bar:
            return True
        if self.max_entries_per_session > 0:
            cap = self._session_cap(session_id)
            return cap > 0 and self._session_entry_counts.get(session_id, 0) >= cap
        return False

    def _session_cap(self, session_id: int) -> int:
        """Return the entry cap of one session.

        Args:
            session_id: Session whose cap is needed.

        Returns:
            The configured cap, or 0 for no cap (off, or a drawn uncapped training session).
        """
        cap = int(self.max_entries_per_session)
        if cap <= 0 or self.uncapped_session_fraction <= 0.0:
            return cap
        if session_id not in self._uncapped_sessions:
            self._uncapped_sessions[session_id] = bool(
                self.np_random.random() < self.uncapped_session_fraction
            )
        return 0 if self._uncapped_sessions[session_id] else cap

    def _entry_budget_features(self) -> tuple[float, float]:
        """Return the share of session entries left and of the cooldown still to run.

        Returns:
            Two values in [0, 1]; no cap reads as 1 left, no cooldown as 0 to run.
        """
        index = min(max(int(self.step_idx), 0), self._n_bars - 1)
        session_id = int(self._session_ids_arr[index]) if self._session_ids_arr is not None else 0
        cap = self._session_cap(session_id)
        used = self._session_entry_counts.get(session_id, 0)
        left = max(cap - used, 0) / cap if cap > 0 else 1.0
        cooldown = 0.0
        if self.entry_rules_active and self.entry_cooldown_bars > 0:
            remaining = self._cooldown_until_bar - int(self.step_idx)
            cooldown = min(max(remaining, 0) / self.entry_cooldown_bars, 1.0)
        return float(left), float(cooldown)

    def _session_seq_start(self, step_idx: int | None = None) -> int:
        """Return the first absolute bar index of the session-scoped ``seq`` window.

        Only bars belonging to the current ``session_id`` are kept (same-day NY context), and the
        window never starts earlier than ``obs_window`` bars before the current step. The exact
        session start is cached across consecutive steps once the true session boundary was reached.

        Args:
            step_idx: Optional bar index override; defaults to ``self.step_idx``.

        Returns:
            Absolute bar index; the window start when session ids are unavailable.
        """
        step = int(self.step_idx if step_idx is None else step_idx)
        window_start = max(0, step - int(self.obs_window))
        session_ids = self._session_ids_arr
        if session_ids is None or not (0 <= step < len(session_ids)):
            return window_start
        sid = int(session_ids[step])
        cache: tuple[Any, int, int, int] | None = getattr(self, "_session_seq_start_cache", None)
        if (
            cache is not None
            and cache[0] is session_ids
            and cache[2] == sid
            and step == cache[1] + 1
        ):
            session_start = cache[3]
            self._session_seq_start_cache = (session_ids, step, sid, session_start)
            return window_start if window_start > session_start else session_start
        i = step
        while i > 0 and int(session_ids[i - 1]) == sid and i > window_start:
            i -= 1
        # Only cache exact session start when we reached the true session boundary
        if i == 0 or int(session_ids[i - 1]) != sid:
            self._session_seq_start_cache = (session_ids, step, sid, i)
        else:
            self._session_seq_start_cache = None
        return i

    def _seq_observation_arrays(
        self, step_idx: int | None = None
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """Build ``(seq, seq_mask)`` observation arrays at ``step_idx``.

        Args:
            step_idx: Optional bar index override; defaults to ``self.step_idx``.

        Returns:
            Padded ``(seq, seq_mask)`` float32 arrays for the observation window.
        """
        index = int(self.step_idx if step_idx is None else step_idx)
        start_idx = self._session_seq_start(index)
        if (self.mtf or self.trade_setup_actions) and self._m1_idx.size:
            seq, _ = _prepare_rolling_window_with_cache(
                self._obs_features_arr,
                start_idx,
                index,
                self.obs_window,
                columns=self._m1_idx,
                include_validity=self.feature_validity_channels,
                cache_key="m1",
                cache=self._m1_prepared_observation_cache,
            )
        elif self.mtf or self.trade_setup_actions:
            seq = self._obs_features_arr[start_idx:index]
            seq = np.zeros((seq.shape[0], 1), dtype=np.float32)
            seq.fill(np.nan)
            seq = prepare_observation_feature_channels(
                seq, include_validity=self.feature_validity_channels
            )
        elif not self._obs_columns:
            seq = self._obs_features_arr[start_idx:index]
            seq = np.full_like(seq, np.nan, dtype=np.float32)
            seq = prepare_observation_feature_channels(
                seq, include_validity=self.feature_validity_channels
            )
        else:
            seq, _ = _prepare_rolling_window_with_cache(
                self._obs_features_arr,
                start_idx,
                index,
                self.obs_window,
                columns=None,
                include_validity=self.feature_validity_channels,
                cache_key="m1",
                cache=self._m1_prepared_observation_cache,
            )
        return pad_observation_window(seq, self.obs_window)

    def _get_observation(self) -> dict[str, np.ndarray[Any, Any]]:
        """Construct the observation dict for the current step.

        ``seq`` is clipped to the current ``session_id`` (same-day NY bars only) and left-padded to
        ``obs_window``. Same-day pre-session features live in the current feature row inside that
        window.

        Returns:
            Mapping from observation key to array.

        Raises:
            ValueError: If the selected account observation schema requires ``normalize_account``
                and it is off.
        """
        seq, seq_mask = self._seq_observation_arrays()

        pos_dir = float(self.position.direction) if self.position is not None else 0.0
        open_pnl = float(self.account.open_pnl) if self.position is not None else 0.0
        unrealised_r = (open_pnl / self.account.equity * 100) if self.account.equity > 0 else 0.0
        dist_to_sl = 0.0
        if self.position is not None and self.position.sl_price is not None:
            dist_to_sl = (
                self.position.entry_price - self.position.sl_price
                if self.position.direction == 1
                else self.position.sl_price - self.position.entry_price
            )

        if 0 <= self.step_idx < self._n_bars:
            current_close = float(self._close_arr[self.step_idx])
        else:
            current_close = 1.0
        trailing_dd = float(self.account.trailing_drawdown_pct())
        exposed_entry_state = (
            self.entry_state_machine.state
            if self.entry_state_observation and self.entry_state_machine is not None
            else None
        )
        if requires_normalized_account_observation(self.observation_schema.version):
            if not self.normalize_account:
                raise ValueError(
                    "the selected account observation schema requires normalize_account=True"
                )
            position = self.position
            position_age_bars = 0.0
            if position is not None and position.entry_timestamp is not None:
                entry_ts_raw = position.entry_timestamp
                ts_cache: tuple[Any, pd.Timestamp] | None = getattr(
                    self, "_entry_timestamp_cache", None
                )
                if ts_cache is not None and ts_cache[0] == entry_ts_raw:
                    entry_time = ts_cache[1]
                else:
                    entry_time = pd.Timestamp(cast(Any, entry_ts_raw))
                    self._entry_timestamp_cache = (entry_ts_raw, entry_time)
                now = self._bar_time(self.step_idx)
                minutes = max(float(self._minutes_per_step), 1.0)
                position_age_bars = max((now - entry_time).total_seconds() / 60.0 / minutes, 0.0)
            account_state = account_state_v2(
                equity=float(self.account.equity),
                initial_balance=float(self.initial_balance),
                position_direction=pos_dir,
                open_pnl=open_pnl,
                planned_risk_usd=float(position.planned_risk_usd or 0.0)
                if position is not None
                else 0.0,
                trailing_drawdown_pct=trailing_dd,
                trailing_drawdown_limit=float(self.guardrails.trailing_dd_limit),
                daily_loss=float(self.account.canonical_daily_loss()),
                daily_loss_limit=float(self.guardrails.daily_limit_for(self.account)),
                loss_from_initial=float(self.account.loss_from_initial()),
                max_loss_limit=float(self.guardrails.max_loss_limit_for(self.account)),
                risk_per_trade_limit=float(self.guardrails.risk_per_trade_limit_for(self.account)),
                current_price=current_close,
                entry_price=float(position.entry_price) if position is not None else 0.0,
                initial_sl_price=(position.sl_initial_price or position.sl_price)
                if position is not None
                else None,
                active_sl_price=position.sl_price if position is not None else None,
                remaining_size=float(position.size) if position is not None else 0.0,
                initial_size=float(position.initial_size or position.size)
                if position is not None
                else 0.0,
                position_age_bars=position_age_bars,
                position_age_scale_bars=self.observation_age_scale_bars,
                tp_hit_mask=int(position.tp_hit_mask) if position is not None else 0,
                tp_prices=(
                    (position.tp1_price, position.tp2_price, position.tp3_price)
                    if position is not None
                    else (None, None, None)
                ),
                sl_mode=position.sl_mode if position is not None else "fixed",
                tp_mode=(
                    "fixed"
                    if position is None or position.tp_mode in {"", "rr"}
                    else position.tp_mode
                ),
                exit_mode=(
                    position.exit_mode
                    if position is not None and position.exit_mode
                    else "structural"
                ),
                entry_state=exposed_entry_state,
            )
        elif self.normalize_account:
            # Rescale so the account vector matches the ~O(1) magnitude of
            # the z-scored seq features. Without this, equity (1e5) and
            # raw open_pnl dwarf the time-series signal.
            account_state = normalized_account_vector(
                equity=float(self.account.equity),
                initial_balance=float(self.initial_balance),
                pos_dir=pos_dir,
                open_pnl=open_pnl,
                dist_to_sl=dist_to_sl,
                trailing_dd=trailing_dd,
                close=current_close,
                entry_state=exposed_entry_state,
            )
        else:
            raw_account = [
                self.account.equity,
                pos_dir,
                open_pnl,
                unrealised_r,
                dist_to_sl,
                float(self.account.trailing_drawdown_pct()),
            ]
            if exposed_entry_state is not None:
                raw_account.extend(entry_state_one_hot(exposed_entry_state))
            account_state = np.asarray(raw_account, dtype=np.float32)

        if self.entry_budget_observation:
            # Before the entry-state tail, matching the observation schema order.
            cut = len(account_state) - (ENTRY_STATE_DIM if exposed_entry_state is not None else 0)
            account_state = np.concatenate(
                [account_state[:cut], self._entry_budget_features(), account_state[cut:]]
            ).astype(np.float32)

        obs: dict[str, np.ndarray[Any, Any]] = {
            "seq": seq,
            "seq_mask": seq_mask,
            "account": account_state,
        }
        if self.regime_observation:
            raw_regime = np.asarray(
                self._obs_features_arr[self.step_idx, self._regime_idx], dtype=np.float32
            )
            obs["regime_mask"] = np.isfinite(raw_regime).astype(np.float32)
            obs["regime"] = np.nan_to_num(raw_regime, nan=0.0, posinf=0.0, neginf=0.0)
        if self.trade_setup_actions:
            mask = self._trade_setup_mask_for_step()
            obs[self._trade_setup_mask_key] = mask
            # The action is judged against what the policy saw: an exit inside the next
            # step can start the cooldown before the action is read.
            self._offered_trade_setup_mask = (int(self.step_idx), mask.copy())
        if bool(getattr(self, "candidate_geometry_actions", False)):
            if bool(getattr(self, "native_candidate_observation", False)):
                from ..native_candidate_bridge import native_candidate_observation

                obs.update(native_candidate_observation(self))
            else:
                from ..candidate_geometry_observation import build_candidate_geometry_observation

                obs.update(build_candidate_geometry_observation(self))
        if self.mtf:
            decision = int(self.step_idx)
            zero_fill = not self.completed_htf_history_enabled
            use_fast_padded = (
                _prepare_closed_window_with_prefix_cache is _DEFAULT_CLOSED_WINDOW_HELPER
            )
            for key, _, seq_key in HTF_BRANCHES:
                length = int(self._mtf_windows.get(key, DEFAULT_HTF_WINDOWS[key]))
                if use_fast_padded:
                    window, mask = _prepare_and_pad_closed_window(
                        self._obs_features_arr,
                        self._htf_starts[key],
                        decision,
                        length,
                        columns=self._htf_idx[key],
                        include_validity=self.feature_validity_channels,
                        cache_key=key,
                        cache=self._htf_prepared_observation_cache,
                        zero_fill=zero_fill,
                    )
                else:
                    values, _ = _prepare_closed_window_with_prefix_cache(
                        self._obs_features_arr,
                        self._htf_starts[key],
                        decision,
                        length,
                        columns=self._htf_idx[key],
                        include_validity=self.feature_validity_channels,
                        cache_key=key,
                        cache=self._htf_prepared_observation_cache,
                        write_current_row_directly=True,
                    )
                    window, mask = pad_observation_window(values, length)
                    if zero_fill:
                        window.fill(0.0)
                        mask.fill(0.0)
                obs[seq_key] = window
                obs[f"mask_{key}"] = mask

        if self.use_vae and self.vae is not None:
            import torch

            latent_dim = int(self.vae.encoder.latent_dim)
            seq_len = int(self.vae.encoder.seq_len)
            n_feat = int(self.vae.encoder.n_features)
            pre_ny_seq: np.ndarray[Any, Any] | None = None

            if self.pre_ny_by_date:
                if self._bundle_arrays is not None:
                    from datetime import date

                    day_key = date.fromordinal(
                        int(self._bundle_arrays["bar_day_ord"][self.step_idx])
                    )
                else:
                    assert self.bars is not None
                    day_key = pd.Timestamp(self.bars.index[self.step_idx]).date()
                pre_ny_seq = self.pre_ny_by_date.get(day_key)
            elif self.pre_ny_data is not None and len(self.pre_ny_data) > 0:
                # A flat pre-NY frame stores each row as a flattened (seq_len * n_features) vector.
                current_idx = min(self.step_idx, len(self.pre_ny_data) - 1)
                flat = np.asarray(self.pre_ny_data.iloc[current_idx].values, dtype=np.float32)
                flat = sanitize_observation_values(flat)
                if flat.size == seq_len * n_feat:
                    pre_ny_seq = flat.reshape(seq_len, n_feat)
                elif flat.ndim == 2:
                    pre_ny_seq = flat.astype(np.float32, copy=False)

            if pre_ny_seq is None:
                vae_z = np.zeros(latent_dim, dtype=np.float32)
            else:
                pre_ny_seq = sanitize_observation_values(pre_ny_seq)
                if pre_ny_seq.shape != (seq_len, n_feat):
                    fixed = np.zeros((seq_len, n_feat), dtype=np.float32)
                    t = min(seq_len, pre_ny_seq.shape[0])
                    f = min(n_feat, pre_ny_seq.shape[1] if pre_ny_seq.ndim == 2 else n_feat)
                    if pre_ny_seq.ndim == 1:
                        pre_ny_seq = pre_ny_seq.reshape(-1, n_feat)[:t, :f]
                    fixed[-t:, :f] = pre_ny_seq[-t:, :f]
                    pre_ny_seq = fixed
                pre_ny_tensor = torch.from_numpy(pre_ny_seq).unsqueeze(0).float()
                vae_device = next(self.vae.parameters()).device
                pre_ny_tensor = pre_ny_tensor.to(vae_device)
                with torch.no_grad():
                    mu, _ = self.vae.encode(pre_ny_tensor)
                vae_z = mu.detach().cpu().numpy().astype(np.float32).reshape(-1)

            obs["vae_z"] = vae_z

        return obs
