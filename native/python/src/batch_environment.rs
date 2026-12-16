//! Python binding for the batched native environment (BATCHED-ENVIRONMENT, offline core).
//!
//! Conversions, error mapping and the GIL release only. The semantics live in
//! `qrl_environment::batch`. Outputs are columnar dicts of lists aligned with the row order of the
//! call; rows without an observation carry zeros and a status code.

use std::sync::Arc;

use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use qrl_domain::Side;
use qrl_environment::batch::{
    decode_action, reason_code, reset_status_code, RowDiagnostics, StepOutcome, ACTION_WIDTH,
};
use qrl_environment::{
    Action, BatchEnvironment, Dataset, EnvError, EnvSpec, Observation, Snapshot,
    ENVIRONMENT_SEMANTICS_VERSION,
};

use crate::environment::{
    breach_name, flatten_features, ledger_dict, parse_bar, parse_diagnostics, parse_exit_layer,
    parse_spec,
};

fn to_py_err(error: EnvError) -> PyErr {
    match error {
        EnvError::NotReady(_)
        | EnvError::Truncated
        | EnvError::Terminated
        | EnvError::BreachNotModelled
        | EnvError::WorkerPanicked(_) => PyRuntimeError::new_err(error.to_string()),
        _ => PyValueError::new_err(error.to_string()),
    }
}

pub(crate) fn encode_action(action: &Action) -> [f64; ACTION_WIDTH] {
    match action {
        Action::Hold => [0.0; ACTION_WIDTH],
        Action::Enter {
            side,
            lots,
            stop_ticks,
            target_ticks,
        } => {
            let code = match side {
                Side::Buy => 1.0,
                Side::Sell => 2.0,
            };
            [code, *lots as f64, *stop_ticks as f64, *target_ticks as f64]
        }
        // Sized entries are not batch rows yet: intent code 3 is outside the decoder's codes, so a
        // batch refuses it. The encoding keeps the risk input in the lots slot for diagnostics only.
        Action::EnterSized {
            risk_input,
            stop_ticks,
            target_ticks,
            ..
        } => [3.0, *risk_input, *stop_ticks as f64, *target_ticks as f64],
        // Decided policy actions are not batch rows yet: intent code 4 is outside the decoder's codes, so a
        // batch refuses it. The payload keeps the categorical index for diagnostics only.
        Action::Decided { index, .. } => [4.0, f64::from(*index), 0.0, 0.0],
        // Trade-setup actions are not batch rows (intent code 5 is outside the decoder's codes).
        Action::TradeSetup { raw } => [5.0, raw.as_slice().len() as f64, 0.0, 0.0],
        // Strategy actions are not batch rows (intent code 6 is outside the decoder's codes).
        Action::Strategy { .. } => [6.0, 0.0, 0.0, 0.0],
    }
}

/// One sparse diagnostics record: the row, its reward components and its ledger delta.
fn diagnostics_dict<'py>(py: Python<'py>, entry: &RowDiagnostics) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("row", entry.row)?;
    let parts = PyDict::new(py);
    for (name, value) in &entry.reward_parts {
        parts.set_item(*name, *value)?;
    }
    dict.set_item("reward_parts", parts)?;
    let delta = entry
        .ledger_delta
        .iter()
        .map(|item| ledger_dict(py, item))
        .collect::<PyResult<Vec<_>>>()?;
    dict.set_item("ledger_delta", delta)?;
    Ok(dict)
}

/// Columns of observations, one row per entry of the call. Rows without an observation hold zeros
/// and `decision_index == -1`.
struct ObservationColumns {
    status: Vec<u32>,
    reason: Vec<u32>,
    decision_index: Vec<i64>,
    seq: Vec<f64>,
    seq_mask: Vec<f64>,
    account: Vec<f64>,
}

impl ObservationColumns {
    fn with_capacity(
        rows: usize,
        seq_width: usize,
        mask_width: usize,
        account_width: usize,
    ) -> Self {
        Self {
            status: Vec::with_capacity(rows),
            reason: Vec::with_capacity(rows),
            decision_index: Vec::with_capacity(rows),
            seq: Vec::with_capacity(rows * seq_width),
            seq_mask: Vec::with_capacity(rows * mask_width),
            account: Vec::with_capacity(rows * account_width),
        }
    }

    fn push_empty(&mut self, spec: &EnvSpec, account_width: usize, status: u8, reason: u8) {
        self.status.push(u32::from(status));
        self.reason.push(u32::from(reason));
        self.decision_index.push(-1);
        let seq_width = spec.obs_window * spec.observed_width();
        self.seq.resize(self.seq.len() + seq_width, 0.0);
        self.seq_mask
            .resize(self.seq_mask.len() + spec.obs_window, 0.0);
        self.account.resize(self.account.len() + account_width, 0.0);
    }

    fn push_observation(&mut self, observation: &Observation, status: u8) {
        self.status.push(u32::from(status));
        self.reason.push(0);
        self.decision_index.push(observation.decision_index as i64);
        self.seq.extend_from_slice(&observation.seq);
        self.seq_mask.extend_from_slice(&observation.seq_mask);
        self.account.extend_from_slice(&observation.account);
    }

    /// Builds the result dict. Observation matrices are NumPy arrays of shape `(rows, width)`
    /// created directly from pre-packed flat buffers without intermediate per-row allocations.
    fn into_dict<'py>(
        self,
        py: Python<'py>,
        seq_width: usize,
        mask_width: usize,
        account_width: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let rows = self.status.len();
        let dict = PyDict::new(py);
        dict.set_item("status", self.status)?;
        dict.set_item("reason", self.reason)?;
        dict.set_item("decision_index", self.decision_index)?;
        dict.set_item(
            "seq",
            PyArray1::from_vec(py, self.seq).reshape((rows, seq_width))?,
        )?;
        dict.set_item(
            "seq_mask",
            PyArray1::from_vec(py, self.seq_mask).reshape((rows, mask_width))?,
        )?;
        dict.set_item(
            "account",
            PyArray1::from_vec(py, self.account).reshape((rows, account_width))?,
        )?;
        Ok(dict)
    }
}

pub(crate) fn parse_snapshot(dict: &Bound<'_, PyDict>) -> PyResult<Snapshot> {
    let version: String = required(dict, "semantics_version")?;
    if version != ENVIRONMENT_SEMANTICS_VERSION {
        return Err(PyValueError::new_err(format!(
            "snapshot semantics version {version:?} differs from {ENVIRONMENT_SEMANTICS_VERSION:?}"
        )));
    }
    let rows: Vec<Vec<f64>> = required(dict, "actions")?;
    let actions = rows
        .iter()
        .map(|row| decode_action(row).map_err(to_py_err))
        .collect::<PyResult<Vec<Action>>>()?;
    Ok(Snapshot {
        semantics_version: ENVIRONMENT_SEMANTICS_VERSION,
        spec_digest: required(dict, "spec_digest")?,
        dataset_digest: required(dict, "dataset_digest")?,
        seed: required(dict, "seed")?,
        actions,
        decision_index: required(dict, "decision_index")?,
        trajectory_digest: required(dict, "trajectory_digest")?,
    })
}

fn required<'py, T>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<T>
where
    T: for<'a> FromPyObject<'a, 'py>,
{
    match dict.get_item(key)? {
        Some(value) => value.extract::<T>().map_err(Into::into),
        None => Err(PyValueError::new_err(format!("missing key {key}"))),
    }
}

pub(crate) fn snapshot_dict<'py>(
    py: Python<'py>,
    snapshot: &Snapshot,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("semantics_version", snapshot.semantics_version)?;
    dict.set_item("spec_digest", snapshot.spec_digest)?;
    dict.set_item("dataset_digest", snapshot.dataset_digest)?;
    dict.set_item("seed", snapshot.seed)?;
    let rows: Vec<[f64; ACTION_WIDTH]> = snapshot.actions.iter().map(encode_action).collect();
    dict.set_item("actions", rows)?;
    dict.set_item("decision_index", snapshot.decision_index)?;
    dict.set_item("trajectory_digest", snapshot.trajectory_digest)?;
    Ok(dict)
}

/// A batch of independent native trading environments over one shared dataset.
///
/// Row `i` is environment `i`. Actions are flat row-major lists of `size * 4` values
/// `[intent, lots, stop_ticks, target_ticks]` with intent 0 hold, 1 buy and 2 sell. Status codes:
/// 0 idle, 1 stepped or reset, 2 refused (environment unchanged), 3 failed (environment closed).
/// Reason codes: 0 none, 1 not ready or closed, 2 truncated, 3 invalid action, 4 breach not
/// modelled, 5 execution error, 6 other, 7 terminated by a breach, 8 worker panic (the row failed
/// and its environment is closed; the other rows are unaffected).
#[pyclass(name = "BatchTradingEnvironment", module = "qrl_native", unsendable)]
pub struct PyBatchTradingEnvironment {
    inner: BatchEnvironment,
}

#[pymethods]
impl PyBatchTradingEnvironment {
    #[new]
    #[pyo3(signature = (spec, bars, features, count, threads, session_ids=None, diagnostics="full", day_ids=None))]
    #[allow(clippy::too_many_arguments)] // Python constructor keywords are the API; grouping them would change it.
    fn new(
        spec: &Bound<'_, PyDict>,
        bars: &Bound<'_, PyList>,
        features: Vec<Vec<Option<f64>>>,
        count: usize,
        threads: usize,
        session_ids: Option<Vec<i64>>,
        diagnostics: &str,
        day_ids: Option<Vec<i64>>,
    ) -> PyResult<Self> {
        let entry_state_visibility = spec
            .get_item("entry_state_visibility")?
            .map(|value| value.extract::<bool>())
            .transpose()?
            .unwrap_or(false);
        let spec = parse_spec(spec)?;
        let level = parse_diagnostics(diagnostics)?;
        let bars = bars
            .iter()
            .map(|item| parse_bar(item.cast::<PyDict>()?))
            .collect::<PyResult<Vec<_>>>()?;
        let flat = flatten_features(features);
        let mut dataset =
            Dataset::new(bars, flat, spec.feature_width, session_ids).map_err(to_py_err)?;
        if let Some(ids) = day_ids {
            dataset = dataset.with_day_ids(ids).map_err(to_py_err)?;
        }
        let mut inner =
            BatchEnvironment::new(spec, Arc::new(dataset), count, threads).map_err(to_py_err)?;
        inner.set_entry_state_visibility(entry_state_visibility);
        inner.set_diagnostics(level);
        Ok(Self { inner })
    }

    /// Number of environments in the batch.
    #[getter]
    fn size(&self) -> usize {
        self.inner.len()
    }

    /// Number of worker threads of the batch pool.
    #[getter]
    fn threads(&self) -> usize {
        self.inner.threads()
    }

    /// Starts an episode in each selected environment. Returns columns in the order of `indices`.
    fn reset<'py>(
        &mut self,
        py: Python<'py>,
        indices: Vec<usize>,
        seeds: Vec<u64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let outcomes = py
            .detach(|| self.inner.reset(&indices, &seeds))
            .map_err(to_py_err)?;
        let spec = *self.inner.spec();
        let account_width = self.inner.account_width();
        let seq_width = spec.obs_window * spec.observed_width();
        let mut columns = ObservationColumns::with_capacity(
            outcomes.len(),
            seq_width,
            spec.obs_window,
            account_width,
        );
        for outcome in &outcomes {
            match outcome {
                Ok(observation) => columns.push_observation(observation, 1),
                Err(error) => {
                    columns.push_empty(
                        &spec,
                        account_width,
                        reset_status_code(error),
                        reason_code(error),
                    );
                }
            }
        }
        columns.into_dict(
            py,
            spec.obs_window * spec.observed_width(),
            spec.obs_window,
            account_width,
        )
    }

    /// Applies one action per row to the rows selected by `active`. Malformed batches raise and
    /// change nothing. Returns per-row status, reason, reward, flags, equity, decision index and
    /// observations. `detail` selects the rows whose reward components and ledger entries are
    /// returned in `diagnostics` (sparse: one dict per selected row that stepped, in row order).
    #[pyo3(signature = (actions, active, detail=None))]
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: Vec<f64>,
        active: Vec<bool>,
        detail: Option<Vec<bool>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let detail = detail.unwrap_or_else(|| vec![false; self.inner.len()]);
        let step = py
            .detach(|| self.inner.step_detailed(&actions, &active, &detail))
            .map_err(to_py_err)?;
        let outcomes = step.outcomes;
        let spec = *self.inner.spec();
        let account_width = self.inner.account_width();
        let seq_width = spec.obs_window * spec.observed_width();
        let rows = outcomes.len();
        let mut columns =
            ObservationColumns::with_capacity(rows, seq_width, spec.obs_window, account_width);
        let mut reward = Vec::with_capacity(rows);
        let mut terminated = Vec::with_capacity(rows);
        let mut truncated = Vec::with_capacity(rows);
        let mut equity_cents = Vec::with_capacity(rows);
        let mut breach: Vec<Option<&'static str>> = Vec::with_capacity(rows);
        for outcome in &outcomes {
            match outcome {
                StepOutcome::Idle => {
                    columns.push_empty(&spec, account_width, outcome.status_code(), 0);
                    reward.push(0.0);
                    terminated.push(false);
                    truncated.push(false);
                    equity_cents.push(0_i64);
                    breach.push(None);
                }
                StepOutcome::Stepped(transition) => {
                    columns.push_observation(&transition.observation, outcome.status_code());
                    reward.push(transition.reward);
                    terminated.push(transition.terminated);
                    truncated.push(transition.truncated);
                    equity_cents.push(transition.equity_cents);
                    breach.push(breach_name(transition.breach));
                }
                StepOutcome::Refused(error) | StepOutcome::Failed(error) => {
                    columns.push_empty(
                        &spec,
                        account_width,
                        outcome.status_code(),
                        reason_code(error),
                    );
                    reward.push(0.0);
                    terminated.push(false);
                    truncated.push(false);
                    equity_cents.push(0_i64);
                    breach.push(None);
                }
            }
        }
        let dict = columns.into_dict(
            py,
            spec.obs_window * spec.observed_width(),
            spec.obs_window,
            account_width,
        )?;
        dict.set_item("reward", reward)?;
        dict.set_item("terminated", terminated)?;
        dict.set_item("truncated", truncated)?;
        dict.set_item("equity_cents", equity_cents)?;
        dict.set_item("breach", breach)?;
        let diagnostics = step
            .diagnostics
            .iter()
            .map(|entry| diagnostics_dict(py, entry))
            .collect::<PyResult<Vec<_>>>()?;
        dict.set_item("diagnostics", diagnostics)?;
        Ok(dict)
    }

    /// Captures a replay recipe of each selected environment. Fails as a whole.
    fn snapshot<'py>(
        &self,
        py: Python<'py>,
        indices: Vec<usize>,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .snapshot(&indices)
            .map_err(to_py_err)?
            .iter()
            .map(|snapshot| snapshot_dict(py, snapshot))
            .collect()
    }

    /// Replays snapshots into the selected environments. Fails as a whole, changing nothing.
    fn restore(
        &mut self,
        py: Python<'_>,
        indices: Vec<usize>,
        snapshots: &Bound<'_, PyList>,
    ) -> PyResult<()> {
        let snapshots = snapshots
            .iter()
            .map(|item| parse_snapshot(item.cast::<PyDict>()?))
            .collect::<PyResult<Vec<Snapshot>>>()?;
        py.detach(|| self.inner.restore(&indices, &snapshots))
            .map_err(to_py_err)
    }

    /// Returns the ledger entries not yet drained, each with its environment index.
    fn drain_events<'py>(&mut self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .drain_events()
            .iter()
            .map(|(index, entry)| {
                let dict = ledger_dict(py, entry)?;
                dict.set_item("env_index", *index)?;
                Ok(dict)
            })
            .collect()
    }

    /// Attaches the quote ticks to every row before the first reset. Keys as in `TradingEnvironment.attach_ticks`.
    fn attach_ticks(&mut self, ts_ns: Vec<i64>, bid: Vec<f64>, ask: Vec<f64>) -> PyResult<()> {
        self.inner
            .set_tick_series(qrl_environment::dataset::TickSeries { ts_ns, bid, ask })
            .map_err(to_py_err)
    }

    /// Sets the exit layer of every environment in the batch. Keys as in `TradingEnvironment.set_exit_layer`.
    fn set_exit_layer(&mut self, layer: &Bound<'_, PyDict>) -> PyResult<()> {
        let layer = parse_exit_layer(layer)?;
        self.inner.set_exit_layer(layer).map_err(to_py_err)
    }

    /// Ends every environment. Resets, steps and snapshots are refused afterwards; drained events
    /// remain available.
    fn close(&mut self) {
        self.inner.close();
    }
}
