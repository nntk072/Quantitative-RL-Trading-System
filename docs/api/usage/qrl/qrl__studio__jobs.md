# QRL Studio & CLI · `studio.jobs`

This page contains 10 public callable records owned by `qrl.studio.jobs`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `StudioJob`

**Kind:** class · **Status:** stable · **Owner:** `qrl.studio.jobs`

**Purpose:** State and bounded log output for one Studio-managed background command.

**Exact API:** {py:obj}`qrl.studio.jobs.StudioJob` · **Source:** [qrl/studio/jobs.py:50](../../../../qrl/studio/jobs.py#L50)

**Observed usage:**

1. [test fixture: `test_worker_observation_uses_process_handles`](../../../../tests/unit/qrl/test_studio_jobs.py#L32)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        from types import SimpleNamespace

        with TemporaryDirectory() as directory:
            manager = StudioJobManager(Path(directory))
            for name in ("live", "exited", "recovered"):
                manager._jobs[name] = StudioJob(
                    job_id=name, kind="train", command=[], status="running"
                )
            manager._processes["live"] = SimpleNamespace(pid=123, poll=lambda: None)  # type: ignore[assignment]
            manager._processes["exited"] = SimpleNamespace(pid=124, poll=lambda: 1)  # type: ignore[assignment]
            snapshots = {job["job_id"]: job["worker_process"] for job in manager.list_jobs()}
            self.assertEqual(snapshots["live"], {"status": "running", "pid": 123})
            self.assertEqual(snapshots["exited"]["status"], "exited")
# … caller assertions omitted …
```

2. [test fixture: `test_completion_requires_evidence`](../../../../tests/unit/qrl/test_studio_jobs.py#L80)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                ("doctor", "failure detail\n", 2, "failed"),
                ("train", "started\n", 0, "incomplete"),
                ("evaluate", "started\n", 0, "incomplete"),
            ):
                with self.subTest(kind=kind, output=output, code=code):
                    job = StudioJob(job_id="test", kind=kind, command=["fake"])
                    with patch(
                        "qrl.studio.jobs.subprocess.Popen", return_value=FakeProcess(output, code)
                    ) as popen:
                        manager._run_job(job)
                    popen.assert_called_once()
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/engineering`
- Generated package reference: {doc}`../../generated/qrl/index`

## `StudioJobManager`

**Kind:** class · **Status:** stable · **Owner:** `qrl.studio.jobs`

**Purpose:** Thread-safe registry for background subprocesses launched by QRL Studio.

**Exact API:** {py:obj}`qrl.studio.jobs.StudioJobManager` · **Source:** [qrl/studio/jobs.py:241](../../../../qrl/studio/jobs.py#L241)

**Observed usage:**

1. [test fixture: `test_worker_observation_uses_process_handles`](../../../../tests/unit/qrl/test_studio_jobs.py#L30)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    def test_worker_observation_uses_process_handles(self) -> None:
        from types import SimpleNamespace

        with TemporaryDirectory() as directory:
            manager = StudioJobManager(Path(directory))
            for name in ("live", "exited", "recovered"):
                manager._jobs[name] = StudioJob(
                    job_id=name, kind="train", command=[], status="running"
                )
            manager._processes["live"] = SimpleNamespace(pid=123, poll=lambda: None)  # type: ignore[assignment]
# … caller assertions omitted …
```

2. [test fixture: `test_launch_requires_new_outputs_for_research_jobs`](../../../../tests/unit/qrl/test_studio_jobs.py#L61)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_launch_requires_new_outputs_for_research_jobs(self) -> None:
    with TemporaryDirectory() as root:
        manager = StudioJobManager(Path(root))
        with self.assertRaises(InvariantViolationError):
            manager.launch("train")
        existing = Path(root) / "existing.json"
        existing.write_text("{}")
        with self.assertRaises(InvariantViolationError):
            manager.launch("evaluate", required_outputs=[existing])
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/engineering`
- Generated package reference: {doc}`../../generated/qrl/index`

## `StudioJob.to_dict`

**Kind:** method · **Status:** stable · **Owner:** `qrl.studio.jobs`

**Purpose:** Serialize job metadata (and optionally log lines) to JSON.

**Exact API:** {py:obj}`qrl.studio.jobs.StudioJob.to_dict` · **Source:** [qrl/studio/jobs.py:68](../../../../qrl/studio/jobs.py#L68)

**Inputs and outputs:**

- **Args:**

  ```text
  include_logs: Whether to include captured stdout/stderr lines.
  ```

- **Returns:**

  ```text
  JSON-compatible dictionary describing the job.
  ```

**Observed usage:**

1. [production caller: `_persist`](../../../../qrl/studio/jobs.py#L281)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _persist(self, job: StudioJob) -> None:
    write_json_atomic(
        self._receipt_path(job.job_id),
        {"schema": "studio-job-v1", **job.to_dict(include_logs=True)},
        default=None,
        new_file_mode=0o600,
    )
```

2. [production caller: `list_jobs`](../../../../qrl/studio/jobs.py#L614)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                state = (
                    "unverified" if proc is None else "running" if proc.poll() is None else "exited"
                )
                snapshots.append(
                    {
                        **job.to_dict(include_logs=False),
                        "worker_process": {
                            "status": state,
                            "pid": proc.pid if proc is not None else None,
                        },
                        "worker_gpu_sample": monitor.latest()
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/engineering`
- Generated package reference: {doc}`../../generated/qrl/index`

## `StudioJobManager.cancel_job`

**Kind:** method · **Status:** stable · **Owner:** `qrl.studio.jobs`

**Purpose:** Terminate a running job if present.

**Exact API:** {py:obj}`qrl.studio.jobs.StudioJobManager.cancel_job` · **Source:** [qrl/studio/jobs.py:644](../../../../qrl/studio/jobs.py#L644)

**Inputs and outputs:**

- **Args:**

  ```text
  job_id: Job identifier to cancel.
  ```

- **Returns:**

  ```text
  ``True`` if the job existed and cancellation was initiated.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = StudioJobManager(...)
result = instance.cancel_job(job_id=...)
```

**Lifecycle context:** This callable participates in `StudioJobManager`: Thread-safe registry for background subprocesses launched by QRL Studio. Related public lifecycle methods: {py:obj}`qrl.studio.jobs.StudioJobManager.launch`, {py:obj}`qrl.studio.jobs.StudioJobManager.validate_admitted`, {py:obj}`qrl.studio.jobs.StudioJobManager.launch_registered`, {py:obj}`qrl.studio.jobs.StudioJobManager.list_jobs`, {py:obj}`qrl.studio.jobs.StudioJobManager.get_job`, {py:obj}`qrl.studio.jobs.StudioJobManager.cancel_job`, {py:obj}`qrl.studio.jobs.StudioJobManager.parse_job_metrics`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/engineering`
- Generated package reference: {doc}`../../generated/qrl/index`

## `StudioJobManager.get_job`

**Kind:** method · **Status:** stable · **Owner:** `qrl.studio.jobs`

**Purpose:** Return full job metadata and captured log lines for ``job_id``.

**Exact API:** {py:obj}`qrl.studio.jobs.StudioJobManager.get_job` · **Source:** [qrl/studio/jobs.py:626](../../../../qrl/studio/jobs.py#L626)

**Inputs and outputs:**

- **Args:**

  ```text
  job_id: Job identifier returned by :meth:`launch`.
  ```

- **Returns:**

  ```text
  Serialized job dictionary with logs, or ``None`` if unknown.
  ```

**Observed usage:**

1. [test fixture: `test_receipt_precedes_dispatch_and_request_deduplicates`](../../../../tests/unit/qrl/test_studio_jobs.py#L119)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_receipt_precedes_dispatch_and_request_deduplicates(self) -> None:
    with TemporaryDirectory() as root:
        manager = StudioJobManager(Path(root), max_jobs=1)
        with patch("qrl.studio.jobs.Thread") as thread:
            first = manager.launch("doctor", request_id="request-1")
            receipt = Path(root) / "logs" / "studio" / "jobs" / f"{first.job_id}.json"
            self.assertTrue(receipt.is_file())
            second = manager.launch("doctor", request_id="request-1")
            self.assertEqual(first.job_id, second.job_id)
            with self.assertRaises(InvariantViolationError):
                manager.launch("config_validate", request_id="request-1")
            manager.launch("doctor", request_id="request-2")
            self.assertIsNotNone(manager.get_job(first.job_id))
            self.assertEqual(thread.return_value.start.call_count, 2)
```

2. [test fixture: `test_restart_never_replays_pending_dispatch`](../../../../tests/unit/qrl/test_studio_jobs.py#L130)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            with patch("qrl.studio.jobs.Thread"):
                job = manager.launch("doctor", request_id="request-1")
            with patch("qrl.studio.jobs.subprocess.Popen") as popen:
                recovered = StudioJobManager(Path(root))
                self.assertIn(
                    require_present(recovered.get_job(job.job_id), "fixture value is required")[
                        "status"
                    ],
                    {"unknown", "interrupted"},
                )
                self.assertEqual(
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/engineering`
- Generated package reference: {doc}`../../generated/qrl/index`

## `StudioJobManager.launch`

**Kind:** method · **Status:** stable · **Owner:** `qrl.studio.jobs`

**Purpose:** Validate and launch an allow-listed background job.

**Exact API:** {py:obj}`qrl.studio.jobs.StudioJobManager.launch` · **Source:** [qrl/studio/jobs.py:342](../../../../qrl/studio/jobs.py#L342)

**Inputs and outputs:**

- **Args:**

  ```text
  kind: Curated job identifier.
  args: Optional CLI arguments forwarded without a shell.
  required_outputs: New files that must exist for a training or evaluation result.
  request_id: Optional stable request key for idempotent submission.
  ```

- **Returns:**

  ```text
  Newly registered :class:`StudioJob`.
  ```

**Observed usage:**

1. [test fixture: `test_launch_requires_new_outputs_for_research_jobs`](../../../../tests/unit/qrl/test_studio_jobs.py#L63)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_launch_requires_new_outputs_for_research_jobs(self) -> None:
    with TemporaryDirectory() as root:
        manager = StudioJobManager(Path(root))
        with self.assertRaises(InvariantViolationError):
            manager.launch("train")
        existing = Path(root) / "existing.json"
        existing.write_text("{}")
        with self.assertRaises(InvariantViolationError):
            manager.launch("evaluate", required_outputs=[existing])
```

2. [test fixture: `test_receipt_precedes_dispatch_and_request_deduplicates`](../../../../tests/unit/qrl/test_studio_jobs.py#L111)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_receipt_precedes_dispatch_and_request_deduplicates(self) -> None:
    with TemporaryDirectory() as root:
        manager = StudioJobManager(Path(root), max_jobs=1)
        with patch("qrl.studio.jobs.Thread") as thread:
            first = manager.launch("doctor", request_id="request-1")
            receipt = Path(root) / "logs" / "studio" / "jobs" / f"{first.job_id}.json"
            self.assertTrue(receipt.is_file())
            second = manager.launch("doctor", request_id="request-1")
            self.assertEqual(first.job_id, second.job_id)
            with self.assertRaises(InvariantViolationError):
                manager.launch("config_validate", request_id="request-1")
            manager.launch("doctor", request_id="request-2")
            self.assertIsNotNone(manager.get_job(first.job_id))
            self.assertEqual(thread.return_value.start.call_count, 2)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/engineering`
- Generated package reference: {doc}`../../generated/qrl/index`

## `StudioJobManager.launch_registered`

**Kind:** method · **Status:** stable · **Owner:** `qrl.studio.jobs`

**Purpose:** Resolve the operator registration again immediately before dispatch.

**Exact API:** {py:obj}`qrl.studio.jobs.StudioJobManager.launch_registered` · **Source:** [qrl/studio/jobs.py:395](../../../../qrl/studio/jobs.py#L395)

**Inputs and outputs:**

- **Args:**

  ```text
  request: Registered action, study and revision identifiers.
  preview_id: Digest returned by the previously reviewed preview.
  request_id: Idempotency key required for an admitted dispatch.
  ```

- **Returns:**

  ```text
  Existing or newly registered job for the request.
  ```

**Observed usage:**

1. [test fixture: `test_admitted_draft_binds_command_receipt_and_deduplicates`](../../../../tests/unit/qrl/test_studio_jobs.py#L278)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                    return_value=(job, "a" * 64, "c" * 64),
                ) as resolver,
                patch("qrl.studio.jobs.Thread") as thread,
            ):
                with self.assertRaises(InvariantViolationError):
                    manager.launch_registered(selector, preview_id="changed", request_id="r")
                first = manager.launch_registered(selector, preview_id=preview, request_id="r")
                second = manager.launch_registered(selector, preview_id=preview, request_id="r")
                self.assertEqual(first.job_id, second.job_id)
                self.assertEqual(resolver.call_count, 3)
                thread.return_value.start.assert_called_once()
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/engineering`
- Generated package reference: {doc}`../../generated/qrl/index`

## `StudioJobManager.list_jobs`

**Kind:** method · **Status:** stable · **Owner:** `qrl.studio.jobs`

**Purpose:** Return metadata snapshots for all retained jobs, newest first.

**Exact API:** {py:obj}`qrl.studio.jobs.StudioJobManager.list_jobs` · **Source:** [qrl/studio/jobs.py:598](../../../../qrl/studio/jobs.py#L598)

**Inputs and outputs:**

- **Returns:**

  ```text
  List of serialized job metadata dictionaries.
  ```

**Observed usage:**

1. [test fixture: `test_worker_observation_uses_process_handles`](../../../../tests/unit/qrl/test_studio_jobs.py#L37)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                manager._jobs[name] = StudioJob(
                    job_id=name, kind="train", command=[], status="running"
                )
            manager._processes["live"] = SimpleNamespace(pid=123, poll=lambda: None)  # type: ignore[assignment]
            manager._processes["exited"] = SimpleNamespace(pid=124, poll=lambda: 1)  # type: ignore[assignment]
            snapshots = {job["job_id"]: job["worker_process"] for job in manager.list_jobs()}
            self.assertEqual(snapshots["live"], {"status": "running", "pid": 123})
            self.assertEqual(snapshots["exited"]["status"], "exited")
            self.assertEqual(snapshots["recovered"], {"status": "unverified", "pid": None})
```

2. [test fixture: `output`](../../../../tests/unit/qrl/test_studio_resource_monitor.py#L70)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def output() -> Iterator[str]:
    gpu, _ = _job_measurements(root, manager.list_jobs())
    self.assertEqual(gpu, observation)
    yield "done\n"
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/engineering`
- Generated package reference: {doc}`../../generated/qrl/index`

## `StudioJobManager.parse_job_metrics`

**Kind:** method · **Status:** stable · **Owner:** `qrl.studio.jobs`

**Purpose:** Extract numeric training curves from captured job logs for live plotting.

**Exact API:** {py:obj}`qrl.studio.jobs.StudioJobManager.parse_job_metrics` · **Source:** [qrl/studio/jobs.py:672](../../../../qrl/studio/jobs.py#L672)

**Inputs and outputs:**

- **Args:**

  ```text
  job_id: Job identifier returned by :meth:`launch`.
  ```

- **Returns:**

  ```text
  Dictionary with ``points`` list and latest status, or ``None`` if unknown.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = StudioJobManager(...)
result = instance.parse_job_metrics(job_id=...)
```

**Lifecycle context:** This callable participates in `StudioJobManager`: Thread-safe registry for background subprocesses launched by QRL Studio. Related public lifecycle methods: {py:obj}`qrl.studio.jobs.StudioJobManager.launch`, {py:obj}`qrl.studio.jobs.StudioJobManager.validate_admitted`, {py:obj}`qrl.studio.jobs.StudioJobManager.launch_registered`, {py:obj}`qrl.studio.jobs.StudioJobManager.list_jobs`, {py:obj}`qrl.studio.jobs.StudioJobManager.get_job`, {py:obj}`qrl.studio.jobs.StudioJobManager.cancel_job`, {py:obj}`qrl.studio.jobs.StudioJobManager.parse_job_metrics`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/engineering`
- Generated package reference: {doc}`../../generated/qrl/index`

## `StudioJobManager.validate_admitted`

**Kind:** method · **Status:** stable · **Owner:** `qrl.studio.jobs`

**Purpose:** Validate a provider's receipt without starting a process.

**Exact API:** {py:obj}`qrl.studio.jobs.StudioJobManager.validate_admitted` · **Source:** [qrl/studio/jobs.py:367](../../../../qrl/studio/jobs.py#L367)

**Inputs and outputs:**

- **Args:**

  ```text
  job: Resolved command and admission receipt.
  draft_sha256: Digest of the draft requested by the caller.
  config_sha256: Digest of the resolved configuration for that draft.
  ```

**Observed usage:**

1. [production caller: `launch_registered`](../../../../qrl/studio/jobs.py#L411)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
        from .admission import resolve_registered_action

        job, draft_hash, config_hash = resolve_registered_action(self._repo_root, request)
        self.validate_admitted(job, draft_sha256=draft_hash, config_sha256=config_hash)
        require(preview_id == admission_preview_id(job), "registered preview changed")
        require(bool(request_id), "admitted jobs require an idempotency key")
        return self._launch(
            job.kind,
            job.args,
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/engineering`
- Generated package reference: {doc}`../../generated/qrl/index`
