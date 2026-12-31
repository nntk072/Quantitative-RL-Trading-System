# QRL Studio & CLI · `studio.server`

This page contains 4 public callable records owned by `qrl.studio.server`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `StudioState`

**Kind:** class · **Status:** stable · **Owner:** `qrl.studio.server`

**Purpose:** Shared runtime state backing one QRL Studio HTTP server instance.

**Exact API:** {py:obj}`qrl.studio.server.StudioState` · **Source:** [qrl/studio/server.py:156](../../../../qrl/studio/server.py#L156)

**Observed usage:**

1. [test fixture: `test_registered_http_preview_submit_and_retry`](../../../../tests/unit/qrl/test_studio_admission.py#L356)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                return_value={"studies": [{"id": "study", "type": "empirical"}]},
            ),
            patch("training.configuration.survival_gate.validate_portfolio_gate"),
            patch("qrl.studio.jobs.Thread") as worker,
        ):
            server = serve_studio(StudioState(repo_root=self.root), host="127.0.0.1", port=0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            def post(route: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                req = urllib.request.Request(
# … caller assertions omitted …
```

2. [test fixture: `assert_http_dispatch`](../../../../tests/unit/qrl/test_studio_admission.py#L508)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    def assert_http_dispatch(self, route: str) -> None:
        server = serve_studio(StudioState(repo_root=self.root), host="127.0.0.1", port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def post(path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            req = urllib.request.Request(
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/engineering`
- Generated package reference: {doc}`../../generated/qrl/index`

## `main`

**Kind:** function · **Status:** stable · **Owner:** `qrl.studio.server`

**Purpose:** Launch the QRL Studio localhost server from the CLI.

**Exact API:** {py:obj}`qrl.studio.server.main` · **Source:** [qrl/studio/server.py:3981](../../../../qrl/studio/server.py#L3981)

**Inputs and outputs:**

- **Args:**

  ```text
  argv: Optional CLI argument list; defaults to ``sys.argv[1:]``.
  ```

- **Returns:**

  ```text
  Zero on clean shutdown.
  ```

**Observed usage:**

1. [test fixture: `test_studio_startup_reports_another_process_holding_database`](../../../../tests/unit/qrl/test_studio_feature_lab.py#L204)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        try:
            assert holder.stdout is not None
            assert holder.stdout.readline().strip() == "ready"
            monkeypatch.chdir(tmp_path)
            with pytest.raises(SystemExit) as failure:
                main(["--port", "0"])
            assert failure.value.code == 2
            assert "another Studio process" in capsys.readouterr().err
        finally:
            if holder.stdin is not None:
                holder.stdin.close()
# … caller assertions omitted …
```

2. [production caller: `main`](../../../../qrl/studio/__main__.py#L14)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def main() -> int:
    return _server_main()
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/engineering`
- Generated package reference: {doc}`../../generated/qrl/index`

## `make_studio_handler`

**Kind:** function · **Status:** stable · **Owner:** `qrl.studio.server`

**Purpose:** Create the HTTP request handler serving QRL Studio UI and JSON APIs.

**Exact API:** {py:obj}`qrl.studio.server.make_studio_handler` · **Source:** [qrl/studio/server.py:1331](../../../../qrl/studio/server.py#L1331)

**Inputs and outputs:**

- **Args:**

  ```text
  state: Shared runtime state backing every route.
  ```

- **Returns:**

  ```text
  Configured ``BaseHTTPRequestHandler`` subclass.
  ```

**Observed usage:**

1. [production caller: `serve_studio`](../../../../qrl/studio/server.py#L3978)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                "Non-loopback Studio requires a token of at least 32 characters and a public origin"
            )
        origin = urlparse(public)
        if origin.scheme != "https" and not _is_loopback_host(origin.hostname or ""):
            raise ValueError("Non-loopback Studio requires an HTTPS public origin")
    return ThreadingHTTPServer((host, port), make_studio_handler(state))
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/engineering`
- Generated package reference: {doc}`../../generated/qrl/index`

## `serve_studio`

**Kind:** function · **Status:** stable · **Owner:** `qrl.studio.server`

**Purpose:** Create (without starting) a bound QRL Studio HTTP server.

**Exact API:** {py:obj}`qrl.studio.server.serve_studio` · **Source:** [qrl/studio/server.py:3948](../../../../qrl/studio/server.py#L3948)

**Inputs and outputs:**

- **Args:**

  ```text
  state: Shared runtime state backing the platform.
  host: Bind address (defaults to loopback ``127.0.0.1``).
  port: Bind port (``0`` picks an ephemeral port).
  ```

- **Returns:**

  ```text
  Bound ``ThreadingHTTPServer`` instance.
  ```

**Observed usage:**

1. [test fixture: `test_registered_http_preview_submit_and_retry`](../../../../tests/unit/qrl/test_studio_admission.py#L356)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                return_value={"studies": [{"id": "study", "type": "empirical"}]},
            ),
            patch("training.configuration.survival_gate.validate_portfolio_gate"),
            patch("qrl.studio.jobs.Thread") as worker,
        ):
            server = serve_studio(StudioState(repo_root=self.root), host="127.0.0.1", port=0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            def post(route: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                req = urllib.request.Request(
# … caller assertions omitted …
```

2. [test fixture: `assert_http_dispatch`](../../../../tests/unit/qrl/test_studio_admission.py#L508)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    def assert_http_dispatch(self, route: str) -> None:
        server = serve_studio(StudioState(repo_root=self.root), host="127.0.0.1", port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def post(path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            req = urllib.request.Request(
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/engineering`
- Generated package reference: {doc}`../../generated/qrl/index`
