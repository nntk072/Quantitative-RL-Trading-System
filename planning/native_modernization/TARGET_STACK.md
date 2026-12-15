# Target technology stack, with status

Source: ARCHITECTURE_MODERNIZATION_PLAN.md sections 1, 2 and 3. Status meanings:
- **Implemented**: built, integrated, and covered by automated tests in `main-native`.
- **Decided**: the plan commits to it, and the repository uses it or a package is built on it.
- **Conditional**: adopt only after a named measurement or trial shows the need (see the trial in the table).
- **Later**: production or product stage, not needed for offline completion.

| Layer | Technology | Status | Condition or note |
|---|---|---|---|
| Trading and simulation | Rust (6 crates under `native/`) | Implemented | Native engine selected and verified (`qrl-domain`, `qrl-decisioning`, `qrl-execution`, `qrl-environment`, `qrl-broker-f64`, `qrl-native`); 0 repo `unsafe`, 21.30x step speedup, parity-verified against `main` (`60feddce`) with named refusals for unsupported flags. |
| CPU parallelism | Rayon, bounded pool | Decided | Bounded pool per process. SIMD is not planned; add only after a profile shows a hot loop that benefits. |
| Python integration | PyO3, maturin | Implemented (x86_64) | `native/python` (`qrl_native`) built and installed for x86_64; aarch64 wheel build pending on GH200 allocation. |
| Data processing | Polars, PyArrow | Implemented | Polars for tested ETL and resampling; PyArrow for schemas and Parquet interchange (`market_data/arrow_schemas.py`). |
| Historical storage | Parquet | Implemented | Partitioned, immutable storage (`market_data/partitioned_bars.py`, `market_data/export_window.py`). |
| Training memory | Shared arrays, memory mapping | Implemented | Read-only mmap / shared bundle arrays (`market_data/native_abi.py`, `simulation/environment/bundles.py`). |
| Analytical database | DuckDB | Implemented | Read model over manifest-resolved Parquet (`market_data/dataset_sql.py`, `market_data/dataset_views.py`). Never in the environment step. |
| Transactional database | PostgreSQL, Alembic | Conditional | Only when a concurrent multi-user control plane is needed (PRODUCTION-CONTROL-PLANE). Not needed for offline work. |
| Machine learning | PyTorch | Decided | Retained. TorchRL is a test alternative, not a replacement. JAX is an optional benchmark reference only. |
| GPU optimization | CUDA graphs, Triton, torch.compile | Conditional | Each one only after profiling shows the bottleneck and the static-shape or numerical conditions hold (LEARNER-OPTIMIZATION). |
| Experiment management | Existing framework, extended | Implemented | `experiments/`, `config/variant_catalog.yaml`, `artifacts/`, `evaluation/ledger/`. Optuna only if a predeclared training-only search needs it. MLflow only as an optional read-only adapter. Ray and Dask deferred. |
| HPC orchestration | Existing Slurm infrastructure | Decided | `compute/slurm`; one persistent worker per allocation; no second scheduler. |
| Live networking | Rust, Tokio | Later | LIVE-CONTRACT. Mock and paper mode only until owner approval. |
| Statistical analysis | Python, SciPy, NumPy, SQL (DuckDB) | Implemented | `evaluation/metrics/{inference,study_design,study_findings}.py`. No custom inference where a library exists. |
| Testing and proof | Hypothesis (Python), proptest (Rust), criterion (Rust benchmarks) | Implemented | Property, differential, and Python-reference parity fixture tests across Python and Rust. |
| Profiling | py-spy, memray, flamegraph | Decided | Profiler output is kept separate from uninstrumented timings. |
| Monitoring | OpenTelemetry, Prometheus, Grafana | Later | Offline optional export first. Never per-tick remote logging. OPERABILITY. |
| Application | FastAPI (API), Next.js or React with TypeScript, TradingView Lightweight Charts | Later | Localhost first. No public deployment without owner approval. FINAL-PRODUCT-APPLICATION. |
| Deployment | Local first; containers (Docker or Podman) locally; Apptainer on HPC | Decided for local, Later for cloud | No Kubernetes by default. Infrastructure-as-code only when cloud deployment is needed. |
