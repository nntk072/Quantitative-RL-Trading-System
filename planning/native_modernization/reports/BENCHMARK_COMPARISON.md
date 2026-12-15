# Benchmark comparison (`main-native`, 2026-12-15)

Measured on Triton compute node `pht7.int.triton.aalto.fi` (Slurm job `22322688`, 16 CPUs, 64 GB RAM) on head `73755edd` via `run_cpu_benchmarks.py` (`cpu_benchmarks.json`).

## Single-Environment Bar-Mode Throughput (`500 steps × 5 repeats`)

| Backend | Median steps/s | IQR steps/s | Parity (`equity_cent_diffs`) |
|---|---|---|---|
| Python `TradingEnv(native_environment=False)` | `3,063.7` | `53.8` | reference |
| Native `TradingEnv(native_environment=True)` (with `seq` projection) | `35,836.0` | `472.3` | `0` (**11.70x** speedup) |

## Batched Native Throughput (`NativeVecEnv`, `500 steps/lane × 3 repeats`)

| Lanes (`count`) | Threads | Aggregate Median steps/s |
|---|---|---|
| `1` | `1` | `36,201.9` |
| `4` | `4` | `87,707.1` |
| `8` | `8` | `119,790.2` |
| `16` | `8` | `156,447.4` |

## Analytical Parquet Query (`100,000 rows × 5 repeats`, groupby `[symbol, session]`)

| Engine | Median latency (ms) | Speedup vs Pandas |
|---|---|---|
| Pandas (`read_parquet` + `groupby`) | `18.46` | `1.00x` |
| DuckDB (`read_parquet` SQL) | `5.87` | `3.14x` |
| Polars (`scan_parquet` + `collect`) | `4.62` | `4.00x` |

Peak benchmark process RSS: `907.9 MB`. GPU learner/2M/20M integrated benchmarks remain pending a GPU allocation (`PERFORMANCE-BASELINE`, `INTEGRATED-BENCHMARK`, `LEARNER-OPTIMIZATION`).
