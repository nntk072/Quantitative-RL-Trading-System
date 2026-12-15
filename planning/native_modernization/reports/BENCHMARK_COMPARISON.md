# Benchmark comparison (`main-native`, 2026-12-15)

Measured on Triton compute nodes `pht7` (job `22322688`) and `pht4` (job `22324108`), 16 CPUs, 64 GB RAM.

## Single-Environment Bar-Mode Throughput (`pht7`, `500 steps × 5 repeats`)

| Backend | Median steps/s | IQR steps/s | Parity (`equity_cent_diffs`) |
|---|---|---|---|
| Python `TradingEnv(native_environment=False)` | `3,063.7` | `53.8` | reference |
| Native `TradingEnv(native_environment=True)` (with `seq` projection) | `35,836.0` | `472.3` | `0` (**11.70x** speedup) |

## Batched Native Throughput (`pht7`, `NativeVecEnv`, `500 steps/lane × 3 repeats`)

| Lanes (`count`) | Threads | Aggregate Median steps/s |
|---|---|---|
| `1` | `1` | `36,201.9` |
| `4` | `4` | `87,707.1` |
| `8` | `8` | `119,790.2` |
| `16` | `8` | `156,447.4` |

## Analytical Parquet Query (`pht7`, `100,000 rows × 5 repeats`, groupby `[symbol, session]`)

| Engine | Median latency (ms) | Speedup vs Pandas |
|---|---|---|
| Pandas (`read_parquet` + `groupby`) | `18.46` | `1.00x` |
| DuckDB (`read_parquet` SQL) | `5.87` | `3.14x` |
| Polars (`scan_parquet` + `collect`) | `4.62` | `4.00x` |

## Pre-2026 Feature Kernels (`pht4`, `w=5,20,60`, median ms across 3 repeats)

| Symbol (pre-2026 M1 rows) | Polars median (ms) | Pandas median (ms) | Speedup |
|---|---|---|---|
| `US100` (`351,432` rows) | `14.38`–`15.76` | `30.47`–`31.33` | `1.99x`–`2.14x` |
| `US500` (`349,973` rows) | `13.84`–`14.50` | `30.47`–`30.68` | `2.11x`–`2.20x` |

## Engine-Reuse Timing Leg (`pht4`, `10 repeats`)

- `minimal` (`119` decisions/ep): median `~1.48 ms`/episode; batched `batch=1`: `12.89 µs`/environment-decision median.
- `trading_env_v1_oracle_episode` (`60` decisions/ep): `~21.2 ms`/episode.

GPU learner/2M/20M integrated benchmarks remain pending a GPU allocation (`PERFORMANCE-BASELINE`, `INTEGRATED-BENCHMARK`, `LEARNER-OPTIMIZATION`).
