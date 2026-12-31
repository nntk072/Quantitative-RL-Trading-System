# Futures reference data

`market_data.futures` resolves versioned instrument specifications, venue
sessions, and contract-roll rules for futures datasets. It owns reference-data
identity and causal roll decisions; it does not fetch provider data or choose
execution prices.

Calendar and instrument revisions are explicit inputs. Missing or ambiguous
coverage must remain unknown and block resolution. Derived feature identity
includes its contract mapping, roll rule, calendar revision, and instrument
specification; raw bar publication stays independent of those derived choices.

`identity_resolver` composes the existing as-of calendar, effective instrument,
roll replay, and overlap contracts into one feature identity. It consumes
caller-supplied evidence and does not establish that a source is official or
complete.

## Module size exceptions

| Module | Reason |
| --- | --- |
| `rollover.py` | Contract selection, effective-dated roll decisions, and causal feature continuity share one time model; extraction needs roll-boundary and missing-session conformance fixtures. |
