# Runbook: market data gap

**Trigger.** Refusals with reason `no_market_data` or `stale_market_data`, or a quote age beyond
`max_quote_age_ns` in the log.

**Automatic behaviour.** The risk gate refuses every intent for a symbol whose last quote is missing or
older than the configured age. Nothing is sent on stale prices.

**Steps.**
1. Confirm the gap in the source feed (provider status page or the feed's own log).
2. Do not back-fill or interpolate quotes into the live stream. Missing time stays missing.
3. When the feed resumes, the next quote refreshes the symbol and new intents are admitted. Intents
   created during the gap that have expired are refused as `intent_expired`; re-decide them.
4. If the gap affects a decision window, record it with the affected run so the evidence records the
   gap rather than hiding it.
