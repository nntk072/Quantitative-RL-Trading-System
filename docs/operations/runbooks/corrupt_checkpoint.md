# Runbook: corrupt checkpoint or event log

**Trigger.** `qrl-live status` reports `verified: false`, a checkpoint digest fails, or the runtime
refuses to open a log with an `EventLogError`.

**Steps.**
1. Do not repair the file in place. Keep the corrupt copy for the evidence record.
2. For the event log: restore the last verified copy from backup, then re-run `qrl-live status` until it
   reports `verified: true`. Replay from the restored log; the broker supplies anything missing after it.
3. For a training checkpoint: restore the artifact from its manifest-recorded location, check its
   SHA-256 against the manifest, and resume only from a verified copy. A checkpoint whose digest does
   not match its manifest is never loaded.
4. Record the incident, the file names, and the digests before and after restoration.
