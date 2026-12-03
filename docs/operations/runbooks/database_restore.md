# Runbook: control database restore

**Scope.** The PostgreSQL control store (`live/control_plane/migrations/`).

**Before any restore.** Stop writers: the runtime must not hold its lease. Confirm the lease owner
in `control_leases` has expired, so no stale writer can accept a fenced write.

**Steps.**
1. Restore from the most recent backup and point-in-time recovery target agreed for the incident.
2. Run the migration runner (`live.control_plane.migrations.migrate`). It refuses a changed migration
   checksum, so a restore that replays an edited migration stops here.
3. Re-create the application role and its grants (DML only, no DDL). These are operator steps; the
   migration does not create roles.
4. Verify one restore exercise: a lease can be acquired, the fencing token increases, an intent can be
   recorded once and a repeat is ignored, and an outbox event is queued once.
5. Only then start the runtime. It replays its event log and reconciles with the broker before sending.
