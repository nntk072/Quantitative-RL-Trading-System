# QRL Studio deployment

## Local startup

Install the repository Python environment for the host architecture using the
project setup instructions. The launchers select a compatible 64-bit Python
with Studio dependencies. From the repository root, run

```bash
bash scripts/start_studio.sh 127.0.0.1 8080
```

On Windows PowerShell, run

```powershell
./scripts/start_studio.ps1 -BindHost 127.0.0.1 -Port 8080
```

The CLI also supports `python -m qrl.studio --host 127.0.0.1 --port 8080`.
The CLI, shell launcher, PowerShell launcher and Docker image read
`QRL_STUDIO_HOST` and `QRL_STUDIO_PORT`. Explicit launcher or CLI arguments
take precedence over the environment. Port `0` selects an available port.
Choose another port if the listener is already in use. Set
`QRL_STUDIO_API_TOKEN` in the environment when authentication is required.

The installed application serves the bundled frontend without a development
server. Startup verifies the bundle version and SHA-256 manifest. If the
bundle is missing or fails verification, restore the matching release or run
`npm ci` and `npm run build` from `qrl/studio/frontend` with Node 22.
The build replaces the generated distribution directory. Preserve any local
changes there before rebuilding.

Studio creates or upgrades its local research database tables on startup.
Back up the database and associated paper journals before upgrading. A locked
or inaccessible database requires resolving the owning process or permissions.
An unresolved paper journal requires the reconciliation procedure in
`qrl/studio/README.md`. Keep the original data and provisioning records.
The Docker image uses the same host, port and token environment settings.
Its default non-loopback binding also requires a public origin as described
below.

The Windows and Linux launcher checks start an isolated workspace on an
available port and verify the installed bundle, authenticated API and standalone
`qrl --help`. The container CI job also starts the image on a nondefault port
with a fixture token and matching public origin. It checks every bundled asset
against the manifest. The probe accepts only a loopback URL and reads the token
from `QRL_STUDIO_API_TOKEN`.

The container installs the locked application dependencies with a CPU build
of PyTorch matching the locked version. The installer exports the lock,
removes CUDA-only packages, and checks the installed dependency graph.
The repository's GPU configuration remains available for research environments.

Studio binds to loopback by default. The API token is optional for local use.
Set `QRL_STUDIO_API_TOKEN` in the server environment to require authentication
for API and metrics access. The browser keeps the token in memory until reload.
A token expires eight hours after server startup. Restart with a new token to
renew access. Avoid passing tokens on the command line.

## SSH tunnel

Run Studio on the remote host with its default loopback binding, then use

```bash
ssh -N -L 8080:127.0.0.1:8080 <user>@<host>
```

Open `http://127.0.0.1:8080/` locally.

## Reverse proxy

Non-loopback binding requires both `QRL_STUDIO_API_TOKEN` and
`QRL_STUDIO_PUBLIC_ORIGIN`, for example `https://studio.example.com`.
Configure a TLS reverse proxy to preserve the public Host header. Restrict
network access to the proxy and do not expose the HTTP listener publicly.

The Docker image uses the same environment variables. Inject the token using
your deployment's secret management facility. The Caddy example expects the
Studio container to be reachable as `qrl-studio:8080` on a private network.

## Offline backup and recovery

Stop Studio and any other process writing its state before taking a backup.
Use a new destination outside the workspace state. The command checks for
active journals and locks and verifies the copied files with SHA-256.

```bash
python -m qrl.studio.recovery backup . /path/to/new-studio-backup --offline
python -m qrl.studio.recovery restore /path/to/new-studio-backup /path/to/new-workspace
```

Restore verifies the manifest and copies state into a new directory. It
never overwrites the original. Version 2 includes all regular Studio state
files, including admission records, job receipts, promoted features,
strategies, HPO results, databases, paper journals and workspace drafts.
Lock files are excluded and active database journals prevent backup.
Version 1 backups lack complete state and are rejected by the restore command.
Preserve them for separate manual recovery. Treat the backup as private. Checksums detect changes
relative to the manifest and do not authenticate an untrusted backup.
Preserve the original directory and any incomplete destination for diagnosis
if a command fails.

The restored directory contains state only. Use the matching application
source and configuration from a trusted checkout before starting Studio
against that workspace. Keep the original stopped until the restored
workspace is verified. For rollback, stop the restored instance and return
to the preserved original workspace. Export browser settings separately
from Settings and validate the import before applying it. Database locks or
missing provisioning records require investigation before resuming paper
activity. Never reset risk or account journals to bypass a lock.

## Browser lifecycle soak

The optional browser soak uses a temporary workspace and a synthetic feed.
It switches chart sources and tabs, pauses and resumes the clock, and checks
socket and browser resource counts. External requests are blocked. Install
Node.js, Playwright and its Chromium browser on the machine used for the test.
Run from the repository root with the Studio Python environment.

```bash
python -m tools.studio_browser_soak --seconds 3600 --interval 60
```

If Playwright is installed outside Node's module search path, supply its
local module directory with `--playwright-module /path/to/playwright`.
Use `--node /path/to/node` to select a different Node executable. For a
short smoke check, use `--seconds 18 --interval 3`.

The JSON output includes samples after garbage collection, resource growth,
socket counts, sampled browser CPU and diagnostic heap and renderer timings. The command fails
on page errors, unexpected socket counts or strictly increasing resource
counts across five samples. Short runs with fewer than five samples cannot
assess sustained growth. CPU samples include live Chromium processes and may omit processes that exit between samples.
Heap, CPU and timing values require separate review.
Run the hour-long check on a machine approved for sustained browser work.

For a keyboard and theme check using the same isolated fixture, run

```bash
python -m tools.studio_browser_accessibility
```

The check supports the same `--node` and `--playwright-module` options.
It checks focus restoration and visible focus at four viewport sizes.
Theme token contrast is also covered by the frontend Node tests.
