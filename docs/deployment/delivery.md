# Delivery

This page describes what the repository delivers, how each artifact is built,
and what each artifact does not contain. The workflow names, triggers, image
stages, and quality profiles are generated into the [reference](reference.md);
this page explains them.

## What a release delivers

| Artifact | Built by | Trigger | Contains | Does not contain |
|---|---|---|---|---|
| Runtime container image | `release.yml`, `docker-build-push` | Release tag `v*`, or a manual run | Source tree, `config/base/default.yaml`, and the locked Python environment | Model checkpoints, market data, cache, logs, credentials, or broker terminals |
| Dev container image | Same job | Same | Runtime image plus `uv` and `git` | Same as runtime |
| Test container image | Same job | Same | Runtime image plus the development extras; runs `pytest` by default | Same as runtime |
| Documentation website | `pages.yml` | Pull requests and pushes to `main`; deployed from `main` only | Sphinx HTML built with warnings as errors | Anything not in `docs/` |
| Source revision | Git | Tag `v*` marks a release commit | The repository at that commit | Built packages |
| Python package | Not published | None | Not applicable | The PyPI job is commented out as out of scope |

Model checkpoints and data are not delivered by any of these artifacts. They
move through the [model promotion](paper-to-live.md#model-promotion) procedure
into a store that the deployment controls.

## Container images

The image is built in four stages. The `builder` stage resolves dependencies
with the locked `uv` environment; the others copy from it.

| Stage | Base | Purpose |
|---|---|---|
| `builder` | `python:3.12-slim` | Resolves and installs the locked environment. Not published. |
| `runtime` | `python:3.12-slim` | Runs the application as uid 1001. The entrypoint is `python`. |
| `dev` | `runtime` | Adds `uv` and `git` for development inside the container. |
| `test` | `runtime` | Adds the development extras. The entrypoint runs `pytest`. |

`.dockerignore` excludes `.env`, Markdown except the README, notebooks, CSV
files, `logs/`, `data/`, `cache/`, `models/`, `outputs/`, virtual environments,
and `.git`. The image therefore carries code and configuration, not results.

### Running an image

The runtime entrypoint is `python`, so pass a module to run it, or override the
entrypoint to run an installed command. The installed commands are on the
image's `PATH`.

```bash
docker run --rm --entrypoint qrl-train ghcr.io/OWNER/REPOSITORY:TAG --help
docker run --rm -v "$PWD/outputs:/app/outputs" --entrypoint qrl-evaluate \
  ghcr.io/OWNER/REPOSITORY:TAG reanalyze --help
```

The container runs as uid 1001. A mounted directory must be writable by that
user before a command writes results into it. Replace `OWNER/REPOSITORY` with
the repository's lowercase GitHub path.

These commands show the intended form. This documentation pass did not run
Docker, so treat them as unverified until a build is run on a host with Docker.

### Known build defect: the CPU build argument has no effect

The Dockerfile declares `ARG TORCH_DEVICE=cpu`, but no instruction reads it.
`pyproject.toml` selects the `pytorch-gpu` index for torch through
`[tool.uv.sources]`, so the image installs CUDA-enabled torch wheels whatever
the argument says. A CPU-only image needs the source line changed to the
`pytorch-cpu` index, as the comment in `pyproject.toml` describes, and then a
build check. Until that change is made, do not describe the runtime image as a
CPU image.

## Tags

The release workflow tags images from the git reference that triggered it.
Replace `OWNER/REPOSITORY` with the lowercase repository path.

| Trigger | Runtime tags | Dev tags | Test tags |
|---|---|---|---|
| Release tag `vX.Y.Z` | `vX.Y.Z`, `latest` | `dev-vX.Y.Z`, `dev-latest` | `test-vX.Y.Z`, `test-latest` |
| Manual run on any ref | `sha-<12 characters>` | `dev-sha-<12 characters>` | `test-sha-<12 characters>` |

`latest` moves on every release tag. Deployments should pin a version tag and
change it deliberately, so a new release never changes a running system without
a decision.

## Documentation website

`pages.yml` builds the site with `./tools/check docs` on every pull request and
push to `main`, and uploads `docs/_build/html`. Only a push to `main` deploys it.
A failed warning in the Sphinx build fails the build, so a broken link or an
orphan page cannot reach the site.

## Release procedure

1. Merge the change to `main` with the CI checks green.
2. Create the tag `vX.Y.Z` on that commit and push the tag. This is the action
   that starts the release workflow.
3. The `validate` job runs `./tools/check full`. The image jobs run only if it passes.
4. Confirm that the runtime, dev, and test tags exist in the GitHub container registry.
5. Update deployments to the new version tag. Do not rely on `latest`.

Running a release is an outward-facing action. It publishes images, so it needs
the same authorization as any other publication.
