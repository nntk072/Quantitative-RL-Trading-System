#!/usr/bin/env bash
# Positive and negative controls ensure the CI tools actually execute.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

expect_failure() {
  local name=$1
  shift
  if "$@" >"$tmp/output" 2>&1; then
    echo "$name accepted its invalid control" >&2
    exit 1
  fi
  echo "$name rejected its invalid control"
}

printf '#!/usr/bin/env bash\necho "$undefined_variable"\n' > "$tmp/bad.sh"
printf 'a: 1\na: 2\n' > "$tmp/bad.yaml"
printf 'NOT_A_DOCKER_INSTRUCTION\n' > "$tmp/Dockerfile"
printf 'SELECT ( FROM;\n' > "$tmp/bad.sql"
printf 'on: push\njobs: {test: {runs-on: ubuntu-latest, steps: [{run: echo, uses: actions/checkout@v4}]}}\n' > "$tmp/bad.yml"
expect_failure shellcheck shellcheck --severity=warning "$tmp/bad.sh"
expect_failure yamllint yamllint --strict "$tmp/bad.yaml"
expect_failure hadolint hadolint "$tmp/Dockerfile"
expect_failure sqlfluff sqlfluff lint --dialect postgres --rules ambiguous,structure "$tmp/bad.sql"
expect_failure actionlint actionlint "$tmp/bad.yml"
