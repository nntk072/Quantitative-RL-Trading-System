#!/usr/bin/env bash
# Check maintained source files with the analyzer for each language.
set -euo pipefail

mapfile -t shell_files < <(git ls-files -- '*.sh' 'tools/check' 'tools/crgraph' ':!.agents/**')
mapfile -t yaml_files < <(git ls-files -- '*.yaml' '*.yml' ':!.agents/**')
mapfile -t sql_files < <(git ls-files -- '*.sql' ':!.agents/**')
mapfile -t docker_files < <(git ls-files -- '*Dockerfile' ':!.agents/**')

shellcheck --severity=warning "${shell_files[@]}"
shfmt -i 2 -ci -ln bash -d "${shell_files[@]}"
yamllint --strict "${yaml_files[@]}"
actionlint
hadolint "${docker_files[@]}"
# The migrations use PostgreSQL. Retain the published migration text and check
# parsing and structural rules without imposing a new formatting convention.
sqlfluff lint --dialect postgres --rules ambiguous,structure,convention.is_null,convention.not_equal "${sql_files[@]}"
