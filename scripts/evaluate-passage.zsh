#!/bin/zsh
set -euo pipefail
umask 077

repo_root="${0:A:h:h}"
common_dir="$(git -C "$repo_root" rev-parse --path-format=absolute --git-common-dir)"
project_root="${common_dir:h}"
report_dir="$repo_root/var/paper-evaluation"
mkdir -p "$report_dir"

exec docker compose --project-directory "$project_root" -f "$repo_root/compose.yaml" \
  run --rm --no-deps \
  -e ANTHROPIC_API_KEY -e PYTHONPATH=/app/src \
  -v "$repo_root/backend/src:/app/src:ro" \
  -v "$repo_root/backend/prompts:/app/prompts:ro" \
  -v "$report_dir:/evaluation-reports" \
  worker python -m redacted_backend.evaluation "$@" --reports /evaluation-reports
