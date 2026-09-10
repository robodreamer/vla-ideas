#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DOC_DIR="$ROOT_DIR/frequency_conditioned_action_flow/docs"
rm -f "$DOC_DIR"/frequency_conditioned_action_flow_report.{aux,log,out}
"$ROOT_DIR/tools/render_latex_pdf.sh" \
  "$DOC_DIR/frequency_conditioned_action_flow_report.tex"
