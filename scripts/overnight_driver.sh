#!/usr/bin/env bash
# Overnight sequential driver: csi500 remainder -> ni225 remainder -> sp500.
# Each stage launches run_stage.py detached (hidden) then watches it via
# win_watcher.sh (boundary stop when remaining time is short; hard deadline 08:00).
# A stage that finishes cleanly (logs/<tag>_done) advances to the next stage.
ROOT="C:/Users/lenovo/Documents/Qoder/2026-12-18/215fbe8f/TIPS"
cd "$ROOT" || exit 1
DL="08:00"
LOG="logs/overnight_driver.log"
echo "=== driver start $(date '+%F %T') ===" >> "$LOG"

run_stage() {
  tag="$1"; mkt="$2"; need_t="$3"; need_s="$4"
  if [ -f "logs/${tag}_done" ]; then
    echo "SKIP $tag (already done) $(date '+%T')" >> "$LOG"
    return 0
  fi
  powershell -NoProfile -Command "Start-Process -FilePath '${ROOT}/.venv/Scripts/python.exe' -ArgumentList 'scripts/run_stage.py','${tag}','seeds=[0]','markets=[${mkt}]','device=cuda:0','wandb=false' -WorkingDirectory '${ROOT}' -WindowStyle Hidden"
  echo "LAUNCH $tag $mkt $(date '+%T')" >> "$LOG"
  bash scripts/win_watcher.sh "$tag" "$mkt" "$DL" "$need_t" "$need_s" >> "$LOG" 2>&1
  if [ -f "logs/${tag}_done" ]; then
    echo "DONE $tag $(date '+%T')" >> "$LOG"
    return 0
  else
    echo "HALTED $tag (boundary/deadline) $(date '+%T')" >> "$LOG"
    return 1
  fi
}

run_stage s2_c500 csi500 2400 600 && \
run_stage s2_n225 ni225 1200 600 && \
run_stage s2_s500 sp500 3600 900

echo "=== driver exit $(date '+%F %T') ===" >> "$LOG"
