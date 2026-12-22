#!/usr/bin/env bash
# Generic boundary watcher for a per-market pipeline.
# Usage: win_watcher.sh <tag> <market> <deadline HH:MM> <need_teacher_sec> <need_student_sec> [stop_at=<n teachers>]
# Prints PROGRESS lines; kills only the pipeline whose cmdline contains markets=[<market>]
# when the time left is too short for the next unit (teacher or student), or at deadline.
TAG="$1"; MKT="$2"; DL="$3"; NEED_T="$4"; NEED_S="$5"; STOP_AT="${6:-7}"
ROOT="C:/Users/lenovo/Documents/Qoder/2026-12-18/215fbe8f/TIPS"
cd "$ROOT" || exit 1
_now=$(date +%s)
_dl=$(date -d "$(date +%F) $DL:00" +%s)
if [ "$_dl" -le "$_now" ]; then _dl=$(date -d "$(date -d tomorrow +%F) $DL:00" +%s); fi
DEADLINE=$_dl

kill_this() {
  powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -match 'markets=\[$MKT\]' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force -ErrorAction SilentlyContinue }" >/dev/null 2>&1
}

last=-1
while true; do
  if [ -f "logs/${TAG}_done" ]; then
    echo "ALL_DONE $MKT $(date +%H:%M:%S)"
    cat "logs/${TAG}_status.txt" 2>/dev/null
    exit 0
  fi
  n=$(ls output/tips_teacher-*_${MKT}/pred_valid_s0.npy 2>/dev/null | wc -l | tr -d ' ')
  now=$(date +%s)
  rem=$(( DEADLINE - now ))
  if [ "$n" -gt "$last" ]; then
    last=$n
    echo "PROGRESS $MKT completed=$n/7 $(date +%H:%M:%S) rem=$(( rem / 60 ))min"
    if [ "$n" -ge "$STOP_AT" ] && [ "$n" -lt 7 ]; then
      kill_this
      echo "USER_STOP $MKT $(date +%H:%M:%S) completed=$n stop_at=$STOP_AT"
      exit 0
    fi
    if [ "$n" -lt 7 ]; then need=$NEED_T; else need=$NEED_S; fi
    if [ "$rem" -lt "$need" ]; then
      kill_this
      echo "BOUNDARY_STOP $MKT $(date +%H:%M:%S) completed=$n rem_before_stop=${rem}s"
      exit 0
    fi
  fi
  if [ "$now" -ge "$DEADLINE" ]; then
    kill_this
    echo "DEADLINE_STOP $MKT $(date +%H:%M:%S) completed=$n"
    exit 0
  fi
  sleep 10
done
