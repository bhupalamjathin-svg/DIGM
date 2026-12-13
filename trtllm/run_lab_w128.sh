#!/usr/bin/env bash
# DIGM-Q window-128 test on LongBench dev tasks (Qwen3-1.7B, then Qwen3-4B; keep 25%, question in the prompt).
# Runs on Linux or WSL2 Ubuntu with an NVIDIA GPU (lab RTX 4080). Needs internet for the first run.
#
#   bash run_lab_w128.sh            # setup + 2-minute smoke test + full run in the background
#   bash run_lab_w128.sh status     # how far it has got
#
# When it finishes, send back: ~/digm_w128/results/summary_Qwen3-1.7B.txt and summary_Qwen3-4B.txt
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="$HOME/digm_w128"
ENV="$WORK/env"
LOG="$WORK/run.log"
OUT="$WORK/results"
DEV_TASKS="narrativeqa,samsum,passage_count,repobench-p"
PRESSES="snapkv,snapkv_w128,digm_q,digm_q_w128,digm_q1,digm_q1_w128"
MODELS="Qwen/Qwen3-1.7B Qwen/Qwen3-4B"   # 1.7B matches our reported results; 4B is the largest Qwen3 that fits 16 GB in bf16

mkdir -p "$WORK/tmp" "$OUT"
export TMPDIR="$WORK/tmp"          # WSL's /tmp is small

if [[ "${1:-}" == "status" ]]; then
  echo "Task runs started: $(grep -c 'keep=' "$LOG" 2>/dev/null || echo 0) of 56 (28 per model)"
  tail -n 5 "$LOG" 2>/dev/null || echo "no log yet"
  for f in "$OUT"/summary_*.txt; do [[ -f "$f" ]] && { echo; echo "DONE: $f"; cat "$f"; }; done
  exit 0
fi

command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: run this inside Linux or WSL2 with the NVIDIA driver."; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# 1. Environment (once)
if [[ ! -x "$ENV/bin/python" ]]; then
  echo "== Setting up Python environment (first run only, ~10 min)"
  python3 -m venv "$ENV"
  "$ENV/bin/pip" install -q --upgrade pip
  "$ENV/bin/pip" install -q torch
  [[ -d "$WORK/kvpress" ]] || git clone -q https://github.com/NVIDIA/kvpress "$WORK/kvpress"
  "$ENV/bin/pip" install -q -e "$WORK/kvpress"
  "$ENV/bin/pip" install -q accelerate datasets jieba fuzzywuzzy rouge pandas pyyaml "fire<0.7"
fi
"$ENV/bin/python" -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'; print('GPU OK:', torch.cuda.get_device_name(0))"

RUN=("$ENV/bin/python" "$HERE/digm_longbench.py" --kvpress-eval "$WORK/kvpress/evaluation"
     --keeps 0.25 --modes qin --max-context 16000)

# 2. Smoke test: tiny sample, two methods, separate folder
echo "== Smoke test"
for M in $MODELS; do
  "${RUN[@]}" --model "$M" --tasks samsum --presses digm_q_w128,snapkv_w128 --fraction 0.02 --output "$WORK/smoke" 2>&1 | tail -n 4
done

# 3. Full run in the background (survives closing the terminal)
echo "== Starting full run: 2 models x 4 dev tasks x (full cache + 6 methods), fraction 0.2"
full_run() {
  for M in $MODELS; do
    "${RUN[@]}" --model "$M" --tasks "$DEV_TASKS" --presses "$PRESSES" --fraction 0.2 --output "$OUT"
  done
}
nohup bash -c "$(declare -p RUN MODELS DEV_TASKS PRESSES OUT); $(declare -f full_run); full_run" > "$LOG" 2>&1 &
echo "Started (PID $!). Check with:  bash $HERE/run_lab_w128.sh status"
echo "Keep this window open (minimised) and the PC awake. Result files when done: $OUT/summary_Qwen3-1.7B.txt, $OUT/summary_Qwen3-4B.txt"
