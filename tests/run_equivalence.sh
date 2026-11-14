#!/usr/bin/env bash
# Run the paper script and the digm package on the same stage-1 questions, then compare.
#   bash tests/run_equivalence.sh [model]
set -e
MODEL=${1:-AMead10/Llama-3.2-3B-Instruct-AWQ}
NAME=$(basename "$MODEL")
cd "$(dirname "$0")/.."
export DIGM_SEL=head:cos DIGM_PERM=1 DIGM_DEBUG=0
(cd paper_artifact && python3 digm_vllm_v18.py "$MODEL" 4 0.8 2 | tail -8)
python3 benchmarks/stage1.py "$MODEL" 4 0.8 2 | tail -8
python3 tests/compare_stage1.py "paper_artifact/logs/vllm_stage1_${NAME}_head-cos_dev_n26.json" "logs/pkg_stage1_${NAME}_head-cos_dev_n26.json"
