# Q2 (docs/ai/planning/2026-11-24-query-attention-plan.md §6): FSA with the two-stream decoder cross-attention
source "$REPO/configs/exp/FSA.sh"
EXP=FSA_DS
ARGS+=(--dual_stream 1)
