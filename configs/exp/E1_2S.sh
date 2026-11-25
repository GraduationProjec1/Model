# Q1 (docs/ai/planning/2026-11-24-query-attention-plan.md §5): E1 from FSA_2S, two-stage + box refine
source "$REPO/configs/exp/E1.sh"
EXP=E1_2S
ARGS+=(--repo_name "$RUNS/FSA_2S/task_1/hf_model" --two_stage --with_box_refine)
