# Q1 (docs/ai/planning/2026-11-24-query-attention-plan.md §5): FSA with two-stage + box refine
source "$REPO/configs/exp/FSA.sh"
EXP=FSA_2S
ARGS+=(--repo_name SenseTime/deformable-detr-with-box-refine-two-stage --two_stage --with_box_refine)
