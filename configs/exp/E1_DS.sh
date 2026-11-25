# Q2 ablation (a): E1 from FSA_DS, two streams only
source "$REPO/configs/exp/E1.sh"
EXP=E1_DS
ARGS+=(--repo_name "$RUNS/FSA_DS/task_1/hf_model" --dual_stream 1)
