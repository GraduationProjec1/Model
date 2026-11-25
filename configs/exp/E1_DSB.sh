# Q2 ablation (b): two streams + the prompt corrections of B (prompts.xattn_*)
source "$REPO/configs/exp/E1_DS.sh"
EXP=E1_DSB
ARGS+=(--prompt_cross_attn 1)
