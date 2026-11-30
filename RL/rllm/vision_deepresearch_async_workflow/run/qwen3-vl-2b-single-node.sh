#!/usr/bin/env bash
set -xeuo pipefail

# ========= Activate conda environment (set CONDA_ENV to override) =========
if [ -n "${CONDA_PREFIX:-}" ]; then
  export PATH="${CONDA_PREFIX}/bin:$PATH"
elif [ -n "${CONDA_ENV:-}" ]; then
  export PATH="${CONDA_ENV}/bin:$PATH"
  export CONDA_PREFIX="${CONDA_ENV}"
fi

# cd to rllm/ so that `python -m vision_deepresearch_async_workflow.*` resolves correctly
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/../.."

# Load .env (API gateway credentials, search keys, etc.)
ROOT_ENV="${SCRIPT_DIR}/../../../../.env"
if [ -f "$ROOT_ENV" ]; then
  set -a; source "$ROOT_ENV"; set +a
elif [ -f .env ]; then
  set -a; source .env; set +a
fi

export WANDB_BASE_URL=${WANDB_BASE_URL:-https://api.wandb.ai}

# ========= Fix: remove system /opt/Megatron-LM from PYTHONPATH =========
export PYTHONPATH="$(echo "${PYTHONPATH:-}" | tr ':' '\n' | grep -v '/opt/Megatron-LM' | tr '\n' ':' | sed 's/:$//')"

# ========= CUDA runtime fix: force system cuBLAS (has cublasLt symbols TE needs) =========
export LD_PRELOAD=/usr/local/cuda/lib64/libcublasLt.so.13:/usr/local/cuda/lib64/libcublas.so.13${LD_PRELOAD:+:$LD_PRELOAD}
export LD_LIBRARY_PATH=/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

# ========= Start Ray head with correct LD_PRELOAD so all workers inherit it =========
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
ray stop --force 2>/dev/null || true
ray start --head --num-gpus=8 --num-cpus=64

# Wait until Ray head is actually ready (avoid RuntimeError: Ray head is not running)
for i in $(seq 1 20); do
  ray status &>/dev/null && echo "[Ray] head ready after ${i}s" && break
  echo "[Ray] waiting for head... (${i}/20)"
  sleep 1
done

python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.version.cuda)"
python -c "import transformer_engine.pytorch as te; print('transformer_engine: ok')"

# ========= rollout =========
rollout_mode="async"   # async=异步 agent 工作流；sync 更稳但慢
rollout_name="sglang" 
if [ "$rollout_mode" = "async" ]; then
  return_raw_chat="True"
else
  return_raw_chat="False"
fi

export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_ENGINE_ITERATION_TIMEOUT_S=100000000000
export CUDA_DEVICE_MAX_CONNECTIONS=1
export VLLM_ALLREDUCE_USE_SYMM_MEM=0
export HYDRA_FULL_ERROR=1

# ========= Fix: Gloo needs a valid network interface (no bond1 on this host) =========
export GLOO_SOCKET_IFNAME=eth0
export NCCL_SOCKET_IFNAME=eth0
export TP_SOCKET_IFNAME=eth0

dtype="bfloat16"       # 训练/推理精度
adv_estimator="grpo"   # 优势估计：GRPO 的组内相对优势
loss_mode="sapo"       # 策略损失：SAPO 算法

# ========= SAPO smoothing (https://arxiv.org/pdf/2511.20347) =========
tau_pos=1.0
tau_neg=1.05

# ========= KL =========
kl_coef=0.001          # ref 模型 KL 惩罚，增大可减轻偏离 SFT
use_kl_loss=False      # 是否在 actor loss 中加 KL
kl_loss_coef=0.001
clip_ratio_high=0.28   # PPO clip 上界，调小则更新更保守

# ========= batch (1N8G, 2B model) — OOM 时优先调小这些 =========
train_prompt_bsz=64          # 每步 prompt 数
n_resp_per_prompt=8          # 每 prompt rollout 数（GRPO 组大小），OOM 时可改为 4 或 2
train_prompt_mini_bsz=16       # PPO 更新 mini batch，OOM 时可改为 8 或 4
n_parallel_tasks=256         # 并发 agent 数，OOM 或队列压力大时可改为 128 或 64
n_parallel_tools=2048          # 并发工具调用（搜索/API），压力大时可改为 512 或 1024

# ========= length — OOM 时优先调小这些 =========
max_prompt_length=4096         # 输入 token 上限
max_response_length=16384      # 输出 token 上限，agent 长回复时影响大

use_dynamic_bsz=True           # 动态 token packing，省显存
actor_ppo_max_token_len_per_gpu=32768   # actor 每卡 token 上限，OOM 时可改为 16384
infer_ppo_max_token_len_per_gpu=32768   # rollout/ref log_prob 每卡 token 上限

# ========= parallel / offload — OOM 可开 offload 或增大 TP =========
offload=False   # True=参数/优化器 offload 到 CPU，慢但省显存
gen_tp=1        # 推理 TP，OOM 可改为 2 多卡推理
gpu_memory_utilization=0.80  # 推理显存占用比例，OOM 时可改为 0.6~0.7
recompute_num_layers=1       
actor_lr=1e-6                # RL 学习率，通常比 SFT 小

# ---- Megatron 训练并行 ----
train_tp=1      # 张量并行，
train_pp=1      # 流水线并行
train_cp=1      # 上下文并行

# ========= sampling =========
temperature=0.7   # rollout 采样温度，增大探索更多，减小更确定
top_p=1.0
top_k=-1
val_top_p=0.95

loss_agg_mode="seq-mean-token-sum"

# ========= cluster =========
NNODES=1
project_name='vision-deepresearch'
exp_name='open_mm_searcher_2b_single_node'

# ========= paths =========
MODEL_PATH="${SCRIPT_DIR}/../../../../SFT/saves/qwen3_vl_2b/full/sft_data_v1/checkpoint-500"  # SFT checkpoint
CKPTS_DIR=checkpoints/${project_name}/${exp_name}

python3 -m vision_deepresearch_async_workflow.train_deepresearch_workflow_megatron \
    algorithm.adv_estimator=${adv_estimator} \
    algorithm.kl_ctrl.kl_coef=${kl_coef} \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    \
    data.train_batch_size=${train_prompt_bsz} \
    data.val_batch_size=64 \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.return_raw_chat=${return_raw_chat} \
    data.seed=3407 \
    \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.use_fused_kernels=True \
    \
    actor_rollout_ref.rollout.name=${rollout_name} \
    actor_rollout_ref.rollout.mode=${rollout_mode} \
    actor_rollout_ref.rollout.dtype=${dtype} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${gen_tp} \
    actor_rollout_ref.rollout.gpu_memory_utilization=${gpu_memory_utilization} \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.temperature=${temperature} \
    actor_rollout_ref.rollout.top_p=${top_p} \
    actor_rollout_ref.rollout.top_k=${top_k} \
    actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.temperature=${temperature} \
    actor_rollout_ref.rollout.val_kwargs.top_p=${val_top_p} \
    actor_rollout_ref.rollout.val_kwargs.top_k=${top_k} \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len_per_gpu} \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    \
    actor_rollout_ref.ref.megatron.dtype=${dtype} \
    actor_rollout_ref.ref.megatron.param_offload=${offload} \
    actor_rollout_ref.ref.megatron.pipeline_model_parallel_size=${train_pp} \
    actor_rollout_ref.ref.megatron.tensor_model_parallel_size=${train_tp} \
    actor_rollout_ref.ref.megatron.expert_model_parallel_size=1 \
    actor_rollout_ref.ref.megatron.expert_tensor_parallel_size=1 \
    actor_rollout_ref.ref.megatron.context_parallel_size=${train_cp} \
    actor_rollout_ref.ref.megatron.use_mbridge=True \
    \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len_per_gpu} \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    \
    actor_rollout_ref.actor.megatron.dtype=${dtype} \
    actor_rollout_ref.actor.megatron.param_offload=${offload} \
    actor_rollout_ref.actor.megatron.optimizer_offload=${offload} \
    actor_rollout_ref.actor.megatron.grad_offload=${offload} \
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=${train_pp} \
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=${train_tp} \
    actor_rollout_ref.actor.megatron.expert_model_parallel_size=1 \
    actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=1 \
    actor_rollout_ref.actor.megatron.context_parallel_size=${train_cp} \
    actor_rollout_ref.actor.megatron.use_mbridge=True \
    \
    actor_rollout_ref.actor.ppo_mini_batch_size=${train_prompt_mini_bsz} \
    actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${actor_ppo_max_token_len_per_gpu} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    \
    actor_rollout_ref.actor.optim.lr=${actor_lr} \
    \
    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_offload_fraction=1 \
    +actor_rollout_ref.actor.optim.override_optimizer_config.overlap_cpu_optimizer_d2h_h2d=True \
    +actor_rollout_ref.actor.optim.override_optimizer_config.use_precision_aware_optimizer=False \
    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_cpu_offload=${offload} \
    \
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform \
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full \
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=${recompute_num_layers} \
    +actor_rollout_ref.actor.megatron.override_transformer_config.gradient_accumulation_fusion=False \
    \
    actor_rollout_ref.actor.use_kl_loss=${use_kl_loss} \
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
    actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode} \
    ++actor_rollout_ref.actor.policy_loss.loss_mode=${loss_mode} \
    +actor_rollout_ref.actor.tau_pos=${tau_pos} \
    +actor_rollout_ref.actor.tau_neg=${tau_neg} \
    \
    rllm.workflow.use_workflow=True \
    rllm.workflow.n_parallel_tasks=${n_parallel_tasks} \
    rllm.workflow.n_parallel_tools=${n_parallel_tools} \
    rllm.compact_filtering.enable=True \
    rllm.compact_filtering.mask_unknown=True \
    rllm.compact_filtering.mask_error=True \
    rllm.rejection_sample.enable=False \
    rllm.rejection_sample.multiplier=1.0 \
    rllm.stepwise_advantage.enable=False \
    \
    trainer.critic_warmup=0 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${exp_name}" \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes="${NNODES}" \
    trainer.save_freq=1 \
    trainer.test_freq=10 \
    trainer.total_epochs=1 \
    trainer.default_local_dir="${CKPTS_DIR}"
