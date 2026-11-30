# 面向智能客服的多模态检索 Agent 系统

**Multimodal Retrieval Agent for Customer Service**

LLaMA-Factory · LoRA · SFT · Fatal-aware GRPO · Qwen3.5-0.8B

## 项目概览

- **项目背景**　智能客服用户常只提供商品截图、局部照片或模糊描述。复杂问题需要先识别视觉线索，再检索并核对外部信息。项目通过自主工具调用与多轮推理，为图文咨询提供有检索证据的回答。
- **多模态 SFT 与工具链适配**　适配 Qwen3.5-0.8B，在 SearchVL-SFT-36K 子集上完成 LoRA 微调，冻结视觉编码器与多模态投影层。集成 **8 个工具接口**，覆盖文本检索、反向搜图、版面解析与图像处理，支持工具调用、执行、结果回填和后续推理。
- **Agentic RL 与奖励设计**　基于 SFT adapter 实现单卡版 Fatal-aware GRPO。连续工具失败时屏蔽失效后缀，对异常轨迹的负优势做单侧归零。以本地 Qwen3-4B Judge、搜索证据命中和输出格式构造复合奖励。从 SearchVL-RL-8K 选取 **256 题**，采样 **1,024 条 rollout**，共完成 **118 次优化器更新**。
- **基准评测与模型效果**　在公开 VDR-Bench-testmini 的 **50 道难题**上完成 SFT 与 GRPO 同题对照，结合工具调用统计和判正案例复核，定位本地 Judge 对错误实体和漏答的误判。**原论文基准**中，Qwen3-VL-8B 在 SimpleVQA、InfoSeek、FVQA 三个基准上的平均准确率由 **64.6% 提升至 71.8%（+7.2 个百分点）**。[论文表 3(b)](https://arxiv.org/pdf/2605.05185#page=10)

<details>
<summary>查看 0.8B 单卡复现实测</summary>

| VDR-Bench-testmini（同一批 50 道题） | SFT | GRPO |
| --- | ---: | ---: |
| 工具调用次数 | 21 | 34 |
| 完整回答率 | 84% | 78% |
| 本地 4B Judge 判正 | 1/50 | 2/50 |
| 精确匹配 | 0/50 | 0/50 |

复核发现 Judge 仍会接受错误奖项或不完整答案。这组结果表明工具使用行为发生变化，准确率提升尚未得到验证。

</details>

## 核心代码

| 阶段 | 入口 | 负责内容 |
| --- | --- | --- |
| 监督微调 | [SFT 配置](SFT/examples/agentic_full/qwen3_5_0_8b_agent_sft.yaml)、[数据映射](SFT/data/dataset_info.json) | 加载图文轨迹，训练 LoRA adapter |
| Agent 推理 | [推理入口](multimodal_agent/run_infer.py)、[多轮循环](multimodal_agent/agent_runtime/pipeline.py)、[模型加载](multimodal_agent/agent_runtime/runners.py) | 加载模型和 adapter，循环执行工具并保存轨迹 |
| 工具 | [分发与参数解析](multimodal_agent/agent_runtime/tools.py)、[远程服务](multimodal_agent/agent_runtime/search.py)、[本地图像处理](multimodal_agent/agent_runtime/image_engines.py) | 搜索、OCR 和图像预处理 |
| 强化学习 | [单卡 GRPO](multimodal_agent/train_grpo_0_8b.py)、[本地 Judge](multimodal_agent/serve_local_judge.py) | 采样、轨迹打分、组内优势、LoRA 更新 |
| 评测 | [VDR 评分入口](multimodal_agent/evaluate.py) | 对照参考答案，生成 Judge 和精确匹配报告 |

## 复现步骤

### 1. 环境与数据

使用 Python 3.12，先安装适配硬件的 CUDA 版 PyTorch、TorchVision 和 TorchAudio，再从仓库根目录安装依赖：

```bash
python -m pip install -r multimodal_agent/requirements-single-gpu.txt
python -m pip install -e ./SFT
cp .env.example .env
# 编辑 .env，按下文配置实际使用的服务
source .env
```

准备 [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)、[Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)、[SearchVL-SFT-36K](https://huggingface.co/datasets/OpenSearch-VL/Search-VL-SFT-36K)、[SearchVL-RL-8K](https://huggingface.co/datasets/OpenSearch-VL/Search-VL-RL-8K) 和 [VDR-Bench-testmini](https://huggingface.co/datasets/Osilly/VDR-Bench-testmini)。将 SFT 数据集放入 `SFT/data/`，按照 [数据映射](SFT/data/dataset_info.json) 保留子目录结构并将每个 `images.zip` 解压到所属子目录。RL 数据保留 `rl_data.jsonl` 和解压后的图片目录，图片路径需能从 JSONL 所在目录或 `--image-root` 解析。

```bash
# 按实际目录替换这四个路径
BASE=/absolute/path/to/Qwen3.5-0.8B
JUDGE=/absolute/path/to/Qwen3-4B-Instruct-2507
RL_DATA=/absolute/path/to/rl_data.jsonl
VDR=/absolute/path/to/VDR-Bench-testmini.parquet
OUT="$PWD/outputs"
export BASE JUDGE RL_DATA VDR OUT
```

### 2. SFT 与 GRPO

```bash
(cd SFT && llamafactory-cli train examples/agentic_full/qwen3_5_0_8b_agent_sft.yaml \
    model_name_or_path="$BASE" output_dir="$OUT/sft" max_samples=150)

# 在独立终端加载 4B Judge，使用同一个环境
python multimodal_agent/serve_local_judge.py --model "$JUDGE" --port 8002
```

```bash
export JUDGE_API_BASE_URL=http://127.0.0.1:8002/v1
export JUDGE_MODEL_MARKER=Qwen3-4B-Instruct-2507
export NO_PROXY=127.0.0.1,localhost
unset JUDGE_API_KEY JUDGE_APP_ID

python multimodal_agent/train_grpo_0_8b.py \
    --base-model "$BASE" --adapter "$OUT/sft" --data "$RL_DATA" \
    --output-dir "$OUT/grpo" --reward-mode hybrid-judge \
    --limit 256 --group-size 4 --max-turns 3 --max-new-tokens 512 --seed 42
```

最小链路验证可将 `--limit` 降到 12，并加上 `--stop-after-updated-groups 1`。有实际更新时才会保存最终 adapter。若只验证本地图片直答，可加 `--local-answer-only`，该模式关闭工具调用。

### 3. VDR 同题对照

```bash
export AGENT_MAX_TURNS=3
for stage in sft grpo; do
    python multimodal_agent/run_infer.py --model 0.8b --checkpoint "$BASE" \
        --adapter "$OUT/$stage" --data-path "$VDR" --dataset test \
        --start 0 --limit 50 --max-tokens 512 --output-dir "$OUT/vdr-$stage"

    python multimodal_agent/evaluate.py --traj_dir "$OUT/vdr-$stage" \
        --benchmark vdr --answer_file "$VDR" --max_workers 1 \
        --output "$OUT/vdr-$stage/judge4b.json"
done
```

用相同题号和 Judge 对比判分，再抽查判正和判分变化的样本。评分脚本也支持 `--exact-match`，可额外输出严格匹配结果。

### 工具依赖

| 工具 | 配置 |
| --- | --- |
| `text_search`、`web_search` | 共用 Serper 搜索后端，配置 `SERPER_API_KEY`。本实验使用 `SEARCH_SNIPPETS_ONLY=1`。 |
| `image_search` | Serper Lens 需要可访问的图片 URL。本地图像可选配 COS 或自己的 `FREEIMAGE_API_KEY`，这会把图像发送到对应托管服务。 |
| `layout_parsing` | 需配置兼容的版面解析服务 `LAYOUT_PARSING_API_URL`。 |
| `crop`、`perspective_correct`、`super_resolution`、`sharpen` | Pillow / OpenCV。本地 EDSR 超分需支持 `dnn_superres` 的 OpenCV 构建，以及通过 `SR_MODEL_PATH` 指定的权重。 |

## 来源与许可

本仓库基于 [OpenSearch-VL](https://github.com/shawn0728/OpenSearch-VL) 的开源实现，侧重 Qwen3.5-0.8B 单卡适配、工具链、混合奖励与评测复现。[仓库许可证](LICENSE)为 Apache 2.0。随附 LLaMA-Factory、rLLM、verl、Megatron-LM 和 mbridge 代码保留各自许可证与声明。模型和公开数据通过各自的发布页获取，并遵循对应许可。
