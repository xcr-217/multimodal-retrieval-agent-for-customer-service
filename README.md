# 面向智能客服的多模态检索 Agent 系统

**Multimodal Retrieval Agent for Customer Service**

**核心技术栈**　`LLaMA-Factory` · `LoRA` · `SFT` · `Fatal-aware GRPO` · `Qwen3.5-0.8B`

## 1. 项目背景与核心架构

### 项目背景
在智能客服与电商咨询场景中，用户常仅提供商品截图、局部照片或模糊描述，传统单轮图文问答模型缺乏主动查证能力，难以跨源核实外部知识且易产生幻觉。本项目构建具备自主工具调用与多跳推理能力的多模态检索 Agent 系统，实现「视觉线索识别 → 多轮工具检索 → 证据回填与作答」的流程。

### 核心技术亮点

- **多模态 SFT 与工具链适配**　适配 Qwen3.5-0.8B，在 SearchVL-SFT-36K 子集上完成 LoRA 微调，冻结视觉编码器与多模态投影层。集成 **8 个工具接口**，覆盖文本检索、反向搜图、版面解析与图像处理，支持工具调用、执行、结果回填和后续推理。
- **Agentic RL 与奖励设计**　基于 SFT adapter 实现单卡版 Fatal-aware GRPO。连续工具失败时屏蔽失效后缀，对异常轨迹的负优势做单侧归零。以本地 Qwen3-4B Judge、搜索证据命中和输出格式构造复合奖励。从 SearchVL-RL-8K 选取 **256 题**，采样 **1,024 条 rollout**，共完成 **118 次优化器更新**。

### 阶段演进与基准评测结果

本项目在公开 VDR-Bench-testmini 的 50 道难题上进行 SFT 与 GRPO 同题评测，并复核本地 Judge 的误判。

| 原论文 Qwen3-VL-8B 消融设置 | SimpleVQA / InfoSeek / FVQA 平均准确率 |
| --- | ---: |
| Qwen3-VL-8B | 53.7% |
| SFT-only | 64.6% |
| Fatal-aware GRPO | 71.8% |

原论文的 Fatal-aware GRPO 相对 SFT-only 提升 7.2 个百分点。[论文表 3(b)](https://arxiv.org/pdf/2605.05185#page=10)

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

---

## 2. 核心代码结构

| 阶段模块 | 核心文件入口 | 功能说明 |
| :--- | :--- | :--- |
| **监督微调 (SFT)** | [`qwen3_5_0_8b_agent_sft.yaml`](SFT/examples/agentic_full/qwen3_5_0_8b_agent_sft.yaml)、[`dataset_info.json`](SFT/data/dataset_info.json) | 配置多模态轨迹数据映射，冻结视觉侧参数并训练 LoRA Adapter |
| **Agent 推理引擎** | [`run_infer.py`](multimodal_agent/run_infer.py)、[`pipeline.py`](multimodal_agent/agent_runtime/pipeline.py)、[`runners.py`](multimodal_agent/agent_runtime/runners.py) | 加载基座模型与 Adapter，驱动多轮工具调用循环并持久化推理轨迹 |
| **多模态工具链** | [`tools.py`](multimodal_agent/agent_runtime/tools.py)、[`search.py`](multimodal_agent/agent_runtime/search.py)、[`image_engines.py`](multimodal_agent/agent_runtime/image_engines.py) | 统一工具调度与参数解析，集成联网搜索、反向搜图、版面解析与本地图像增强 |
| **强化学习 (GRPO)** | [`train_grpo_0_8b.py`](multimodal_agent/train_grpo_0_8b.py)、[`serve_local_judge.py`](multimodal_agent/serve_local_judge.py) | Fatal-aware GRPO 训练主程序与本地 Judge 复合奖励打分服务 |
| **基准自动化评测** | [`evaluate.py`](multimodal_agent/evaluate.py) | 对照标准参考答案，自动生成语义评分与精确匹配（EM）评测报告 |

---

## 3. 环境配置与数据准备

### 3.1 依赖安装
建议使用 Python 3.12 环境，先安装匹配本地 CUDA 版本的 `PyTorch`、`TorchVision` 与 `TorchAudio`，随后安装项目依赖：

```bash
python -m pip install -r multimodal_agent/requirements-single-gpu.txt
python -m pip install -e ./SFT

# 配置环境变量与工具 API 密钥
cp .env.example .env
# 在 .env 填入所用服务的凭据，再加载配置
source .env
```

### 3.2 模型与数据集准备
1. **模型权重**：准备 `Qwen3.5-0.8B` 多模态基座权重及 `Qwen3-4B-Instruct-2507` 本地奖励 Judge 权重。
2. **训练与评测数据**：下载 [SearchVL-SFT-36K](https://huggingface.co/datasets/OpenSearch-VL/Search-VL-SFT-36K)、[SearchVL-RL-8K](https://huggingface.co/datasets/OpenSearch-VL/Search-VL-RL-8K) 及 [VDR-Bench-testmini](https://huggingface.co/datasets/Osilly/VDR-Bench-testmini) 评测集。
   * 将 SFT 数据集置于 `SFT/data/` 目录下，参照 [`dataset_info.json`](SFT/data/dataset_info.json) 保持子目录结构并解压对应的 `images.zip`。
   * 确保 RL 数据 `rl_data.jsonl` 中的图像路径可由 JSONL 所在目录或 `--image-root` 正确解析。

```bash
# 导出本地路径变量
export BASE=/absolute/path/to/Qwen3.5-0.8B
export JUDGE=/absolute/path/to/Qwen3-4B-Instruct-2507
export RL_DATA=/absolute/path/to/rl_data.jsonl
export VDR=/absolute/path/to/VDR-Bench-testmini.parquet
export OUT="$PWD/outputs"
```

---

## 4. 训练与评测全流程

### 4.1 阶段一：多模态监督微调 (SFT)
基于 LLaMA-Factory 启动 LoRA 监督微调，冻结视觉编码器与多模态投影层，使模型掌握 8 个工具接口的调用协议与基础多跳检索推理能力：

```bash
(cd SFT && llamafactory-cli train examples/agentic_full/qwen3_5_0_8b_agent_sft.yaml \
    model_name_or_path="$BASE" \
    output_dir="$OUT/sft" max_samples=150)
```

### 4.2 阶段二：Fatal-aware GRPO 策略对齐
首先在独立终端启动本地 Judge 打分服务：

```bash
python multimodal_agent/serve_local_judge.py --model "$JUDGE" --port 8002
```

配置本地 Judge 环境变量后，在 SFT Adapter 基础上启动 Fatal-aware GRPO 训练（执行组内多轨迹采样、失效后缀屏蔽与负优势单侧归零）：

```bash
export JUDGE_API_BASE_URL=http://127.0.0.1:8002/v1
export JUDGE_MODEL_MARKER=Qwen3-4B-Instruct-2507
export NO_PROXY=127.0.0.1,localhost
unset JUDGE_API_KEY JUDGE_APP_ID

python multimodal_agent/train_grpo_0_8b.py \
    --base-model "$BASE" \
    --adapter "$OUT/sft" \
    --data "$RL_DATA" \
    --output-dir "$OUT/grpo" \
    --reward-mode hybrid-judge --limit 256 \
    --group-size 4 \
    --max-turns 3 \
    --max-new-tokens 512 \
    --seed 42
```

> **快速调试提示**：如需在单卡环境下快速验证训练链路连通性，可追加 `--limit 12 --stop-after-updated-groups 1`；若仅验证纯本地图像直答（关闭外部工具调用），可添加 `--local-answer-only`。

### 4.3 阶段三：多跳基准推理与自动化评测
在公开多跳视觉问答基准上对 SFT 与 GRPO 两个阶段的模型执行同题对照推理与自动化评分（支持追加 `--exact-match` 输出严格匹配指标）：

```bash
export AGENT_MAX_TURNS=3

for stage in sft grpo; do
    python multimodal_agent/run_infer.py --model 0.8b \
        --checkpoint "$BASE" \
        --adapter "$OUT/$stage" \
        --data-path "$VDR" \
        --dataset test --start 0 --limit 50 \
        --max-tokens 512 \
        --output-dir "$OUT/eval-$stage"

    python multimodal_agent/evaluate.py \
        --traj_dir "$OUT/eval-$stage" \
        --benchmark vdr --max_workers 1 \
        --answer_file "$VDR" \
        --output "$OUT/eval-$stage/report.json"
done
```

---

## 5. 工具链接口与环境变量说明

系统共注册 **8 个多模态与检索工具接口**，按需在 `.env` 中配置对应服务：

| 工具名称 | 功能类别 | 依赖服务与环境变量配置 |
| :--- | :--- | :--- |
| `text_search`、`web_search` | 文本与网页检索 | 接入 Serper 搜索后端，需配置 `SERPER_API_KEY`（默认启用 `SEARCH_SNIPPETS_ONLY=1`） |
| `image_search` | 反向视觉搜图 | 接入 Serper Lens，需配置可公网访问的图像托管服务（COS 或 `FREEIMAGE_API_KEY`） |
| `layout_parsing` | 文档与版面解析 | 需配置兼容版面解析服务地址 `LAYOUT_PARSING_API_URL` |
| `crop`、`perspective_correct`、`super_resolution`、`sharpen` | 本地视觉预处理 | 基于 Pillow / OpenCV 实现；超分辨率（EDSR）需支持 `dnn_superres` 的 OpenCV 并配置 `SR_MODEL_PATH` |

---

## 6. 参考与致谢
* **核心方法参考**：*OpenSearch-VL: An Open Recipe for Frontier Multimodal Search Agents* ([arXiv:2605.05185](https://arxiv.org/pdf/2605.05185))
* **训练与推理框架**：基于 [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) 与 OpenSearch-VL 开源推理评测框架适配实现。

本仓库基于 [OpenSearch-VL](https://github.com/shawn0728/OpenSearch-VL) 的开源实现，侧重 Qwen3.5-0.8B 单卡适配、工具链、混合奖励与评测复现。[仓库许可证](LICENSE)为 Apache 2.0。随附 LLaMA-Factory、rLLM、verl、Megatron-LM 和 mbridge 代码保留各自许可证与声明。模型和公开数据通过各自的发布页获取，并遵循对应许可。
