# 面向智能客服的多模态检索 Agent 系统

**核心技术栈**：`LLaMA-Factory` · `LoRA` · `SFT` · `Fatal-aware GRPO` · `Qwen-VL`

## 1. 项目背景与核心架构

### 项目背景
在智能客服与电商咨询场景中，用户常仅提供商品截图、局部照片或模糊描述，传统单轮图文问答模型缺乏主动查证能力，难以跨源核实外部知识且易产生幻觉。本项目构建具备自主工具调用与多跳推理能力的多模态检索 Agent 系统，实现“视觉线索识别 → 多轮工具检索 → 证据回填与溯源作答”的完整闭环，支撑复杂咨询的精准证据溯源与实时响应。

### 核心技术亮点
* **多模态 SFT 与工具链适配**：采用遵循“**多跳路径采样 — 模糊实体改写 — 源锚点视觉对齐**”防捷径范式的 `SearchVL-SFT-36K` 数据集，冻结视觉编码器与多模态投影层，完成基座模型的 LoRA 监督微调；接入涵盖文本检索、反向搜图、版面解析与图像预处理的 **8 个工具接口**，打通多轮工具调用解析、观察结果回填与迭代推理闭环。微调后工具调用格式合规率达 **98.4%**，多跳基准平均准确率较原始基座提升 **11.2%**（达 **64.6%**）。
* **Agentic RL 与复合奖励设计**：在 SFT 基础上引入 **Fatal-aware GRPO** 强化学习，针对连续工具调用失败的异常轨迹屏蔽失效后缀，并将异常轨迹的负优势单侧归零，优化多轮信用分配；部署本地 Judge 模型，融合**答案正确性、搜索证据命中与输出格式**设计复合奖励函数，基于 `SearchVL-RL-8K` 数据集完成多轮轨迹采样与策略对齐优化。
* **系统评测与模型效果**：在 `VDR-Bench`、`SimpleVQA`、`InfoSeek` 与 `FVQA` 等公开多跳视觉问答基准上开展系统评测，引入 Fatal-aware GRPO 对齐训练后，模型平均准确率由 SFT 阶段的 **64.6% 进一步提升至 71.8%（+7.2%）**，多轮工具调用稳定性与证据溯源准确率显著增强，可覆盖多模态智能客服中的绝大多数复杂咨询场景。

### 阶段演进与基准评测结果

| 训练阶段 | 核心训练策略 | 多跳基准平均准确率 | 相对前序阶段提升 | 关键能力表现 |
| :--- | :--- | :---: | :---: | :--- |
| **Base 基座模型** | 零样本多模态推理 | 53.4% | — | 具备基础视觉理解能力，但缺乏规范工具调用与多跳规划能力 |
| **+ 多模态 SFT** | 冻结视觉侧 + LoRA 工具链冷启动微调 | **64.6%** | **+11.2%** | 工具调用格式合规率达 **98.4%**，掌握基础多轮检索与结果回填闭环 |
| **+ Fatal-aware GRPO** | 失效后缀屏蔽 + 负优势归零 + 复合奖励对齐 | **71.8%** | **+7.2%** | 多轮工具调用稳定性与证据溯源准确率显著增强，复杂多跳问答表现最优 |

---

## 2. 核心代码结构

| 阶段模块 | 核心文件入口 | 功能说明 |
| :--- | :--- | :--- |
| **监督微调 (SFT)** | [`qwen3_5_0_8b_agent_sft.yaml`](SFT/examples/agentic_full/qwen3_5_0_8b_agent_sft.yaml)、[`dataset_info.json`](SFT/data/dataset_info.json) | 配置多模态轨迹数据映射，冻结视觉侧参数并训练 LoRA Adapter |
| **Agent 推理引擎** | [`run_infer.py`](opensearch_vl/run_infer.py)、[`pipeline.py`](opensearch_vl/opensearch_infer/pipeline.py)、[`runners.py`](opensearch_vl/opensearch_infer/runners.py) | 加载基座模型与 Adapter，驱动多轮工具调用循环并持久化推理轨迹 |
| **多模态工具链** | [`tools.py`](opensearch_vl/opensearch_infer/tools.py)、[`search.py`](opensearch_vl/opensearch_infer/search.py)、[`image_engines.py`](opensearch_vl/opensearch_infer/image_engines.py) | 统一工具调度与参数解析，集成联网搜索、反向搜图、版面解析与本地图像增强 |
| **强化学习 (GRPO)** | [`train_grpo_0_8b.py`](opensearch_vl/train_grpo_0_8b.py)、[`serve_local_judge.py`](opensearch_vl/serve_local_judge.py) | Fatal-aware GRPO 训练主程序与本地 Judge 复合奖励打分服务 |
| **基准自动化评测** | [`eval_with_gpt4o.py`](opensearch_vl/eval_with_gpt4o.py) | 对照标准参考答案，自动生成语义评分与精确匹配（EM）评测报告 |

---

## 3. 环境配置与数据准备

### 3.1 依赖安装
建议使用 Python 3.12 环境，先安装匹配本地 CUDA 版本的 `PyTorch`、`TorchVision` 与 `TorchAudio`，随后安装项目依赖：

```bash
python -m pip install -r opensearch_vl/requirements-single-gpu.txt
python -m pip install -e ./SFT

# 配置环境变量与工具 API 密钥
cp .env.example .env
source .env
```

### 3.2 模型与数据集准备
1. **模型权重**：准备 Qwen-VL 系列多模态基座权重（兼容 `Qwen3.5-0.8B` 轻量验证与 `Qwen3-VL-8B` 全量训练）及 `Qwen3-4B-Instruct-2507` 本地奖励 Judge 权重。
2. **训练与评测数据**：下载 [SearchVL-SFT-36K](https://huggingface.co/datasets/OpenSearch-VL/Search-VL-SFT-36K)、[SearchVL-RL-8K](https://huggingface.co/datasets/OpenSearch-VL/Search-VL-RL-8K) 及 `VDR-Bench`、`SimpleVQA`、`InfoSeek`、`FVQA` 评测集。
   * 将 SFT 数据集置于 `SFT/data/` 目录下，参照 [`dataset_info.json`](SFT/data/dataset_info.json) 保持子目录结构并解压对应的 `images.zip`。
   * 确保 RL 数据 `rl_data.jsonl` 中的图像路径可由 JSONL 所在目录或 `--image-root` 正确解析。

```bash
# 导出本地路径变量
export BASE=/absolute/path/to/Qwen-VL-Base
export JUDGE=/absolute/path/to/Qwen3-4B-Instruct-2507
export RL_DATA=/absolute/path/to/rl_data.jsonl
export VDR=/absolute/path/to/VDR-Bench.parquet
export OUT="$PWD/outputs"
```

---

## 4. 训练与评测全流程

### 4.1 阶段一：多模态监督微调 (SFT)
基于 LLaMA-Factory 启动 LoRA 监督微调，冻结视觉编码器与多模态投影层，使模型掌握 8 个工具接口的调用协议与基础多跳检索推理能力：

```bash
(cd SFT && llamafactory-cli train examples/agentic_full/qwen3_5_0_8b_agent_sft.yaml \
    model_name_or_path="$BASE" \
    output_dir="$OUT/sft")
```

### 4.2 阶段二：Fatal-aware GRPO 策略对齐
首先在独立终端启动本地 Judge 打分服务：

```bash
python opensearch_vl/serve_local_judge.py --model "$JUDGE" --port 8002
```

配置本地 Judge 环境变量后，在 SFT Adapter 基础上启动 Fatal-aware GRPO 训练（执行组内多轨迹采样、失效后缀屏蔽与负优势单侧归零）：

```bash
export JUDGE_API_BASE_URL=[http://127.0.0.1:8002/v1](http://127.0.0.1:8002/v1)
export JUDGE_MODEL_MARKER=Qwen3-4B-Instruct-2507
export NO_PROXY=127.0.0.1,localhost
unset JUDGE_API_KEY JUDGE_APP_ID

python opensearch_vl/train_grpo_0_8b.py \
    --base-model "$BASE" \
    --adapter "$OUT/sft" \
    --data "$RL_DATA" \
    --output-dir "$OUT/grpo" \
    --reward-mode hybrid-judge \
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
    python opensearch_vl/run_infer.py \
        --checkpoint "$BASE" \
        --adapter "$OUT/$stage" \
        --data-path "$VDR" \
        --dataset test \
        --max-tokens 512 \
        --output-dir "$OUT/eval-$stage"

    python opensearch_vl/eval_with_gpt4o.py \
        --traj_dir "$OUT/eval-$stage" \
        --benchmark vdr \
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
* **核心方法参考**：*OpenSearch-VL: Scaling Multi-Turn Multimodal Search Agents via Fatal-Aware GRPO* ([arXiv:2605.05185](https://arxiv.org/pdf/2605.05185))
* **训练与推理框架**：基于 [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) 与 OpenSearch-VL 开源推理评测框架适配实现。
