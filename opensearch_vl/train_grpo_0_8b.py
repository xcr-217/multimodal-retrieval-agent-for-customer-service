"""Train the SFT adapter with single-GPU, fatal-aware GRPO rollouts."""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import statistics
import tempfile
import unicodedata
from collections.abc import Callable
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path

import torch
import torch.nn.functional as F

from eval_with_gpt4o import APP_ID, APP_KEY, LOCAL_JUDGE, extract_boxed_content, judge_common
from opensearch_infer import config, pipeline, tools
from opensearch_infer.runners import InferenceConfig, Qwen3VLRunner


RESPONSE_RE = re.compile(r"<response>(.*?)</response>", re.DOTALL)
ANSWER_LINE_RE = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]+)?(?:final[ \t]+)?answer(?:[ \t]*:[ \t]*(.*)|[ \t]*)$",
    re.IGNORECASE | re.MULTILINE,
)
BARE_BOX_RE = re.compile(r"(?<![\w\\])boxed\{")
NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
PERCENT_RE = re.compile(rf"(?<![\w\d.,+-])({NUMBER})\s*(?:%|percent\b|per cent\b)")
SEARCH_TOOLS = {"text_search", "web_search", "local_search", "image_search", "local_image_search", "lens_scan"}
TOOL_ERROR = "<observation>\nTool execution error:"


@dataclass
class GeneratedTurn:
    prompt: dict[str, torch.Tensor]
    completion: torch.Tensor


@dataclass
class Reward:
    total: float
    correct: bool
    evidence_match: bool
    format_score: float
    retained_turns: int
    fatal: bool
    answer: str
    accuracy_source: str
    judge_verdict: str | None = None


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.replace("**", "").replace("__", "").replace("`", "")
    return " ".join(text.split()).strip(" .。*\"'")


def extract_conclusion(text: str) -> str:
    """Use a boxed answer or an explicit answer line when one is present."""
    # The agent prompt illustrates the box without a leading backslash.
    text = BARE_BOX_RE.sub(r"\\boxed{", text)
    plain = unicodedata.normalize("NFKC", text).replace("**", "").replace("__", "")
    headers = list(ANSWER_LINE_RE.finditer(plain))
    if headers:
        header = headers[-1]
        conclusion = (header.group(1) or "").strip()
        if not conclusion:
            conclusion = next((line.strip() for line in plain[header.end():].splitlines() if line.strip()), "")
        if conclusion:
            return extract_boxed_content(conclusion) or conclusion
    return extract_boxed_content(text) or text


def reference_aliases(answer: str | list[str]) -> set[str]:
    refs = answer if isinstance(answer, list) else [answer]
    aliases = {
        normalize(form)
        for ref in refs if ref is not None
        for form in (str(ref), extract_conclusion(str(ref)))
    }
    aliases.discard("")
    return aliases


def has_short_answer(answer: str | list[str], max_words: int) -> bool:
    return any(len(alias.split()) <= max_words for alias in reference_aliases(answer))


def judge_with_percentage_check(question: str, reference: str, response: str) -> dict:
    expected = {
        Decimal(match.group(1))
        for alias in reference_aliases(reference)
        if (match := PERCENT_RE.fullmatch(alias))
    }
    if len(expected) == 1:
        conclusion = normalize(extract_conclusion(response))
        values = {Decimal(value) for value in PERCENT_RE.findall(conclusion)}
        if not values and re.fullmatch(NUMBER, conclusion):
            values = {Decimal(conclusion)}
        return {
            "acc": int(values == expected),
            "raw_judge": None,
            "accuracy_source": "percentage_check",
        }
    return judge_common(question, reference, response)


def score_rollout(
    turns: list[dict],
    answer: str | list[str],
    *,
    question: str = "",
    judge: Callable[[str, str, str], dict] | None = None,
) -> Reward:
    """Combine answer accuracy with a small search-evidence reward."""
    aliases = reference_aliases(answer)
    last_reply = turns[-1].get("response_text", "") if turns else ""
    match = RESPONSE_RE.search(last_reply)
    final_reply = match.group(1).strip() if match else ""
    prediction = extract_conclusion(final_reply) if final_reply else ""

    consecutive_errors = 0
    retained = len(turns)
    for index, turn in enumerate(turns):
        observation = turn.get("tool_output", "")
        consecutive_errors = consecutive_errors + 1 if observation.startswith(TOOL_ERROR) else 0
        if consecutive_errors == 3:
            retained = index - 2
            break

    fatal = retained < len(turns) or not prediction
    correct = False
    accuracy_source = "no_valid_final"
    judge_verdict = None
    if not fatal:
        if judge is None:
            correct = normalize(prediction) in aliases
            accuracy_source = "exact_match"
        else:
            reference = json.dumps(answer, ensure_ascii=False) if isinstance(answer, list) else str(answer)
            result = judge(question, reference, final_reply)
            correct = bool(result["acc"])
            accuracy_source = result.get("accuracy_source", "llm_judge")
            judge_verdict = result["raw_judge"]
    valid_turns = 0
    evidence_match = False
    for index, turn in enumerate(turns[:retained]):
        observation = turn.get("tool_output", "")
        text = turn.get("response_text", "")
        if observation.startswith(TOOL_ERROR):
            continue
        if observation or (index == len(turns) - 1 and prediction):
            valid_turns += 1
        if not observation:
            continue
        call = tools.extract_tool_call(text)
        if call and json.loads(call)["name"] in SEARCH_TOOLS:
            normalized = normalize(observation)
            evidence_match |= any(
                re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", normalized) is not None
                for alias in aliases
                if len(alias) >= 5 and alias != "false"
            )

    format_score = valid_turns / retained if retained else 0.0
    total = format_score * (0.8 * correct + 0.2 * evidence_match)
    return Reward(total, correct, evidence_match, format_score, retained, fatal, prediction, accuracy_source, judge_verdict)


def group_advantages(rewards: list[Reward]) -> list[float]:
    scores = [reward.total for reward in rewards]
    mean, std = statistics.mean(scores), statistics.stdev(scores)
    advantages = [(score - mean) / (std + 1e-6) for score in scores]
    return [max(adv, 0.0) if reward.fatal else adv for adv, reward in zip(advantages, rewards)]


class GrpoRunner(Qwen3VLRunner):
    def __init__(self, checkpoint: str, adapter: str, temperature: float) -> None:
        super().__init__(config.MODEL_REGISTRY["0.8b"], checkpoint, adapter=adapter, trainable_adapter=True)
        self.temperature = temperature
        self.generated_turns: list[GeneratedTurn] = []
        self.media_token_ids: list[int] = []

    def load(self) -> None:
        super().load()
        model_config = self._model.config
        self.media_token_ids = [
            token_id for token_id in (model_config.image_token_id, model_config.video_token_id)
            if token_id is not None
        ]

    def _generate(self, inputs, cfg: InferenceConfig) -> tuple[str, int, int]:
        device = self._resolve_io_device()
        prompt = {key: tensor.detach().cpu() for key, tensor in inputs.items()}
        prompt_length = prompt["input_ids"].shape[-1]
        with torch.no_grad():
            result = self._model.generate(
                **inputs.to(device),
                max_new_tokens=cfg.max_tokens,
                use_cache=True,
                do_sample=True,
                temperature=self.temperature,
                top_k=0,
                top_p=1.0,
                repetition_penalty=1.0,
                suppress_tokens=self.media_token_ids,
            )
        completion = result[:, prompt_length:].detach().cpu()
        if not completion.numel():
            raise RuntimeError("The policy generated no tokens.")
        self.generated_turns.append(GeneratedTurn(prompt, completion))
        decoded = self._processor.batch_decode(
            completion, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        return decoded, prompt_length, completion.shape[-1]

    def completion_log_probs(self, turn: GeneratedTurn) -> torch.Tensor:
        device = self._resolve_io_device()
        completion = turn.completion.to(device)
        inputs = {key: tensor.to(device) for key, tensor in turn.prompt.items()}
        inputs["input_ids"] = torch.cat((inputs["input_ids"], completion), dim=-1)
        if "attention_mask" in inputs:
            mask = inputs["attention_mask"]
            inputs["attention_mask"] = torch.cat((mask, torch.ones_like(completion, dtype=mask.dtype)), dim=-1)
        for name in ("token_type_ids", "mm_token_type_ids"):
            if name in inputs:
                token_types = inputs[name]
                inputs[name] = torch.cat((token_types, torch.zeros_like(completion, dtype=token_types.dtype)), dim=-1)
        # The model recomputes multimodal positions for the extended prompt.
        inputs.pop("position_ids", None)
        output = self._model(**inputs, use_cache=False, logits_to_keep=completion.shape[-1] + 1)
        logits = output.logits[:, :-1, :].float().squeeze(0) / self.temperature
        logits[:, self.media_token_ids] = -torch.inf
        return -F.cross_entropy(logits, completion.squeeze(0), reduction="none")


def rollout(
    runner: GrpoRunner,
    row: dict,
    cfg: InferenceConfig,
    max_turns: int,
    judge: Callable[[str, str, str], dict] | None,
    local_answer_only: bool,
) -> tuple[list[GeneratedTurn], Reward]:
    runner.generated_turns = []
    with tempfile.TemporaryDirectory(prefix="opensearch-grpo-") as intermediate:
        trajectory = pipeline.process_single_case(
            row, runner, intermediate, row["case_idx"], inference_cfg=cfg,
            max_turns=max_turns, save_trajectory=False, local_answer_only=local_answer_only,
        )
    turns = trajectory["turns"]
    for turn in turns:
        error = turn.get("error") or turn.get("response", {}).get("raw_response", {}).get("error")
        if error:
            raise RuntimeError(f"Rollout failed for {row['data_id']}: {error}")
    if len(turns) != len(runner.generated_turns):
        raise RuntimeError("The rollout and generated-token records do not align.")
    reward = score_rollout(turns, row["answer"], question=row["prompt"][0]["content"], judge=judge)
    return runner.generated_turns[:reward.retained_turns], reward


def update_group(runner, optimizer, parameters, samples, advantages, policy_epochs: int) -> int:
    weighted_turns = [(turn, advantage) for turns, advantage in zip(samples, advantages) if advantage for turn in turns]
    if not weighted_turns:
        return 0

    with torch.no_grad():
        old_log_probs = [runner.completion_log_probs(turn).cpu() for turn, _ in weighted_turns]
    updates = 0
    for _ in range(policy_epochs):
        optimizer.zero_grad(set_to_none=True)
        for (turn, advantage), old in zip(weighted_turns, old_log_probs):
            current = runner.completion_log_probs(turn)
            # Match the repository's SAPO temperatures and sequence-mean token sum.
            tau = 1.0 if advantage > 0 else 1.05
            ratio = ((current - old.to(current.device)).clamp(-20.0, 20.0) / tau).exp()
            loss = -advantage * ratio.sum() / len(samples)
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Non-finite GRPO loss.")
            loss.backward()

        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        if norm.item() > 0:
            optimizer.step()
            updates += 1
    return updates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--data", required=True, type=Path, help="RL training JSONL with local image paths")
    parser.add_argument("--image-root", type=Path, help="Additional root for relative image paths")
    parser.add_argument("--output-dir", required=True, type=Path, help="A new directory for the final adapter")
    parser.add_argument("--reward-mode", choices=("rules", "llm-judge", "hybrid-judge"), default="rules",
                        help="Use a local LLM judge for final answer accuracy")
    parser.add_argument("--local-answer-only", action="store_true",
                        help="Run an image-and-answer pilot with external tools disabled")
    parser.add_argument("--limit", type=int, default=0, help="Number of questions, or 0 for one pass over the file")
    parser.add_argument("--max-answer-words", type=int, default=0, help="Sample only questions with a short reference answer")
    parser.add_argument("--stop-after-updated-groups", type=int, default=0, help="Stop the pilot after this many groups produce updates")
    parser.add_argument("--group-size", type=int, default=2)
    parser.add_argument("--max-turns", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--policy-epochs", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.limit, args.max_answer_words, args.stop_after_updated_groups) < 0:
        parser.error("Sample and early-stop limits must be nonnegative.")
    if args.group_size < 2 or min(args.max_turns, args.max_new_tokens, args.policy_epochs) < 1:
        parser.error("Use at least two rollouts per group and positive turn, token and policy limits.")
    if args.temperature <= 0 or args.learning_rate <= 0:
        parser.error("Temperature and learning rate must be positive.")
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}")
    if not torch.cuda.is_available():
        parser.error("This training entry point requires a CUDA GPU.")
    judge = None
    if args.reward_mode != "rules":
        if not LOCAL_JUDGE or (APP_ID and APP_KEY):
            parser.error("Set JUDGE_API_BASE_URL to a local /v1 endpoint and unset JUDGE_APP_ID and JUDGE_API_KEY.")
        judge = judge_with_percentage_check if args.reward_mode == "hybrid-judge" else judge_common

    with args.data.open() as source:
        data = [json.loads(line) for line in source if line.strip()]
    if args.max_answer_words:
        data = [task for task in data if has_short_answer(task["answer"], args.max_answer_words)]
    random.Random(args.seed).shuffle(data)
    data = data[:args.limit] if args.limit else data
    if not data:
        parser.error("No training questions match the requested selection.")

    # The official JSONL may resolve image paths relative to RL/rllm or to the dataset.
    roots = (args.data.parent, args.image_root or Path.cwd())
    for task in data:
        images = [
            next((root / ref for root in roots if (root / ref).is_file()), None)
            for ref in task["images"]
        ]
        if not images or any(path is None for path in images):
            parser.error(f"Missing local image for RL sample {task.get('id', task['question'])!r}.")
        task["local_images"] = images

    logging.basicConfig(level=logging.INFO)
    torch.manual_seed(args.seed)
    runner = GrpoRunner(args.base_model, args.adapter, args.temperature)
    runner.load()
    # Eval mode disables dropout, while gradients still flow into the trainable PEFT adapter.
    parameters = [parameter for parameter in runner._model.parameters() if parameter.requires_grad]
    if not parameters:
        raise RuntimeError("The SFT adapter has no trainable parameters.")
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate)
    cfg = InferenceConfig(temperature=args.temperature, max_tokens=args.max_new_tokens)

    total_updates = 0
    updated_groups = 0
    groups_with_reward_variation = 0
    groups = []
    for index, task in enumerate(data):
        row = {
            "data_id": f"rl_{index}",
            "case_idx": index,
            "answer": task["answer"],
            "prompt": [{"role": "user", "content": task["question"]}],
            "images": [path.read_bytes() for path in task["local_images"]],
        }
        samples, rewards = zip(*(
            rollout(runner, row, cfg, args.max_turns, judge, args.local_answer_only) for _ in range(args.group_size)
        ))
        advantages = group_advantages(list(rewards))
        updates = update_group(runner, optimizer, parameters, samples, advantages, args.policy_epochs)
        total_updates += updates
        updated_groups += bool(updates)
        reward_varies = len({reward.total for reward in rewards}) > 1
        groups_with_reward_variation += reward_varies
        group = {
            "question_index": index,
            "question_id": task.get("id", index),
            "reference": task["answer"],
            "reference_aliases": sorted(reference_aliases(task["answer"])),
            "reward_mode": args.reward_mode,
            "rewards": [asdict(reward) for reward in rewards],
            "advantages": advantages,
            "reward_varies": reward_varies,
            "optimizer_steps": updates,
        }
        groups.append(group)
        print(json.dumps(group, ensure_ascii=False), flush=True)
        if args.stop_after_updated_groups and updated_groups >= args.stop_after_updated_groups:
            break

    summary = {
        "reward_mode": args.reward_mode,
        "local_answer_only": args.local_answer_only,
        "questions_processed": len(groups),
        "groups_with_reward_variation": groups_with_reward_variation,
        "groups_updated": updated_groups,
        "optimizer_steps": total_updates,
    }
    print(json.dumps(summary), flush=True)
    if not total_updates:
        raise SystemExit("No optimizer update. See the reward variation and update counts above. No adapter saved.")
    args.output_dir.mkdir(parents=True)
    runner._model.save_pretrained(args.output_dir)
    (args.output_dir / "grpo_metrics.json").write_text(
        json.dumps({**summary, "groups": groups}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved final adapter after {total_updates} optimizer steps to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
