import argparse
import json
import os
import random
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

try:
    from math_verify import parse as mv_parse
    from math_verify import verify as mv_verify
    HAS_MATH_VERIFY = True
except Exception:
    HAS_MATH_VERIFY = False


os.environ["TOKENIZERS_PARALLELISM"] = "false"


@dataclass
class BenchmarkSpec:
    name: str
    path: str
    question_key: str
    answer_key: str
    n: int
    metrics: Sequence[str]
    max_samples: int = -1


BENCHMARK_SPECS: Dict[str, BenchmarkSpec] = {
    "aime24": BenchmarkSpec(
        name="aime24",
        path="/root/ysm/data/AIME24/data/aime2024.parquet",
        question_key="problem",
        answer_key="solution",
        n=32,
        metrics=("maj@32", "avg@32"),
    ),
    "aime25": BenchmarkSpec(
        name="aime25",
        path="/root/ysm/data/AIME25/aime2025.jsonl",
        question_key="problem",
        answer_key="answer",
        n=32,
        metrics=("maj@32", "avg@32"),
    ),
    "aime26": BenchmarkSpec(
        name="aime26",
        path="/root/ysm/data/AIME26/aime2026.jsonl",
        question_key="problem",
        answer_key="answer",
        n=32,
        metrics=("maj@32", "avg@32"),
    ),
    "math500": BenchmarkSpec(
        name="math500",
        path="/root/ysm/data/MATH-500/math500.jsonl",
        question_key="problem",
        answer_key="answer",
        n=8,
        metrics=("maj@8", "avg@8"),
    ),
    "amc23": BenchmarkSpec(
        name="amc23",
        path="/root/ysm/data/AMC23/AMC23.parquet",
        question_key="question",
        answer_key="answer",
        n=16,
        metrics=("maj@16", "avg@16"),
    ),
}


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_jsonl(file_path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_parquet(file_path: str) -> List[Dict[str, Any]]:
    df = pd.read_parquet(file_path)
    return df.to_dict(orient="records")


def read_dataset(path: str) -> List[Dict[str, Any]]:
    if os.path.isfile(path):
        suffix = os.path.splitext(path)[1].lower()
        if suffix in (".jsonl", ".json"):
            return read_jsonl(path)
        if suffix == ".parquet":
            return read_parquet(path)
        raise ValueError(f"Unsupported file type: {path}")

    if os.path.isdir(path):
        try:
            from datasets import load_from_disk
        except Exception as e:
            raise RuntimeError(
                f"Path is a directory ({path}), but `datasets` is unavailable to load it."
            ) from e
        ds = load_from_disk(path)
        if "test" in ds:
            rows = ds["test"]
        elif "train" in ds:
            rows = ds["train"]
        else:
            rows = ds
        return [dict(x) for x in rows]

    raise FileNotFoundError(f"Dataset path not found: {path}")

def apply_llama_base_prompt(question: str) -> str:
    return (
        "Please solve the following math problem step by step.\n"
        "Always end with exactly one line in the format: Final answer: \\boxed{...}\n\n"
        "Problem:\n"
        "If a + b = 10 and ab = 21, compute a^2 + b^2.\n\n"
        "Solution:\n"
        "We use a^2 + b^2 = (a+b)^2 - 2ab.\n"
        "Thus a^2 + b^2 = 10^2 - 2 \\cdot 21 = 100 - 42 = 58.\n"
        "Final answer: \\boxed{58}\n\n"
        "Problem:\n"
        + question.strip()
        + "\n\nSolution:\n"
    )

def build_prompt(question: str, tokenizer: AutoTokenizer, model_path: str) -> str:
    return apply_llama_base_prompt(question)

    
def collect_stop_strings(tokenizer: AutoTokenizer) -> List[str]:
    candidates = [
        "<|im_end|>",
        "<|endoftext|>",
        "<|eot_id|>",
        "<|end|>",
    ]
    for attr in ("eos_token", "sep_token", "pad_token"):
        value = getattr(tokenizer, attr, None)
        if isinstance(value, str) and value:
            candidates.append(value)

    seen = set()
    stops: List[str] = []
    for s in candidates:
        if not s or s in seen:
            continue
        seen.add(s)
        stops.append(s)
    return stops


def collect_stop_token_ids(tokenizer: AutoTokenizer) -> List[int]:
    token_ids: List[int] = []
    for attr in ("eos_token_id", "pad_token_id", "sep_token_id"):
        value = getattr(tokenizer, attr, None)
        if isinstance(value, int) and value >= 0 and value not in token_ids:
            token_ids.append(value)

    additional = getattr(tokenizer, "additional_special_tokens", None) or []
    for token in additional:
        if token in {"<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end|>"}:
            try:
                tid = tokenizer.convert_tokens_to_ids(token)
            except Exception:
                tid = None
            if isinstance(tid, int) and tid >= 0 and tid not in token_ids:
                token_ids.append(tid)
    return token_ids


def _extract_boxed_content(text: str) -> str:
    key = "\\boxed{"
    idx = text.rfind(key)
    if idx == -1:
        return ""

    i = idx + len(key)
    depth = 1
    out = []
    while i < len(text):
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
            out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip()


def _to_decimal(value: Any) -> Optional[Decimal]:
    s = _normalize_text(value)
    if not s:
        return None
    if '/' in s:
        num, den = s.split('/', 1)
        try:
            den_dec = Decimal(den)
            if den_dec == 0:
                return None
            return Decimal(num) / den_dec
        except (InvalidOperation, ValueError, ZeroDivisionError):
            return None
    try:
        return Decimal(s)
    except InvalidOperation:
        return None


def _numeric_equal(a: Any, b: Any) -> bool:
    da = _to_decimal(a)
    db = _to_decimal(b)
    if da is None or db is None:
        return False
    return da == db


def _normalize_text(x: Any) -> str:
    if x is None:
        return ""
    s = str(x).strip()
    s = s.replace("$", "")
    s = s.replace(",", "")
    s = s.replace(" ", "")
    s = s.replace("\n", "")
    if s.endswith("."):
        s = s[:-1]
    return s


def _fallback_extract_answer(text: str) -> str:
    boxed = _extract_boxed_content(text)
    if boxed:
        return _normalize_text(boxed)

    nums = re.findall(r"-?\d+(?:/\d+)?(?:\.\d+)?", text)
    if nums:
        return _normalize_text(nums[-1])
    return _normalize_text(text)


def trim_response_for_display(text: str) -> str:
    boxed = _extract_boxed_content(text)
    if boxed:
        last_boxed_start = text.rfind("\\boxed{")
        if last_boxed_start != -1:
            i = last_boxed_start + len("\\boxed{")
            depth = 1
            while i < len(text):
                ch = text[i]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return text[: i + 1]
                i += 1
    return text


def parse_answer(text: Any) -> Any:
    raw = trim_response_for_display(str(text))

    if HAS_MATH_VERIFY:
        try:
            parsed = mv_parse(raw)
            if isinstance(parsed, (list, tuple)):
                if len(parsed) > 1 and parsed[1] not in ("", None):
                    return parsed[1]
                if len(parsed) > 0:
                    return parsed[0]
                return ""
            return parsed
        except Exception:
            pass

    return _fallback_extract_answer(raw)


def verify_answer(pred: Any, gold: Any) -> bool:
    if HAS_MATH_VERIFY:
        try:
            if bool(mv_verify(gold, pred)):
                return True
        except Exception:
            pass
    if _numeric_equal(pred, gold):
        return True
    return _normalize_text(pred) == _normalize_text(gold)


def majority_by_equivalence(parsed_predictions: Sequence[Any]) -> Any:
    groups: List[Tuple[Any, int]] = []
    for pred in parsed_predictions:
        if pred in ("", None):
            continue
        matched = False
        for i, (rep, cnt) in enumerate(groups):
            if verify_answer(pred, rep):
                groups[i] = (rep, cnt + 1)
                matched = True
                break
        if not matched:
            groups.append((pred, 1))
    if not groups:
        return ""
    groups.sort(key=lambda x: x[1], reverse=True)
    return groups[0][0]


def _gold_to_eval_form(gold_raw: Any) -> Any:
    g = str(gold_raw)
    if "\\boxed" in g:
        return parse_answer(g)
    return parse_answer(f"\\boxed{{{g}}}")


def evaluate_one_benchmark(
    llm: LLM,
    tokenizer: AutoTokenizer,
    model_path: str,
    spec: BenchmarkSpec,
    temperature: float,
    max_new_tokens: int,
    output_dir: str,
) -> Dict[str, Any]:
    data = read_dataset(spec.path)
    if spec.max_samples > 0:
        data = data[: spec.max_samples]

    prompts = [build_prompt(str(x[spec.question_key]), tokenizer, model_path) for x in data]

    stop_strings = collect_stop_strings(tokenizer)
    stop_token_ids = collect_stop_token_ids(tokenizer)
    sampling_params = SamplingParams(
        n=spec.n,
        temperature=temperature,
        max_tokens=max_new_tokens,
        top_p=0.7,
        top_k=-1,
        seed=42,
        stop=stop_strings,
    )
    if stop_token_ids:
        sampling_params.stop_token_ids = stop_token_ids

    outputs = llm.generate(prompts, sampling_params=sampling_params, use_tqdm=True)

    metric_values: Dict[str, List[int]] = {m: [] for m in spec.metrics}
    per_example: List[Dict[str, Any]] = []

    pass_ks = sorted(
        {int(m.split("@")[1]) for m in spec.metrics if m.startswith("pass@")}
    )
    maj_ks = sorted(
        {int(m.split("@")[1]) for m in spec.metrics if m.startswith("maj@")}
    )
    avg_ks = sorted(
        {int(m.split("@")[1]) for m in spec.metrics if m.startswith("avg@")}
    )

    for row, out in zip(data, outputs):
        gold_eval = _gold_to_eval_form(row[spec.answer_key])
        raw_responses = [trim_response_for_display(resp.text) for resp in out.outputs]
        parsed_responses = [parse_answer(r) for r in raw_responses]
        flags = [int(verify_answer(p, gold_eval)) for p in parsed_responses]

        cur_metrics: Dict[str, int] = {}

        for k in pass_ks:
            value = int(any(flags[:k]))
            key = f"pass@{k}"
            if key in metric_values:
                metric_values[key].append(value)
                cur_metrics[key] = value

        for k in maj_ks:
            maj_pred = majority_by_equivalence(parsed_responses[:k])
            value = int(verify_answer(maj_pred, gold_eval))
            key = f"maj@{k}"
            if key in metric_values:
                metric_values[key].append(value)
                cur_metrics[key] = value

        for k in avg_ks:
            denom = min(k, len(flags))
            value = (float(sum(flags[:k])) / denom) if denom > 0 else 0.0
            key = f"avg@{k}"
            if key in metric_values:
                metric_values[key].append(value)
                cur_metrics[key] = value

        per_example.append(
            {
                "question": row[spec.question_key],
                "gold": row[spec.answer_key],
                "responses": raw_responses,
                "parsed_responses": [str(x) for x in parsed_responses],
                "metrics": cur_metrics,
            }
        )

    summary = {
        "benchmark": spec.name,
        "dataset_path": spec.path,
        "num_samples": len(data),
        "n": spec.n,
        "temperature": temperature,
        "max_new_tokens": max_new_tokens,
    }
    for metric in spec.metrics:
        vals = metric_values[metric]
        summary[metric] = float(np.mean(vals)) if vals else 0.0

    os.makedirs(output_dir, exist_ok=True)
    with open(
        os.path.join(output_dir, f"{spec.name}_summary.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(
        os.path.join(output_dir, f"{spec.name}_details.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(per_example, f, ensure_ascii=False, indent=2)

    return summary


def clean_model_name(model_path: str) -> str:
    base = os.path.basename(model_path.rstrip("/\\"))
    return base.replace("/", "_")


def parse_benchmark_list(x: str) -> List[str]:
    x = x.strip().lower()
    if x == "all":
        return list(BENCHMARK_SPECS.keys())
    names = [v.strip().lower() for v in x.split(",") if v.strip()]
    invalid = [n for n in names if n not in BENCHMARK_SPECS]
    if invalid:
        raise ValueError(f"Unknown benchmark(s): {invalid}")
    return names


def override_paths_from_args(args: argparse.Namespace) -> None:
    if args.aime24_path:
        BENCHMARK_SPECS["aime24"].path = args.aime24_path
    if args.aime25_path:
        BENCHMARK_SPECS["aime25"].path = args.aime25_path
    if args.aime26_path:
        BENCHMARK_SPECS["aime26"].path = args.aime26_path
    if args.math500_path:
        BENCHMARK_SPECS["math500"].path = args.math500_path
    if args.amc23_path:
        BENCHMARK_SPECS["amc23"].path = args.amc23_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate one model on 5 benchmarks from 实验评估脚本编写.pdf"
    )
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--benchmarks", type=str, default="all")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max_new_tokens", type=int, default=8192)
    parser.add_argument("--tensor_parallel_size", type=int, default=2)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="results_five_benchmarks")

    parser.add_argument("--aime24_path", type=str, default=None)
    parser.add_argument("--aime25_path", type=str, default=None)
    parser.add_argument("--aime26_path", type=str, default=None)
    parser.add_argument("--math500_path", type=str, default=None)
    parser.add_argument("--amc23_path", type=str, default=None)
    # 新增参数：控制从哪个 benchmark 开始
    parser.add_argument("--start_from", type=str, default=None,
                       help="从指定的 benchmark 开始测试（包含该 benchmark），跳过之前的所有 benchmark")

    args = parser.parse_args()
    set_random_seed(args.seed)
    override_paths_from_args(args)

    selected = parse_benchmark_list(args.benchmarks)
    # ========== 新增：处理从指定 benchmark 开始 ==========
    if args.start_from:
        start_from = args.start_from.strip().lower()
        if start_from not in BENCHMARK_SPECS:
            raise ValueError(f"未知的起始 benchmark: {args.start_from}。可用的有: {list(BENCHMARK_SPECS.keys())}")
        if start_from not in selected:
            raise ValueError(f"起始 benchmark '{args.start_from}' 不在选定的测试列表中。当前选定的列表: {selected}")
        
        start_idx = selected.index(start_from)
        skipped = selected[:start_idx]
        selected = selected[start_idx:]
        
        if skipped:
            print(f"⚠️  跳过以下 benchmarks: {skipped}")
        print(f"✓ 将从 '{args.start_from}' 开始测试，待测试列表: {selected}")
    # =====================================================
    
    for name in selected:
        if not os.path.exists(BENCHMARK_SPECS[name].path):
            raise FileNotFoundError(
                f"{name} path does not exist: {BENCHMARK_SPECS[name].path}"
            )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, use_fast=True, trust_remote_code=True
    )

    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )

    model_name = clean_model_name(args.model_path)
    root_out = os.path.join(args.output_dir, model_name)
    os.makedirs(root_out, exist_ok=True)

    all_results: Dict[str, Dict[str, Any]] = {}
    for name in selected:
        spec = BENCHMARK_SPECS[name]
        bench_out = os.path.join(root_out, name)
        print(f"========== Evaluating {name} ==========")
        summary = evaluate_one_benchmark(
            llm=llm,
            tokenizer=tokenizer,
            model_path=args.model_path,
            spec=spec,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            output_dir=bench_out,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        all_results[name] = summary

    merged_path = os.path.join(root_out, "all_benchmarks_summary_llama.json")
    with open(merged_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"Saved merged summary to: {merged_path}")


if __name__ == "__main__":
    main()
