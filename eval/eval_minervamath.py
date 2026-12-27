import argparse
import json
import os

from transformers import AutoTokenizer
from vllm import LLM

from eval import (
    BenchmarkSpec,
    clean_model_name,
    evaluate_one_benchmark,
    set_random_seed,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate one Hugging Face model on math-ai/minervamath."
    )
    parser.add_argument("--model_path", required=True)
    parser.add_argument(
        "--dataset_path",
        default="/lustre/home/zdhs0108/ysm/data/minervamath/test.jsonl",
    )
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max_new_tokens", type=int, default=8192)
    parser.add_argument("--tensor_parallel_size", type=int, default=2)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument(
        "--output_dir",
        default="/lustre/home/zdhs0108/ysm/eval_results/minervamath",
    )
    args = parser.parse_args()

    if args.seed != 42:
        raise ValueError("The prior benchmark protocol fixes the evaluation seed at 42.")
    if args.n != 8:
        raise ValueError("Minerva-Math uses the same n=8 protocol as MATH500.")
    if not os.path.isfile(args.dataset_path):
        raise FileNotFoundError(args.dataset_path)

    set_random_seed(args.seed)
    spec = BenchmarkSpec(
        name="minervamath",
        path=args.dataset_path,
        question_key="question",
        answer_key="answer",
        n=args.n,
        metrics=(f"maj@{args.n}", f"avg@{args.n}"),
        max_samples=args.max_samples,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        use_fast=True,
        trust_remote_code=True,
    )
    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )

    model_name = clean_model_name(args.model_path)
    benchmark_dir = os.path.join(args.output_dir, model_name, spec.name)
    summary = evaluate_one_benchmark(
        llm=llm,
        tokenizer=tokenizer,
        model_path=args.model_path,
        spec=spec,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        output_dir=benchmark_dir,
    )
    summary["model_path"] = args.model_path
    summary["evaluation_seed"] = args.seed

    merged_path = os.path.join(args.output_dir, model_name, "all_benchmarks_summary.json")
    with open(merged_path, "w", encoding="utf-8") as f:
        json.dump({spec.name: summary}, f, ensure_ascii=False, indent=2)
    with open(
        os.path.join(benchmark_dir, "minervamath_summary.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved merged summary to: {merged_path}")


if __name__ == "__main__":
    main()
