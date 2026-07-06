from __future__ import annotations

import argparse
from pathlib import Path

from data_utils import normalize_messages, normalize_preference, read_jsonl, train_eval_split, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean and split SFT/DPO datasets.")
    parser.add_argument("--instruction-data", required=True)
    parser.add_argument("--preference-data", required=True)
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--eval-ratio", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)

    sft_records = [normalize_messages(record) for record in read_jsonl(args.instruction_data)]
    dpo_records = [normalize_preference(record) for record in read_jsonl(args.preference_data)]

    sft_train, sft_eval = train_eval_split(sft_records, args.eval_ratio, args.seed)
    dpo_train, dpo_eval = train_eval_split(dpo_records, args.eval_ratio, args.seed)

    write_jsonl(output_dir / "sft_train.jsonl", sft_train)
    write_jsonl(output_dir / "sft_eval.jsonl", sft_eval)
    write_jsonl(output_dir / "dpo_train.jsonl", dpo_train)
    write_jsonl(output_dir / "dpo_eval.jsonl", dpo_eval)
    write_jsonl(output_dir / "eval_prompts.jsonl", [{"prompt": r["messages"][-2]["content"] if len(r["messages"]) > 1 else r["messages"][0]["content"]} for r in sft_eval])

    print(f"Prepared {len(sft_train)} SFT train / {len(sft_eval)} SFT eval records.")
    print(f"Prepared {len(dpo_train)} DPO train / {len(dpo_eval)} DPO eval records.")


if __name__ == "__main__":
    main()
