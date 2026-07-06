from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable, Sequence


ALLOWED_ROLES = {"system", "user", "assistant"}


def read_jsonl(path: str | Path) -> list[dict]:
    records: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number} is not valid JSON") from exc
    return records


def write_jsonl(path: str | Path, records: Iterable[dict]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def normalize_messages(record: dict) -> dict:
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("instruction record must contain a non-empty messages list")

    normalized = []
    for message in messages:
        role = str(message.get("role", "")).strip().lower()
        content = str(message.get("content", "")).strip()
        if role not in ALLOWED_ROLES:
            raise ValueError(f"unsupported role: {role}")
        if not content:
            raise ValueError("message content cannot be empty")
        normalized.append({"role": role, "content": content})

    if normalized[-1]["role"] != "assistant":
        raise ValueError("last message must be an assistant answer")
    return {"messages": normalized}


def normalize_preference(record: dict) -> dict:
    prompt = str(record.get("prompt", "")).strip()
    chosen = str(record.get("chosen", "")).strip()
    rejected = str(record.get("rejected", "")).strip()
    if not prompt or not chosen or not rejected:
        raise ValueError("preference record requires prompt, chosen and rejected")
    if chosen == rejected:
        raise ValueError("chosen and rejected answers must differ")
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected}


def train_eval_split(records: Sequence[dict], eval_ratio: float, seed: int) -> tuple[list[dict], list[dict]]:
    if not records:
        raise ValueError("cannot split an empty dataset")
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    eval_size = max(1, int(len(shuffled) * eval_ratio)) if len(shuffled) > 1 else 1
    eval_records = shuffled[:eval_size]
    train_records = shuffled[eval_size:] or shuffled
    return train_records, eval_records
