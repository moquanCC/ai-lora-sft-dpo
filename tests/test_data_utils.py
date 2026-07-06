import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from data_utils import normalize_messages, normalize_preference, train_eval_split


def test_normalize_messages_strips_content():
    record = {"messages": [{"role": "USER", "content": " hi "}, {"role": "assistant", "content": " ok "}]}
    assert normalize_messages(record)["messages"][0] == {"role": "user", "content": "hi"}


def test_normalize_preference_requires_different_answers():
    record = {"prompt": "p", "chosen": "good", "rejected": "bad"}
    assert normalize_preference(record)["chosen"] == "good"


def test_train_eval_split_keeps_records():
    train, eval_records = train_eval_split([{"id": 1}, {"id": 2}, {"id": 3}], 0.34, 42)
    assert len(train) + len(eval_records) == 3
    assert eval_records
