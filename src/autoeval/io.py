# src/autoeval/io.py
import json
import os
from datetime import datetime
from typing import Any, Dict


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def append_jsonl(path: str, record: Dict[str, Any]) -> None:
    dirpath = os.path.dirname(path)
    if dirpath:
        ensure_dir(dirpath)

    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def now_iso() -> str:
    return datetime.utcnow().isoformat() + "Z"
