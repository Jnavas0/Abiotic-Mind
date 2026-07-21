from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import ijson


_DATASET_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
_MAX_ROW_BYTES = 16 * 1024 * 1024
_MAX_SAMPLE_BYTES = 16 * 1024


class DatasetError(ValueError):
    """Raised when a dataset cannot be safely registered."""


@dataclass(slots=True)
class DatasetSummary:
    name: str
    format: str
    rows: int
    file_name: str
    sample: dict[str, Any]


def _validate_row(row: dict[str, Any], format_name: str, row_number: int) -> None:
    if format_name == "alpaca":
        if not isinstance(row.get("instruction"), str) or not isinstance(row.get("output"), str):
            raise DatasetError(f"Row {row_number} must contain string instruction and output fields.")
        if not row["instruction"].strip() or not row["output"].strip():
            raise DatasetError(f"Row {row_number} must contain non-empty instruction and output fields.")
    elif format_name == "alpaca_preference":
        if not isinstance(row.get("instruction"), str):
            raise DatasetError(f"Row {row_number} must contain a string instruction field.")
        if not isinstance(row.get("chosen"), str) or not isinstance(row.get("rejected"), str):
            raise DatasetError(f"Row {row_number} must contain string chosen and rejected fields.")
        if not row["chosen"].strip() or not row["rejected"].strip() or row["chosen"] == row["rejected"]:
            raise DatasetError(f"Row {row_number} must contain distinct, non-empty preference responses.")
    elif format_name == "pretrain":
        if not isinstance(row.get("text"), str) or not row["text"].strip():
            raise DatasetError(f"Row {row_number} must contain non-empty text.")
    elif format_name in {"openai", "sharegpt", "sharegpt_preference", "openai_kto"}:
        is_openai = format_name in {"openai", "openai_kto"}
        messages = row.get("messages" if is_openai else "conversations")
        if not isinstance(messages, list) or not messages:
            raise DatasetError(f"Row {row_number} must contain a non-empty message list.")
        for message in messages:
            if not isinstance(message, dict):
                raise DatasetError(f"Row {row_number} contains a message that is not an object.")
            role_key, content_key = (("role", "content") if is_openai else ("from", "value"))
            if not isinstance(message.get(role_key), str) or not isinstance(message.get(content_key), str):
                raise DatasetError(f"Row {row_number} contains an invalid message.")
            if not message[role_key].strip() or not message[content_key].strip():
                raise DatasetError(f"Row {row_number} contains an empty message role or content value.")
        if format_name == "sharegpt_preference":
            for field in ("chosen", "rejected"):
                response = row.get(field)
                if not isinstance(response, dict):
                    raise DatasetError(f"Row {row_number} must contain object {field} responses.")
                if not isinstance(response.get("from"), str) or not isinstance(response.get("value"), str):
                    raise DatasetError(f"Row {row_number} contains an invalid {field} response.")
            chosen = row["chosen"].get("value", "")
            rejected = row["rejected"].get("value", "")
            if not chosen.strip() or not rejected.strip() or chosen == rejected:
                raise DatasetError(f"Row {row_number} must contain distinct preference responses.")
        if format_name == "openai_kto" and not isinstance(row.get("label"), bool):
            raise DatasetError(f"Row {row_number} must contain a boolean label field.")


def inspect_dataset(path: Path) -> DatasetSummary:
    """Stream-validate a JSON/JSONL dataset without retaining it in memory."""

    suffix = path.suffix.lower()
    if suffix not in {".json", ".jsonl"}:
        raise DatasetError("Datasets must be .json or .jsonl files.")

    first: dict[str, Any] | None = None
    count = 0
    format_name: str | None = None

    def accept(value: Any) -> None:
        nonlocal first, count, format_name
        if not isinstance(value, dict):
            raise DatasetError(f"Row {count + 1} is not an object.")
        if first is None:
            first = value
            format_name = detect_format([value])
        assert format_name is not None
        count += 1
        _validate_row(value, format_name, count)

    if suffix == ".jsonl":
        with path.open("rb") as handle:
            line_number = 0
            while raw := handle.readline(_MAX_ROW_BYTES + 1):
                line_number += 1
                if len(raw) > _MAX_ROW_BYTES:
                    raise DatasetError(f"JSONL row {line_number} exceeds the 16 MiB row limit.")
                if not raw.strip():
                    continue
                try:
                    accept(json.loads(raw.decode("utf-8")))
                except UnicodeDecodeError as exc:
                    raise DatasetError(f"JSONL row {line_number} is not valid UTF-8.") from exc
                except json.JSONDecodeError as exc:
                    raise DatasetError(f"JSONL row {line_number} is invalid JSON.") from exc
    else:
        parsed_any = False
        try:
            with path.open("rb") as handle:
                for value in ijson.items(handle, "item"):
                    parsed_any = True
                    accept(value)
            if not parsed_any:
                with path.open("rb") as handle:
                    for value in ijson.items(handle, "data.item"):
                        parsed_any = True
                        accept(value)
        except (ijson.JSONError, UnicodeDecodeError) as exc:
            raise DatasetError("Dataset is not valid UTF-8 JSON.") from exc
        if not parsed_any:
            raise DatasetError("JSON datasets must contain an array, or an object with a data array.")

    if first is None or format_name is None:
        raise DatasetError("The dataset is empty.")
    return DatasetSummary(
        name="",
        format=format_name,
        rows=count,
        file_name=path.name,
        sample=_sample_preview(first),
    )


def _sample_preview(value: dict[str, Any]) -> dict[str, Any]:
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(encoded) <= _MAX_SAMPLE_BYTES:
        return value

    def compact(item: Any, depth: int = 0) -> Any:
        if depth >= 8:
            return "…"
        if isinstance(item, str):
            return item if len(item) <= 512 else item[:512] + "…"
        if isinstance(item, list):
            output = [compact(child, depth + 1) for child in item[:12]]
            if len(item) > 12:
                output.append(f"… {len(item) - 12} more items")
            return output
        if isinstance(item, dict):
            output = {
                str(key)[:128]: compact(child, depth + 1)
                for key, child in list(item.items())[:32]
            }
            if len(item) > 32:
                output["_more_fields"] = len(item) - 32
            return output
        return item

    preview = compact(value)
    preview["_sample_truncated"] = True
    if len(json.dumps(preview, ensure_ascii=False).encode("utf-8")) <= _MAX_SAMPLE_BYTES:
        return preview
    return {
        "_sample_truncated": True,
        "preview": encoded[: _MAX_SAMPLE_BYTES - 256].decode("utf-8", errors="replace"),
    }


def _read_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, raw in enumerate(handle, 1):
                if not raw.strip():
                    continue
                value = json.loads(raw)
                if not isinstance(value, dict):
                    raise DatasetError(f"JSONL row {line_number} is not an object.")
                rows.append(value)
        return rows
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if isinstance(value, dict) and isinstance(value.get("data"), list):
        value = value["data"]
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise DatasetError("JSON datasets must contain a list of objects.")
    return value


def detect_format(rows: Iterable[dict[str, Any]]) -> str:
    rows = list(rows)
    if not rows:
        raise DatasetError("The dataset is empty.")
    first = rows[0]
    if {"instruction", "chosen", "rejected"}.issubset(first):
        return "alpaca_preference"
    if {"instruction", "output"}.issubset(first):
        return "alpaca"
    if isinstance(first.get("conversations"), list) and {"chosen", "rejected"}.issubset(first):
        return "sharegpt_preference"
    if isinstance(first.get("conversations"), list):
        return "sharegpt"
    if isinstance(first.get("messages"), list) and isinstance(first.get("label"), bool):
        return "openai_kto"
    if isinstance(first.get("messages"), list):
        return "openai"
    if "text" in first:
        return "pretrain"
    raise DatasetError(
        "Expected supervised Alpaca/messages, preference chosen/rejected, KTO messages with labels, or pre-training text."
    )


def dataset_definition(file_name: str, format_name: str) -> dict[str, Any]:
    if format_name == "alpaca":
        return {
            "file_name": file_name,
            "columns": {
                "prompt": "instruction",
                "query": "input",
                "response": "output",
                "system": "system",
                "history": "history",
            },
        }
    if format_name == "sharegpt":
        return {
            "file_name": file_name,
            "formatting": "sharegpt",
            "columns": {"messages": "conversations"},
            "tags": {"role_tag": "from", "content_tag": "value", "user_tag": "human", "assistant_tag": "gpt"},
        }
    if format_name == "sharegpt_preference":
        return {
            "file_name": file_name,
            "ranking": True,
            "formatting": "sharegpt",
            "columns": {"messages": "conversations", "chosen": "chosen", "rejected": "rejected"},
            "tags": {"role_tag": "from", "content_tag": "value", "user_tag": "human", "assistant_tag": "gpt"},
        }
    if format_name == "alpaca_preference":
        return {
            "file_name": file_name,
            "ranking": True,
            "columns": {
                "prompt": "instruction",
                "query": "input",
                "chosen": "chosen",
                "rejected": "rejected",
                "system": "system",
            },
        }
    if format_name == "openai":
        return {
            "file_name": file_name,
            "formatting": "sharegpt",
            "columns": {"messages": "messages"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant"},
        }
    if format_name == "openai_kto":
        return {
            "file_name": file_name,
            "formatting": "sharegpt",
            "columns": {"messages": "messages", "kto_tag": "label"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant"},
        }
    return {"file_name": file_name, "columns": {"prompt": "text"}}


def validate_and_register(path: Path, *, name: str, dataset_dir: Path) -> DatasetSummary:
    if not _DATASET_NAME.fullmatch(name):
        raise DatasetError("Dataset name must use letters, numbers, dots, dashes, or underscores.")
    inspected = inspect_dataset(path)
    format_name = inspected.format
    dataset_dir.mkdir(parents=True, exist_ok=True)
    target = dataset_dir / f"{name}{path.suffix.lower()}"
    if path.resolve() != target.resolve():
        target.write_bytes(path.read_bytes())
    info_path = dataset_dir / "dataset_info.json"
    info: dict[str, Any] = {}
    if info_path.exists():
        with info_path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
            if isinstance(value, dict):
                info = value
    info[name] = dataset_definition(target.name, format_name)
    with info_path.open("w", encoding="utf-8") as handle:
        json.dump(info, handle, indent=2, ensure_ascii=False)
    return DatasetSummary(name=name, format=format_name, rows=inspected.rows, file_name=target.name, sample=inspected.sample)


def list_registered(dataset_dir: Path) -> list[dict[str, Any]]:
    info_path = dataset_dir / "dataset_info.json"
    if not info_path.exists():
        return []
    with info_path.open("r", encoding="utf-8") as handle:
        info = json.load(handle)
    output = []
    for name, definition in info.items():
        file_name = definition.get("file_name", "")
        file_path = dataset_dir / file_name
        try:
            rows = len(_read_rows(file_path)) if file_path.exists() else 0
        except (DatasetError, json.JSONDecodeError):
            rows = 0
        output.append({"name": name, "file_name": file_name, "rows": rows, "formatting": definition.get("formatting", "alpaca")})
    return output
