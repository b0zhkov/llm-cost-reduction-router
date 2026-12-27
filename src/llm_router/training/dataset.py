"""Leakage-free bilingual routing dataset loading and group-aware splits."""

from __future__ import annotations

import json
import os
import random
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Language = Literal["en", "bg"]
Domain = Literal[
    "ai_sanitizator",
    "user-rights-rag",
    "summarization",
    "extraction",
    "code_math",
]

_REQUIRED_FIELDS = (
    "id",
    "group_id",
    "domain",
    "language",
    "prompt",
    "local_quality",
    "frontier_quality",
    "local_sufficient",
    "prompt_tokens",
    "completion_tokens",
)


@dataclass(frozen=True, slots=True)
class RoutingExample:
    """One labeled routing prompt with local vs frontier quality scores."""

    id: str
    group_id: str
    domain: str
    language: Language
    prompt: str
    local_quality: float
    frontier_quality: float
    local_sufficient: int
    prompt_tokens: int
    completion_tokens: int

    def as_dict(self) -> dict[str, str | float | int]:
        return {
            "id": self.id,
            "group_id": self.group_id,
            "domain": self.domain,
            "language": self.language,
            "prompt": self.prompt,
            "local_quality": self.local_quality,
            "frontier_quality": self.frontier_quality,
            "local_sufficient": self.local_sufficient,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }


@dataclass(frozen=True, slots=True)
class DatasetSplits:
    """Group-disjoint train / validation / test partitions."""

    train: tuple[RoutingExample, ...]
    val: tuple[RoutingExample, ...]
    test: tuple[RoutingExample, ...]

    def group_ids(self) -> dict[str, frozenset[str]]:
        return {
            "train": frozenset(example.group_id for example in self.train),
            "val": frozenset(example.group_id for example in self.val),
            "test": frozenset(example.group_id for example in self.test),
        }


def default_dataset_path() -> Path:
    """Resolve the curated benchmark JSONL from env or the repository layout."""

    env_path = os.environ.get("ROUTER_DATASET_PATH")
    if env_path:
        return Path(env_path)
    candidates = (
        Path.cwd() / "data" / "router_benchmark.jsonl",
        Path(__file__).resolve().parents[3] / "data" / "router_benchmark.jsonl",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def load_dataset(path: str | Path | None = None) -> list[RoutingExample]:
    """Load and validate ``router_benchmark.jsonl``."""

    dataset_path = Path(path) if path is not None else default_dataset_path()
    if not dataset_path.is_file():
        raise FileNotFoundError(f"routing dataset not found: {dataset_path}")

    examples: list[RoutingExample] = []
    seen_ids: set[str] = set()
    with dataset_path.open(encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            payload = json.loads(line)
            example = _parse_example(payload, line_number=line_number)
            if example.id in seen_ids:
                raise ValueError(f"duplicate example id {example.id!r} at line {line_number}")
            seen_ids.add(example.id)
            examples.append(example)
    if not examples:
        raise ValueError(f"routing dataset is empty: {dataset_path}")
    return examples


def split_by_group(
    records: Sequence[RoutingExample],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 13,
) -> DatasetSplits:
    """Stratified group split. Paraphrases that share ``group_id`` stay together.

    Stratification key is ``(domain, language, majority local_sufficient)``.
    Raises ``AssertionError`` if any group leaks across splits.
    """

    _validate_ratios(train_ratio, val_ratio, test_ratio)
    if not records:
        raise ValueError("cannot split an empty dataset")

    grouped: dict[str, list[RoutingExample]] = defaultdict(list)
    for record in records:
        grouped[record.group_id].append(record)

    strata: dict[tuple[str, str, int], list[str]] = defaultdict(list)
    for group_id, members in grouped.items():
        strata[_stratum_key(members)].append(group_id)

    rng = random.Random(seed)
    train_groups: list[str] = []
    val_groups: list[str] = []
    test_groups: list[str] = []

    for key in sorted(strata):
        group_ids = list(strata[key])
        rng.shuffle(group_ids)
        assigned_train, assigned_val, assigned_test = _partition_groups(
            group_ids,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
        )
        train_groups.extend(assigned_train)
        val_groups.extend(assigned_val)
        test_groups.extend(assigned_test)

    splits = DatasetSplits(
        train=_collect(grouped, train_groups),
        val=_collect(grouped, val_groups),
        test=_collect(grouped, test_groups),
    )
    assert_no_group_leakage(splits)
    return splits


def assert_no_group_leakage(splits: DatasetSplits) -> None:
    """Fail if any ``group_id`` appears in more than one split."""

    ids = splits.group_ids()
    overlaps = {
        "train_and_val": ids["train"] & ids["val"],
        "train_and_test": ids["train"] & ids["test"],
        "val_and_test": ids["val"] & ids["test"],
    }
    leaked = {name: sorted(values) for name, values in overlaps.items() if values}
    if leaked:
        raise AssertionError(f"group leakage across splits: {leaked}")

    assigned = ids["train"] | ids["val"] | ids["test"]
    if not splits.train or not splits.val or not splits.test:
        raise AssertionError("each split must contain at least one group")
    if len(assigned) != len(ids["train"]) + len(ids["val"]) + len(ids["test"]):
        raise AssertionError("group assignment is not a partition")


def write_dataset(records: Iterable[RoutingExample], path: str | Path) -> None:
    """Write records as JSONL with stable key order."""

    dataset_path = Path(path)
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    with dataset_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.as_dict(), ensure_ascii=False) + "\n")


def _parse_example(payload: Mapping[str, object], *, line_number: int) -> RoutingExample:
    missing = [field for field in _REQUIRED_FIELDS if field not in payload]
    if missing:
        raise ValueError(f"line {line_number} missing fields: {missing}")

    language = payload["language"]
    if language not in ("en", "bg"):
        raise ValueError(f"line {line_number} has invalid language {language!r}")

    local_sufficient = _as_int(
        payload["local_sufficient"], field="local_sufficient", line=line_number
    )
    if local_sufficient not in (0, 1):
        raise ValueError(f"line {line_number} local_sufficient must be 0 or 1")

    local_quality = _as_float(payload["local_quality"], field="local_quality", line=line_number)
    frontier_quality = _as_float(
        payload["frontier_quality"], field="frontier_quality", line=line_number
    )
    if not 0.0 <= local_quality <= 1.0 or not 0.0 <= frontier_quality <= 1.0:
        raise ValueError(f"line {line_number} quality scores must be in [0, 1]")

    prompt = str(payload["prompt"]).strip()
    if not prompt:
        raise ValueError(f"line {line_number} prompt is empty")

    return RoutingExample(
        id=str(payload["id"]),
        group_id=str(payload["group_id"]),
        domain=str(payload["domain"]),
        language=language,
        prompt=prompt,
        local_quality=local_quality,
        frontier_quality=frontier_quality,
        local_sufficient=local_sufficient,
        prompt_tokens=_as_int(payload["prompt_tokens"], field="prompt_tokens", line=line_number),
        completion_tokens=_as_int(
            payload["completion_tokens"], field="completion_tokens", line=line_number
        ),
    )


def _as_int(value: object, *, field: str, line: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise ValueError(f"line {line} field {field} must be an integer")
    return int(value)


def _as_float(value: object, *, field: str, line: int) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise ValueError(f"line {line} field {field} must be a float")
    return float(value)


def _stratum_key(members: Sequence[RoutingExample]) -> tuple[str, str, int]:
    first = members[0]
    positives = sum(member.local_sufficient for member in members)
    majority = 1 if positives * 2 >= len(members) else 0
    return (first.domain, first.language, majority)


def _partition_groups(
    group_ids: Sequence[str],
    *,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> tuple[list[str], list[str], list[str]]:
    n_groups = len(group_ids)
    if n_groups == 1:
        return [group_ids[0]], [], []
    if n_groups == 2:
        return [group_ids[0]], [group_ids[1]], []

    n_test = max(1, round(n_groups * test_ratio))
    n_val = max(1, round(n_groups * val_ratio))
    n_train = n_groups - n_val - n_test
    if n_train < 1:
        n_train = 1
        leftover = n_groups - n_train
        n_val = max(1, leftover // 2)
        n_test = leftover - n_val
    train = list(group_ids[:n_train])
    val = list(group_ids[n_train : n_train + n_val])
    test = list(group_ids[n_train + n_val :])
    if not test:
        test = [val.pop()]
    return train, val, test


def _collect(
    grouped: Mapping[str, Sequence[RoutingExample]], group_ids: Sequence[str]
) -> tuple[RoutingExample, ...]:
    collected: list[RoutingExample] = []
    for group_id in group_ids:
        collected.extend(grouped[group_id])
    collected.sort(key=lambda example: example.id)
    return tuple(collected)


def _validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    total = train_ratio + val_ratio + test_ratio
    if min(train_ratio, val_ratio, test_ratio) <= 0.0:
        raise ValueError("split ratios must be positive")
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"split ratios must sum to 1.0, got {total}")
