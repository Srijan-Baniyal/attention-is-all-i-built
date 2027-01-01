"""Load simple tab-separated parallel text corpora."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ParallelExample:
    source: str
    target: str


def read_parallel_tsv(path: str | Path) -> list[ParallelExample]:
    """Read UTF-8 rows formatted as `source<TAB>target`; blank rows are ignored."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"parallel corpus not found: {path}")
    examples: list[ParallelExample] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                continue
            if "\t" not in line:
                raise ValueError(f"{path}:{line_number}: expected source and target separated by a tab")
            source, target = line.split("\t", maxsplit=1)
            source, target = source.strip(), target.strip()
            if not source or not target:
                raise ValueError(f"{path}:{line_number}: source and target must both be non-empty")
            examples.append(ParallelExample(source, target))
    if not examples:
        raise ValueError(f"parallel corpus is empty: {path}")
    return examples
