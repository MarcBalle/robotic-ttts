"""
RobotLog: a parser and container for the robotic-experiment log format.

Log structure
─────────────
  <key>:\n<value>\n  ...   ← header key/value pairs
  ---…---                  ← separator
  col1 col2(N) col3 …      ← column specification (N = number of sub-columns)
  ---…---                  ← separator
  <whitespace-separated data rows>
"""

import re
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any


# ──────────────────────────────────────────────────────────────────────────────
# Data containers
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ColumnSpec:
    """Describes one logical column in the log header."""
    name: str           # canonical name, e.g. "joints"
    width: int          # number of raw numeric columns it occupies (1 for scalars)
    index: int          # starting index in the flat data array


@dataclass
class RobotLog:
    """
    Parsed representation of one robot-experiment log file.

    Attributes
    ----------
    filepath : Path
        Source file.
    metadata : dict[str, str]
        Key/value pairs from the header section (keys are lower-cased).
    columns : list[ColumnSpec]
        Ordered list of logical columns with their widths and flat indices.
    data : np.ndarray  shape (n_rows, n_raw_cols)
        All numeric data as a float64 array.

    Usage
    -----
    log = RobotLog.load("logs_RobotExperiment_0001.txt")

    # Scalar field → 1-D array of length n_rows
    ts = log["timestamp"]

    # Vector field → 2-D array of shape (n_rows, width)
    joints = log["joints"]

    # Direct attribute access for metadata
    print(log.metadata["user id"])
    """

    filepath: Path
    metadata: dict[str, str]
    columns: list[ColumnSpec]
    data: np.ndarray          # shape (n_rows, total_raw_cols)

    # ── convenience ──────────────────────────────────────────────────────────

    @property
    def n_rows(self) -> int:
        return self.data.shape[0]

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]

    def __getitem__(self, name: str) -> np.ndarray:
        """
        Return the data for a logical column by name (case-insensitive).

        Returns a 1-D array for scalar columns, a 2-D array (n_rows × width)
        for multi-column fields.
        """
        name_lower = name.lower()
        for col in self.columns:
            if col.name.lower() == name_lower:
                sl = self.data[:, col.index: col.index + col.width]
                return sl[:, 0] if col.width == 1 else sl
        raise KeyError(f"Column '{name}' not found. Available: {self.column_names}")

    def __repr__(self) -> str:
        meta_str = ", ".join(f"{k}={v!r}" for k, v in self.metadata.items())
        cols_str = ", ".join(
            c.name if c.width == 1 else f"{c.name}({c.width})"
            for c in self.columns
        )
        return (
            f"RobotLog(\n"
            f"  file    = {self.filepath.name!r},\n"
            f"  rows    = {self.n_rows},\n"
            f"  columns = [{cols_str}],\n"
            f"  meta    = {{{meta_str}}}\n"
            f")"
        )

    # ── factory ──────────────────────────────────────────────────────────────

    @classmethod
    def load(cls, filepath: str | Path) -> "RobotLog":
        """Parse the log file at *filepath* and return a :class:`RobotLog`."""
        return _parse(Path(filepath))


# ──────────────────────────────────────────────────────────────────────────────
# Parser internals
# ──────────────────────────────────────────────────────────────────────────────

_SEPARATOR = re.compile(r"^-{3,}\s*$")
_COL_SPEC   = re.compile(r"^(\w+)(?:\((\d+)\))?$")   # name  or  name(N)


def _parse(path: Path) -> RobotLog:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()

    # ── 1. split into three sections separated by dashed lines ───────────────
    sep_indices = [i for i, ln in enumerate(lines) if _SEPARATOR.match(ln)]
    if len(sep_indices) < 2:
        raise ValueError(
            f"Expected at least 2 separator lines (---), found {len(sep_indices)}."
        )

    header_lines  = lines[: sep_indices[0]]
    col_line      = lines[sep_indices[0] + 1 : sep_indices[1]]
    data_lines    = lines[sep_indices[1] + 1 :]

    # ── 2. parse header (interleaved key / value lines) ──────────────────────
    metadata = _parse_header(header_lines)

    # ── 3. parse column specification ────────────────────────────────────────
    columns = _parse_columns(col_line)

    # ── 4. parse numeric data ────────────────────────────────────────────────
    data = _parse_data(data_lines)

    # ── 5. sanity-check column count ─────────────────────────────────────────
    total_width = sum(c.width for c in columns)
    if data.size > 0 and data.shape[1] != total_width:
        raise ValueError(
            f"Column spec totals {total_width} raw columns, "
            f"but data rows have {data.shape[1]} values."
        )

    return RobotLog(filepath=path, metadata=metadata, columns=columns, data=data)


def _parse_header(lines: list[str]) -> dict[str, str]:
    """
    Consume pairs of lines: odd lines are keys (ending with ':'), even are values.
    Lines that don't match a key pattern are attached to the previous value.
    """
    metadata: dict[str, str] = {}
    key: str | None = None

    for raw in lines:
        ln = raw.strip()
        if not ln:
            continue
        if ln.endswith(":"):
            key = ln[:-1].strip()   # strip trailing colon
        elif key is not None:
            metadata[key] = ln
            key = None

    return metadata


def _parse_columns(lines: list[str]) -> list[ColumnSpec]:
    """Parse the single header line that lists column names."""
    tokens: list[str] = []
    for ln in lines:
        tokens.extend(ln.split())

    columns: list[ColumnSpec] = []
    flat_idx = 0
    for token in tokens:
        m = _COL_SPEC.match(token)
        if not m:
            raise ValueError(f"Cannot parse column token: {token!r}")
        name  = m.group(1)
        width = int(m.group(2)) if m.group(2) else 1
        columns.append(ColumnSpec(name=name, width=width, index=flat_idx))
        flat_idx += width

    return columns


def _parse_data(lines: list[str]) -> np.ndarray:
    """Convert all non-empty data lines into a float64 ndarray."""
    rows: list[list[float]] = []
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        rows.append([float(v) for v in ln.split()])

    if not rows:
        return np.empty((0, 0), dtype=np.float64)

    # Validate uniform row length
    widths = {len(r) for r in rows}
    if len(widths) > 1:
        raise ValueError(f"Inconsistent row lengths in data section: {widths}")

    return np.array(rows, dtype=np.float64)


# ──────────────────────────────────────────────────────────────────────────────
# Quick demo
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/logs_RobotExperiment_0001.txt"
    log = RobotLog.load(path)

    print(log)
    print()

    # Example accesses
    ts     = log["timestamp"]
    joints = log["joints"]          # shape (n_rows, 6)
    cart   = log["cartessianPosition"]  # shape (n_rows, 3)

    print(f"Timestamp range : {ts[0]:.3f} → {ts[-1]:.3f}")
    print(f"Joints shape    : {joints.shape}")
    print(f"First joint row : {joints[0]}")
    print(f"Cartesian shape : {cart.shape}")