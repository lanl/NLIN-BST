#!/usr/bin/env python3
"""Combine completed NLIN-BST segments. Requires only Python 3's standard library.

Usage: python3 combine_segments.py /absolute/path/to/run --through 1

The output directory is RUN_ROOT/combined. Segment files are never modified.
Run only after the selected segments have stopped writing. Time-series CSVs
are rebuilt; other files and individual field snapshots are symlinked.
"""
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

FLUX = ("cum_inner_flux", "cum_outer_flux")
ENERGY = ("cum_inner_flux_signed", "cum_outer_flux_signed",
          "cum_sponge_dissipation", "cum_bulk_power")
RESET_COLUMNS = {"fluxes.csv": FLUX, "energy_fluxes.csv": ENERGY,
                 "energy_budget.csv": ENERGY}
DERIVED = {
    "energy_budget.csv": {"initial_control_energy", "accounted_energy_signed",
        "energy_balance_residual", "relative_energy_balance_residual"},
    "energy_checks.csv": {"residual_without_horizon", "residual_without_outer",
        "residual_without_sponge", "residual_without_bulk",
        "horizon_energy_only_estimate", "horizon_inferred_from_balance",
        "horizon_inference_difference", "control_energy_rate_finite_difference",
        "rate_balance_residual"},
}
MARKER = ".combined_segments_generated"

def number(value, context):
    try:
        x = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid number in {context}: {value!r}") from exc
    if not math.isfinite(x):
        raise ValueError(f"Non-finite number in {context}: {value!r}")
    return x

def fmt(x):
    return format(x, ".17g")

def close(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)

def read_csv(path):
    with path.open(newline="") as f:
        r = csv.DictReader(f)
        if not r.fieldnames or len(set(r.fieldnames)) != len(r.fieldnames):
            raise ValueError(f"Invalid or duplicate CSV header: {path}")
        rows = list(r)
        for row in rows:
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"Incomplete CSV row: {path}")
        return r.fieldnames, rows

def key(row, context):
    step = number(row["step"], context)
    if not step.is_integer():
        raise ValueError(f"Noninteger step in {context}")
    return int(step), number(row["time"], context)

def check_pair(previous, current, filename):
    ignored = set(RESET_COLUMNS.get(filename, ())) | DERIVED.get(filename, set())
    for col in previous:
        if col in ignored:
            continue
        a, b = previous[col], current[col]
        try:
            same = close(float(a), float(b))
        except ValueError:
            same = a == b
        if not same:
            raise ValueError(f"Boundary mismatch in {filename}, column {col}: {a} vs {b}")

def combine_csv(name, segments):
    header = None
    merged = []
    previous = None
    for segment in segments:
        path = segment / name
        if not path.exists():
            raise ValueError(f"Missing time-series file: {path}")
        cols, rows = read_csv(path)
        if header is None:
            header = cols
        elif cols != header:
            raise ValueError(f"CSV header changed: {path}")
        if not rows:
            raise ValueError(f"No data rows: {path}")
        reset = RESET_COLUMNS.get(name, ())
        if any(col not in cols for col in reset):
            raise ValueError(f"Missing expected cumulative columns: {path}")
        offsets = {col: 0.0 for col in reset}
        if previous is not None:
            old_step, old_time = key(previous, name)
            new_step, new_time = key(rows[0], name)
            if old_step != new_step or not close(old_time, new_time):
                raise ValueError(f"Missing shared boundary for {path}: previous "
                                 f"({old_step}, {old_time}) vs first ({new_step}, {new_time})")
            check_pair(previous, rows[0], name)
            for col in reset:
                # The next segment's first sample must represent the same boundary.
                offsets[col] = number(previous[col], name) - number(rows[0][col], name)
        last_local = None
        for i, row in enumerate(rows):
            current = key(row, str(path))
            if last_local is not None and (current[0] <= last_local[0] or current[1] <= last_local[1]):
                raise ValueError(f"Non-increasing step or time in {path}")
            last_local = current
            for col, offset in offsets.items():
                row[col] = fmt(number(row[col], f"{path}:{col}") + offset)
            if previous is not None and i == 0:
                continue
            merged.append(row)
        previous = merged[-1]
    return header, merged

def recalculate_energy(tables):
    if "energy_budget.csv" not in tables:
        if "energy_checks.csv" in tables:
            raise ValueError("energy_checks.csv requires energy_budget.csv")
        return
    _, rows = tables["energy_budget.csv"]
    needed = {"step", "time", "initial_control_energy", "control_energy", *ENERGY,
              "accounted_energy_signed", "energy_balance_residual",
              "relative_energy_balance_residual"}
    if not needed.issubset(tables["energy_budget.csv"][0]):
        raise ValueError("Unrecognized energy_budget.csv schema")
    e0 = number(rows[0]["initial_control_energy"], "initial energy")
    lookup = {}
    for row in rows:
        H, O, D, B = (number(row[c], c) for c in ENERGY)
        E = number(row["control_energy"], "control_energy")
        accounted = E + H + O + D - B
        residual = accounted - e0
        row.update(initial_control_energy=fmt(e0), accounted_energy_signed=fmt(accounted),
                   energy_balance_residual=fmt(residual),
                   relative_energy_balance_residual=fmt(residual / abs(e0) if e0 else 0.0))
        lookup[key(row, "energy_budget")[0]] = (key(row, "energy_budget")[1], E, H, O, D, B, residual)
    if "energy_checks.csv" not in tables:
        return
    previous = None
    for row in tables["energy_checks.csv"][1]:
        step, time = key(row, "energy_checks")
        if step not in lookup or not close(time, lookup[step][0]):
            raise ValueError(f"No corresponding energy budget row for energy_checks step {step}")
        _, E, H, O, D, B, residual = lookup[step]
        row.update(residual_without_horizon=fmt(residual-H),
                   residual_without_outer=fmt(residual-O),
                   residual_without_sponge=fmt(residual-D),
                   residual_without_bulk=fmt(residual+B),
                   horizon_energy_only_estimate=fmt(e0-E),
                   horizon_inferred_from_balance=fmt(e0-E-O-D+B),
                   horizon_inference_difference=fmt(H-(e0-E-O-D+B)))
        if previous is not None:
            dt = time - previous[0]
            rate = (E - previous[1]) / dt
            rhs = number(row["instantaneous_balance_rhs"], "energy checks RHS")
            row["control_energy_rate_finite_difference"] = fmt(rate)
            row["rate_balance_residual"] = fmt(rate-rhs)
        previous = (time, E)

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.digest()

def link(source, target):
    target.symlink_to(source.resolve())

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--through", type=int, required=True,
                        help="last completed segment number (inclusive)")
    args = parser.parse_args()
    root = args.run_root.resolve()
    if args.through < 0 or not root.is_dir():
        raise ValueError("Provide an existing run directory and nonnegative --through")
    segments = [root / f"segment_{i:04d}" for i in range(args.through + 1)]
    for seg in segments:
        if not seg.is_dir():
            raise ValueError(f"Missing segment: {seg}")
    latest = segments[-1]
    output = root / "combined"
    if output.is_symlink() or (output.exists() and not (output / MARKER).is_file()):
        raise ValueError(f"Refusing to replace existing non-generated path: {output}")
    temp = Path(tempfile.mkdtemp(prefix=".combined-build-", dir=root))
    try:
        all_csv = sorted({p.name for s in segments for p in s.glob("*.csv")})
        tables = {}
        for name in all_csv:
            candidates = [s / name for s in segments if (s / name).exists()]
            header, _ = read_csv(candidates[0])
            if "step" in header and "time" in header:
                tables[name] = combine_csv(name, segments)
            elif "time" in header or "step" in header:
                raise ValueError(f"Unrecognized time-series schema in {candidates[0]}")
        recalculate_energy(tables)
        for name, (header, rows) in tables.items():
            with (temp / name).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=header)
                writer.writeheader()
                writer.writerows(rows)
        # Static CSVs and all other top-level files are taken from the last segment.
        for item in latest.iterdir():
            if item.name == "fields" or item.name in tables:
                continue
            link(item, temp / item.name)
        # Each field file is a snapshot, so collect files rather than concatenate rows.
        field_dir = temp / "fields"
        field_dir.mkdir()
        collected = {}
        for segment in segments:
            src = segment / "fields"
            if not src.is_dir():
                continue
            for item in sorted(src.iterdir()):
                if not item.is_file() or item.name == "README.txt":
                    continue
                if item.name in collected:
                    if digest(collected[item.name]) != digest(item):
                        raise ValueError(f"Conflicting field snapshot name: {item.name}")
                else:
                    collected[item.name] = item
        for name, item in collected.items():
            link(item, field_dir / name)
        readme = latest / "fields" / "README.txt"
        if readme.is_file():
            link(readme, field_dir / "README.txt")
        (temp / MARKER).write_text(f"Segments 0 through {args.through}\n")
        (temp / "combined_info.txt").write_text(
            f"Combined segments 0 through {args.through}.\n"
            "Original segment files are unchanged. Static files and field snapshots are links.\n"
            "Cumulative columns are offset at repeated boundaries. Energy budgets and checks "
            "are recomputed from the stitched energy ledger.\n"
            "Cumulative reconstruction assumes each segment resets its accumulators at the boundary.\n")
        backup = None
        if output.exists():
            backup = Path(tempfile.mkdtemp(prefix=".combined-old-", dir=root))
            backup.rmdir()
            output.rename(backup)
        try:
            temp.rename(output)
        except Exception:
            if backup is not None:
                backup.rename(output)
            raise
        if backup is not None:
            shutil.rmtree(backup)
        print(f"Combined segments 0 through {args.through}: {output}")
        for name, (_, rows) in tables.items():
            print(f"  {name}: {len(rows)} rows")
        print(f"  fields: {len(collected)} individual files")
    finally:
        if temp.exists():
            shutil.rmtree(temp)

if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, csv.Error) as exc:
        print(f"Cannot combine segments: {exc}", file=sys.stderr)
        sys.exit(1)

