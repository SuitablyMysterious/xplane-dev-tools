#!/usr/bin/env python3
"""Generate an X-Plane AFL file from a folder of AirfoilTools CSV polars.

The tool expects one or more CSV files exported from airfoiltools.com with this
shape:
  - Metadata lines that include "Reynolds number,<value>"
  - A header line: "Alpha,Cl,Cd,Cdp,Cm,..."
  - Polar rows

It creates one AFL polar block per Reynolds number, sorted ascending by Re.
By default it attempts to reuse the header and config template from an existing
*.afl file in the current working directory. If none is found, it falls back to
an embedded generic header.

Generated polar rows use the AFL-standard 721-point alpha grid:
    - -180 to -20 in 1.0 deg steps
    - -19.9 to 20.0 in 0.1 deg steps
    - 21 to 180 in 1.0 deg steps
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple


DEFAULT_HEADER_LINES: List[str] = [
    "I",
    "1110 Version",
    "1234 device type code",
    "0.120000",
    "0.830000",
    "-0.25000  0.00000",
    "-0.22000  0.20000",
    "-0.15000  0.40000",
    " 0.00000  0.50000",
    " 0.20000  0.50000",
    " 0.75000  0.00000",
    " 0.75000  0.00000",
    " 0.75000  0.00000",
    " 0.75000  0.00000",
    " 0.20000 -0.50000",
    " 0.00000 -0.50000",
    "-0.15000 -0.40000",
    "-0.22000 -0.20000",
    "-0.25000 -0.00000",
]

DEFAULT_CONFIG_VALUES: List[float] = [
    1.00000,
    0.10000,
    0.15000,
    -16.00000,
    16.00000,
    10.00000,
    1.75000,
    1.50000,
    0.00000,
    2.10000,
    0.40000,
    0.00600,
    0.16000,
    0.01000,
    2.20000,
    0.00000,
    0.00000,
    0.00000,
    0.00000,
    -2.00000,
    15.00000,
    0.02990,
    -0.00500,
    -0.05500,
    -0.06500,
]


def build_afl_standard_alpha_grid() -> List[float]:
    grid: List[float] = []

    for alpha in range(-180, -19):
        grid.append(float(alpha))

    for i in range(400):
        grid.append(round(-19.9 + 0.1 * i, 1))

    for alpha in range(21, 181):
        grid.append(float(alpha))

    return grid


AFL_STANDARD_ALPHA_GRID: List[float] = build_afl_standard_alpha_grid()


@dataclass(frozen=True)
class PolarPoint:
    alpha: float
    cl: float
    cd: float
    cm: float


@dataclass(frozen=True)
class PolarData:
    reynolds: int
    path: Path
    points: List[PolarPoint]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a .afl file from AirfoilTools CSV files in a folder."
    )
    parser.add_argument("input_folder", help="Folder containing AirfoilTools CSV files")
    parser.add_argument(
        "-o",
        "--output",
        help="Output AFL path (default: <input folder name>.afl in current directory)",
    )
    parser.add_argument(
        "-t",
        "--template",
        help=(
            "Optional template AFL to reuse geometry/header and baseline config values. "
            "If omitted, the tool auto-detects a single *.afl in current directory."
        ),
    )
    parser.add_argument(
        "--integer-grid-only",
        action="store_true",
        help="Use only integer alpha rows (-180..180) instead of the AFL-standard 721-point alpha grid.",
    )
    return parser.parse_args()


def find_csv_files(folder: Path) -> List[Path]:
    files = sorted(p for p in folder.glob("*.csv") if p.is_file())
    if not files:
        raise ValueError(f"No CSV files found in folder: {folder}")
    return files


def parse_airfoiltools_csv(path: Path) -> PolarData:
    raw = path.read_text(encoding="utf-8-sig")
    lines = raw.splitlines()

    reynolds: int | None = None
    header_index: int | None = None

    for idx, line in enumerate(lines):
        if line.startswith("Reynolds number,"):
            parts = line.split(",", 1)
            if len(parts) == 2:
                reynolds = int(float(parts[1].strip()))
        if line.strip().startswith("Alpha,Cl,Cd"):
            header_index = idx
            break

    if reynolds is None:
        match = re.search(r"(\d+)(?=\.csv$)", path.name)
        if match is None:
            raise ValueError(f"Could not determine Reynolds number for {path.name}")
        reynolds = int(match.group(1))

    if header_index is None:
        raise ValueError(f"Could not find CSV data header in {path.name}")

    reader = csv.DictReader(lines[header_index:])
    dedup: dict[float, PolarPoint] = {}

    for row in reader:
        try:
            alpha = float(row["Alpha"])
            cl = float(row["Cl"])
            cd = float(row["Cd"])
            cm = float(row["Cm"])
        except (KeyError, TypeError, ValueError):
            continue

        dedup[alpha] = PolarPoint(alpha=alpha, cl=cl, cd=cd, cm=cm)

    points = sorted(dedup.values(), key=lambda p: p.alpha)
    if len(points) < 2:
        raise ValueError(f"Not enough usable polar rows in {path.name}")

    return PolarData(reynolds=reynolds, path=path, points=points)


def parse_template_afl(path: Path) -> Tuple[List[str], List[float]]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    try:
        first_alpha_header = next(
            idx for idx, line in enumerate(lines) if line.strip() == "alpha cl cd cm:"
        )
    except StopIteration as exc:
        raise ValueError(f"Template {path} does not contain an AFL polar section header") from exc

    config_idx = first_alpha_header - 1
    if config_idx < 0:
        raise ValueError(f"Template {path} appears malformed")

    count_idx = config_idx - 1
    while count_idx >= 0 and not re.fullmatch(r"\d+", lines[count_idx].strip()):
        count_idx -= 1

    if count_idx < 0:
        raise ValueError(
            f"Template {path} does not contain a recognizable polar count line before first section"
        )

    header_lines = lines[:count_idx]

    try:
        config_values = [float(token) for token in lines[config_idx].split()]
    except ValueError as exc:
        raise ValueError(
            f"Template config line is not numeric in {path} at line {config_idx + 1}"
        ) from exc

    if len(config_values) < 4:
        raise ValueError(f"Template config line in {path} looks too short")

    return header_lines, config_values


def maybe_auto_template() -> Path | None:
    candidates = sorted(Path.cwd().glob("*.afl"))
    if len(candidates) == 1:
        return candidates[0]
    return None


def linear_interp(alpha: float, points: Sequence[PolarPoint]) -> Tuple[float, float, float]:
    if alpha <= points[0].alpha:
        p = points[0]
        return p.cl, p.cd, p.cm
    if alpha >= points[-1].alpha:
        p = points[-1]
        return p.cl, p.cd, p.cm

    lo = 0
    hi = len(points) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if points[mid].alpha <= alpha:
            lo = mid
        else:
            hi = mid

    a = points[lo]
    b = points[hi]
    t = (alpha - a.alpha) / (b.alpha - a.alpha)

    cl = a.cl + t * (b.cl - a.cl)
    cd = a.cd + t * (b.cd - a.cd)
    cm = a.cm + t * (b.cm - a.cm)
    return cl, cd, cm


def flat_plate(alpha_deg: float, cl_scale: float, cd_min: float, cm_ref: float) -> Tuple[float, float, float]:
    rad = math.radians(alpha_deg)
    cl = cl_scale * math.sin(2.0 * rad)
    cd = cd_min + (2.0 - cd_min) * (math.sin(rad) ** 2)
    cm = cm_ref * math.cos(rad)
    return cl, cd, cm


def blend_extrapolation(
    alpha: float,
    anchor_alpha: float,
    anchor_actual: Tuple[float, float, float],
    cl_scale: float,
    cd_min: float,
    cm_ref: float,
) -> Tuple[float, float, float]:
    flat_anchor = flat_plate(anchor_alpha, cl_scale, cd_min, cm_ref)
    flat_now = flat_plate(alpha, cl_scale, cd_min, cm_ref)

    delta_cl = anchor_actual[0] - flat_anchor[0]
    delta_cd = anchor_actual[1] - flat_anchor[1]
    delta_cm = anchor_actual[2] - flat_anchor[2]

    distance = abs(alpha - anchor_alpha)
    decay = math.exp(-distance / 45.0)

    cl = flat_now[0] + delta_cl * decay
    cd = max(0.0, flat_now[1] + delta_cd * decay)
    cm = flat_now[2] + delta_cm * decay
    return cl, cd, cm


def alpha_grid(points: Sequence[PolarPoint], integer_only: bool) -> List[float]:
    if integer_only:
        return [float(a) for a in range(-180, 181)]
    return AFL_STANDARD_ALPHA_GRID


def extend_polar(points: Sequence[PolarPoint], integer_only: bool) -> List[PolarPoint]:
    sorted_points = sorted(points, key=lambda p: p.alpha)

    min_alpha = sorted_points[0].alpha
    max_alpha = sorted_points[-1].alpha

    min_cd = min(p.cd for p in sorted_points)
    max_abs_cl = max(abs(p.cl) for p in sorted_points)
    cl_scale = max(1.2, max_abs_cl)

    cm_ref = linear_interp(0.0, sorted_points)[2]
    left_anchor = linear_interp(min_alpha, sorted_points)
    right_anchor = linear_interp(max_alpha, sorted_points)

    out: List[PolarPoint] = []
    for alpha in alpha_grid(sorted_points, integer_only):
        if min_alpha <= alpha <= max_alpha:
            cl, cd, cm = linear_interp(alpha, sorted_points)
        elif alpha < min_alpha:
            cl, cd, cm = blend_extrapolation(
                alpha=alpha,
                anchor_alpha=min_alpha,
                anchor_actual=left_anchor,
                cl_scale=cl_scale,
                cd_min=min_cd,
                cm_ref=cm_ref,
            )
        else:
            cl, cd, cm = blend_extrapolation(
                alpha=alpha,
                anchor_alpha=max_alpha,
                anchor_actual=right_anchor,
                cl_scale=cl_scale,
                cd_min=min_cd,
                cm_ref=cm_ref,
            )

        out.append(PolarPoint(alpha=alpha, cl=cl, cd=cd, cm=cm))

    return out


def format_config(values: Sequence[float]) -> str:
    return " ".join(f"{value:.5f}" for value in values)


def format_data_row(point: PolarPoint) -> str:
    return f"{point.alpha:8.3f} {point.cl:9.5f} {point.cd:9.5f} {point.cm:9.5f}"


def build_afl_text(
    header_lines: Sequence[str],
    config_values: Sequence[float],
    polars: Sequence[PolarData],
    integer_only: bool,
) -> str:
    out_lines = list(header_lines)
    out_lines.append(str(len(polars)))

    for polar in polars:
        cfg = list(config_values)
        cfg[0] = polar.reynolds / 1_000_000.0

        out_lines.append(format_config(cfg))
        out_lines.append("alpha cl cd cm:")

        for point in extend_polar(polar.points, integer_only=integer_only):
            out_lines.append(format_data_row(point))

    return "\n".join(out_lines) + "\n"


def run() -> int:
    args = parse_args()

    input_folder = Path(args.input_folder)
    if not input_folder.exists() or not input_folder.is_dir():
        print(f"Input folder does not exist or is not a directory: {input_folder}", file=sys.stderr)
        return 1

    if args.output:
        output_path = Path(args.output)
    else:
        output_path = Path.cwd() / f"{input_folder.name}.afl"

    template_path: Path | None = None
    if args.template:
        template_path = Path(args.template)
        if not template_path.exists():
            print(f"Template AFL not found: {template_path}", file=sys.stderr)
            return 1
    else:
        template_path = maybe_auto_template()

    if template_path is not None:
        header_lines, config_values = parse_template_afl(template_path)
        print(f"Using template AFL: {template_path}")
    else:
        header_lines, config_values = DEFAULT_HEADER_LINES, DEFAULT_CONFIG_VALUES
        print("No template AFL detected. Using embedded default header/config.")

    csv_files = find_csv_files(input_folder)
    polars = [parse_airfoiltools_csv(path) for path in csv_files]
    polars.sort(key=lambda p: p.reynolds)

    text = build_afl_text(
        header_lines=header_lines,
        config_values=config_values,
        polars=polars,
        integer_only=args.integer_grid_only,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8", newline="\n")

    reynolds_list = ", ".join(str(p.reynolds) for p in polars)
    print(f"Wrote AFL: {output_path}")
    print(f"Input folder: {input_folder}")
    print(f"CSV files: {len(csv_files)}")
    print(f"Reynolds numbers: {reynolds_list}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
