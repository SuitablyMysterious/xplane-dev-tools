#!/usr/bin/env python3
"""Recursively copy PNGs to a staging folder and convert them to DDS with X-Plane DDSTool.

Behavior:
- Walks source_root recursively and finds all .png files (case-insensitive).
- Copies PNGs to png_staging_root while preserving relative folder layout.
- Runs DDSTool to produce .dds files under dds_output_root, preserving layout.
- Optionally replaces original PNGs with DDS files at the source location after
    successful conversion.

DDSTool command handling:
- If --ddstool-template is provided, it is used directly.
- Otherwise, the script uses the official command format from the DDSTool manual:
    DDSTool <mode flag> <src file> <dst file>

Power-of-two handling:
- DDSTool cannot convert non-power-of-two PNG dimensions.
- By default these files are skipped (but still copied into the staging tree).
- Use --include-non-power-of-two to attempt them anyway.

Template placeholders:
- {ddstool}: DDSTool executable path
- {input_png}: input PNG path
- {output_dds}: desired output DDS path
- {input_dir}: folder containing input PNG
- {output_dir}: folder for output DDS
"""

from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence


VALID_MODES = ["png2dxt", "png2dxt1", "png2dxt3", "png2dxt5", "png2rgb"]


@dataclass(frozen=True)
class Job:
    source_png: Path
    staged_png: Path
    output_dds: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recursively copy PNGs to a staging folder and convert to DDS with DDSTool."
    )
    parser.add_argument("source_root", help="Root folder to search recursively for PNG files")
    parser.add_argument("png_staging_root", help="Folder where PNGs will be copied")
    parser.add_argument("dds_output_root", help="Folder where DDS files will be written")
    parser.add_argument(
        "--ddstool",
        default="DDSTool.exe",
        help="DDSTool executable path or command name on PATH (default: DDSTool.exe)",
    )
    parser.add_argument(
        "--ddstool-template",
        help=(
            "Optional command template. If omitted, the script uses DDSTool manual syntax. "
            "Example: \"{ddstool} --png2dxt {input_png} {output_dds}\""
        ),
    )
    parser.add_argument(
        "--mode",
        choices=VALID_MODES,
        default="png2dxt",
        help="DDSTool conversion mode when --ddstool-template is not provided (default: png2dxt)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing staged PNG and DDS files",
    )
    parser.add_argument(
        "--replace",
        "--replace-originals",
        dest="replace_originals",
        action="store_true",
        help=(
            "Replace original PNGs with DDS files in source_root after successful conversion. "
            "Original PNG is deleted only after DDS output is verified."
        ),
    )
    parser.add_argument(
        "--include-non-power-of-two",
        action="store_true",
        help="Attempt conversion for non-power-of-two PNG dimensions instead of skipping them",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop on first conversion error (default is continue and summarize failures)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would happen without copying or converting",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print each file conversion command",
    )
    return parser.parse_args()


def find_pngs(source_root: Path, exclude_roots: Sequence[Path]) -> List[Path]:
    if not source_root.exists() or not source_root.is_dir():
        raise ValueError(f"Source folder does not exist or is not a directory: {source_root}")

    source_root_resolved = source_root.resolve()
    exclude_resolved = [path.resolve() for path in exclude_roots]

    pngs: List[Path] = []
    for path in source_root.rglob("*"):
        if path.is_file() and path.suffix.lower() == ".png":
            candidate = path.resolve()
            if any(candidate.is_relative_to(excluded) for excluded in exclude_resolved):
                continue
            if candidate == source_root_resolved:
                continue
            pngs.append(path)
    return sorted(pngs)


def build_jobs(source_root: Path, png_staging_root: Path, dds_output_root: Path, pngs: Iterable[Path]) -> List[Job]:
    jobs: List[Job] = []
    for source_png in pngs:
        rel = source_png.relative_to(source_root)
        staged_png = png_staging_root / rel
        output_dds = (dds_output_root / rel).with_suffix(".dds")
        jobs.append(Job(source_png=source_png, staged_png=staged_png, output_dds=output_dds))
    return jobs


def render_command_args(template: str, ddstool: str, input_png: Path, output_dds: Path) -> List[str]:
    mapping = {
        "ddstool": str(ddstool),
        "input_png": str(input_png),
        "output_dds": str(output_dds),
        "input_dir": str(input_png.parent),
        "output_dir": str(output_dds.parent),
    }

    tokens = shlex.split(template, posix=False)
    return [token.format(**mapping) for token in tokens]


def default_template_for_mode(mode: str) -> str:
    return f"{{ddstool}} --{mode} {{input_png}} {{output_dds}}"


def ensure_staged(job: Job, overwrite: bool, dry_run: bool) -> None:
    if job.staged_png.exists() and not overwrite:
        return

    if dry_run:
        return

    job.staged_png.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(job.source_png, job.staged_png)


def find_generated_fallback_dds(staged_png: Path) -> Path:
    # Some DDSTool variants write output next to input when no output path is passed.
    return staged_png.with_suffix(".dds")


def read_png_dimensions(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        header = f.read(24)

    if len(header) < 24:
        raise ValueError("File too short to be a PNG")
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Not a PNG signature")
    if header[12:16] != b"IHDR":
        raise ValueError("Missing IHDR chunk")

    width = int.from_bytes(header[16:20], "big")
    height = int.from_bytes(header[20:24], "big")
    return width, height


def is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def run_command(command_args: List[str], verbose: bool, dry_run: bool) -> subprocess.CompletedProcess[str]:
    if verbose or dry_run:
        print(" ".join(command_args))

    if dry_run:
        return subprocess.CompletedProcess(args=command_args, returncode=0, stdout="", stderr="")

    return subprocess.run(command_args, shell=False, text=True, capture_output=True)


def convert_job(job: Job, ddstool: str, template: str, dry_run: bool, overwrite: bool, verbose: bool) -> None:
    if job.output_dds.exists() and not overwrite:
        return

    if not dry_run:
        job.output_dds.parent.mkdir(parents=True, exist_ok=True)

    command_args = render_command_args(template, ddstool, job.staged_png, job.output_dds)
    result = run_command(command_args, verbose=verbose, dry_run=dry_run)

    if result.returncode != 0:
        stderr = (result.stderr or "").strip()
        stdout = (result.stdout or "").strip()
        message = stderr or stdout or f"DDSTool command failed with exit code {result.returncode}"
        raise RuntimeError(f"Failed converting {job.staged_png}: {message}")

    if dry_run:
        return

    if job.output_dds.exists():
        return

    fallback = find_generated_fallback_dds(job.staged_png)
    if fallback.exists():
        if job.output_dds.exists() and overwrite:
            job.output_dds.unlink()
        job.output_dds.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(fallback), str(job.output_dds))
        return

    raise RuntimeError(
        f"DDSTool returned success but no DDS output was found for {job.staged_png}. "
        f"Expected {job.output_dds} or {fallback}."
    )


def replace_original_with_dds(job: Job, overwrite: bool, dry_run: bool, verbose: bool) -> None:
    source_png = job.source_png
    source_dds = source_png.with_suffix(".dds")

    if dry_run:
        if verbose:
            print(f"Would replace original: {source_png} -> {source_dds}")
        return

    if not job.output_dds.exists():
        raise RuntimeError(
            f"Cannot replace original for {source_png}; converted DDS not found at {job.output_dds}."
        )

    if source_dds.exists():
        if overwrite:
            source_dds.unlink()
        else:
            raise RuntimeError(
                f"Cannot replace original for {source_png}; destination already exists: {source_dds}. "
                "Use --overwrite to allow replacing existing DDS files."
            )

    shutil.copy2(job.output_dds, source_dds)
    source_png.unlink()

    if verbose:
        print(f"Replaced original PNG with DDS: {source_png} -> {source_dds}")


def resolve_ddstool(ddstool: str) -> str:
    ddstool_path = Path(ddstool)
    if ddstool_path.exists():
        return str(ddstool_path)

    on_path = shutil.which(ddstool)
    if on_path:
        return on_path

    return ddstool


def run() -> int:
    args = parse_args()

    source_root = Path(args.source_root)
    png_staging_root = Path(args.png_staging_root)
    dds_output_root = Path(args.dds_output_root)
    ddstool = resolve_ddstool(args.ddstool)

    exclude_roots = [png_staging_root, dds_output_root]

    try:
        pngs = find_pngs(source_root, exclude_roots=exclude_roots)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if not pngs:
        print(f"No PNG files found under: {source_root}")
        return 0

    jobs = build_jobs(source_root, png_staging_root, dds_output_root, pngs)

    for job in jobs:
        ensure_staged(job, overwrite=args.overwrite, dry_run=args.dry_run)

    template = args.ddstool_template
    if template:
        print("Using user-specified DDSTool template.")
    else:
        template = default_template_for_mode(args.mode)
        print(f"Using DDSTool mode: --{args.mode}")

    converted = 0
    skipped_existing = 0
    skipped_non_power2 = 0
    replaced_originals = 0
    failures: List[str] = []
    for job in jobs:
        if job.output_dds.exists() and not args.overwrite:
            skipped_existing += 1
            continue

        if not args.include_non_power_of_two:
            try:
                width, height = read_png_dimensions(job.source_png)
            except ValueError:
                width, height = (0, 0)

            if not (is_power_of_two(width) and is_power_of_two(height)):
                skipped_non_power2 += 1
                if args.verbose:
                    print(f"Skipping non-power-of-two PNG: {job.staged_png} ({width}x{height})")
                continue

        try:
            convert_job(
                job,
                ddstool=ddstool,
                template=template,
                dry_run=args.dry_run,
                overwrite=args.overwrite,
                verbose=args.verbose,
            )

            if args.replace_originals:
                replace_original_with_dds(
                    job,
                    overwrite=args.overwrite,
                    dry_run=args.dry_run,
                    verbose=args.verbose,
                )
                replaced_originals += 1

            converted += 1
        except RuntimeError as exc:
            message = str(exc)
            failures.append(message)
            if args.fail_fast:
                print(message, file=sys.stderr)
                return 1
            print(message, file=sys.stderr)

    print(f"Source root: {source_root}")
    print(f"Staging root: {png_staging_root}")
    print(f"DDS output root: {dds_output_root}")
    print(f"PNG files found: {len(jobs)}")
    print(f"DDS converted: {converted}")
    print(f"DDS skipped (already existed): {skipped_existing}")
    print(f"DDS skipped (non-power-of-two): {skipped_non_power2}")
    print(f"Original PNG replaced with DDS: {replaced_originals}")
    print(f"DDS failed: {len(failures)}")

    if failures:
        print("\nFailure summary:", file=sys.stderr)
        for message in failures[:20]:
            print(f"- {message}", file=sys.stderr)
        if len(failures) > 20:
            print(f"- ... {len(failures) - 20} more", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(run())
