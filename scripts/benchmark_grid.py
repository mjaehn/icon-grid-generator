"""Generate an ICON grid to NetCDF and report timing/storage metrics.

Splits the run into the same two phases used by the Performance tables in
docs/design.md: ``Generation`` (topology/metric computation plus checkpoint
writes) and ``NetCDF export`` (field computation, HDF5 serialization, file
close). Small grids that fit ``generate_grid_to_netcdf``'s in-memory budget
skip checkpointing entirely, so ``Checkpoint storage`` is reported as 0.

Timings are captured by wrapping the internal functions that
``generate_grid_to_netcdf`` already dispatches to, rather than reimplementing
its branch selection:

- in-memory path: ``grid_generator.generate_grid``
- streamed path: ``_streaming._generate_compact_global_grid`` /
  ``_streaming._write_compact_global_grid``

Only one pair is exercised per run; whichever fires determines the phase
split. On the streamed path, ``generate_grid`` is also invoked internally to
build the in-memory base stage, but its wrapper always finishes (and
overwrites the "generation" timing) before the outer
``_generate_compact_global_grid`` wrapper does, so the final value is the
full staged generation time, not just the base stage.
"""

from __future__ import annotations

import argparse
import json
import resource
import shutil
import sys
import time
from pathlib import Path

from grid_generator import IconGridOptions, generate_grid_to_netcdf
from grid_generator import grid_generator as _grid_generator
from grid_generator import _streaming
from grid_generator.grid_generator import parse_grid_spec

# Standard ICON R<n>B<k> convention: average grid spacing (km) = 5050 / (n * 2^k).
RESOLUTION_KM_FACTOR = 5050.0


def resolution_km(frequency: int) -> float:
    return RESOLUTION_KM_FACTOR / frequency


def format_resolution(km: float) -> str:
    return f"{km:.3f} km" if km < 1 else f"{km:.2f} km"


def format_duration(seconds: float) -> str:
    return f"{seconds:.1f} s" if seconds < 60 else f"{seconds / 60:.2f} min"


def format_bytes(num_bytes: int) -> str:
    return f"{num_bytes / (1024 ** 3):.2f} GiB"


def directory_size(path: Path) -> int:
    if not path.is_dir():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def timed(timings: dict[str, float], name: str, fn):
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            timings[name] = time.perf_counter() - start

    return wrapper


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", required=True, help="ICON grid name, e.g. R2B10")
    parser.add_argument("--output", help="NetCDF output path")
    parser.add_argument("--work-dir", help="Checkpoint directory")
    parser.add_argument("--fields", default="full", help="NetCDF field profile")
    parser.add_argument(
        "--accelerator", default="auto", choices=["auto", "numpy", "numba"]
    )
    parser.add_argument(
        "--max-cells",
        type=int,
        default=None,
        help="Safety cap on cell count (default: unbounded, required for large grids)",
    )
    parser.add_argument(
        "--chunk-size", type=int, default=_streaming.DEFAULT_STREAM_CHUNK_SIZE
    )
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument(
        "--keep-checkpoints",
        action="store_true",
        help="Do not delete the checkpoint directory after a successful export",
    )
    parser.add_argument(
        "--metrics-out", help="Also write machine-readable metrics as JSON to this path"
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)

    spec = parse_grid_spec(args.grid)
    canonical = spec.name
    cells = spec.expected_cells
    res_km = resolution_km(spec.frequency)

    output_path = Path(
        args.output or f"profiling/{canonical}/icon_grid_{canonical}.nc"
    )
    work_dir = Path(args.work_dir or f"profiling/{canonical}/checkpoints")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    options = IconGridOptions(max_cells=args.max_cells, accelerator=args.accelerator)

    timings: dict[str, float] = {}
    _grid_generator.generate_grid = timed(
        timings, "generation", _grid_generator.generate_grid
    )
    _streaming._generate_compact_global_grid = timed(
        timings, "generation", _streaming._generate_compact_global_grid
    )
    _streaming._write_compact_global_grid = timed(
        timings, "netcdf_export", _streaming._write_compact_global_grid
    )

    wall_start = time.perf_counter()
    try:
        generate_grid_to_netcdf(
            spec,
            output_path,
            options=options,
            work_dir=work_dir,
            resume=not args.no_resume,
            fields=args.fields,
        )
    finally:
        wall_elapsed = time.perf_counter() - wall_start

    generation_s = timings.get("generation", 0.0)
    netcdf_export_s = timings.get("netcdf_export")
    if netcdf_export_s is None:
        # In-memory path: generate_grid() and to_netcdf() ran as one chained
        # call, so derive the export share from the remaining wall time.
        netcdf_export_s = max(wall_elapsed - generation_s, 0.0)
    total_s = generation_s + netcdf_export_s

    peak_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_bytes = (
        peak_rss_kib * 1024
        if sys.platform.startswith("linux")
        else peak_rss_kib
    )

    checkpoint_bytes = directory_size(work_dir)
    netcdf_bytes = output_path.stat().st_size

    if checkpoint_bytes and not args.keep_checkpoints:
        shutil.rmtree(work_dir, ignore_errors=True)

    row = {
        "grid": canonical,
        "resolution": format_resolution(res_km),
        "cells": f"{cells:,}",
        "generation": format_duration(generation_s),
        "netcdf_export": format_duration(netcdf_export_s),
        "total": format_duration(total_s),
        "peak_rss": format_bytes(peak_rss_bytes),
        "checkpoint_storage": format_bytes(checkpoint_bytes),
        "netcdf_storage": format_bytes(netcdf_bytes),
    }
    print(
        "| "
        + " | ".join(
            [
                row["grid"],
                row["resolution"],
                row["cells"],
                row["generation"],
                row["netcdf_export"],
                row["total"],
                row["peak_rss"],
                row["checkpoint_storage"],
                row["netcdf_storage"],
            ]
        )
        + " |"
    )

    if args.metrics_out:
        Path(args.metrics_out).write_text(
            json.dumps(
                {
                    "grid": canonical,
                    "resolution_km": res_km,
                    "cells": cells,
                    "generation_seconds": generation_s,
                    "netcdf_export_seconds": netcdf_export_s,
                    "total_seconds": total_s,
                    "peak_rss_bytes": peak_rss_bytes,
                    "checkpoint_storage_bytes": checkpoint_bytes,
                    "netcdf_storage_bytes": netcdf_bytes,
                    "output": str(output_path),
                },
                indent=2,
            )
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

