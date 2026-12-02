"""Summarise pack_bench.sh jobs: throughput, GPU, memory and CPU for each number of copies.

Usage::  python pack_bench_report.py <pack_bench dir>     (all job folders below it)

Writes ``<pack_bench dir>/pack_bench.md`` with one row per kind of work and number of
copies, and a suggested job size: the copies just before throughput stops growing, with
the CPUs and RAM those copies need.
"""

from __future__ import annotations

import csv
import json
import math
import pathlib
import sys


def gpu_stats(path: pathlib.Path) -> tuple[float, float]:
    """Return (mean GPU utilisation %, peak memory used in GB) from an nvidia-smi csv."""
    util, mem = [], []
    if path.exists():
        with open(path) as handle:
            for row in csv.DictReader(handle, skipinitialspace=True):
                try:
                    util.append(float(row["utilization.gpu [%]"].split()[0]))
                    mem.append(float(row["memory.used [MiB]"].split()[0]) / 1024)
                except (KeyError, ValueError, IndexError, AttributeError):
                    continue
    return (sum(util) / len(util), max(mem)) if util else (math.nan, math.nan)


def main() -> None:
    root = pathlib.Path(sys.argv[1])
    rows = []
    for summary in sorted(root.glob("**/logs/pack_*.jsonl")):
        tag = summary.stem.removeprefix("pack_")
        recs = [json.loads(line) for line in summary.read_text().splitlines() if line.strip()]
        tasks = [r for r in recs if "minutes" in r]
        job = [r for r in recs if "job_total_minutes" in r]
        if not tasks or not job:
            continue
        kind, n = tag.rsplit("_N", 1)
        ok = [r for r in tasks if r["exit"] == 0 and r["done_file_written"]]
        util, gmem = gpu_stats(summary.parent / f"gpu_{tag}.csv")
        rows.append(dict(
            kind=kind, n=int(n), ok=len(ok), total=len(tasks), wall=job[-1]["job_total_minutes"],
            per_task=sum(r["minutes"] for r in tasks) / len(tasks), util=util, gmem=gmem,
            ram=max((r.get("peak_gb", math.nan) for r in tasks), default=math.nan),
            cores=sum(r.get("cpu_cores", math.nan) for r in tasks) / len(tasks)))
    rows.sort(key=lambda r: (r["kind"], r["n"]))
    for r in rows:
        r["rate"] = 60 * r["ok"] / r["wall"] if r["wall"] else 0.0
    base = {r["kind"]: r["rate"] for r in rows if r["n"] == 1}

    lines = ["# How many heliostat processes per GPU (pack_bench)", "",
             "Speed-up = tasks per hour relative to one copy at a time, same kind of work. "
             "RAM = largest peak of one task; cores = mean CPU cores one task kept busy.", "",
             "| work | copies | ok | wall min | min per task | tasks per hour | speed-up | "
             "GPU util % | GPU mem GB | RAM per task GB | cores per task |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        speed = r["rate"] / base[r["kind"]] if base.get(r["kind"]) else math.nan
        lines.append(f"| {r['kind']} | {r['n']} | {r['ok']}/{r['total']} | {r['wall']:.1f} | {r['per_task']:.1f} | "
                     f"{r['rate']:.1f} | {speed:.2f} | {r['util']:.0f} | {r['gmem']:.1f} | {r['ram']:.2f} | "
                     f"{r['cores']:.2f} |")

    lines += ["", "## Suggested job size", "",
              "Copies = smallest N whose throughput is within 10 % of the best measured. "
              "CPUs = copies x cores per task, rounded up to an even number, +2 for the runner. "
              "RAM = copies x RAM per task x 1.3, +2 GB.", ""]
    for kind in sorted({r["kind"] for r in rows}):
        rs = [r for r in rows if r["kind"] == kind and r["ok"]]
        if not rs:
            continue
        best = max(r["rate"] for r in rs)
        pick = min((r for r in rs if r["rate"] >= 0.9 * best), key=lambda r: r["n"])
        cpus = 2 * math.ceil(pick["n"] * max(pick["cores"], 0.5) / 2) + 2
        ram = math.ceil(pick["n"] * pick["ram"] * 1.3 + 2)
        lines.append(f"- **{kind}:** {pick['n']} copies per GPU, {pick['rate']:.1f} tasks per hour "
                     f"({pick['per_task']:.1f} min per task) -> `--cpus-per-task={cpus} --mem={ram}G`")
    text = "\n".join(lines) + "\n"
    (root / "pack_bench.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
