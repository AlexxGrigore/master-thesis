"""Run many independent heliostat tasks inside ONE job, several at a time on one GPU.

Each task is its own process (ARTIST and the blocking code handle one heliostat per
process), so a crash in one task never touches the others. The job keeps ``--parallel``
tasks running; when one finishes, the next one starts, so a slow heliostat does not
hold back a whole batch.

Task file: one task per line, tab separated::

    <task id> <TAB> <done file> <TAB> <command>

* ``task id``   short unique name, used for the log file (e.g. ``BA72_p50_model_all``)
* ``done file`` path that exists once the task has finished; the task is skipped if it is
                already there, so rerunning a chunk only redoes what is missing
* ``command``   shell command, run from the directory given by ``--cwd``

Lines starting with ``#`` and empty lines are ignored. Never edit a task file while jobs
that use it are pending: chunk numbers are line positions.

Each job takes one chunk of the file (``--chunk i --chunk-size k``: lines i*k .. i*k+k-1),
which is how a SLURM array spreads a long task file over several GPUs.

Outputs (in ``--log-dir``):

* ``<task id>.log``                 stdout and stderr of the task
* ``pack_<tag>.jsonl``              one record per task: start, minutes, exit code, skipped,
                                    peak memory (GB) and CPU use (cores) of the task
* ``gpu_<tag>.csv`` (optional)      nvidia-smi samples (utilisation, memory) every few seconds

Usage::

    python run_pack.py tasks.tsv --parallel 8
    python run_pack.py tasks.tsv --parallel 8 --chunk $SLURM_ARRAY_TASK_ID --chunk-size 40
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time


def read_tasks(path: pathlib.Path) -> list[tuple[str, str, str]]:
    """Return (task id, done file, command) for every task line of ``path``."""
    tasks = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t", 2)
        if len(parts) != 3:
            sys.exit(f"{path}:{n}: expected 3 tab-separated fields, got {len(parts)}")
        tasks.append((parts[0].strip(), parts[1].strip(), parts[2].strip()))
    ids = [t[0] for t in tasks]
    if len(ids) != len(set(ids)):
        sys.exit(f"{path}: task ids are not unique")
    return tasks


def start_gpu_monitor(csv_path: pathlib.Path, every_s: int) -> subprocess.Popen | None:
    """Start nvidia-smi sampling into ``csv_path``; return None when there is no GPU tool."""
    if shutil.which("nvidia-smi") is None:
        return None
    query = "timestamp,utilization.gpu,utilization.memory,memory.used,memory.total"
    return subprocess.Popen(
        ["nvidia-smi", f"--query-gpu={query}", "--format=csv", "-l", str(every_s)],
        stdout=open(csv_path, "w"), stderr=subprocess.DEVNULL)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("task_file", type=pathlib.Path)
    parser.add_argument("--parallel", type=int, required=True, help="tasks running at the same time")
    parser.add_argument("--chunk", type=int, default=None, help="chunk index (e.g. the SLURM array index)")
    parser.add_argument("--chunk-size", type=int, default=None, help="tasks per chunk")
    parser.add_argument("--cwd", type=pathlib.Path, default=pathlib.Path.cwd(), help="working directory of tasks")
    parser.add_argument("--log-dir", type=pathlib.Path, default=pathlib.Path("logs/pack"))
    parser.add_argument("--tag", default=None, help="name of this job's summary files")
    parser.add_argument("--gpu-sample-s", type=int, default=0, help="nvidia-smi interval in s (0 = off)")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads per task (OMP/MKL/torch)")
    args = parser.parse_args()

    tasks = read_tasks(args.task_file)
    if args.chunk is not None:
        if not args.chunk_size:
            sys.exit("--chunk needs --chunk-size")
        tasks = tasks[args.chunk * args.chunk_size:(args.chunk + 1) * args.chunk_size]
    tag = args.tag or (f"{args.task_file.stem}_c{args.chunk}" if args.chunk is not None else args.task_file.stem)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    summary = open(args.log_dir / f"pack_{tag}.jsonl", "a")

    def record(**kw) -> None:
        summary.write(json.dumps(kw) + "\n")
        summary.flush()

    # One thread per task by default: N processes x many threads each would fight for the
    # few cores the job gets.
    env = dict(os.environ)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[var] = str(args.threads)

    monitor = start_gpu_monitor(args.log_dir / f"gpu_{tag}.csv", args.gpu_sample_s) if args.gpu_sample_s else None
    todo = []
    for tid, done, cmd in tasks:
        if pathlib.Path(done).exists():
            record(task=tid, skipped=True)
        else:
            todo.append((tid, done, cmd))
    print(f"[pack {tag}] {len(tasks)} tasks in chunk, {len(tasks) - len(todo)} already done, "
          f"{len(todo)} to run, {args.parallel} at a time", flush=True)

    t_job = time.time()
    running: dict[str, tuple[subprocess.Popen, float, str]] = {}
    failed = 0
    queue = list(todo)
    while queue or running:
        while queue and len(running) < args.parallel:
            tid, done, cmd = queue.pop(0)
            log = open(args.log_dir / f"{tid}.log", "a")
            log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {cmd}\n")
            log.flush()
            proc = subprocess.Popen(cmd, shell=True, cwd=args.cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
            running[tid] = (proc, time.time(), done)
        time.sleep(2)
        for tid in list(running):
            proc, t0, done = running[tid]
            # wait4 instead of poll: the kernel also returns the task's peak memory and CPU
            # time (including the python process the shell started and waited for).
            pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
            if pid == 0:
                continue
            proc.returncode = code = os.waitstatus_to_exitcode(status)
            wall_s = time.time() - t0
            minutes = round(wall_s / 60, 2)
            # ru_maxrss is in kB on Linux, in bytes on macOS
            peak_gb = usage.ru_maxrss / (1024 ** 3 if sys.platform == "darwin" else 1024 ** 2)
            cores = (usage.ru_utime + usage.ru_stime) / max(wall_s, 1e-6)
            ok = code == 0 and pathlib.Path(done).exists()
            failed += not ok
            record(task=tid, exit=code, done_file_written=pathlib.Path(done).exists(), minutes=minutes,
                   started=round(t0 - t_job, 1), parallel=args.parallel,
                   peak_gb=round(peak_gb, 2), cpu_cores=round(cores, 2))
            print(f"[pack {tag}] {tid} exit {code} {minutes} min, peak {peak_gb:.2f} GB, "
                  f"{cores:.2f} cores{'' if ok else '  FAILED'}", flush=True)
            del running[tid]

    if monitor is not None:
        monitor.terminate()
    total = round((time.time() - t_job) / 60, 2)
    record(job_total_minutes=total, ran=len(todo), failed=failed, parallel=args.parallel)
    print(f"[pack {tag}] finished {len(todo)} tasks in {total} min, {failed} failed", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
