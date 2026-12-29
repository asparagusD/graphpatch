#!/usr/bin/env python3
"""Generate 3D radiation patterns for the air datasets (25x25, or another grid with --grid) with several MATLAB processes.

    python scripts/radiation_patterns/run_patterns_25x25.py --pilot      # first 1,000 antennas
    python scripts/radiation_patterns/run_patterns_25x25.py              # everything; continues from the pilot
    python scripts/radiation_patterns/run_patterns_25x25.py --status     # progress only
    python scripts/radiation_patterns/run_patterns_25x25.py --select <csv> --out <folder>   # a chosen subset
    python scripts/radiation_patterns/run_patterns_25x25.py --grid 35 --data <raw folder> --select <csv> --out <folder>

Stop with Ctrl+C at any time and run the same command to continue: finished blocks of 50 antennas are
kept, unfinished ones are redone. The PC is kept awake while this runs. Needs only the Python standard
library and MATLAB with the Antenna Toolbox. The output format is described in generate_patterns_25x25.m.
"""
import argparse
import csv
import ctypes
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = r"H:\antenna_dataset\training dataset\25x25"
OUT = r"H:\antenna_dataset\radiation patterns\25x25"
MATLAB = r"C:\Program Files\MATLAB\R2025a\bin\matlab.exe"
BLOCK = 50             # antennas per output file
BLOCKS_PER_JOB = 20    # a MATLAB process is replaced after 1,000 antennas, which frees memory and leftover helpers
MAX_TRIES = 3          # per block, if MATLAB crashes


def list_files(root):
    """Relative paths in the order that numbers the 25x25 graphs (sample_<i>.pt)."""
    return sorted(p.relative_to(root).as_posix() for p in Path(root).rglob("Mat_Files/*.mat"))


def read_selection(path, files, numbered_by_position=True):
    """(sample_idx, file) rows of a selection CSV, checked against the dataset. 25x25 numbers are positions in the
    file list; the other grids use the processed graph numbers, which select_single_band_other_grids.py has verified."""
    with open(path, newline="") as f:
        rows = [(int(x["sample_idx"]), x["file"]) for x in csv.DictReader(f)]
    if numbered_by_position:
        wrong = any(i >= len(files) or files[i] != name for i, name in rows)
    else:
        wrong = len({name for _, name in rows}) != len(rows) or not {name for _, name in rows} <= set(files)
    if len({i for i, _ in rows}) != len(rows) or wrong:
        sys.exit(f"STOP: {path} does not match the dataset")
    return rows


def make_blocks(numbered, size):
    return [numbered[i:i + size] for i in range(0, len(numbered), size)]


def pending_blocks(out, n_blocks):
    done = {int(m[1]) for f in os.listdir(out) if (m := re.fullmatch(r"patterns_(\d{5})\.mat", f))}
    return [b for b in range(n_blocks) if b not in done]


def job_size(n_blocks, processes):
    """Blocks per MATLAB process: small enough that every process gets work."""
    return max(1, min(BLOCKS_PER_JOB, n_blocks // processes))


def write_job(path, blocks, ids):
    Path(path).write_text("".join(f"{b}\t{i}\t{f}\n" for b in ids for i, f in blocks[b]))


def check_plan(out, files, size):
    """Block numbers are only meaningful for one file list, so a changed list must not be mixed in."""
    plan = dict(n_files=len(files), block_size=size, files_sha256=hashlib.sha256("\n".join(files).encode()).hexdigest())
    p = Path(out) / "plan.json"
    if p.exists():
        if json.loads(p.read_text()) != plan:
            sys.exit(f"STOP: {out} was made from a different file list or block size. Use another --out folder.")
    else:
        p.write_text(json.dumps(plan, indent=1))


def powershell(script):
    return subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True).stdout


def family(known, rows):
    """known PIDs plus all their descendants; rows are (pid, parent pid)."""
    known = set(known)
    while new := {pid for pid, parent in rows if parent in known} - known:
        known |= new
    return known


def our_matlab_pids(known, since):
    """Every MATLAB process descending from the ones this script started, exited parents included."""
    rows = powershell("Get-CimInstance Win32_Process -Filter \"Name LIKE '%matlab%'\" | "
                      f"Where-Object {{ $_.CreationDate -ge [datetime]'{since:%Y-%m-%dT%H:%M:%S}' }} | "
                      "ForEach-Object { \"$($_.ProcessId) $($_.ParentProcessId)\" }")
    return family(known, [tuple(map(int, line.split())) for line in rows.splitlines() if line.strip()])


def stop_leftover_helpers(ours):
    """MATLAB sometimes leaves a hidden MATLABWindow process that keeps a CPU core busy. Stop only those that
    descend from this script and whose parent has already exited."""
    if ours:
        powershell(f"$o=@({','.join(map(str, ours))}); Get-CimInstance Win32_Process -Filter \"Name='MATLABWindow.exe'\" | "
                   "Where-Object { $o -contains $_.ProcessId -and $o -contains $_.ParentProcessId -and "
                   "-not (Get-Process -Id $_.ParentProcessId -ErrorAction SilentlyContinue) } | "
                   "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -Confirm:$false }")


def hours(s):
    return f"{s / 3600:.1f} h" if s >= 3600 else f"{s / 60:.0f} min"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", action="store_true", help="only the first 1,000 antennas (seeds are random, so this is a fair sample)")
    ap.add_argument("--status", action="store_true", help="show progress and exit")
    ap.add_argument("--antennas", type=int, help="only the first N antennas")
    ap.add_argument("--select", help="CSV from select_balanced_25x25.py: only these antennas (use a separate --out)")
    ap.add_argument("--processes", type=int, default=6)
    ap.add_argument("--grid", type=int, default=25, choices=(12, 15, 25, 35, 45), help="pixels per side; other than 25 needs --data, --select and --out")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--matlab", default=MATLAB)
    a = ap.parse_args()

    if a.grid != 25 and (a.data == DATA or a.out == OUT or not a.select):
        sys.exit("STOP: another grid needs its own --data, --select and --out")
    files = list_files(a.data)
    if not files:
        sys.exit(f"STOP: no */Mat_Files/*.mat files under {a.data}")
    if not Path(a.matlab).exists():
        sys.exit(f"STOP: MATLAB not found at {a.matlab}; set --matlab")
    numbered = read_selection(a.select, files, a.grid == 25) if a.select else list(enumerate(files))
    plan = [f"{i}\t{f}" for i, f in numbered] if a.select else files
    blocks = make_blocks(numbered, BLOCK)
    limit = 1000 if a.pilot else a.antennas or len(numbered)
    n_blocks = min(len(blocks), -(-limit // BLOCK))
    out = Path(a.out)
    if a.status and not out.exists():
        sys.exit("nothing generated yet")
    out.mkdir(parents=True, exist_ok=True)
    check_plan(out, plan, BLOCK)
    todo = pending_blocks(out, n_blocks)
    print(f"{len(numbered):,} antennas | {n_blocks - len(todo):,} of {n_blocks:,} blocks of {BLOCK} already done | output: {out}")
    if a.status or not todo:
        return
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    for f in out.glob("patterns_*.tmp.mat"):       # half-written blocks of an interrupted run
        f.unlink()

    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)     # keep Windows awake while running
    started, t0, total = datetime.now(), time.time(), len(todo)
    per_job = job_size(total, a.processes)
    queue, tries, running, ours, job_no, last = list(todo), {}, {}, set(), 0, 0.0
    try:
        while queue or running:
            while queue and len(running) < a.processes:
                ids, queue = queue[:per_job], queue[per_job:]
                job_no += 1
                job = logs / f"job_{started:%Y%m%d_%H%M%S}_{job_no:04d}.txt"
                write_job(job, blocks, ids)
                q = lambda p: str(p).replace("\\", "/").replace("'", "''")
                cmd = f"cd('{q(HERE)}'); generate_patterns_25x25('{q(job)}','{q(a.data)}','{q(out)}',{a.grid})"
                log = open(job.with_suffix(".log"), "w")
                proc = subprocess.Popen([a.matlab, "-batch", cmd], stdout=log, stderr=subprocess.STDOUT)
                running[proc] = (ids, log)
                time.sleep(2)
            time.sleep(5)
            ours = our_matlab_pids(ours | {p.pid for p in running}, started)
            for proc in [p for p in running if p.poll() is not None]:
                ids, log = running.pop(proc)
                log.close()
                missing = [b for b in ids if b in set(pending_blocks(out, n_blocks))]
                for b in missing:
                    tries[b] = tries.get(b, 0) + 1
                retry = [b for b in missing if tries[b] < MAX_TRIES]
                queue += retry
                if missing:
                    print(f"\n  a MATLAB process stopped early ({log.name}); {len(retry)} blocks will be retried, "
                          f"{len(missing) - len(retry)} given up")
            if time.time() - last > 30:
                last = time.time()
                stop_leftover_helpers(ours)
                done = total - len(set(pending_blocks(out, n_blocks)) & set(todo))
                eta = f" | about {hours((total - done) * (time.time() - t0) / done)} left" if done else ""
                print(f"\r  {done:,}/{total:,} blocks | {hours(time.time() - t0)} elapsed{eta}      ", end="", flush=True)
    except KeyboardInterrupt:
        print("\nstopping; finished blocks are kept. Run the same command to continue.")
        for proc in running:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    finally:
        time.sleep(4)                              # helpers outlive MATLAB by a moment
        stop_leftover_helpers(our_matlab_pids(ours, started) if ours else ours)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    left = pending_blocks(out, n_blocks)
    print(f"\n{n_blocks - len(left):,} of {n_blocks:,} blocks done in {hours(time.time() - t0)}" + (f"; {len(left)} left" if left else ""))


if __name__ == "__main__":
    main()
