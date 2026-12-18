#!/usr/bin/env python3
"""Run each configuration in a fresh CUDA process and retain raw measurements."""
import argparse
import csv
import itertools
import json
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIELDS = ("benchmark variant total_mib window_mib drift_pct phases hot_passes "
          "headroom_mib prefetch_scope prefix_preferred device gpu_total_mib "
          "gpu_free_before_mib gpu_free_after_mib prefetched_mib host_init_s "
          "setup_s execution_s total_s bytes_read checksum driver_api runtime_api "
          "compute_capability gpu").split()


def mem_available():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    raise RuntimeError("Cannot read MemAvailable")


def capture(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return p.stdout + p.stderr
    except (OSError, subprocess.TimeoutExpired) as e:
        return str(e)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("benchmark", choices=["drift", "hotcold"])
    p.add_argument("--out", type=Path)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--variants", nargs="+", choices=["uvm", "prefetch", "mapped", "mixte"],
                   default=["uvm", "prefetch", "mapped", "mixte"])
    p.add_argument("--drifts", nargs="+", type=int, default=[0, 25, 50, 75, 100])
    p.add_argument("--total-mib", type=int, default=24576, help="Drift allocation")
    p.add_argument("--footprints-mib", nargs="+", type=int, default=[12288, 16384, 20480, 24576])
    p.add_argument("--window-mib", type=int, help="Default: 3072 drift; 8192 hotcold")
    p.add_argument("--phases", type=int, default=8)
    p.add_argument("--hot-passes", type=int, default=8)
    p.add_argument("--headroom-mib", type=int, default=256)
    p.add_argument("--prefetch-scope", choices=["fit", "hot", "all"], default="fit")
    p.add_argument("--prefix-preferred", choices=["device", "host"], default="device")
    p.add_argument("--host-headroom-mib", type=int, default=2048)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--seed", type=int, default=5080)
    args = p.parse_args()
    if args.reps < 1 or args.timeout < 1 or args.headroom_mib < 0 or args.host_headroom_mib < 0:
        p.error("Invalid repetitions, timeout or headroom")
    if len(set(args.variants)) != len(args.variants):
        p.error("Repeated variants")
    window = args.window_mib if args.window_mib is not None else (3072 if args.benchmark == "drift" else 8192)
    if args.benchmark == "drift":
        settings = [(args.total_mib, drift) for drift in args.drifts]
    else:
        settings = [(size, 0) for size in args.footprints_mib]
    if len(set(settings)) != len(settings):
        p.error("Repeated sweep points")
    for total, drift in settings:
        if total < window or window <= 0 or total % 2 or window % 2:
            p.error("Sizes must be positive multiples of 2 MiB; total >= window")
        if not 0 <= drift <= 100:
            p.error("Drift must be in [0,100]")
        if args.benchmark == "drift":
            step = 2 * ((window // 2) * drift // 100)
            if window + (args.phases - 1) * step > total:
                p.error("Window exceeds allocation; reduce window size/phases or increase total")
    if not (HERE / "benchmark").is_file():
        p.error("Build first with make (CUDA 12.8+ for sm_120)")
    out = args.out or HERE / "results" / args.benchmark
    out.mkdir(parents=True, exist_ok=False)
    params = Path("/sys/module/nvidia_uvm/parameters")
    module = {}
    if params.is_dir():
        for f in sorted(params.iterdir()):
            try:
                module[f.name] = f.read_text().strip()
            except OSError:
                module[f.name] = "<unreadable>"
    meta = {"arguments": vars(args), "window_mib": window, "nvidia_smi": capture(["nvidia-smi"]),
            "nvcc": capture(["nvcc", "--version"]), "uname": capture(["uname", "-a"]),
            "gcc": capture(["gcc", "--version"]), "uvm_parameters": module,
            "meminfo": Path("/proc/meminfo").read_text()}
    (out / "environment.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")

    rng = random.Random(args.seed)
    successes = failures = 0
    with (out / "measurements.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["rep", "status", "process_s", "error"] + FIELDS)
        writer.writeheader()
        for rep in range(1, args.reps+1):
            order = list(itertools.product(settings, args.variants))
            rng.shuffle(order)
            for (total, drift), variant in order:
                row = dict(rep=rep, benchmark=args.benchmark, variant=variant, total_mib=total,
                           window_mib=window, drift_pct=drift, phases=args.phases,
                           hot_passes=args.hot_passes, headroom_mib=args.headroom_mib,
                           prefetch_scope=args.prefetch_scope, prefix_preferred=args.prefix_preferred,
                           device=args.device)
                cmd = [str(HERE / "benchmark"), args.benchmark, variant,
                       "--total-mib", str(total), "--window-mib", str(window), "--drift", str(drift),
                       "--phases", str(args.phases), "--hot-passes", str(args.hot_passes),
                       "--headroom-mib", str(args.headroom_mib), "--prefetch-scope", args.prefetch_scope,
                       "--prefix-preferred", args.prefix_preferred, "--device", str(args.device)]
                print(f"rep {rep}/{args.reps} {variant:8s} {total:5d} MiB drift={drift:3d}%", flush=True)
                t = time.monotonic()
                try:
                    available = mem_available()
                    if available < total + args.host_headroom_mib:
                        raise RuntimeError(f"Only {available} MiB available host RAM; need {total + args.host_headroom_mib} MiB")
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
                    if r.returncode:
                        raise RuntimeError(f"exit {r.returncode}: {r.stderr.strip()[:500]}")
                    vals = list(csv.reader(r.stdout.splitlines()))
                    if len(vals) != 1 or len(vals[0]) != len(FIELDS):
                        raise RuntimeError(f"Unexpected benchmark output: {r.stdout[:500]}")
                    row.update(dict(zip(FIELDS, vals[0])))
                    row["status"] = "ok"
                    successes += 1
                except subprocess.TimeoutExpired:
                    row.update(status="timeout", error=f"Process exceeded {args.timeout}s")
                    failures += 1
                except (RuntimeError, OSError) as exc:
                    row.update(status="error", error=str(exc))
                    failures += 1
                row["process_s"] = time.monotonic() - t
                writer.writerow(row)
                stream.flush()
                if row["status"] != "ok":
                    print(f"  {row['status']}: {row['error']}", file=sys.stderr, flush=True)
                else:
                    print(f"  setup={float(row['setup_s']):.3f}s execution={float(row['execution_s']):.3f}s", flush=True)
    print(f"{successes} successful, {failures} failed/timed out. Raw data: {out / 'measurements.csv'}")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
