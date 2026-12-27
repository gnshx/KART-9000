"""Reusable thermal-guarded GPU job runner (aborts cleanly if GPU hits max_temp_c)."""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


def query_gpu() -> tuple[int, str]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=temperature.gpu,fan.speed,power.draw,memory.used,utilization.gpu", "--format=csv,noheader"],
        text=True,
    ).strip()
    temp = int(out.split(",")[0].strip())
    return temp, out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-temp", type=int, default=84)
    parser.add_argument("--interval", type=float, default=3.0)
    parser.add_argument("--log", type=Path, default=Path("artifacts/gpu_guard.log"))
    parser.add_argument("cmd", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        raise SystemExit("Provide command after --")

    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("w") as lf:
        t0 = time.monotonic()
        temp0, st0 = query_gpu()
        lf.write(f"[{0.0:6.1f}s] START GPU: {st0}\n")
        lf.flush()
        if temp0 >= args.max_temp:
            lf.write(f"ABORT: initial temp {temp0}C >= {args.max_temp}C\n")
            sys.exit(2)
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        peak = temp0
        try:
            while proc.poll() is None:
                temp, st = query_gpu()
                peak = max(peak, temp)
                lf.write(f"[{time.monotonic() - t0:6.1f}s] GPU: {st}\n")
                lf.flush()
                if temp >= args.max_temp:
                    lf.write(f"THERMAL_GUARD_ABORT at {temp}C (limit {args.max_temp}C)\n")
                    lf.flush()
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    sys.exit(3)
                time.sleep(args.interval)
            lf.write(f"[{time.monotonic() - t0:6.1f}s] EXIT={proc.returncode} PEAK_TEMP={peak}C\n")
            sys.exit(proc.returncode)
        finally:
            if proc.poll() is None:
                proc.kill()


if __name__ == "__main__":
    main()
