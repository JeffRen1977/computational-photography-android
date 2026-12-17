#!/usr/bin/env python3
"""Deploy and benchmark Chapter 17 ONNX computational photography models on a Snapdragon phone
across ARM64 CPU, Adreno 622 GPU (libQnnGpu.so), and Hexagon HTP NPU (libQnnHtp.so)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from ..common.capture_common import adb, get_device_info, resolve_serial

PKG = "com.book.qnnbench"
ACTIVITY = f"{PKG}/.QnnBenchActivity"
AUTHORITY = f"content://{PKG}.files"


def pull_file(serial: str, rel_path: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as f:
        subprocess.run(
            ["adb", "-s", serial, "exec-out", "content", "read", "--uri", f"{AUTHORITY}/{rel_path}"],
            stdout=f,
            stderr=subprocess.PIPE,
            check=True,
        )


def list_files(serial: str, subdir: str) -> list[tuple[str, int]]:
    res = adb(serial, "shell", "content", "query", "--uri", f"{AUTHORITY}/{subdir}", check=False)
    out = []
    for line in res.stdout.splitlines():
        m = re.search(r"name=([^,\s]+),\s*bytes=(\d+)", line)
        if m:
            out.append((m.group(1), int(m.group(2))))
    return sorted(out)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--serial", default=None, help="ADB device serial (default: $ANDROID_SERIAL or the only attached device)")
    p.add_argument("--models", type=Path, default=Path("/tmp/ch17_models"))
    p.add_argument("--apk", type=Path, default=Path("/tmp/ch17-qnn-build/book-ch17-qnn.apk"))
    p.add_argument("--out", type=Path, default=Path("english/data/captures/ch17_snapdragon"))
    p.add_argument("--sustained-sec", type=int, default=45)
    p.add_argument("--install-apk", action="store_true")
    args = p.parse_args()
    args.serial = resolve_serial(args.serial)

    args.out.mkdir(parents=True, exist_ok=True)
    dev_info = get_device_info(args.serial)
    (args.out / "device_info.json").write_text(json.dumps(dev_info, indent=2) + "\n")

    if args.install_apk:
        print(f"Installing {args.apk} on {args.serial}...", flush=True)
        adb(args.serial, "install", "-r", "-g", str(args.apk))

    # Push ONNX models & real chart input tensors
    remote_dir = "/data/local/tmp/ch17_models"
    adb(args.serial, "shell", f"rm -rf {remote_dir} && mkdir -p {remote_dir}")
    for f in sorted(list(args.models.glob("*.onnx")) + list(args.models.glob("input_*.bin"))):
        adb(args.serial, "push", str(f), f"{remote_dir}/{f.name}")
    adb(args.serial, "shell", f"chmod 644 {remote_dir}/*")

    # Clean previous results inside app storage
    adb(args.serial, "shell", "content", "delete", "--uri", f"{AUTHORITY}/ch17_out", check=False)
    adb(args.serial, "shell", "input keyevent KEYCODE_WAKEUP", check=False)
    adb(args.serial, "shell", "wm dismiss-keyguard", check=False)

    print(f"Launching {ACTIVITY} on {args.serial} (sustained_sec={args.sustained_sec})...", flush=True)
    adb(
        args.serial, "shell", "am", "start", "-W", "-n", ACTIVITY,
        "--es", "model_dir", remote_dir,
        "--ei", "sustained_sec", str(args.sustained_sec),
    )

    # Poll for ch17_out/ch17_bench.json
    t0 = time.time()
    timeout_s = 300
    bench_txt = ""
    while time.time() - t0 < timeout_s:
        res = adb(args.serial, "shell", "content", "read", "--uri", f"{AUTHORITY}/ch17_out/ch17_bench.json", check=False)
        if res.returncode == 0 and res.stdout.strip().startswith("{"):
            try:
                json.loads(res.stdout)
                bench_txt = res.stdout
                break
            except json.JSONDecodeError:
                pass
        time.sleep(2.0)

    if not bench_txt:
        lc = adb(args.serial, "shell", "logcat -d -s BookQnnBench AndroidRuntime", check=False).stdout
        raise TimeoutError(f"Timed out waiting for ch17_bench.json.\nLogcat:\n{lc[-4000:]}")

    bench = json.loads(bench_txt)
    (args.out / "ch17_bench.json").write_text(json.dumps(bench, indent=2) + "\n")
    if not bench.get("ok"):
        raise RuntimeError(f"On-device QNN benchmark failed: {bench.get('error')}")

    # Pull all output float32 tensors for host numerical accuracy verification
    files = list_files(args.serial, "ch17_out")
    tensor_dir = args.out / "device_outputs"
    tensor_dir.mkdir(parents=True, exist_ok=True)
    for name, size in files:
        if name.endswith(".bin"):
            pull_file(args.serial, f"ch17_out/{name}", tensor_dir / name)
            print(f"Pulled {name} ({size / 1e6:.2f} MB)", flush=True)

    # Clean remote temp files
    adb(args.serial, "shell", f"rm -rf {remote_dir}", check=False)
    adb(args.serial, "shell", "content", "delete", "--uri", f"{AUTHORITY}/ch17_out", check=False)

    print("\n=== Chapter 17 a Snapdragon phone QNN Summary ===")
    for row in bench.get("exp17a_quicksr_matrix", []):
        print(f"  17A {row['case']:24s} | ok={row.get('ok')} | {row.get('actual_backend','?'):34s} | med={row.get('median_ms', -1):7.2f} ms | init={row.get('init_ms', -1):7.1f} ms")
    for row in bench.get("exp17b_lowlight_matrix", []):
        print(f"  17B {row['case']:24s} | ok={row.get('ok')} | {row.get('actual_backend','?'):34s} | med={row.get('median_ms', -1):7.2f} ms")
    for row in bench.get("exp17c_fallback_surgery", []):
        print(f"  17C {row['case']:24s} | ok={row.get('ok')} | {row.get('actual_backend','?'):34s} | med={row.get('median_ms', -1):7.2f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
