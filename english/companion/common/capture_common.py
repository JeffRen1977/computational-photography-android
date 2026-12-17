#!/usr/bin/env python3
"""Shared ADB orchestration helpers for BookCamCapture across Chapters 01–18."""
from __future__ import annotations
import os
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

PKG = "com.book.camcapture"
ACTIVITY = f"{PKG}/.CaptureActivity"
AUTHORITY = f"content://{PKG}.files"


def adb(serial: str, *args: str, check: bool = True, capture_output: bool = True) -> subprocess.CompletedProcess:
    cmd = ["adb", "-s", serial, *args]
    return subprocess.run(cmd, check=check, capture_output=capture_output, text=True)


# The ADB serial and device brand/model identifiers are masked before writing
# any capture file so that published datasets identify only the OS/API contract.
SERIAL_PLACEHOLDER = "<DEVICE_SERIAL>"
MASKED_PROPS = {
    "ro.product.model": "<DEVICE_MODEL>",
    "ro.product.device": "<DEVICE_NAME>",
    "ro.product.manufacturer": "<MANUFACTURER>",
    "ro.hardware": "<HARDWARE>",
    "ro.board.platform": "<PLATFORM>",
    "ro.build.fingerprint": "<BUILD_FINGERPRINT>",
}


def resolve_serial(serial=None) -> str:
    """Return the ADB serial to use: --serial, then $ANDROID_SERIAL, then the only attached device."""
    serial = serial or os.environ.get("ANDROID_SERIAL")
    if serial:
        return serial
    out = subprocess.run(["adb", "devices"], capture_output=True, text=True, check=False).stdout
    attached = [ln.split()[0] for ln in out.splitlines()[1:] if ln.strip().endswith("\tdevice")]
    if len(attached) == 1:
        return attached[0]
    raise SystemExit(
        f"{len(attached)} Android devices attached; pass --serial <DEVICE_SERIAL> or set ANDROID_SERIAL "
        "(list devices with `adb devices`)."
    )


def _raw_device_props(serial: str) -> dict:
    props = [
        "ro.product.model",
        "ro.product.device",
        "ro.product.manufacturer",
        "ro.hardware",
        "ro.board.platform",
        "ro.build.version.release",
        "ro.build.version.sdk",
        "ro.build.fingerprint",
    ]
    shell_cmd = "; ".join(f"echo {p}=$(getprop {p})" for p in props)
    out = adb(serial, "shell", shell_cmd).stdout
    raw = {}
    for line in out.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            raw[k.strip()] = v.strip()
    return raw


def scrub_device_text(text: str, serial: str, raw_props: dict) -> str:
    """Mask physical serial and brand/model/codename tokens in plain-text dumps."""
    if serial:
        text = text.replace(serial, SERIAL_PLACEHOLDER)
    replacements = [
        (raw_props.get("ro.build.fingerprint", ""), "<BUILD_FINGERPRINT>"),
        (raw_props.get("ro.product.model", ""), "<DEVICE_MODEL>"),
        (raw_props.get("ro.product.model", "").replace(" ", "_"), "<DEVICE_MODEL>"),
        (raw_props.get("ro.product.device", ""), "<DEVICE_NAME>"),
        (raw_props.get("ro.board.platform", ""), "<PLATFORM>"),
        (raw_props.get("ro.product.manufacturer", ""), "<MANUFACTURER>"),
        (raw_props.get("ro.product.manufacturer", "").lower(), "<manufacturer>"),
        (".pixel.", ".<vendor>."),
    ]
    for token, mask in replacements:
        if token and len(token) >= 3:
            text = text.replace(token, mask)
    return text


def scrub_image_file(path: Path, raw_props: dict | None = None) -> bool:
    """In-place fixed-length EXIF/TIFF ASCII header scrub for .jpg and .dng files.

    Replaces device Make, Model, UniqueCameraModel, and Software/fingerprint ASCII
    strings inside the leading 64 KiB metadata header with equal-length NUL-padded
    placeholders so every TIFF strip/tile offset and compressed image byte stays intact.
    """
    if path.suffix.lower() not in (".jpg", ".jpeg", ".dng"):
        return False
    data = path.read_bytes()
    hdr_len = min(len(data), 65536)
    hdr = data[:hdr_len]

    candidates: list[tuple[bytes, bytes]] = []
    if raw_props:
        fp = raw_props.get("ro.build.fingerprint", "").encode("utf-8")
        mdl = raw_props.get("ro.product.model", "").encode("utf-8")
        mfg = raw_props.get("ro.product.manufacturer", "").encode("utf-8")
        if mdl and mfg:
            combo = mdl + b"-" + mfg + b"-" + mfg.lower() + b"\x00"
            candidates.append((combo, b"Android 17 Phone"))
        if fp:
            candidates.append((fp + b"\x00", b"Android 17 (API 37)"))
        if mdl:
            candidates.append((mdl + b"\x00", b"Android 17"))
        if mfg:
            candidates.append((mfg + b"\x00", b"Device"))

    changed = False
    for target, label in candidates:
        if target in hdr:
            if len(label) >= len(target):
                repl = label[: len(target) - 1] + b"\x00"
            else:
                repl = label + b"\x00" * (len(target) - len(label))
            assert len(repl) == len(target)
            hdr = hdr.replace(target, repl)
            changed = True

    if changed:
        path.write_bytes(hdr + data[hdr_len:])
    return changed


def get_device_info(serial: str) -> dict:
    raw = _raw_device_props(serial)
    info = {"serial": SERIAL_PLACEHOLDER}
    for k, v in raw.items():
        info[k] = MASKED_PROPS.get(k, v)
    return info


def content_read_text(serial: str, rel_path: str) -> str:
    res = adb(serial, "shell", "content", "read", "--uri", f"{AUTHORITY}/{rel_path}", check=False)
    if res.returncode != 0:
        return ""
    return res.stdout


def content_pull_file(serial: str, rel_path: str, local_dest: Path):
    local_dest.parent.mkdir(parents=True, exist_ok=True)
    with open(local_dest, "wb") as f:
        subprocess.run(
            ["adb", "-s", serial, "exec-out", "content", "read", "--uri", f"{AUTHORITY}/{rel_path}"],
            stdout=f,
            stderr=subprocess.PIPE,
            check=True,
        )


def content_list_files(serial: str, session_name: str) -> list[tuple[str, int]]:
    res = adb(serial, "shell", "content", "query", "--uri", f"{AUTHORITY}/{session_name}", check=False)
    items = []
    for line in res.stdout.splitlines():
        m = re.search(r"name=([^,\s]+),\s*bytes=(\d+)", line)
        if m:
            items.append((m.group(1), int(m.group(2))))
    return sorted(items)


def run_capture_session(serial: str, session_name: str, spec: dict, local_out_dir: Path, timeout_s: int = 120) -> Path:
    """Push JSON spec to the phone, run CaptureActivity, pull results via ContentProvider, and wipe device temp files."""
    local_out_dir.mkdir(parents=True, exist_ok=True)

    spec_local = local_out_dir / "capture_spec.json"
    spec_local.write_text(json.dumps(spec, indent=2) + "\n")
    remote_spec = f"/data/local/tmp/{session_name}_spec.json"
    adb(serial, "push", str(spec_local), remote_spec)
    adb(serial, "shell", f"chmod 644 {remote_spec}")

    # Clean any stale session directory
    adb(serial, "shell", "content", "delete", "--uri", f"{AUTHORITY}/{session_name}", check=False)

    # Wake device screen so Camera2 foreground activity can open the camera cleanly
    adb(serial, "shell", "input keyevent KEYCODE_WAKEUP", check=False)
    adb(serial, "shell", "wm dismiss-keyguard", check=False)

    print(f"Launching {ACTIVITY} on {serial} for session '{session_name}'...", flush=True)
    adb(
        serial,
        "shell",
        "am",
        "start",
        "-W",
        "-n",
        ACTIVITY,
        "--es",
        "session",
        session_name,
        "--es",
        "spec_path",
        remote_spec,
    )

    t0 = time.time()
    status_data = None
    while time.time() - t0 < timeout_s:
        txt = content_read_text(serial, f"{session_name}/status.json")
        if txt.strip().startswith("{"):
            try:
                status_data = json.loads(txt)
                break
            except json.JSONDecodeError:
                pass
        time.sleep(1.0)

    if status_data is None:
        logcat = adb(serial, "shell", "logcat -d -s BookCamCapture AndroidRuntime", check=False).stdout
        raise TimeoutError(f"Timed out waiting for status.json in session {session_name}.\nLogcat:\n{logcat}")

    if not status_data.get("ok"):
        raise RuntimeError(f"Device capture failed: {json.dumps(status_data, indent=2)}")

    files = content_list_files(serial, session_name)
    total_mb = sum(sz for _, sz in files) / (1024 * 1024)
    print(
        f"Device capture succeeded ({status_data.get('frames_captured', 0)} frames, {len(files)} files, {total_mb:.1f} MiB). Pulling...",
        flush=True,
    )

    raw_props = _raw_device_props(serial)
    for fname, expected_bytes in files:
        dest = local_out_dir / fname
        content_pull_file(serial, f"{session_name}/{fname}", dest)
        actual_bytes = dest.stat().st_size
        if actual_bytes != expected_bytes:
            raise IOError(f"Byte count mismatch for {fname}: expected {expected_bytes}, got {actual_bytes}")
        scrub_image_file(dest, raw_props)

    # Dump full dumpsys media.camera snapshot for provenance (masked for device anonymity)
    ds = scrub_device_text(adb(serial, "shell", "dumpsys media.camera").stdout, serial, raw_props)
    (local_out_dir / "dumpsys_media_camera.txt").write_text(ds)

    # Save masked device properties (retaining Android version & API level)
    (local_out_dir / "device_info.json").write_text(json.dumps(get_device_info(serial), indent=2) + "\n")

    # Clean up device storage immediately so the phone stays tidy
    adb(serial, "shell", "content", "delete", "--uri", f"{AUTHORITY}/{session_name}", check=False)
    adb(serial, "shell", f"rm -f {remote_spec}", check=False)
    return local_out_dir


def write_sha256_manifest(directory: Path) -> Path:
    manifest = {}
    for p in sorted(directory.rglob("*")):
        if p.is_file() and p.name != "manifest_sha256.json":
            rel = str(p.relative_to(directory))
            manifest[rel] = {
                "bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
    out = directory / "manifest_sha256.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    return out
