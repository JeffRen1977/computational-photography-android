#!/usr/bin/env python3
"""Train, export (PyTorch -> ONNX), and statically quantize (W8A8 / W8A16 / dark-cal)
real computational photography models on Snapdragon captured imagery for Chapter 17.

Models exported to /tmp/ch17_models (or --out):
  1. quicksr_fp32.onnx          : 2x Super-Resolution CNN (256x256 -> 512x512, DepthToSpace CRD)
  2. quicksr_w8a8.onnx          : Static QDQ W8A8 (normal calibration on independent chart patches)
  3. quicksr_w8a8_darkcal.onnx  : Static QDQ W8A8 (0.25x dark calibration mismatch ablation)
  4. quicksr_w8a16.onnx         : Static QDQ W8A16 (uint16 activations + int8 weights for Hexagon HTP)
  5. quicksr_fallback.onnx      : Unoptimized 2x SR graph (bicubic Resize + InstanceNorm -> HTP fallback demo)
  6. lowlight_fp32.onnx         : Compact Low-Light Denoising/Enhancement U-Net (256x256 -> 256x256)
  7. lowlight_w8a8.onnx         : Static QDQ W8A8 (exposes shadow quantization loss)
  8. lowlight_w8a16.onnx        : Static QDQ W8A16 (recovers shadow fidelity on Hexagon HTP)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
import torch
import torch.nn as nn
import torch.nn.functional as F


class QuickSRNet2x(nn.Module):
    """HTP-friendly 2x Super-Resolution CNN (Conv 3x3 + ReLU + DepthToSpace + bilinear skip)."""

    def __init__(self, channels: int = 32, num_mid: int = 4):
        super().__init__()
        self.head = nn.Conv2d(3, channels, 3, padding=1)
        self.body = nn.ModuleList([nn.Conv2d(channels, channels, 3, padding=1) for _ in range(num_mid)])
        self.tail = nn.Conv2d(channels, 3 * 4, 3, padding=1)
        self.ps = nn.PixelShuffle(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        f = F.relu(self.head(x))
        for conv in self.body:
            f = F.relu(conv(f))
        res = self.ps(self.tail(f))
        return torch.clamp(base + res, 0.0, 1.0)


class QuickSRFallback2x(nn.Module):
    """Same SR task using bicubic Resize + InstanceNorm2d (demonstrates HTP -> CPU op fallback)."""

    def __init__(self, channels: int = 32, num_mid: int = 4):
        super().__init__()
        self.head = nn.Conv2d(3, channels, 3, padding=1)
        self.norm = nn.InstanceNorm2d(channels, affine=True)
        self.body = nn.ModuleList([nn.Conv2d(channels, channels, 3, padding=1) for _ in range(num_mid)])
        self.tail = nn.Conv2d(channels, 3 * 4, 3, padding=1)
        self.ps = nn.PixelShuffle(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.interpolate(x, scale_factor=2.0, mode="bicubic", align_corners=False)
        f = F.relu(self.norm(self.head(x)))
        for conv in self.body:
            f = F.relu(conv(f))
        res = self.ps(self.tail(f))
        return torch.clamp(base + res, 0.0, 1.0)


class LowLightUNet(nn.Module):
    """Compact residual encoder-decoder U-Net for low-light denoising & exposure lift."""

    def __init__(self, c: int = 24):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(3, c, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(c, c, 3, padding=1), nn.ReLU(inplace=True))
        self.down = nn.Conv2d(c, c * 2, 3, stride=2, padding=1)
        self.mid = nn.Sequential(nn.ReLU(inplace=True), nn.Conv2d(c * 2, c * 2, 3, padding=1), nn.ReLU(inplace=True))
        self.dec1 = nn.Sequential(nn.Conv2d(c * 3, c, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(c, 3, 3, padding=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        m = self.mid(self.down(e1))
        up = F.interpolate(m, scale_factor=2.0, mode="nearest")
        d = self.dec1(torch.cat([up, e1], dim=1))
        return torch.clamp(x * 4.5 + d, 0.0, 1.0)


class ArrayCalibReader(CalibrationDataReader):
    def __init__(self, input_name: str, samples: list[np.ndarray]):
        self.input_name = input_name
        self._iter = iter([{input_name: s.astype(np.float32)} for s in samples])

    def get_next(self):
        return next(self._iter, None)


def load_chart_rgb(img_path: Path) -> np.ndarray:
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read reference chart image: {img_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    if rgb.shape[0] < 640 or rgb.shape[1] < 1024:
        scale = max(640.0 / rgb.shape[0], 1024.0 / rgb.shape[1])
        rgb = cv2.resize(rgb, (int(round(rgb.shape[1] * scale)), int(round(rgb.shape[0] * scale))), interpolation=cv2.INTER_LANCZOS4)
        rgb = np.clip(rgb, 0.0, 1.0).astype(np.float32)
    return rgb


def extract_crops(rgb: np.ndarray, size: int, grid_rc: list[tuple[float, float]]) -> list[np.ndarray]:
    H, W, _ = rgb.shape
    crops = []
    for rf, cf in grid_rc:
        r0 = int(np.clip(rf * (H - size), 0, H - size))
        c0 = int(np.clip(cf * (W - size), 0, W - size))
        crops.append(rgb[r0:r0 + size, c0:c0 + size].copy())
    return crops


def hwc_to_nchw(img: np.ndarray) -> np.ndarray:
    return np.transpose(img, (2, 0, 1))[None, ...].astype(np.float32)


def make_lowlight(clean: np.ndarray, rng: np.random.Generator, gain: float = 0.20) -> np.ndarray:
    dark = clean * gain
    # Realistic signal-dependent shot noise + Gaussian read noise
    shot = rng.normal(0.0, np.sqrt(np.maximum(dark, 1e-5)) * 0.035).astype(np.float32)
    read = rng.normal(0.0, 0.008, size=dark.shape).astype(np.float32)
    return np.clip(dark + shot + read, 0.0, 1.0).astype(np.float32)


def train_quicksr(model: nn.Module, train_hr: list[np.ndarray], steps: int = 160) -> None:
    torch.manual_seed(42)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    hr_t = torch.from_numpy(np.concatenate([hwc_to_nchw(c) for c in train_hr], axis=0))
    lr_t = F.interpolate(hr_t, scale_factor=0.5, mode="area")
    model.train()
    for _ in range(steps):
        pred = model(lr_t)
        loss = F.l1_loss(pred, hr_t)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()


def train_lowlight(model: nn.Module, train_clean: list[np.ndarray], steps: int = 180) -> None:
    torch.manual_seed(108)
    rng = np.random.default_rng(108)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    clean_t = torch.from_numpy(np.concatenate([hwc_to_nchw(c) for c in train_clean], axis=0))
    model.train()
    for _ in range(steps):
        noisy_np = np.concatenate([hwc_to_nchw(make_lowlight(c, rng)) for c in train_clean], axis=0)
        noisy_t = torch.from_numpy(noisy_np)
        pred = model(noisy_t)
        loss = F.l1_loss(pred, clean_t)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()


def export_onnx(model: nn.Module, dummy: torch.Tensor, path: Path) -> None:
    torch.onnx.export(
        model,
        dummy,
        str(path),
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(path)))


def quantize_qdq(fp32_path: Path, out_path: Path, calib_samples: list[np.ndarray], act_type: QuantType, wt_type: QuantType) -> None:
    reader = ArrayCalibReader("input", calib_samples)
    quantize_static(
        model_input=str(fp32_path),
        model_output=str(out_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=act_type,
        weight_type=wt_type,
        per_channel=True,
        extra_options={
            "ActivationSymmetric": False,
            "WeightSymmetric": True,
        },
    )


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, default=Path("english/data/captures/ch17_snapdragon/snapdragon_chart_ref.png"))
    parser.add_argument("--out", type=Path, default=Path("/tmp/ch17_models"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rgb = load_chart_rgb(args.image)

    # Spatial regions of the bright color+grayscale chart:
    # - Training patches (outer regions + rotated/flipped augmentations)
    # - Calibration patches (independent crops)
    # - Evaluation test patch (center region spanning dark/light grayscale + red/orange/yellow/green patches + text)
    train_hr = extract_crops(rgb, 512, [(0.0, 0.0), (0.0, 0.95), (1.0, 0.0), (1.0, 0.95)])
    calib_hr = extract_crops(rgb, 512, [(0.15, 0.10), (0.15, 0.85), (0.85, 0.15), (0.85, 0.85)])
    test_hr = extract_crops(rgb, 512, [(0.35, 0.42)])[0]

    # Downsample 512->256 for SR inputs
    test_lr = cv2.resize(test_hr, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    calib_lr = [hwc_to_nchw(cv2.resize(c, (256, 256), interpolation=cv2.INTER_AREA)) for c in calib_hr]
    calib_lr_dark = [c * 0.25 for c in calib_lr]

    # Low-light 256x256 crops (disjoint!)
    rng_eval = np.random.default_rng(777)
    train_ll_clean = [cv2.resize(c, (256, 256), interpolation=cv2.INTER_AREA) for c in train_hr]
    calib_ll_clean = [cv2.resize(c, (256, 256), interpolation=cv2.INTER_AREA) for c in calib_hr]
    test_ll_clean = cv2.resize(test_hr, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    calib_ll_in = [hwc_to_nchw(make_lowlight(c, rng_eval)) for c in calib_ll_clean]
    test_ll_in = make_lowlight(test_ll_clean, rng_eval)

    print("Training QuickSRNet-2x (256x256 -> 512x512)...", flush=True)
    sr_model = QuickSRNet2x(channels=32, num_mid=4)
    train_quicksr(sr_model, train_hr, steps=140)

    sr_fallback = QuickSRFallback2x(channels=32, num_mid=4)
    sr_fallback.head.load_state_dict(sr_model.head.state_dict())
    sr_fallback.body.load_state_dict(sr_model.body.state_dict())
    sr_fallback.tail.load_state_dict(sr_model.tail.state_dict())
    sr_fallback.eval()

    print("Training LowLightUNet (256x256 -> 256x256)...", flush=True)
    ll_model = LowLightUNet(c=24)
    train_lowlight(ll_model, train_ll_clean, steps=160)

    dummy = torch.zeros(1, 3, 256, 256, dtype=torch.float32)
    export_onnx(sr_model, dummy, args.out / "quicksr_fp32.onnx")
    export_onnx(sr_fallback, dummy, args.out / "quicksr_fallback.onnx")
    export_onnx(ll_model, dummy, args.out / "lowlight_fp32.onnx")

    print("Quantizing static QDQ models (W8A8, W8A8 dark-cal, W8A16)...", flush=True)
    quantize_qdq(args.out / "quicksr_fp32.onnx", args.out / "quicksr_w8a8.onnx", calib_lr, QuantType.QUInt8, QuantType.QInt8)
    quantize_qdq(args.out / "quicksr_fp32.onnx", args.out / "quicksr_w8a8_darkcal.onnx", calib_lr_dark, QuantType.QUInt8, QuantType.QInt8)
    quantize_qdq(args.out / "quicksr_fp32.onnx", args.out / "quicksr_w8a16.onnx", calib_lr, QuantType.QUInt16, QuantType.QInt8)

    quantize_qdq(args.out / "lowlight_fp32.onnx", args.out / "lowlight_w8a8.onnx", calib_ll_in, QuantType.QUInt8, QuantType.QInt8)
    quantize_qdq(args.out / "lowlight_fp32.onnx", args.out / "lowlight_w8a16.onnx", calib_ll_in, QuantType.QUInt16, QuantType.QInt8)

    # Save evaluation inputs, ground truths, and PyTorch FP32 reference outputs
    sr_in_nchw = hwc_to_nchw(test_lr)
    ll_in_nchw = hwc_to_nchw(test_ll_in)
    with torch.no_grad():
        sr_ref = sr_model(torch.from_numpy(sr_in_nchw)).numpy().astype(np.float32)
        sr_fb_ref = sr_fallback(torch.from_numpy(sr_in_nchw)).numpy().astype(np.float32)
        ll_ref = ll_model(torch.from_numpy(ll_in_nchw)).numpy().astype(np.float32)

    sr_in_nchw.astype("<f4").tofile(args.out / "input_sr_256x256.bin")
    hwc_to_nchw(test_hr).astype("<f4").tofile(args.out / "gt_sr_512x512.bin")
    sr_ref.astype("<f4").tofile(args.out / "ref_sr_fp32.bin")
    sr_fb_ref.astype("<f4").tofile(args.out / "ref_sr_fallback_fp32.bin")

    ll_in_nchw.astype("<f4").tofile(args.out / "input_ll_256x256.bin")
    hwc_to_nchw(test_ll_clean).astype("<f4").tofile(args.out / "gt_ll_256x256.bin")
    ll_ref.astype("<f4").tofile(args.out / "ref_ll_fp32.bin")

    # Compute baseline PyTorch task PSNR vs ground truth
    def psnr(a: np.ndarray, b: np.ndarray) -> float:
        mse = float(np.mean((a - b) ** 2))
        return float(10.0 * np.log10(1.0 / max(mse, 1e-12)))

    bicubic_sr = hwc_to_nchw(cv2.resize(test_lr, (512, 512), interpolation=cv2.INTER_CUBIC))
    manifest = {
        "source_chart_image": str(args.image),
        "torch_version": torch.__version__,
        "onnx_version": onnx.__version__,
        "quicksr_params": sum(p.numel() for p in sr_model.parameters()),
        "lowlight_params": sum(p.numel() for p in ll_model.parameters()),
        "baseline_psnr_db": {
            "sr_bicubic_vs_gt": round(psnr(bicubic_sr, hwc_to_nchw(test_hr)), 2),
            "sr_fp32_vs_gt": round(psnr(sr_ref, hwc_to_nchw(test_hr)), 2),
            "ll_noisy_scaled_vs_gt": round(psnr(np.clip(ll_in_nchw * 5.0, 0, 1), hwc_to_nchw(test_ll_clean)), 2),
            "ll_fp32_vs_gt": round(psnr(ll_ref, hwc_to_nchw(test_ll_clean)), 2),
        },
        "models_sha256": {
            p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p in sorted(args.out.glob("*.onnx"))
        },
        "inputs_sha256": {
            "input_sr_256x256.bin": sha256_file(args.out / "input_sr_256x256.bin"),
            "input_ll_256x256.bin": sha256_file(args.out / "input_ll_256x256.bin"),
        },
    }
    (args.out / "model_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
