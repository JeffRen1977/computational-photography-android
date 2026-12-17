# Chapter 17 Snapdragon Phone On-Device Edge AI Report

- **Device:** Snapdragon phone (Android `16`, API `36`), `Adreno 622 v1`
- **Runtime:** ONNX Runtime Android QNN `1.29.0` + Qualcomm QNN Runtime `2.42.0` (`libQnnGpu.so`, `libQnnHtp.so` + `libQnnHtpV81Stub.so`)
- **HTP Access Boundary:** `UNAVAILABLE_PERMISSION_BOUNDARY` — `On this Snapdragon phone (Android 16 SELinux Enforcing), /dev/fastrpc-cdsp is owned by system:system (crw-rw-r--); unprivileged APKs cannot open IDspService/CDSP session (libQnnHtpV81Stub -> libcdsprpc DspClient::openSession).`

## Key Measured Results
1. **17A QuickSRNet-2× (`256×256→512×512`, `41,356` params):**
   - `CPU 1T FP32`: `253.49 ms`
   - `CPU 4T FP32`: `217.54 ms`
   - `CPU 4T W8A8`: `71.86 ms` (`PSNR vs FP32 = 56.75 dB`)
   - `CPU 4T W8A8 Dark-Cal (0.3×)`: `70.67 ms` (`PSNR vs FP32 = 6.95 dB` — clipped!)
   - `CPU 4T W8A16`: `218.74 ms` (`PSNR vs FP32 = 87.36 dB`)
   - **`QNN Adreno 622 GPU (100% QNN)`**: **`77.36 ms`** (`3.42×` vs CPU 1T, `2.42×` vs CPU 4T, `PSNR vs FP32 = 120.0 dB`)
2. **17B LowLightUNet (`256×256→256×256`, `53,307` params):**
   - `CPU 4T FP32`: `143.47 ms` | `CPU 4T W8A8`: `53.93 ms` (`PSNR vs FP32 = 54.79 dB`) | `CPU 4T W8A16`: `159.75 ms` (`PSNR vs FP32 = 68.01 dB`) | `QNN Adreno 622 GPU`: `88.01 ms` (`PSNR vs FP32 = 120.0 dB`)
3. **17C Operator-Fallback Surgery (`QNN Adreno 622 GPU`):**
   - Unoptimized (`bicubic Resize + InstanceNorm`, hybrid `1 QNN + 1 CPU`): **`317.52 ms`**
   - Optimized (`bilinear Resize + DepthToSpace`, `100% QNN`): **`81.45 ms`** (**`3.90×` speedup!**)
4. **17D End-to-End Budget (Ch 16 Camera2 `60.48 ms` + pre `2.56 ms` + post `7.46 ms` = `70.5 ms` fixed):**
   - Total drops from `323.99 ms` (`CPU 1T`) → `147.86 ms` (`QNN GPU`, `2.19×`), vs. Amdahl ceiling `70.5 ms` (`4.6×`).
5. **17E Sustained 45 s Thermal Stability:**
   - `CPU 4T`: `237` frames (`5.27 fps`), peak CPU **`45.3 °C`**
   - `QNN Adreno 622 GPU`: **`574` frames (`12.76 fps`, `2.42×`)**, peak CPU **`44.6 °C`**, peak GPU **`38.4 °C`**
