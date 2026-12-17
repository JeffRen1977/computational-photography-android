# Chapter 16 Android 17 Phone Real-Device Camera2 Report

- **Device:** Android 17 phone (API 37) (Android `17`, API `37`)
- **Camera2 Contract:** Camera `0`, `FULL`, `SENSOR_INFO_TIMESTAMP_SOURCE = REALTIME (1)`

## Key Measured Results
1. **16A Stream Matrix:** `10 / 10` combinations configured (`median open = 21.22 ms`, `config = 51.36 ms`, `close = 97.72 ms`), including the 5-stream case `S10` (`3×YUV + RAW + JPEG`). Note that `16A` verifies session configuration (`onConfigured`); live frame delivery is verified in `16B–16D`.
2. **16B Multi-Stream Async Arrival (`RAW 4080×3064 + YUV 1280×720 + JPEG 4080×3064`, 15 single captures):**
   - Medians relative to start of exposure (`SENSOR_TIMESTAMP`): `STARTED = +11.46 ms`, `RAW = +28.11 ms`, `PARTIAL_1 = +62.0 ms`, `TotalCaptureResult = +71.2 ms`, `YUV = +80.61 ms`, `JPEG = +136.51 ms`.
   - On all 15 frames, `RAW` arrived **before** `PARTIAL_1` and `TotalCaptureResult`, while `YUV` and `JPEG` arrived **after** `TotalCaptureResult` — confirming that image buffers can precede or follow metadata and must be paired by `SENSOR_TIMESTAMP`.
   - Callback CPU copy duration: RAW `33.11 ms` median (`39.11 ms` P90, equivalent single-thread copy capacity `30.2 fps` median / `25.6 fps` P90), YUV 720p `4.57 ms`, JPEG `1.99 ms`.
3. **16C YUV Stride, `HardwareBuffer` Handle Handoff, and `maxImages = 3` Exhaustion:**
   - At `4080×3064`, the camera HAL returned `rowStride = 4096` (`16` bytes of row padding per row beyond width `4080`), with semi-planar interleaved chroma (`U/V pixelStride = 2`).
   - Obtaining a `HardwareBuffer` handle took `0.0317 ms` vs. bulk copy `10.06 ms` vs. stride-packed CPU copy `22.32 ms` (a `703.7×` handle-vs.-copy ratio; actual end-to-end savings require a GPU/NPU consumer that imports `HardwareBuffer` directly).
   - Holding 3 unclosed images with `maxImages = 3` triggered `IllegalStateException: maxImages (3) has already been acquired, call #close before acquiring more.`, cleanly released in `finally`.
4. **16D Computational Photography `captureBurst()` & Hardware ISP Modes:**
   - 3-frame HDR bracket (`2.5 / 10.0 / 40.0 ms`, `ISO 100`): line-time quantized actual exposures `[2.494, 9.998, 39.992] ms`, frame durations `[33.336, 33.336, 40.195] ms`, start-to-start span `69.5 ms`, first-start to last-end motion window `109.49 ms`.
   - 8-frame MFNR RAW burst (`15 ms`, `ISO 800`, `4080×3064`): zero drops, exact `33.33 ms` inter-frame spacing (`30.00 fps`), total span `233.31 ms`, median start-of-exposure to RAW `31.77 ms`.
   - Hardware ISP `NR × Edge` modes (5 samples each): `OFF` (`52.97 / 88.71 ms`), `FAST` (`82.93 / 139.14 ms`), `HIGH_QUALITY` (`82.91 / 140.63 ms`) for YUV / JPEG.
