package com.book.qnnbench;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import android.app.Activity;
import android.content.Context;
import android.os.Bundle;
import android.os.SystemClock;
import android.system.Os;
import android.util.Log;
import android.view.WindowManager;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Chapter 17 real-device Qualcomm QNN / ONNX Runtime benchmark activity.
 * Runs computational photography models (QuickSRNet-2x, LowLightUNet, Fallback Surgery)
 * on CPU, Adreno GPU (libQnnGpu.so), and Hexagon HTP (libQnnHtp.so), plus end-to-end
 * pre/post timing and sustained thermal monitoring.
 */
public class QnnBenchActivity extends Activity {
    private static final String TAG = "BookQnnBench";
    private static final AtomicBoolean sRunning = new AtomicBoolean(false);

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);

        if (!sRunning.compareAndSet(false, true)) {
            Log.w(TAG, "Ignoring duplicate onCreate while benchmark is running");
            return;
        }

        final String modelDirPath = getIntent().getStringExtra("model_dir") != null
                ? getIntent().getStringExtra("model_dir") : "/data/local/tmp/ch17_models";
        final String outDirPath = getIntent().getStringExtra("out_dir") != null
                ? getIntent().getStringExtra("out_dir") : "/data/local/tmp/ch17_out";
        final int sustainedSec = getIntent().getIntExtra("sustained_sec", 45);

        new Thread(() -> {
            Context dctx = createDeviceProtectedStorageContext();
            File localOut = new File(dctx.getFilesDir(), "ch17_out");
            localOut.mkdirs();
            File modelDir = new File(modelDirPath);
            JSONObject report = new JSONObject();
            try {
                String nativeLibDir = getApplicationInfo().nativeLibraryDir;
                // Set FastRPC ADSP_LIBRARY_PATH so Hexagon CDSP finds bundled libQnnHtpV*Skel.so
                String adspPath = nativeLibDir + ";/vendor/lib64/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/dsp";
                Os.setenv("ADSP_LIBRARY_PATH", adspPath, true);
                Os.setenv("LD_LIBRARY_PATH", nativeLibDir + ":/vendor/lib64:/system/lib64", true);
                Log.i(TAG, "nativeLibDir=" + nativeLibDir + " ADSP_LIBRARY_PATH=" + adspPath);

                report.put("native_lib_dir", nativeLibDir);
                report.put("adsp_library_path", adspPath);
                report.put("started_utc_ms", System.currentTimeMillis());

                OrtEnvironment env = OrtEnvironment.getEnvironment();
                report.put("ort_version", env.getVersion());

                float[] srInput = readFloatBin(new File(modelDir, "input_sr_256x256.bin"));
                float[] llInput = readFloatBin(new File(modelDir, "input_ll_256x256.bin"));
                long[] shape256 = new long[]{1, 3, 256, 256};

                String htpLib = new File(nativeLibDir, "libQnnHtp.so").getAbsolutePath();
                String gpuLib = new File(nativeLibDir, "libQnnGpu.so").getAbsolutePath();
                File cdspDev = new File("/dev/fastrpc-cdsp");
                boolean cdspWritable = cdspDev.exists() && cdspDev.canRead() && cdspDev.canWrite();
                report.put("htp_lib_exists", new File(htpLib).exists());
                report.put("gpu_lib_exists", new File(gpuLib).exists());
                report.put("fastrpc_cdsp_accessible_to_app", cdspWritable);
                JSONObject htpBoundary = new JSONObject();
                htpBoundary.put("requested_backend", "QNN_HTP_V81");
                htpBoundary.put("actual_backend", cdspWritable ? "AVAILABLE" : "UNAVAILABLE_PERMISSION_BOUNDARY");
                htpBoundary.put("reason", "On this Snapdragon phone (Android 16 SELinux Enforcing), /dev/fastrpc-cdsp is owned by system:system (crw-rw-r--); unprivileged APKs cannot open IDspService/CDSP session (libQnnHtpV81Stub -> libcdsprpc DspClient::openSession).");
                report.put("htp_access_boundary", htpBoundary);

                // -------------------------------------------------------------
                // 17A: QuickSRNet-2x Backend x Precision Matrix (Real Chart Image)
                // -------------------------------------------------------------
                JSONArray exp17a = new JSONArray();
                exp17a.put(runCase(env, "sr_cpu_1t_fp32", new File(modelDir, "quicksr_fp32.onnx"),
                        "CPU_1T_FP32", null, null, 1, srInput, shape256, 3, 15, localOut));
                exp17a.put(runCase(env, "sr_cpu_4t_fp32", new File(modelDir, "quicksr_fp32.onnx"),
                        "CPU_4T_FP32", null, null, 4, srInput, shape256, 5, 25, localOut));
                exp17a.put(runCase(env, "sr_cpu_4t_w8a8", new File(modelDir, "quicksr_w8a8.onnx"),
                        "CPU_4T_W8A8", null, null, 4, srInput, shape256, 5, 20, localOut));
                exp17a.put(runCase(env, "sr_cpu_4t_w8a8_darkcal", new File(modelDir, "quicksr_w8a8_darkcal.onnx"),
                        "CPU_4T_W8A8_DARKCAL", null, null, 4, srInput, shape256, 3, 10, localOut));
                exp17a.put(runCase(env, "sr_cpu_4t_w8a16", new File(modelDir, "quicksr_w8a16.onnx"),
                        "CPU_4T_W8A16", null, null, 4, srInput, shape256, 3, 15, localOut));
                exp17a.put(runCase(env, "sr_qnn_gpu_adreno622", new File(modelDir, "quicksr_fp32.onnx"),
                        "QNN_GPU_ADRENO622", gpuLib, mapOf("qnn_context_priority", "high"),
                        2, srInput, shape256, 8, 35, localOut));
                exp17a.put(runCase(env, "sr_nnapi_fp32", new File(modelDir, "quicksr_fp32.onnx"),
                        "NNAPI_FP32", "NNAPI", null,
                        4, srInput, shape256, 5, 25, localOut));
                report.put("exp17a_quicksr_matrix", exp17a);

                // -------------------------------------------------------------
                // 17B: LowLightUNet Quantization Fidelity (FP32 vs W8A8 vs W8A16 vs QNN GPU)
                // -------------------------------------------------------------
                JSONArray exp17b = new JSONArray();
                exp17b.put(runCase(env, "ll_cpu_4t_fp32", new File(modelDir, "lowlight_fp32.onnx"),
                        "CPU_4T_FP32", null, null, 4, llInput, shape256, 5, 20, localOut));
                exp17b.put(runCase(env, "ll_cpu_4t_w8a8", new File(modelDir, "lowlight_w8a8.onnx"),
                        "CPU_4T_W8A8", null, null, 4, llInput, shape256, 5, 20, localOut));
                exp17b.put(runCase(env, "ll_cpu_4t_w8a16", new File(modelDir, "lowlight_w8a16.onnx"),
                        "CPU_4T_W8A16", null, null, 4, llInput, shape256, 3, 15, localOut));
                exp17b.put(runCase(env, "ll_qnn_gpu_fp32", new File(modelDir, "lowlight_fp32.onnx"),
                        "QNN_GPU_FP32", gpuLib, mapOf("qnn_context_priority", "high"),
                        2, llInput, shape256, 8, 35, localOut));
                report.put("exp17b_lowlight_matrix", exp17b);

                // -------------------------------------------------------------
                // 17C: Operator Fallback Surgery on Qualcomm QNN GPU (Adreno 622)
                // -------------------------------------------------------------
                JSONArray exp17c = new JSONArray();
                exp17c.put(runCase(env, "fb_unoptimized_qnn_gpu", new File(modelDir, "quicksr_fallback.onnx"),
                        "QNN_GPU", gpuLib, mapOf("qnn_context_priority", "high"),
                        4, srInput, shape256, 5, 25, localOut));
                exp17c.put(runCase(env, "fb_optimized_qnn_gpu", new File(modelDir, "quicksr_fp32.onnx"),
                        "QNN_GPU", gpuLib, mapOf("qnn_context_priority", "high"),
                        4, srInput, shape256, 5, 25, localOut));
                report.put("exp17c_fallback_surgery", exp17c);

                // -------------------------------------------------------------
                // 17D: Pre/Post Processing Stage Benchmark on Snapdragon CPU
                // -------------------------------------------------------------
                report.put("exp17d_prepost_stages", benchPrePostStages(srInput, 256, 256, 512, 512));

                // -------------------------------------------------------------
                // 17E: Sustained Thermal & Latency Stability (CPU 4T vs Adreno 622 QNN GPU)
                // -------------------------------------------------------------
                JSONObject exp17e = new JSONObject();
                exp17e.put("cpu_4t_fp32", runSustained(env, new File(modelDir, "quicksr_fp32.onnx"),
                        null, null, 4, srInput, shape256, sustainedSec));
                Thread.sleep(10000);
                exp17e.put("qnn_gpu_adreno622", runSustained(env, new File(modelDir, "quicksr_fp32.onnx"),
                        gpuLib, mapOf("qnn_context_priority", "high"), 2, srInput, shape256, sustainedSec));
                report.put("exp17e_sustained_thermal", exp17e);

                report.put("ok", true);
                report.put("finished_utc_ms", System.currentTimeMillis());
            } catch (Throwable t) {
                Log.e(TAG, "Benchmark failed", t);
                try {
                    report.put("ok", false);
                    report.put("error", t.toString());
                    report.put("stack", Log.getStackTraceString(t));
                } catch (Exception ignored) {}
            }
            try {
                writeText(new File(localOut, "ch17_bench.json"), report.toString(2));
                // Also copy report + outputs to world-readable outDir if accessible, else rely on run-as/files
                File extOut = new File(outDirPath);
                if (extOut.exists() || extOut.mkdirs()) {
                    writeText(new File(extOut, "ch17_bench.json"), report.toString(2));
                }
            } catch (Exception e) {
                Log.e(TAG, "Write error", e);
            }
            Log.i(TAG, "DONE ok=" + report.optBoolean("ok"));
            sRunning.set(false);
            runOnUiThread(this::finish);
        }, "QnnBenchWorker").start();
    }

    private static JSONObject runCase(
            OrtEnvironment env, String caseName, File modelFile, String requestedBackend,
            String qnnBackendPath, Map<String, String> qnnExtraOpts, int cpuThreads,
            float[] inputData, long[] shape, int warmup, int repeats, File outDir) throws Exception {

        JSONObject row = new JSONObject();
        row.put("case", caseName);
        row.put("model", modelFile.getName());
        row.put("requested_backend", requestedBackend);
        row.put("warmup", warmup);
        row.put("repeats", repeats);

        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        opts.setIntraOpNumThreads(cpuThreads);
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        File profPrefix = new File(outDir, "prof_" + caseName);
        opts.enableProfiling(profPrefix.getAbsolutePath());

        if ("NNAPI".equals(qnnBackendPath)) {
            try {
                opts.addNnapi();
            } catch (Throwable t) {
                row.put("ok", false);
                row.put("actual_backend", "NNAPI_INIT_FAILED");
                row.put("error", t.getClass().getSimpleName() + ": " + t.getMessage());
                opts.close();
                return row;
            }
        } else if (qnnBackendPath != null) {
            Map<String, String> qnnOpts = new LinkedHashMap<>();
            qnnOpts.put("backend_path", qnnBackendPath);
            if (qnnExtraOpts != null) qnnOpts.putAll(qnnExtraOpts);
            try {
                opts.addQnn(qnnOpts);
            } catch (Throwable t) {
                row.put("ok", false);
                row.put("actual_backend", "QNN_INIT_FAILED");
                row.put("error", t.getClass().getSimpleName() + ": " + t.getMessage());
                opts.close();
                return row;
            }
        }

        OrtSession session = null;
        OnnxTensor inputTensor = null;
        try {
            long tInit0 = SystemClock.elapsedRealtimeNanos();
            session = env.createSession(modelFile.getAbsolutePath(), opts);
            long tInit1 = SystemClock.elapsedRealtimeNanos();
            row.put("init_ms", (tInit1 - tInit0) / 1e6);

            inputTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(inputData), shape);
            Map<String, OnnxTensor> feeds = Collections.singletonMap("input", inputTensor);

            // First call (cold-in-session)
            long tf0 = SystemClock.elapsedRealtimeNanos();
            float[] firstOut;
            try (OrtSession.Result r0 = session.run(feeds)) {
                firstOut = extractFlatFloat((OnnxTensor) r0.get(0));
            }
            long tf1 = SystemClock.elapsedRealtimeNanos();
            row.put("first_call_ms", (tf1 - tf0) / 1e6);

            // Save exact output tensor for host numerical fidelity verification!
            writeFloatBin(new File(outDir, "out_" + caseName + ".bin"), firstOut);
            row.put("output_elements", firstOut.length);

            // Warmup
            for (int w = 0; w < warmup; w++) {
                try (OrtSession.Result rw = session.run(feeds)) {
                    // sync completion
                }
            }

            // Timed calls
            List<Double> samples = new ArrayList<>(repeats);
            for (int i = 0; i < repeats; i++) {
                long t0 = SystemClock.elapsedRealtimeNanos();
                try (OrtSession.Result ri = session.run(feeds)) {
                    // synchronous completion
                }
                long t1 = SystemClock.elapsedRealtimeNanos();
                samples.add((t1 - t0) / 1e6);
            }
            Collections.sort(samples);
            row.put("min_ms", samples.get(0));
            row.put("median_ms", percentile(samples, 0.50));
            row.put("p90_ms", percentile(samples, 0.90));
            row.put("p99_ms", percentile(samples, 0.99));
            row.put("max_ms", samples.get(samples.size() - 1));
            row.put("fps_median", 1000.0 / Math.max(percentile(samples, 0.50), 1e-6));

            // Parse ORT profiling JSON to verify ACTUAL Execution Provider per node!
            String profFile = session.endProfiling();
            JSONObject epCounts = parseProfileProviders(new File(profFile));
            row.put("profiler_node_providers", epCounts);
            int qnnNodes = epCounts.optInt("QNNExecutionProvider", 0);
            int nnapiNodes = epCounts.optInt("NnapiExecutionProvider", 0);
            int cpuNodes = epCounts.optInt("CPUExecutionProvider", 0);
            if ("NNAPI".equals(qnnBackendPath)) {
                row.put("actual_backend", "NNAPI (" + nnapiNodes + " NNAPI, " + cpuNodes + " CPU)");
            } else if (qnnBackendPath != null) {
                if (qnnNodes > 0 && cpuNodes == 0) {
                    row.put("actual_backend", requestedBackend + " (100% QNN)");
                } else if (qnnNodes > 0) {
                    row.put("actual_backend", requestedBackend + " (HYBRID: " + qnnNodes + " QNN, " + cpuNodes + " CPU)");
                } else {
                    row.put("actual_backend", "CPU_FALLBACK (" + cpuNodes + " CPU nodes)");
                }
            } else {
                row.put("actual_backend", requestedBackend + " (" + cpuNodes + " CPU nodes)");
            }
            new File(profFile).delete();
            row.put("ok", true);
            Log.i(TAG, caseName + " -> " + row.optString("actual_backend")
                    + " init=" + String.format("%.1f", row.optDouble("init_ms"))
                    + "ms med=" + String.format("%.2f", row.optDouble("median_ms")) + "ms");
        } catch (Throwable t) {
            row.put("ok", false);
            row.put("actual_backend", "EXEC_FAILED");
            row.put("error", t.getClass().getSimpleName() + ": " + t.getMessage());
            Log.e(TAG, caseName + " failed: " + t.getMessage());
        } finally {
            if (inputTensor != null) try { inputTensor.close(); } catch (Exception ignored) {}
            if (session != null) try { session.close(); } catch (Exception ignored) {}
            opts.close();
        }
        return row;
    }

    private static JSONObject parseProfileProviders(File profFile) {
        JSONObject counts = new JSONObject();
        try {
            if (!profFile.exists()) return counts;
            byte[] data = readAllBytes(profFile);
            JSONArray arr = new JSONArray(new String(data, StandardCharsets.UTF_8));
            Map<String, Integer> map = new HashMap<>();
            // Count unique node names per provider across one inference (use first occurrence per node)
            Map<String, String> nodeProvider = new HashMap<>();
            for (int i = 0; i < arr.length(); i++) {
                JSONObject ev = arr.getJSONObject(i);
                if (!"Node".equals(ev.optString("cat"))) continue;
                String name = ev.optString("name", "");
                JSONObject args = ev.optJSONObject("args");
                if (args == null) continue;
                String prov = args.optString("provider", "");
                if (!prov.isEmpty() && !nodeProvider.containsKey(name)) {
                    nodeProvider.put(name, prov);
                }
            }
            for (String prov : nodeProvider.values()) {
                map.put(prov, map.getOrDefault(prov, 0) + 1);
            }
            for (Map.Entry<String, Integer> e : map.entrySet()) {
                counts.put(e.getKey(), e.getValue());
            }
        } catch (Exception e) {
            Log.w(TAG, "Profile parse err: " + e.getMessage());
        }
        return counts;
    }

    private static JSONObject benchPrePostStages(float[] srInput, int inW, int inH, int outW, int outH) throws Exception {
        // Simulate real YUV_420_888 256x256 -> NCHW float32 preprocess, tensor wrap, and NCHW float32 512x512 -> ARGB8888 postprocess
        byte[] yPlane = new byte[inW * inH];
        byte[] uPlane = new byte[(inW / 2) * (inH / 2)];
        byte[] vPlane = new byte[(inW / 2) * (inH / 2)];
        for (int i = 0; i < yPlane.length; i++) yPlane[i] = (byte) (i & 0xFF);
        float[] nchw = new float[3 * inW * inH];
        float[] outRgb = new float[3 * outW * outH];
        int[] argb = new int[outW * outH];
        for (int i = 0; i < outRgb.length; i++) outRgb[i] = 0.5f;

        List<Double> preMs = new ArrayList<>();
        List<Double> postMs = new ArrayList<>();
        for (int it = 0; it < 25; it++) {
            long t0 = SystemClock.elapsedRealtimeNanos();
            int planeSize = inW * inH;
            for (int y = 0; y < inH; y++) {
                int uvRow = (y >> 1) * (inW >> 1);
                for (int x = 0; x < inW; x++) {
                    int idx = y * inW + x;
                    int Y = yPlane[idx] & 0xFF;
                    int U = (uPlane[uvRow + (x >> 1)] & 0xFF) - 128;
                    int V = (vPlane[uvRow + (x >> 1)] & 0xFF) - 128;
                    float r = (Y + 1.402f * V) * (1.0f / 255.0f);
                    float g = (Y - 0.344136f * U - 0.714136f * V) * (1.0f / 255.0f);
                    float b = (Y + 1.772f * U) * (1.0f / 255.0f);
                    nchw[idx] = Math.max(0f, Math.min(1f, r));
                    nchw[planeSize + idx] = Math.max(0f, Math.min(1f, g));
                    nchw[2 * planeSize + idx] = Math.max(0f, Math.min(1f, b));
                }
            }
            long t1 = SystemClock.elapsedRealtimeNanos();
            if (it >= 5) preMs.add((t1 - t0) / 1e6);

            long p0 = SystemClock.elapsedRealtimeNanos();
            int oPlane = outW * outH;
            for (int i = 0; i < oPlane; i++) {
                int r = (int) (Math.max(0f, Math.min(1f, outRgb[i])) * 255f + 0.5f);
                int g = (int) (Math.max(0f, Math.min(1f, outRgb[oPlane + i])) * 255f + 0.5f);
                int b = (int) (Math.max(0f, Math.min(1f, outRgb[2 * oPlane + i])) * 255f + 0.5f);
                argb[i] = 0xFF000000 | (r << 16) | (g << 8) | b;
            }
            long p1 = SystemClock.elapsedRealtimeNanos();
            if (it >= 5) postMs.add((p1 - p0) / 1e6);
        }
        Collections.sort(preMs);
        Collections.sort(postMs);
        JSONObject o = new JSONObject();
        o.put("yuv_to_nchw_256x256_median_ms", percentile(preMs, 0.50));
        o.put("nchw_to_argb_512x512_median_ms", percentile(postMs, 0.50));
        return o;
    }

    private static JSONObject runSustained(
            OrtEnvironment env, File modelFile, String qnnBackendPath, Map<String, String> qnnExtraOpts,
            int cpuThreads, float[] inputData, long[] shape, int durationSec) throws Exception {

        JSONObject res = new JSONObject();
        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        opts.setIntraOpNumThreads(cpuThreads);
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        if (qnnBackendPath != null) {
            Map<String, String> qnnOpts = new LinkedHashMap<>();
            qnnOpts.put("backend_path", qnnBackendPath);
            if (qnnExtraOpts != null) qnnOpts.putAll(qnnExtraOpts);
            opts.addQnn(qnnOpts);
        }
        OrtSession session = null;
        OnnxTensor inputTensor = null;
        try {
            session = env.createSession(modelFile.getAbsolutePath(), opts);
            inputTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(inputData), shape);
            Map<String, OnnxTensor> feeds = Collections.singletonMap("input", inputTensor);
            for (int w = 0; w < 5; w++) {
                try (OrtSession.Result rw = session.run(feeds)) {}
            }

            JSONArray timeline = new JSONArray();
            long tStart = SystemClock.elapsedRealtime();
            long tEnd = tStart + durationSec * 1000L;
            long windowMs = 3000L;
            int totalFrames = 0;

            while (SystemClock.elapsedRealtime() < tEnd) {
                long wStart = SystemClock.elapsedRealtime();
                List<Double> wLat = new ArrayList<>();
                while (SystemClock.elapsedRealtime() - wStart < windowMs && SystemClock.elapsedRealtime() < tEnd) {
                    long f0 = SystemClock.elapsedRealtimeNanos();
                    try (OrtSession.Result r = session.run(feeds)) {}
                    long f1 = SystemClock.elapsedRealtimeNanos();
                    wLat.add((f1 - f0) / 1e6);
                    totalFrames++;
                }
                if (!wLat.isEmpty()) {
                    Collections.sort(wLat);
                    JSONObject pt = new JSONObject();
                    pt.put("elapsed_s", (SystemClock.elapsedRealtime() - tStart) / 1000.0);
                    pt.put("frames_in_window", wLat.size());
                    pt.put("median_ms", percentile(wLat, 0.50));
                    pt.put("p90_ms", percentile(wLat, 0.90));
                    pt.put("fps", 1000.0 / Math.max(percentile(wLat, 0.50), 1e-6));
                    pt.put("thermal_mC", readThermalZones());
                    timeline.put(pt);
                }
            }
            res.put("ok", true);
            res.put("duration_s", durationSec);
            res.put("total_frames", totalFrames);
            res.put("timeline", timeline);
        } catch (Throwable t) {
            res.put("ok", false);
            res.put("error", t.toString());
        } finally {
            if (inputTensor != null) try { inputTensor.close(); } catch (Exception ignored) {}
            if (session != null) try { session.close(); } catch (Exception ignored) {}
            opts.close();
        }
        return res;
    }

    private static JSONObject readThermalZones() {
        JSONObject therm = new JSONObject();
        File root = new File("/sys/class/thermal");
        File[] zones = root.listFiles();
        if (zones == null) return therm;
        for (File z : zones) {
            if (!z.getName().startsWith("thermal_zone")) continue;
            try {
                String type = new String(readAllBytes(new File(z, "type")), StandardCharsets.UTF_8).trim();
                if (type.equals("cpu-max-virtual") || type.equals("gpu-max-virtual")
                        || type.equals("nsphvx-0") || type.equals("nsphmx-0")
                        || type.equals("nsp-max-virtual") || type.equals("camera")) {
                    String temp = new String(readAllBytes(new File(z, "temp")), StandardCharsets.UTF_8).trim();
                    therm.put(type, Integer.parseInt(temp));
                }
            } catch (Exception ignored) {}
        }
        return therm;
    }

    private static Map<String, String> mapOf(String... kv) {
        Map<String, String> m = new LinkedHashMap<>();
        for (int i = 0; i + 1 < kv.length; i += 2) m.put(kv[i], kv[i + 1]);
        return m;
    }

    private static float[] extractFlatFloat(OnnxTensor tensor) {
        FloatBuffer fb = tensor.getFloatBuffer();
        fb.rewind();
        float[] out = new float[fb.remaining()];
        fb.get(out);
        return out;
    }

    private static float[] readFloatBin(File f) throws Exception {
        byte[] b = readAllBytes(f);
        FloatBuffer fb = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
        float[] out = new float[fb.remaining()];
        fb.get(out);
        return out;
    }

    private static void writeFloatBin(File f, float[] data) throws Exception {
        ByteBuffer bb = ByteBuffer.allocate(data.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        bb.asFloatBuffer().put(data);
        try (FileOutputStream fos = new FileOutputStream(f)) {
            fos.write(bb.array());
        }
    }

    private static byte[] readAllBytes(File f) throws Exception {
        try (FileInputStream fis = new FileInputStream(f)) {
            byte[] buf = new byte[(int) f.length()];
            int off = 0, n;
            while (off < buf.length && (n = fis.read(buf, off, buf.length - off)) > 0) off += n;
            return buf;
        }
    }

    private static void writeText(File f, String s) throws Exception {
        try (FileOutputStream fos = new FileOutputStream(f)) {
            fos.write(s.getBytes(StandardCharsets.UTF_8));
        }
    }

    private static double percentile(List<Double> sorted, double p) {
        if (sorted.isEmpty()) return -1.0;
        int idx = (int) Math.min(sorted.size() - 1, Math.max(0, Math.ceil(p * sorted.size()) - 1));
        return sorted.get(idx);
    }
}
