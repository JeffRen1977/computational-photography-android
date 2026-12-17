package com.book.camcapture;

import android.app.Activity;
import android.content.Context;
import android.graphics.ImageFormat;
import android.graphics.Rect;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CameraMetadata;
import android.hardware.camera2.CaptureFailure;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.CaptureResult;
import android.hardware.camera2.DngCreator;
import android.hardware.camera2.TotalCaptureResult;
import android.hardware.camera2.params.BlackLevelPattern;
import android.hardware.camera2.params.ColorSpaceTransform;
import android.hardware.camera2.params.RggbChannelVector;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.Image;
import android.media.ImageReader;
import android.os.Bundle;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.SystemClock;
import android.util.Log;
import android.util.Pair;
import android.util.Range;
import android.util.Rational;
import android.util.Size;
import android.view.Surface;
import android.view.WindowManager;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

public class CaptureActivity extends Activity {
    private static final String TAG = "BookCamCapture";
    private static final java.util.concurrent.atomic.AtomicBoolean sJobRunning = new java.util.concurrent.atomic.AtomicBoolean(false);

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);

        final String session = getIntent().getStringExtra("session");
        final String specPath = getIntent().getStringExtra("spec_path");
        final String specInline = getIntent().getStringExtra("spec");

        if (session == null || session.isEmpty()) {
            Log.i(TAG, "Launched without session extra; idle.");
            return;
        }

        if (!sJobRunning.compareAndSet(false, true)) {
            Log.w(TAG, "Ignoring duplicate onCreate while capture job is already running for session=" + session);
            return;
        }

        new Thread(() -> {
            Context storageCtx = createDeviceProtectedStorageContext();
            File outDir = new File(storageCtx.getFilesDir(), session);
            outDir.mkdirs();
            JSONObject status = new JSONObject();
            try {
                status.put("session", session);
                status.put("started_utc_ms", System.currentTimeMillis());

                JSONObject spec;
                if (specInline != null && !specInline.isEmpty()) {
                    spec = new JSONObject(specInline);
                } else if (specPath != null && !specPath.isEmpty()) {
                    File sf = new File(specPath);
                    byte[] raw = readAll(sf);
                    spec = new JSONObject(new String(raw, StandardCharsets.UTF_8));
                } else {
                    spec = new JSONObject();
                    spec.put("mode", "capabilities");
                }

                String mode = spec.optString("mode", "capabilities");
                CameraManager cm = (CameraManager) getSystemService(Context.CAMERA_SERVICE);

                if ("capabilities".equals(mode) || spec.optBoolean("dump_capabilities", true)) {
                    JSONObject caps = dumpCapabilities(cm);
                    writeText(new File(outDir, "capabilities.json"), caps.toString(2));
                }

                if ("capture".equals(mode)) {
                    JSONObject report = runCaptureJob(cm, spec, outDir);
                    writeText(new File(outDir, "capture_ledger.json"), report.toString(2));
                    status.put("frames_captured", report.optJSONArray("frames") != null ? report.optJSONArray("frames").length() : 0);
                } else if ("ch16_bench".equals(mode)) {
                    JSONObject report = Ch16BenchRunner.run(cm, spec, outDir);
                    writeText(new File(outDir, "ch16_bench.json"), report.toString(2));
                    status.put("mode", "ch16_bench");
                } else if ("ch10_multicam".equals(mode)) {
                    JSONObject report = Ch10MultiCamRunner.run(cm, spec, outDir);
                    writeText(new File(outDir, "ch10_multicam.json"), report.toString(2));
                    status.put("mode", "ch10_multicam");
                } else if ("ch12_video".equals(mode)) {
                    JSONObject report = Ch12VideoRunner.run(CaptureActivity.this, cm, spec, outDir);
                    writeText(new File(outDir, "ch12_video.json"), report.toString(2));
                    status.put("mode", "ch12_video");
                    status.put("saved_frames", report.optInt("saved_frames", 0));
                }

                status.put("ok", true);
                status.put("finished_utc_ms", System.currentTimeMillis());
            } catch (Throwable t) {
                Log.e(TAG, "Capture failed", t);
                try {
                    status.put("ok", false);
                    status.put("error", t.toString());
                    status.put("stack", Log.getStackTraceString(t));
                } catch (Exception ignored) {}
            }
            try {
                writeText(new File(outDir, "status.json"), status.toString(2));
            } catch (Exception e) {
                Log.e(TAG, "Failed writing status.json", e);
            }
            sJobRunning.set(false);
            runOnUiThread(this::finish);
        }, "CaptureWorker").start();
    }

    private JSONObject dumpCapabilities(CameraManager cm) throws Exception {
        JSONObject root = new JSONObject();
        root.put("timestamp_ms", System.currentTimeMillis());
        JSONArray camArr = new JSONArray();
        for (String id : cm.getCameraIdList()) {
            CameraCharacteristics cc = cm.getCameraCharacteristics(id);
            JSONObject c = new JSONObject();
            c.put("camera_id", id);
            c.put("lens_facing", cc.get(CameraCharacteristics.LENS_FACING));
            c.put("hardware_level", cc.get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL));
            c.put("timestamp_source", cc.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE));
            c.put("cfa", cc.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT));
            c.put("white_level", cc.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL));
            c.put("max_analog_sensitivity", cc.get(CameraCharacteristics.SENSOR_MAX_ANALOG_SENSITIVITY));
            c.put("min_focus_distance", cc.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE));
            c.put("hyperfocal_distance", cc.get(CameraCharacteristics.LENS_INFO_HYPERFOCAL_DISTANCE));
            c.put("max_frame_duration_ns", cc.get(CameraCharacteristics.SENSOR_INFO_MAX_FRAME_DURATION));

            Rect active = cc.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE);
            if (active != null) {
                c.put("active_array_size", new JSONArray(Arrays.asList(active.left, active.top, active.right, active.bottom)));
            }
            Size pixelArr = cc.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE);
            if (pixelArr != null) {
                c.put("pixel_array_size", new JSONArray(Arrays.asList(pixelArr.getWidth(), pixelArr.getHeight())));
            }
            BlackLevelPattern blp = cc.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN);
            if (blp != null) {
                int[] vals = new int[4];
                blp.copyTo(vals, 0);
                JSONArray a = new JSONArray();
                for (int v : vals) a.put(v);
                c.put("black_level_pattern", a);
            }
            Range<Long> expRange = cc.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE);
            if (expRange != null) {
                c.put("exposure_time_range_ns", new JSONArray(Arrays.asList(expRange.getLower(), expRange.getUpper())));
            }
            Range<Integer> isoRange = cc.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE);
            if (isoRange != null) {
                c.put("sensitivity_range", new JSONArray(Arrays.asList(isoRange.getLower(), isoRange.getUpper())));
            }
            float[] fls = cc.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS);
            if (fls != null) {
                JSONArray a = new JSONArray();
                for (float v : fls) a.put(v);
                c.put("focal_lengths_mm", a);
            }
            float[] aps = cc.get(CameraCharacteristics.LENS_INFO_AVAILABLE_APERTURES);
            if (aps != null) {
                JSONArray a = new JSONArray();
                for (float v : aps) a.put(v);
                c.put("apertures", a);
            }
            int[] caps = cc.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES);
            if (caps != null) {
                JSONArray a = new JSONArray();
                for (int v : caps) a.put(v);
                c.put("capabilities", a);
            }
            float[] intr = cc.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION);
            if (intr != null) {
                JSONArray a = new JSONArray();
                for (float v : intr) a.put(v);
                c.put("lens_intrinsic_calibration", a);
            }
            float[] dist = cc.get(CameraCharacteristics.LENS_DISTORTION);
            if (dist != null) {
                JSONArray a = new JSONArray();
                for (float v : dist) a.put(v);
                c.put("lens_distortion", a);
            }
            StreamConfigurationMap map = cc.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
            if (map != null) {
                JSONObject streams = new JSONObject();
                for (int fmt : new int[]{ImageFormat.RAW_SENSOR, ImageFormat.JPEG, ImageFormat.YUV_420_888}) {
                    Size[] sizes = map.getOutputSizes(fmt);
                    JSONArray sa = new JSONArray();
                    if (sizes != null) {
                        for (Size sz : sizes) {
                            sa.put(sz.getWidth() + "x" + sz.getHeight());
                        }
                    }
                    streams.put(formatName(fmt), sa);
                }
                c.put("stream_sizes", streams);
            }
            camArr.put(c);
        }
        root.put("cameras", camArr);
        return root;
    }

    private JSONObject runCaptureJob(CameraManager cm, JSONObject spec, File outDir) throws Exception {
        String cameraId = spec.optString("camera_id", "0");
        CameraCharacteristics cc = cm.getCameraCharacteristics(cameraId);
        StreamConfigurationMap map = cc.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);

        boolean wantRaw = spec.optBoolean("raw", true);
        boolean wantDng = spec.optBoolean("dng", true);
        boolean wantJpeg = spec.optBoolean("jpeg", true);
        boolean wantYuv = spec.optBoolean("yuv", false);
        int maxImages = spec.optInt("max_images", 4);

        HandlerThread ht = new HandlerThread("Cam2Thread");
        ht.start();
        Handler handler = new Handler(ht.getLooper());

        List<Surface> surfaces = new ArrayList<>();
        ImageReader rawReader = null;
        ImageReader jpegReader = null;
        ImageReader yuvReader = null;

        if (wantRaw || wantDng) {
            Size sz = chooseSize(map.getOutputSizes(ImageFormat.RAW_SENSOR), spec.optString("raw_size", ""));
            rawReader = ImageReader.newInstance(sz.getWidth(), sz.getHeight(), ImageFormat.RAW_SENSOR, maxImages);
            surfaces.add(rawReader.getSurface());
        }
        if (wantJpeg) {
            Size sz = chooseSize(map.getOutputSizes(ImageFormat.JPEG), spec.optString("jpeg_size", ""));
            jpegReader = ImageReader.newInstance(sz.getWidth(), sz.getHeight(), ImageFormat.JPEG, maxImages);
            surfaces.add(jpegReader.getSurface());
        }
        if (wantYuv) {
            Size sz = chooseSize(map.getOutputSizes(ImageFormat.YUV_420_888), spec.optString("yuv_size", "1280x720"));
            yuvReader = ImageReader.newInstance(sz.getWidth(), sz.getHeight(), ImageFormat.YUV_420_888, maxImages);
            surfaces.add(yuvReader.getSurface());
        }

        // Open camera
        CountDownLatch openLatch = new CountDownLatch(1);
        AtomicReference<CameraDevice> devRef = new AtomicReference<>();
        AtomicReference<String> errRef = new AtomicReference<>();
        cm.openCamera(cameraId, new CameraDevice.StateCallback() {
            @Override public void onOpened(CameraDevice camera) { devRef.set(camera); openLatch.countDown(); }
            @Override public void onDisconnected(CameraDevice camera) { errRef.set("disconnected"); camera.close(); openLatch.countDown(); }
            @Override public void onError(CameraDevice camera, int error) { errRef.set("camera_error_" + error); camera.close(); openLatch.countDown(); }
        }, handler);
        if (!openLatch.await(10, TimeUnit.SECONDS) || devRef.get() == null) {
            throw new RuntimeException("Failed to open camera " + cameraId + ": " + errRef.get());
        }
        CameraDevice device = devRef.get();

        // Create capture session
        CountDownLatch sessLatch = new CountDownLatch(1);
        AtomicReference<CameraCaptureSession> sessRef = new AtomicReference<>();
        device.createCaptureSession(surfaces, new CameraCaptureSession.StateCallback() {
            @Override public void onConfigured(CameraCaptureSession session) { sessRef.set(session); sessLatch.countDown(); }
            @Override public void onConfigureFailed(CameraCaptureSession session) { errRef.set("session_config_failed"); sessLatch.countDown(); }
        }, handler);
        if (!sessLatch.await(10, TimeUnit.SECONDS) || sessRef.get() == null) {
            device.close();
            throw new RuntimeException("Failed to configure session: " + errRef.get());
        }
        CameraCaptureSession session = sessRef.get();

        // Track incoming images by sensor timestamp (and also log callback arrival order!)
        final Object imgLock = new Object();
        final Map<Long, byte[]> rawBytesByTs = new HashMap<>();
        final Map<Long, JSONObject> rawMetaByTs = new HashMap<>();
        final Map<Long, Image> rawImageForDng = new HashMap<>();
        final Map<Long, byte[]> jpegBytesByTs = new HashMap<>();
        final Map<Long, JSONObject> yuvMetaByTs = new HashMap<>();
        final Map<Long, byte[]> yuvBytesByTs = new HashMap<>();
        final Map<Long, Long> imgArrivalNs = new HashMap<>();
        final List<String> callbackOrder = new ArrayList<>();

        if (rawReader != null) {
            rawReader.setOnImageAvailableListener(reader -> {
                Image img = reader.acquireNextImage();
                if (img == null) return;
                long arrival = SystemClock.elapsedRealtimeNanos();
                long ts = img.getTimestamp();
                try {
                    Image.Plane plane = img.getPlanes()[0];
                    ByteBuffer buf = plane.getBuffer();
                    byte[] copy = new byte[buf.remaining()];
                    buf.get(copy);
                    buf.rewind();
                    JSONObject m = new JSONObject();
                    m.put("width", img.getWidth());
                    m.put("height", img.getHeight());
                    m.put("row_stride", plane.getRowStride());
                    m.put("pixel_stride", plane.getPixelStride());
                    m.put("bytes", copy.length);
                    synchronized (imgLock) {
                        rawBytesByTs.put(ts, copy);
                        rawMetaByTs.put(ts, m);
                        imgArrivalNs.put(ts, arrival);
                        callbackOrder.add("RAW:" + ts);
                        if (wantDng) {
                            rawImageForDng.put(ts, img);
                            img = null; // keep open until DngCreator writes it
                        }
                        imgLock.notifyAll();
                    }
                } catch (Exception e) {
                    Log.e(TAG, "RAW listener error", e);
                } finally {
                    if (img != null) img.close();
                }
            }, handler);
        }

        if (jpegReader != null) {
            jpegReader.setOnImageAvailableListener(reader -> {
                Image img = reader.acquireNextImage();
                if (img == null) return;
                long arrival = SystemClock.elapsedRealtimeNanos();
                long ts = img.getTimestamp();
                try {
                    ByteBuffer buf = img.getPlanes()[0].getBuffer();
                    byte[] copy = new byte[buf.remaining()];
                    buf.get(copy);
                    synchronized (imgLock) {
                        jpegBytesByTs.put(ts, copy);
                        imgArrivalNs.putIfAbsent(ts, arrival);
                        callbackOrder.add("JPEG:" + ts);
                        imgLock.notifyAll();
                    }
                } catch (Exception e) {
                    Log.e(TAG, "JPEG listener error", e);
                } finally {
                    img.close();
                }
            }, handler);
        }

        if (yuvReader != null) {
            yuvReader.setOnImageAvailableListener(reader -> {
                Image img = reader.acquireNextImage();
                if (img == null) return;
                long arrival = SystemClock.elapsedRealtimeNanos();
                long ts = img.getTimestamp();
                try {
                    JSONObject m = new JSONObject();
                    m.put("width", img.getWidth());
                    m.put("height", img.getHeight());
                    JSONArray planesArr = new JSONArray();
                    ByteArrayOutputStream baos = new ByteArrayOutputStream();
                    for (int pi = 0; pi < img.getPlanes().length; pi++) {
                        Image.Plane p = img.getPlanes()[pi];
                        ByteBuffer b = p.getBuffer();
                        byte[] arr = new byte[b.remaining()];
                        b.get(arr);
                        baos.write(arr);
                        JSONObject pm = new JSONObject();
                        pm.put("plane", pi);
                        pm.put("row_stride", p.getRowStride());
                        pm.put("pixel_stride", p.getPixelStride());
                        pm.put("bytes", arr.length);
                        planesArr.put(pm);
                    }
                    m.put("planes", planesArr);
                    synchronized (imgLock) {
                        yuvBytesByTs.put(ts, baos.toByteArray());
                        yuvMetaByTs.put(ts, m);
                        imgArrivalNs.putIfAbsent(ts, arrival);
                        callbackOrder.add("YUV:" + ts);
                        imgLock.notifyAll();
                    }
                } catch (Exception e) {
                    Log.e(TAG, "YUV listener error", e);
                } finally {
                    img.close();
                }
            }, handler);
        }

        JSONArray shots = spec.getJSONArray("shots");
        JSONArray frameRecords = new JSONArray();
        TotalCaptureResult lastAutoResult = null;
        int globalIndex = 0;

        try {
            // Optional warmup auto-3A frames (using JPEG or YUV target only if available, or all targets discarding)
            int warmup = spec.optInt("warmup_frames", 5);
            for (int w = 0; w < warmup; w++) {
                CaptureRequest.Builder wb = device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE);
                if (jpegReader != null) wb.addTarget(jpegReader.getSurface());
                else if (yuvReader != null) wb.addTarget(yuvReader.getSurface());
                else if (rawReader != null) wb.addTarget(rawReader.getSurface());
                wb.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO);
                wb.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON);
                wb.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
                wb.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_AUTO);
                TotalCaptureResult wr = captureSingle(session, wb.build(), handler);
                if (wr != null) {
                    lastAutoResult = wr;
                    Long ts = wr.get(CaptureResult.SENSOR_TIMESTAMP);
                    if (ts != null) {
                        synchronized (imgLock) {
                            Image ri = rawImageForDng.remove(ts);
                            if (ri != null) ri.close();
                            rawBytesByTs.remove(ts);
                            rawMetaByTs.remove(ts);
                            jpegBytesByTs.remove(ts);
                            yuvBytesByTs.remove(ts);
                            yuvMetaByTs.remove(ts);
                        }
                    }
                }
            }

            // Record baseline auto-3A metrics if we got a warmup result
            Long baselineExpNs = (lastAutoResult != null) ? lastAutoResult.get(CaptureResult.SENSOR_EXPOSURE_TIME) : 10_000_000L;
            Integer baselineIso = (lastAutoResult != null) ? lastAutoResult.get(CaptureResult.SENSOR_SENSITIVITY) : 200;
            Float baselineFocus = (lastAutoResult != null) ? lastAutoResult.get(CaptureResult.LENS_FOCUS_DISTANCE) : 0.0f;
            RggbChannelVector baselineWb = (lastAutoResult != null) ? lastAutoResult.get(CaptureResult.COLOR_CORRECTION_GAINS) : null;
            ColorSpaceTransform baselineCcm = (lastAutoResult != null) ? lastAutoResult.get(CaptureResult.COLOR_CORRECTION_TRANSFORM) : null;

            for (int si = 0; si < shots.length(); si++) {
                JSONObject shot = shots.getJSONObject(si);
                String label = shot.optString("label", "shot_" + si);
                int count = shot.optInt("count", 1);

                for (int ci = 0; ci < count; ci++) {
                    globalIndex++;
                    String stem = String.format("%03d_%s%s", globalIndex, label, count > 1 ? String.format("_f%02d", ci + 1) : "");

                    CaptureRequest.Builder rb = device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE);
                    if (rawReader != null) rb.addTarget(rawReader.getSurface());
                    if (jpegReader != null) rb.addTarget(jpegReader.getSurface());
                    if (yuvReader != null) rb.addTarget(yuvReader.getSurface());

                    JSONObject reqLog = new JSONObject();
                    String aeMode = shot.optString("ae_mode", "AUTO");
                    reqLog.put("ae_mode", aeMode);

                    if ("OFF".equals(aeMode)) {
                        rb.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO);
                        rb.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF);
                        long expNs;
                        if (shot.has("exposure_ns")) {
                            expNs = shot.getLong("exposure_ns");
                        } else if (shot.has("exposure_scale")) {
                            expNs = Math.round(baselineExpNs * shot.getDouble("exposure_scale"));
                        } else {
                            expNs = baselineExpNs;
                        }
                        int iso;
                        if (shot.has("iso")) {
                            iso = shot.getInt("iso");
                        } else if (shot.has("iso_scale")) {
                            iso = (int) Math.round(baselineIso * shot.getDouble("iso_scale"));
                        } else {
                            iso = baselineIso;
                        }
                        rb.set(CaptureRequest.SENSOR_EXPOSURE_TIME, expNs);
                        rb.set(CaptureRequest.SENSOR_SENSITIVITY, iso);
                        reqLog.put("exposure_ns", expNs);
                        reqLog.put("iso", iso);
                        if (shot.has("frame_duration_ns")) {
                            long fd = shot.getLong("frame_duration_ns");
                            rb.set(CaptureRequest.SENSOR_FRAME_DURATION, fd);
                            reqLog.put("frame_duration_ns", fd);
                        }
                    } else if ("AUTO_LOCK".equals(aeMode)) {
                        rb.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON);
                        rb.set(CaptureRequest.CONTROL_AE_LOCK, true);
                        reqLog.put("ae_lock", true);
                    } else {
                        rb.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON);
                        rb.set(CaptureRequest.CONTROL_AE_LOCK, false);
                    }

                    // Focus control
                    String afMode = shot.optString("af_mode", "LOCK_BASELINE");
                    reqLog.put("af_mode", afMode);
                    if ("OFF".equals(afMode)) {
                        rb.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF);
                        float d = (float) shot.optDouble("focus_diopters", baselineFocus != null ? baselineFocus : 0.0);
                        rb.set(CaptureRequest.LENS_FOCUS_DISTANCE, d);
                        reqLog.put("focus_diopters", d);
                    } else if ("LOCK_BASELINE".equals(afMode) && baselineFocus != null) {
                        rb.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF);
                        rb.set(CaptureRequest.LENS_FOCUS_DISTANCE, baselineFocus);
                        reqLog.put("focus_diopters", baselineFocus);
                    } else {
                        rb.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
                    }

                    // AWB control
                    String awbMode = shot.optString("awb_mode", "AUTO");
                    reqLog.put("awb_mode", awbMode);
                    if ("OFF".equals(awbMode)) {
                        rb.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_OFF);
                        rb.set(CaptureRequest.COLOR_CORRECTION_MODE, CameraMetadata.COLOR_CORRECTION_MODE_TRANSFORM_MATRIX);
                        if (shot.has("wb_gains")) {
                            JSONArray g = shot.getJSONArray("wb_gains");
                            rb.set(CaptureRequest.COLOR_CORRECTION_GAINS, new RggbChannelVector(
                                    (float) g.getDouble(0), (float) g.getDouble(1),
                                    (float) g.getDouble(2), (float) g.getDouble(3)));
                            reqLog.put("wb_gains", g);
                        } else if (baselineWb != null) {
                            rb.set(CaptureRequest.COLOR_CORRECTION_GAINS, baselineWb);
                        }
                        if (shot.has("ccm")) {
                            JSONArray cmArr = shot.getJSONArray("ccm");
                            int[] nums = new int[18];
                            for (int cmIdx = 0; cmIdx < 9; cmIdx++) {
                                nums[2 * cmIdx] = (int) Math.round(cmArr.getDouble(cmIdx) * 1000.0);
                                nums[2 * cmIdx + 1] = 1000;
                            }
                            rb.set(CaptureRequest.COLOR_CORRECTION_TRANSFORM, new ColorSpaceTransform(nums));
                            reqLog.put("ccm", cmArr);
                        } else if (baselineCcm != null) {
                            rb.set(CaptureRequest.COLOR_CORRECTION_TRANSFORM, baselineCcm);
                        }
                    } else if ("AUTO_OVERRIDE_TEST".equals(awbMode)) {
                        // Deliberately leave AWB=AUTO while passing manual gains to verify AWB overrides manual gains!
                        rb.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_AUTO);
                        rb.set(CaptureRequest.COLOR_CORRECTION_MODE, CameraMetadata.COLOR_CORRECTION_MODE_TRANSFORM_MATRIX);
                        if (shot.has("wb_gains")) {
                            JSONArray g = shot.getJSONArray("wb_gains");
                            rb.set(CaptureRequest.COLOR_CORRECTION_GAINS, new RggbChannelVector(
                                    (float) g.getDouble(0), (float) g.getDouble(1),
                                    (float) g.getDouble(2), (float) g.getDouble(3)));
                            reqLog.put("wb_gains", g);
                        }
                    } else if ("LOCK_BASELINE".equals(awbMode)) {
                        rb.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_AUTO);
                        rb.set(CaptureRequest.CONTROL_AWB_LOCK, true);
                        reqLog.put("awb_lock", true);
                    } else if ("INCANDESCENT".equals(awbMode)) {
                        rb.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_INCANDESCENT);
                    } else if ("FLUORESCENT".equals(awbMode)) {
                        rb.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_FLUORESCENT);
                    } else if ("WARM_FLUORESCENT".equals(awbMode)) {
                        rb.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_WARM_FLUORESCENT);
                    } else if ("DAYLIGHT".equals(awbMode)) {
                        rb.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_DAYLIGHT);
                    } else if ("CLOUDY_DAYLIGHT".equals(awbMode)) {
                        rb.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_CLOUDY_DAYLIGHT);
                    } else if ("SHADE".equals(awbMode)) {
                        rb.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_SHADE);
                    } else {
                        rb.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_AUTO);
                    }

                    // Optional NR / Edge modes
                    if (shot.has("nr_mode")) {
                        int nr = shot.getInt("nr_mode");
                        rb.set(CaptureRequest.NOISE_REDUCTION_MODE, nr);
                        reqLog.put("nr_mode", nr);
                    }
                    if (shot.has("edge_mode")) {
                        int ed = shot.getInt("edge_mode");
                        rb.set(CaptureRequest.EDGE_MODE, ed);
                        reqLog.put("edge_mode", ed);
                    }

                    long submitNs = SystemClock.elapsedRealtimeNanos();
                    TotalCaptureResult result = captureSingle(session, rb.build(), handler);
                    long resultNs = SystemClock.elapsedRealtimeNanos();
                    if (result == null) {
                        throw new RuntimeException("Capture failed for shot " + stem);
                    }
                    Long ts = result.get(CaptureResult.SENSOR_TIMESTAMP);
                    if (ts == null) throw new RuntimeException("Null SENSOR_TIMESTAMP for " + stem);
                    callbackOrder.add("RESULT:" + ts);

                    // Wait for all requested image surfaces matching this timestamp
                    long deadline = System.currentTimeMillis() + 8000;
                    synchronized (imgLock) {
                        while (System.currentTimeMillis() < deadline) {
                            boolean rawOk = (rawReader == null) || rawBytesByTs.containsKey(ts);
                            boolean jpgOk = (jpegReader == null) || jpegBytesByTs.containsKey(ts);
                            boolean yuvOk = (yuvReader == null) || yuvBytesByTs.containsKey(ts);
                            if (rawOk && jpgOk && yuvOk) break;
                            imgLock.wait(200);
                        }
                    }

                    JSONObject filesObj = new JSONObject();
                    if (rawReader != null) {
                        byte[] rawData;
                        JSONObject rawMeta;
                        Image dngImg;
                        synchronized (imgLock) {
                            rawData = rawBytesByTs.remove(ts);
                            rawMeta = rawMetaByTs.remove(ts);
                            dngImg = rawImageForDng.remove(ts);
                        }
                        if (wantRaw && rawData != null) {
                            String fname = stem + ".raw16";
                            writeBytes(new File(outDir, fname), rawData);
                            filesObj.put("raw16", fname);
                            filesObj.put("raw_meta", rawMeta);
                        }
                        if (wantDng && dngImg != null) {
                            try (DngCreator creator = new DngCreator(cc, result);
                                 FileOutputStream fos = new FileOutputStream(new File(outDir, stem + ".dng"))) {
                                creator.writeImage(fos, dngImg);
                                filesObj.put("dng", stem + ".dng");
                            } finally {
                                dngImg.close();
                            }
                        } else if (dngImg != null) {
                            dngImg.close();
                        }
                    }
                    if (jpegReader != null) {
                        byte[] jpgData;
                        synchronized (imgLock) { jpgData = jpegBytesByTs.remove(ts); }
                        if (jpgData != null) {
                            String fname = stem + ".jpg";
                            writeBytes(new File(outDir, fname), jpgData);
                            filesObj.put("jpeg", fname);
                            filesObj.put("jpeg_bytes", jpgData.length);
                        }
                    }
                    if (yuvReader != null) {
                        byte[] yuvData;
                        JSONObject yuvMeta;
                        synchronized (imgLock) {
                            yuvData = yuvBytesByTs.remove(ts);
                            yuvMeta = yuvMetaByTs.remove(ts);
                        }
                        if (yuvData != null) {
                            String fname = stem + ".yuv";
                            writeBytes(new File(outDir, fname), yuvData);
                            filesObj.put("yuv", fname);
                            filesObj.put("yuv_meta", yuvMeta);
                        }
                    }

                    JSONObject rec = new JSONObject();
                    rec.put("index", globalIndex);
                    rec.put("stem", stem);
                    rec.put("label", label);
                    rec.put("frame_number", result.getFrameNumber());
                    rec.put("requested", reqLog);
                    rec.put("actual", resultToJson(result));
                    JSONObject timing = new JSONObject();
                    timing.put("submit_elapsed_ns", submitNs);
                    timing.put("result_callback_elapsed_ns", resultNs);
                    synchronized (imgLock) {
                        Long ia = imgArrivalNs.remove(ts);
                        if (ia != null) timing.put("image_callback_elapsed_ns", ia);
                    }
                    rec.put("timing", timing);
                    rec.put("files", filesObj);
                    frameRecords.put(rec);
                }
            }

            JSONObject report = new JSONObject();
            report.put("camera_id", cameraId);
            report.put("baseline_auto_exposure_ns", baselineExpNs);
            report.put("baseline_auto_iso", baselineIso);
            report.put("baseline_auto_focus_diopters", baselineFocus);
            report.put("frames", frameRecords);
            report.put("callback_order_sample", new JSONArray(callbackOrder));
            return report;
        } finally {
            synchronized (imgLock) {
                for (Image im : rawImageForDng.values()) {
                    try { im.close(); } catch (Exception ignored) {}
                }
                rawImageForDng.clear();
            }
            try { session.close(); } catch (Exception ignored) {}
            try { device.close(); } catch (Exception ignored) {}
            if (rawReader != null) rawReader.close();
            if (jpegReader != null) jpegReader.close();
            if (yuvReader != null) yuvReader.close();
            ht.quitSafely();
        }
    }

    private TotalCaptureResult captureSingle(CameraCaptureSession session, CaptureRequest req, Handler handler) throws Exception {
        CountDownLatch latch = new CountDownLatch(1);
        AtomicReference<TotalCaptureResult> resRef = new AtomicReference<>();
        session.capture(req, new CameraCaptureSession.CaptureCallback() {
            @Override
            public void onCaptureCompleted(CameraCaptureSession s, CaptureRequest r, TotalCaptureResult result) {
                resRef.set(result);
                latch.countDown();
            }
            @Override
            public void onCaptureFailed(CameraCaptureSession s, CaptureRequest r, CaptureFailure failure) {
                Log.e(TAG, "Capture failed reason=" + failure.getReason());
                latch.countDown();
            }
        }, handler);
        latch.await(10, TimeUnit.SECONDS);
        return resRef.get();
    }

    private JSONObject resultToJson(TotalCaptureResult r) throws Exception {
        JSONObject o = new JSONObject();
        o.put("SENSOR_EXPOSURE_TIME_ns", r.get(CaptureResult.SENSOR_EXPOSURE_TIME));
        o.put("SENSOR_SENSITIVITY", r.get(CaptureResult.SENSOR_SENSITIVITY));
        o.put("SENSOR_FRAME_DURATION_ns", r.get(CaptureResult.SENSOR_FRAME_DURATION));
        o.put("SENSOR_TIMESTAMP_ns", r.get(CaptureResult.SENSOR_TIMESTAMP));
        o.put("SENSOR_ROLLING_SHUTTER_SKEW_ns", r.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW));
        o.put("CONTROL_AE_MODE", r.get(CaptureResult.CONTROL_AE_MODE));
        o.put("CONTROL_AE_STATE", r.get(CaptureResult.CONTROL_AE_STATE));
        o.put("CONTROL_AE_LOCK", r.get(CaptureResult.CONTROL_AE_LOCK));
        o.put("CONTROL_AF_MODE", r.get(CaptureResult.CONTROL_AF_MODE));
        o.put("CONTROL_AF_STATE", r.get(CaptureResult.CONTROL_AF_STATE));
        o.put("LENS_FOCUS_DISTANCE", r.get(CaptureResult.LENS_FOCUS_DISTANCE));
        o.put("LENS_STATE", r.get(CaptureResult.LENS_STATE));
        o.put("LENS_APERTURE", r.get(CaptureResult.LENS_APERTURE));
        o.put("LENS_FOCAL_LENGTH", r.get(CaptureResult.LENS_FOCAL_LENGTH));
        o.put("CONTROL_AWB_MODE", r.get(CaptureResult.CONTROL_AWB_MODE));
        o.put("CONTROL_AWB_STATE", r.get(CaptureResult.CONTROL_AWB_STATE));
        o.put("NOISE_REDUCTION_MODE", r.get(CaptureResult.NOISE_REDUCTION_MODE));
        o.put("EDGE_MODE", r.get(CaptureResult.EDGE_MODE));
        float[] dbl = r.get(CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL);
        if (dbl != null) {
            JSONArray a = new JSONArray();
            for (float v : dbl) a.put(v);
            o.put("SENSOR_DYNAMIC_BLACK_LEVEL", a);
        }
        Integer dwl = r.get(CaptureResult.SENSOR_DYNAMIC_WHITE_LEVEL);
        if (dwl != null) {
            o.put("SENSOR_DYNAMIC_WHITE_LEVEL", dwl);
        }
        Integer boost = r.get(CaptureResult.CONTROL_POST_RAW_SENSITIVITY_BOOST);
        if (boost != null) {
            o.put("CONTROL_POST_RAW_SENSITIVITY_BOOST", boost);
        }
        @SuppressWarnings("unchecked")
        Pair<Double, Double>[] np = r.get(CaptureResult.SENSOR_NOISE_PROFILE);
        if (np != null) {
            JSONArray a = new JSONArray();
            for (Pair<Double, Double> p : np) {
                JSONArray pairArr = new JSONArray();
                pairArr.put(p.first);
                pairArr.put(p.second);
                a.put(pairArr);
            }
            o.put("SENSOR_NOISE_PROFILE", a);
        }
        RggbChannelVector wb = r.get(CaptureResult.COLOR_CORRECTION_GAINS);
        if (wb != null) {
            o.put("COLOR_CORRECTION_GAINS", new JSONArray(Arrays.asList(
                    wb.getRed(), wb.getGreenEven(), wb.getGreenOdd(), wb.getBlue())));
        }
        ColorSpaceTransform ccm = r.get(CaptureResult.COLOR_CORRECTION_TRANSFORM);
        if (ccm != null) {
            JSONArray a = new JSONArray();
            for (int row = 0; row < 3; row++) {
                for (int col = 0; col < 3; col++) {
                    Rational rat = ccm.getElement(col, row);
                    a.put(rat.doubleValue());
                }
            }
            o.put("COLOR_CORRECTION_TRANSFORM", a);
        }
        return o;
    }

    private Size chooseSize(Size[] sizes, String requested) {
        if (sizes == null || sizes.length == 0) throw new RuntimeException("No output sizes available");
        if (requested != null && requested.contains("x")) {
            String[] parts = requested.split("x");
            int w = Integer.parseInt(parts[0]), h = Integer.parseInt(parts[1]);
            for (Size s : sizes) {
                if (s.getWidth() == w && s.getHeight() == h) return s;
            }
        }
        Arrays.sort(sizes, Comparator.comparingLong(s -> (long) s.getWidth() * s.getHeight()));
        return sizes[sizes.length - 1];
    }

    private String formatName(int fmt) {
        if (fmt == ImageFormat.RAW_SENSOR) return "RAW_SENSOR";
        if (fmt == ImageFormat.JPEG) return "JPEG";
        if (fmt == ImageFormat.YUV_420_888) return "YUV_420_888";
        return String.valueOf(fmt);
    }

    private static byte[] readAll(File f) throws Exception {
        ByteArrayOutputStream baos = new ByteArrayOutputStream();
        try (InputStream in = new java.io.FileInputStream(f)) {
            byte[] buf = new byte[8192];
            int n;
            while ((n = in.read(buf)) > 0) baos.write(buf, 0, n);
        }
        return baos.toByteArray();
    }

    private static void writeText(File f, String txt) throws Exception {
        writeBytes(f, txt.getBytes(StandardCharsets.UTF_8));
    }

    private static void writeBytes(File f, byte[] data) throws Exception {
        try (FileOutputStream fos = new FileOutputStream(f)) {
            fos.write(data);
        }
    }
}
