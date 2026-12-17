package com.book.camcapture;

import android.app.Activity;
import android.content.Context;
import android.graphics.Color;
import android.graphics.ImageFormat;
import android.graphics.Rect;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureFailure;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.CaptureResult;
import android.hardware.camera2.TotalCaptureResult;
import android.hardware.camera2.params.OutputConfiguration;
import android.hardware.camera2.params.SessionConfiguration;
import android.media.Image;
import android.media.ImageReader;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.SystemClock;
import android.util.Log;
import android.util.Range;
import android.util.Size;
import android.util.SizeF;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.Surface;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.view.ViewGroup;
import android.widget.FrameLayout;
import android.widget.TextView;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedOutputStream;
import java.io.BufferedWriter;
import java.io.File;
import java.io.FileOutputStream;
import java.io.FileWriter;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executor;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Chapter 12 video stabilization & temporal consistency capture runner using 100% public Android
 * Camera2 + SensorManager APIs:
 *   - Displays a live SurfaceView camera preview with a large countdown/recording banner.
 *   - Streams fixed-FPS YUV_420_888 (saved losslessly as packed I420) with explicit Camera2
 *     LENS_OPTICAL_STABILIZATION_MODE (OFF/ON) and CONTROL_VIDEO_STABILIZATION_MODE (OFF/ON/PREVIEW).
 *   - Logs per-frame SENSOR_TIMESTAMP, SENSOR_FRAME_DURATION, SENSOR_EXPOSURE_TIME,
 *     SENSOR_ROLLING_SHUTTER_SKEW, callback arrival elapsedRealtimeNanos, image arrival time,
 *     reported OIS/EIS modes, zoom ratio, and crop region.
 *   - Concurrently logs high-rate Sensor.TYPE_GYROSCOPE (rad/s) on the shared CLOCK_BOOTTIME
 *     (REALTIME) clock for cross-checking gyro angular velocity vs. optical displacement.
 */
public class Ch12VideoRunner {
    private static final String TAG = "Ch12Video";

    private static final class FramePacket {
        final int index;
        final long imageTimestampNs;
        final long imageArrivalElapsedNs;
        final byte[] i420;

        FramePacket(int index, long imageTimestampNs, long imageArrivalElapsedNs, byte[] i420) {
            this.index = index;
            this.imageTimestampNs = imageTimestampNs;
            this.imageArrivalElapsedNs = imageArrivalElapsedNs;
            this.i420 = i420;
        }
    }

    private static final class ResultMeta {
        long sensorTimestampNs;
        long frameDurationNs;
        long exposureTimeNs;
        long rollingShutterSkewNs;
        long callbackArrivalElapsedNs;
        int iso;
        float focalLengthMm;
        float focusDistanceDiopters;
        int oisMode;
        int eisMode;
        float zoomRatio;
        int afState;
        int aeState;
        Rect cropRegion;
    }

    public static JSONObject run(Activity activity, CameraManager cm, JSONObject spec, File outDir) throws Exception {
        final String cameraId = spec.optString("camera_id", "0");
        final String label = spec.optString("label", "12A_clip");
        final int width = spec.optInt("width", 640);
        final int height = spec.optInt("height", 480);
        final int targetFps = spec.optInt("target_fps", 30);
        final int numFrames = spec.optInt("num_frames", 120);
        final int countdownSec = spec.optInt("countdown_sec", 3);
        final int oisMode = spec.optInt("ois_mode", CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_OFF);
        final int eisMode = spec.optInt("eis_mode", CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF);
        final boolean lockAeAwb = spec.optBoolean("lock_ae_awb", true);
        final String promptHint = spec.optString("prompt", "");

        CameraCharacteristics cc = cm.getCameraCharacteristics(cameraId);
        JSONObject root = new JSONObject();
        root.put("label", label);
        root.put("camera_id", cameraId);
        root.put("width", width);
        root.put("height", height);
        root.put("target_fps", targetFps);
        root.put("requested_frames", numFrames);
        root.put("requested_ois_mode", oisMode);
        root.put("requested_eis_mode", eisMode);
        root.put("lock_ae_awb", lockAeAwb);
        root.put("camera_characteristics", extractCharacteristics(cc));

        // 1. Set up live SurfaceView preview + big status banner on UI thread
        final CountDownLatch surfaceReady = new CountDownLatch(1);
        final AtomicReference<Surface> previewSurfaceRef = new AtomicReference<>();
        final AtomicReference<TextView> bannerRef = new AtomicReference<>();
        final AtomicInteger displayRotationRef = new AtomicInteger(0);

        activity.runOnUiThread(() -> {
            try {
                if (activity.getDisplay() != null) {
                    displayRotationRef.set(activity.getDisplay().getRotation());
                }
            } catch (Throwable ignored) {}

            FrameLayout container = new FrameLayout(activity);
            container.setBackgroundColor(Color.BLACK);

            SurfaceView sv = new SurfaceView(activity);
            sv.getHolder().setFixedSize(width, height);
            sv.getHolder().addCallback(new SurfaceHolder.Callback() {
                @Override
                public void surfaceCreated(SurfaceHolder holder) {
                    previewSurfaceRef.set(holder.getSurface());
                    surfaceReady.countDown();
                }

                @Override
                public void surfaceChanged(SurfaceHolder holder, int format, int w, int h) {
                    previewSurfaceRef.set(holder.getSurface());
                    surfaceReady.countDown();
                }

                @Override
                public void surfaceDestroyed(SurfaceHolder holder) {
                    previewSurfaceRef.set(null);
                }
            });
            FrameLayout.LayoutParams svLp = new FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    Gravity.CENTER
            );
            container.addView(sv, svLp);

            TextView banner = new TextView(activity);
            banner.setTextColor(Color.WHITE);
            banner.setBackgroundColor(Color.argb(215, 25, 45, 95));
            banner.setTextSize(TypedValue.COMPLEX_UNIT_SP, 24);
            banner.setGravity(Gravity.CENTER);
            banner.setPadding(32, 36, 32, 36);
            banner.setText("INITIALIZING " + label + "...");
            FrameLayout.LayoutParams bLp = new FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                    Gravity.TOP
            );
            container.addView(banner, bLp);
            bannerRef.set(banner);

            activity.setContentView(container);
        });

        if (!surfaceReady.await(5, TimeUnit.SECONDS)) {
            Log.w(TAG, "Preview surface timed out; proceeding headless.");
        }
        Surface previewSurface = previewSurfaceRef.get();
        root.put("display_rotation_enum", displayRotationRef.get());

        // 2. Start background threads (camera, sensor, disk writer)
        HandlerThread camThread = new HandlerThread("Ch12CamThread");
        camThread.start();
        Handler camHandler = new Handler(camThread.getLooper());
        Executor camExecutor = camHandler::post;

        HandlerThread imgThread = new HandlerThread("Ch12ImgThread");
        imgThread.start();
        Handler imgHandler = new Handler(imgThread.getLooper());

        HandlerThread sensorThread = new HandlerThread("Ch12SensorThread");
        sensorThread.start();
        Handler sensorHandler = new Handler(sensorThread.getLooper());

        final File rawYuvFile = new File(outDir, label + "_frames_i420.bin");
        final File gyroCsvFile = new File(outDir, label + "_gyro.csv");

        final LinkedBlockingQueue<FramePacket> writeQueue = new LinkedBlockingQueue<>(64);
        final AtomicBoolean writerDone = new AtomicBoolean(false);
        final List<FramePacket> savedPacketsMeta = Collections.synchronizedList(new ArrayList<>());
        final AtomicReference<Throwable> writerErr = new AtomicReference<>();

        Thread writerThread = new Thread(() -> {
            try (BufferedOutputStream bos = new BufferedOutputStream(new FileOutputStream(rawYuvFile), 1 << 20)) {
                while (!writerDone.get() || !writeQueue.isEmpty()) {
                    FramePacket pkt = writeQueue.poll(50, TimeUnit.MILLISECONDS);
                    if (pkt == null) continue;
                    bos.write(pkt.i420);
                    // Drop pixel payload reference after writing to keep RAM bounded
                    savedPacketsMeta.add(new FramePacket(pkt.index, pkt.imageTimestampNs, pkt.imageArrivalElapsedNs, null));
                }
                bos.flush();
            } catch (Throwable t) {
                writerErr.set(t);
            }
        }, "Ch12DiskWriter");
        writerThread.start();

        // 3. Set up high-rate gyroscope logger (shared REALTIME/CLOCK_BOOTTIME base)
        SensorManager sm = (SensorManager) activity.getSystemService(Context.SENSOR_SERVICE);
        Sensor gyroSensor = sm != null ? sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE) : null;
        final AtomicBoolean logGyro = new AtomicBoolean(false);
        final AtomicInteger gyroCount = new AtomicInteger(0);
        final BufferedWriter gyroWriter = new BufferedWriter(new FileWriter(gyroCsvFile), 1 << 16);
        gyroWriter.write("timestamp_ns,arrival_elapsed_ns,wx_rad_s,wy_rad_s,wz_rad_s\n");

        SensorEventListener gyroListener = new SensorEventListener() {
            @Override
            public void onSensorChanged(SensorEvent event) {
                if (!logGyro.get()) return;
                long arrivalNs = SystemClock.elapsedRealtimeNanos();
                try {
                    gyroWriter.write(String.format(Locale.US, "%d,%d,%.8f,%.8f,%.8f\n",
                            event.timestamp, arrivalNs, event.values[0], event.values[1], event.values[2]));
                    gyroCount.incrementAndGet();
                } catch (Exception e) {
                    Log.w(TAG, "Gyro write error", e);
                }
            }

            @Override
            public void onAccuracyChanged(Sensor sensor, int accuracy) {}
        };
        if (sm != null && gyroSensor != null) {
            sm.registerListener(gyroListener, gyroSensor, SensorManager.SENSOR_DELAY_FASTEST, sensorHandler);
            root.put("gyro_sensor_name", gyroSensor.getName());
            root.put("gyro_min_delay_us", gyroSensor.getMinDelay());
        } else {
            root.put("gyro_sensor_name", JSONObject.NULL);
        }

        // 4. Open Camera2 device + ImageReader + Preview session
        final AtomicBoolean recording = new AtomicBoolean(false);
        final AtomicInteger capturedCount = new AtomicInteger(0);
        final AtomicInteger droppedCount = new AtomicInteger(0);
        final CountDownLatch recordingDone = new CountDownLatch(1);
        final Map<Long, ResultMeta> resultByTimestamp = Collections.synchronizedMap(new HashMap<>());

        ImageReader reader = ImageReader.newInstance(width, height, ImageFormat.YUV_420_888, 12);
        reader.setOnImageAvailableListener(r -> {
            Image img = r.acquireNextImage();
            if (img == null) return;
            long arrivalNs = SystemClock.elapsedRealtimeNanos();
            try {
                if (!recording.get()) {
                    return;
                }
                int idx = capturedCount.getAndIncrement();
                if (idx >= numFrames) {
                    recording.set(false);
                    recordingDone.countDown();
                    return;
                }
                byte[] i420 = packYuv420ToI420(img, width, height);
                long ts = img.getTimestamp();
                if (!writeQueue.offer(new FramePacket(idx, ts, arrivalNs, i420))) {
                    droppedCount.incrementAndGet();
                }
                if (idx % 10 == 0 || idx == numFrames - 1) {
                    final int shown = idx + 1;
                    updateBanner(activity, bannerRef.get(),
                            Color.argb(225, 195, 25, 25),
                            String.format(Locale.US, "● REC [%s]  %d / %d  (%.1fs)%s",
                                    label, shown, numFrames, shown / (double) targetFps,
                                    promptHint.isEmpty() ? "" : "\n" + promptHint));
                }
                if (idx + 1 >= numFrames) {
                    recording.set(false);
                    recordingDone.countDown();
                }
            } finally {
                img.close();
            }
        }, imgHandler);

        CameraDevice cameraDevice = null;
        CameraCaptureSession session = null;
        try {
            cameraDevice = openCamera(cm, cameraId, camHandler);

            List<OutputConfiguration> outputs = new ArrayList<>();
            outputs.add(new OutputConfiguration(reader.getSurface()));
            if (previewSurface != null && previewSurface.isValid()) {
                outputs.add(new OutputConfiguration(previewSurface));
            }
            session = createSession(cameraDevice, outputs, camExecutor);

            CameraCaptureSession.CaptureCallback captureCb = new CameraCaptureSession.CaptureCallback() {
                @Override
                public void onCaptureCompleted(CameraCaptureSession s, CaptureRequest req, TotalCaptureResult res) {
                    long arrivalNs = SystemClock.elapsedRealtimeNanos();
                    if (!recording.get() && capturedCount.get() == 0) {
                        return;
                    }
                    Long ts = res.get(CaptureResult.SENSOR_TIMESTAMP);
                    if (ts == null) return;
                    ResultMeta m = new ResultMeta();
                    m.sensorTimestampNs = ts;
                    m.callbackArrivalElapsedNs = arrivalNs;
                    Long fd = res.get(CaptureResult.SENSOR_FRAME_DURATION);
                    m.frameDurationNs = fd != null ? fd : -1L;
                    Long exp = res.get(CaptureResult.SENSOR_EXPOSURE_TIME);
                    m.exposureTimeNs = exp != null ? exp : -1L;
                    Long skew = res.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW);
                    m.rollingShutterSkewNs = skew != null ? skew : -1L;
                    Integer iso = res.get(CaptureResult.SENSOR_SENSITIVITY);
                    m.iso = iso != null ? iso : -1;
                    Float fl = res.get(CaptureResult.LENS_FOCAL_LENGTH);
                    m.focalLengthMm = fl != null ? fl : -1f;
                    Float fdist = res.get(CaptureResult.LENS_FOCUS_DISTANCE);
                    m.focusDistanceDiopters = fdist != null ? fdist : -1f;
                    Integer ois = res.get(CaptureResult.LENS_OPTICAL_STABILIZATION_MODE);
                    m.oisMode = ois != null ? ois : -1;
                    Integer eis = res.get(CaptureResult.CONTROL_VIDEO_STABILIZATION_MODE);
                    m.eisMode = eis != null ? eis : -1;
                    Float zr = res.get(CaptureResult.CONTROL_ZOOM_RATIO);
                    m.zoomRatio = zr != null ? zr : 1.0f;
                    Integer afs = res.get(CaptureResult.CONTROL_AF_STATE);
                    m.afState = afs != null ? afs : -1;
                    Integer aes = res.get(CaptureResult.CONTROL_AE_STATE);
                    m.aeState = aes != null ? aes : -1;
                    m.cropRegion = res.get(CaptureResult.SCALER_CROP_REGION);
                    resultByTimestamp.put(ts, m);
                }

                @Override
                public void onCaptureFailed(CameraCaptureSession s, CaptureRequest req, CaptureFailure failure) {
                    Log.w(TAG, "Capture failed reason=" + failure.getReason());
                }
            };

            // Start repeating stream with both surfaces right away so AE/AF/EIS stabilize during countdown
            CaptureRequest warmupReq = buildRequest(cameraDevice, previewSurface, reader.getSurface(),
                    targetFps, oisMode, eisMode, false);
            session.setRepeatingRequest(warmupReq, captureCb, camHandler);

            // Visual countdown
            for (int sec = countdownSec; sec >= 1; sec--) {
                updateBanner(activity, bannerRef.get(),
                        Color.argb(225, 200, 120, 10),
                        String.format(Locale.US, "GET READY [%s]   Starting in %d...%s",
                                label, sec, promptHint.isEmpty() ? "" : "\n" + promptHint));
                if (sec == 1) {
                    // Start gyro logging 0.5s before recording starts
                    Thread.sleep(500);
                    logGyro.set(true);
                    if (lockAeAwb) {
                        CaptureRequest lockedReq = buildRequest(cameraDevice, previewSurface, reader.getSurface(),
                                targetFps, oisMode, eisMode, true);
                        session.setRepeatingRequest(lockedReq, captureCb, camHandler);
                    }
                    Thread.sleep(500);
                } else {
                    Thread.sleep(1000);
                }
            }

            // Begin recording
            long recordStartElapsedNs = SystemClock.elapsedRealtimeNanos();
            recording.set(true);
            updateBanner(activity, bannerRef.get(),
                    Color.argb(225, 195, 25, 25),
                    String.format(Locale.US, "● REC [%s]  0 / %d%s",
                            label, numFrames, promptHint.isEmpty() ? "" : "\n" + promptHint));

            long timeoutSec = Math.max(15, (numFrames / Math.max(1, targetFps)) + 12);
            boolean completed = recordingDone.await(timeoutSec, TimeUnit.SECONDS);
            recording.set(false);
            long recordEndElapsedNs = SystemClock.elapsedRealtimeNanos();

            // Keep gyro logging briefly (300 ms) so last frame's readout is bracketed
            Thread.sleep(300);
            logGyro.set(false);

            updateBanner(activity, bannerRef.get(),
                    Color.argb(225, 25, 145, 55),
                    String.format(Locale.US, "✓ DONE [%s]  %d frames saved", label, Math.min(capturedCount.get(), numFrames)));

            try {
                session.stopRepeating();
            } catch (Exception ignored) {}

            // Flush writer thread
            writerDone.set(true);
            writerThread.join(10000);
            if (writerErr.get() != null) {
                throw new RuntimeException("Disk writer failed", writerErr.get());
            }

            // Hold green DONE banner briefly so user clearly sees take finished
            Thread.sleep(500);

            // Build per-frame JSON metadata joined by SENSOR_TIMESTAMP
            JSONArray framesArr = new JSONArray();
            for (FramePacket pkt : savedPacketsMeta) {
                JSONObject fo = new JSONObject();
                fo.put("frame_idx", pkt.index);
                fo.put("sensor_timestamp_ns", pkt.imageTimestampNs);
                fo.put("image_arrival_elapsed_ns", pkt.imageArrivalElapsedNs);
                ResultMeta m = resultByTimestamp.get(pkt.imageTimestampNs);
                if (m != null) {
                    fo.put("callback_arrival_elapsed_ns", m.callbackArrivalElapsedNs);
                    fo.put("frame_duration_ns", m.frameDurationNs);
                    fo.put("exposure_time_ns", m.exposureTimeNs);
                    fo.put("rolling_shutter_skew_ns", m.rollingShutterSkewNs);
                    fo.put("iso", m.iso);
                    fo.put("focal_length_mm", m.focalLengthMm);
                    fo.put("focus_distance_diopters", m.focusDistanceDiopters);
                    fo.put("ois_mode_reported", m.oisMode);
                    fo.put("eis_mode_reported", m.eisMode);
                    fo.put("zoom_ratio", m.zoomRatio);
                    fo.put("af_state", m.afState);
                    fo.put("ae_state", m.aeState);
                    if (m.cropRegion != null) {
                        JSONArray cr = new JSONArray();
                        cr.put(m.cropRegion.left).put(m.cropRegion.top)
                          .put(m.cropRegion.right).put(m.cropRegion.bottom);
                        fo.put("crop_region", cr);
                    }
                }
                framesArr.put(fo);
            }

            root.put("completed", completed);
            root.put("saved_frames", savedPacketsMeta.size());
            root.put("dropped_frames", droppedCount.get());
            root.put("gyro_samples", gyroCount.get());
            root.put("record_start_elapsed_ns", recordStartElapsedNs);
            root.put("record_end_elapsed_ns", recordEndElapsedNs);
            root.put("yuv_file", rawYuvFile.getName());
            root.put("gyro_file", gyroCsvFile.getName());
            root.put("frames", framesArr);
            return root;
        } finally {
            logGyro.set(false);
            if (sm != null && gyroSensor != null) {
                try { sm.unregisterListener(gyroListener); } catch (Exception ignored) {}
            }
            try { gyroWriter.flush(); gyroWriter.close(); } catch (Exception ignored) {}
            if (session != null) { try { session.close(); } catch (Exception ignored) {} }
            if (cameraDevice != null) { try { cameraDevice.close(); } catch (Exception ignored) {} }
            try { reader.close(); } catch (Exception ignored) {}
            writerDone.set(true);
            camThread.quitSafely();
            imgThread.quitSafely();
            sensorThread.quitSafely();
        }
    }

    private static void updateBanner(Activity activity, TextView tv, int bgColor, String text) {
        if (tv == null) return;
        activity.runOnUiThread(() -> {
            tv.setBackgroundColor(bgColor);
            tv.setText(text);
        });
    }

    private static CaptureRequest buildRequest(
            CameraDevice dev, Surface previewSurface, Surface readerSurface,
            int targetFps, int oisMode, int eisMode, boolean lockAeAwb) throws Exception {
        int template = (eisMode == CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_ON)
                ? CameraDevice.TEMPLATE_RECORD
                : CameraDevice.TEMPLATE_PREVIEW;
        CaptureRequest.Builder b = dev.createCaptureRequest(template);
        if (previewSurface != null && previewSurface.isValid()) {
            b.addTarget(previewSurface);
        }
        b.addTarget(readerSurface);
        b.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO);
        b.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON);
        b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, new Range<>(targetFps, targetFps));
        b.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO);
        b.set(CaptureRequest.CONTROL_AWB_MODE, CaptureRequest.CONTROL_AWB_MODE_AUTO);
        b.set(CaptureRequest.CONTROL_AE_LOCK, lockAeAwb);
        b.set(CaptureRequest.CONTROL_AWB_LOCK, lockAeAwb);
        b.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, oisMode);
        b.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, eisMode);
        return b.build();
    }

    private static byte[] packYuv420ToI420(Image img, int width, int height) {
        int ySize = width * height;
        int uvW = width / 2;
        int uvH = height / 2;
        int uvSize = uvW * uvH;
        byte[] out = new byte[ySize + 2 * uvSize];

        // Y plane
        Image.Plane yPlane = img.getPlanes()[0];
        ByteBuffer yBuf = yPlane.getBuffer();
        int yRowStride = yPlane.getRowStride();
        int yPixStride = yPlane.getPixelStride();
        int pos = 0;
        if (yPixStride == 1 && yRowStride == width) {
            yBuf.get(out, 0, ySize);
            pos = ySize;
        } else {
            byte[] rowTmp = new byte[yRowStride];
            for (int r = 0; r < height; r++) {
                yBuf.position(r * yRowStride);
                if (yPixStride == 1) {
                    yBuf.get(out, pos, width);
                    pos += width;
                } else {
                    int toRead = Math.min(yRowStride, yBuf.remaining());
                    yBuf.get(rowTmp, 0, toRead);
                    for (int c = 0; c < width; c++) {
                        out[pos++] = rowTmp[c * yPixStride];
                    }
                }
            }
        }

        // U and V planes
        for (int p = 1; p <= 2; p++) {
            Image.Plane plane = img.getPlanes()[p];
            ByteBuffer buf = plane.getBuffer();
            int rowStride = plane.getRowStride();
            int pixStride = plane.getPixelStride();
            byte[] rowTmp = new byte[rowStride];
            for (int r = 0; r < uvH; r++) {
                buf.position(r * rowStride);
                if (pixStride == 1) {
                    buf.get(out, pos, uvW);
                    pos += uvW;
                } else {
                    int toRead = Math.min(rowStride, buf.remaining());
                    buf.get(rowTmp, 0, toRead);
                    for (int c = 0; c < uvW; c++) {
                        out[pos++] = rowTmp[c * pixStride];
                    }
                }
            }
        }
        return out;
    }

    private static JSONObject extractCharacteristics(CameraCharacteristics cc) throws Exception {
        JSONObject o = new JSONObject();
        o.put("timestamp_source", cc.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE));
        o.put("sensor_orientation", cc.get(CameraCharacteristics.SENSOR_ORIENTATION));
        Rect active = cc.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE);
        if (active != null) {
            o.put("active_array", new JSONArray(Arrays.asList(active.left, active.top, active.right, active.bottom)));
        }
        SizeF phys = cc.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE);
        if (phys != null) {
            o.put("physical_size_mm", new JSONArray(Arrays.asList(phys.getWidth(), phys.getHeight())));
        }
        float[] intr = cc.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION);
        if (intr != null) {
            JSONArray a = new JSONArray();
            for (float v : intr) a.put(v);
            o.put("intrinsic_calibration", a);
        }
        int[] oisModes = cc.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION);
        if (oisModes != null) {
            JSONArray a = new JSONArray();
            for (int v : oisModes) a.put(v);
            o.put("available_ois_modes", a);
        }
        int[] eisModes = cc.get(CameraCharacteristics.CONTROL_AVAILABLE_VIDEO_STABILIZATION_MODES);
        if (eisModes != null) {
            JSONArray a = new JSONArray();
            for (int v : eisModes) a.put(v);
            o.put("available_eis_modes", a);
        }
        return o;
    }

    private static CameraDevice openCamera(CameraManager cm, String id, Handler handler) throws Exception {
        final CountDownLatch latch = new CountDownLatch(1);
        final AtomicReference<CameraDevice> devRef = new AtomicReference<>();
        final AtomicReference<String> errRef = new AtomicReference<>();
        cm.openCamera(id, new CameraDevice.StateCallback() {
            @Override
            public void onOpened(CameraDevice camera) {
                devRef.set(camera);
                latch.countDown();
            }

            @Override
            public void onDisconnected(CameraDevice camera) {
                camera.close();
                errRef.set("Camera disconnected");
                latch.countDown();
            }

            @Override
            public void onError(CameraDevice camera, int error) {
                camera.close();
                errRef.set("Camera open error: " + error);
                latch.countDown();
            }
        }, handler);
        if (!latch.await(10, TimeUnit.SECONDS)) {
            throw new RuntimeException("Timeout opening camera " + id);
        }
        if (errRef.get() != null) {
            throw new RuntimeException(errRef.get());
        }
        return devRef.get();
    }

    private static CameraCaptureSession createSession(
            CameraDevice dev, List<OutputConfiguration> outputs, Executor executor) throws Exception {
        final CountDownLatch latch = new CountDownLatch(1);
        final AtomicReference<CameraCaptureSession> sessRef = new AtomicReference<>();
        final AtomicReference<String> errRef = new AtomicReference<>();
        SessionConfiguration cfg = new SessionConfiguration(
                SessionConfiguration.SESSION_REGULAR,
                outputs,
                executor,
                new CameraCaptureSession.StateCallback() {
                    @Override
                    public void onConfigured(CameraCaptureSession session) {
                        sessRef.set(session);
                        latch.countDown();
                    }

                    @Override
                    public void onConfigureFailed(CameraCaptureSession session) {
                        errRef.set("CameraCaptureSession configure failed");
                        latch.countDown();
                    }
                }
        );
        dev.createCaptureSession(cfg);
        if (!latch.await(10, TimeUnit.SECONDS)) {
            throw new RuntimeException("Timeout creating capture session");
        }
        if (errRef.get() != null) {
            throw new RuntimeException(errRef.get());
        }
        return sessRef.get();
    }
}
