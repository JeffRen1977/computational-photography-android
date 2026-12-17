package com.book.camcapture;

import android.graphics.ImageFormat;
import android.graphics.Rect;
import android.hardware.HardwareBuffer;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CameraMetadata;
import android.hardware.camera2.CaptureFailure;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.CaptureResult;
import android.hardware.camera2.TotalCaptureResult;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.Image;
import android.media.ImageReader;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.SystemClock;
import android.util.Log;
import android.util.Size;
import android.view.Surface;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Chapter 16 real-device Camera2 benchmark suite using 100% public Android Camera2 APIs.
 * Measures:
 *   16A: Multi-stream session configuration matrix (format/size combinations)
 *   16B: Asynchronous callback & image arrival skew (RAW + YUV + JPEG + Partial/Total results)
 *   16C: YUV_420_888 stride/alignment, CPU stride-copy vs HardwareBuffer zero-copy, maxImages exhaustion
 *   16D: Computational photography captureBurst() patterns (HDR bracket, 8-frame MFNR RAW burst, Spectra ISP NR/Edge latency)
 */
public class Ch16BenchRunner {
    private static final String TAG = "BookCamCh16";

    public static JSONObject run(CameraManager cm, JSONObject spec, File outDir) throws Exception {
        String cameraId = spec.optString("camera_id", "0");
        CameraCharacteristics cc = cm.getCameraCharacteristics(cameraId);
        StreamConfigurationMap map = cc.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);

        HandlerThread ht = new HandlerThread("Ch16CamThread");
        ht.start();
        Handler handler = new Handler(ht.getLooper());

        JSONObject root = new JSONObject();
        root.put("camera_id", cameraId);
        root.put("hardware_level", cc.get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL));
        root.put("timestamp_source", cc.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE));

        try {
            root.put("exp16a_stream_matrix", runStreamMatrix(cm, cameraId, map, handler));
            root.put("exp16b_async_timeline", runAsyncTimeline(cm, cameraId, map, handler, outDir));
            root.put("exp16c_stride_and_copy", runStrideAndCopy(cm, cameraId, map, handler));
            root.put("exp16d_comp_photo_bursts", runCompPhotoBursts(cm, cameraId, map, handler, outDir));
        } finally {
            ht.quitSafely();
        }
        return root;
    }

    // -------------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------------
    private static CameraDevice openCameraSync(CameraManager cm, String cameraId, Handler handler, long[] outOpenNs) throws Exception {
        long t0 = SystemClock.elapsedRealtimeNanos();
        CountDownLatch latch = new CountDownLatch(1);
        AtomicReference<CameraDevice> devRef = new AtomicReference<>();
        AtomicReference<String> errRef = new AtomicReference<>();
        cm.openCamera(cameraId, new CameraDevice.StateCallback() {
            @Override public void onOpened(CameraDevice camera) { devRef.set(camera); latch.countDown(); }
            @Override public void onDisconnected(CameraDevice camera) { errRef.set("disconnected"); camera.close(); latch.countDown(); }
            @Override public void onError(CameraDevice camera, int error) { errRef.set("camera_error_" + error); camera.close(); latch.countDown(); }
        }, handler);
        if (!latch.await(10, TimeUnit.SECONDS) || devRef.get() == null) {
            throw new RuntimeException("openCamera failed: " + errRef.get());
        }
        if (outOpenNs != null && outOpenNs.length > 0) {
            outOpenNs[0] = SystemClock.elapsedRealtimeNanos() - t0;
        }
        return devRef.get();
    }

    private static CameraCaptureSession createSessionSync(CameraDevice device, List<Surface> surfaces, Handler handler, long[] outCfgNs, String[] outErr) throws Exception {
        long t0 = SystemClock.elapsedRealtimeNanos();
        CountDownLatch latch = new CountDownLatch(1);
        AtomicReference<CameraCaptureSession> sessRef = new AtomicReference<>();
        device.createCaptureSession(surfaces, new CameraCaptureSession.StateCallback() {
            @Override public void onConfigured(CameraCaptureSession session) { sessRef.set(session); latch.countDown(); }
            @Override public void onConfigureFailed(CameraCaptureSession session) {
                if (outErr != null && outErr.length > 0) outErr[0] = "onConfigureFailed";
                latch.countDown();
            }
        }, handler);
        boolean ok = latch.await(10, TimeUnit.SECONDS);
        if (outCfgNs != null && outCfgNs.length > 0) {
            outCfgNs[0] = SystemClock.elapsedRealtimeNanos() - t0;
        }
        if (!ok && outErr != null && outErr.length > 0 && outErr[0] == null) {
            outErr[0] = "configure_timeout";
        }
        return sessRef.get();
    }

    private static Size pickSize(Size[] sizes, int targetW, int targetH) {
        if (sizes == null || sizes.length == 0) return null;
        if (targetW <= 0 || targetH <= 0) {
            // largest
            Size best = sizes[0];
            for (Size s : sizes) {
                if ((long) s.getWidth() * s.getHeight() > (long) best.getWidth() * best.getHeight()) best = s;
            }
            return best;
        }
        for (Size s : sizes) {
            if (s.getWidth() == targetW && s.getHeight() == targetH) return s;
        }
        // nearest area
        long targetArea = (long) targetW * targetH;
        Size best = sizes[0];
        long bestDiff = Math.abs((long) best.getWidth() * best.getHeight() - targetArea);
        for (Size s : sizes) {
            long diff = Math.abs((long) s.getWidth() * s.getHeight() - targetArea);
            if (diff < bestDiff) { best = s; bestDiff = diff; }
        }
        return best;
    }

    private static void safeClose(ImageReader r) {
        if (r != null) { try { r.close(); } catch (Exception ignored) {} }
    }

    private static void safeClose(CameraCaptureSession s) {
        if (s != null) { try { s.close(); } catch (Exception ignored) {} }
    }

    private static void safeClose(CameraDevice d) {
        if (d != null) { try { d.close(); } catch (Exception ignored) {} }
    }

    private static void writeBytes(File f, byte[] data) throws Exception {
        try (FileOutputStream fos = new FileOutputStream(f)) {
            fos.write(data);
        }
    }

    // -------------------------------------------------------------------------
    // 16A: Multi-stream capability & session configuration matrix
    // -------------------------------------------------------------------------
    private static JSONArray runStreamMatrix(CameraManager cm, String cameraId, StreamConfigurationMap map, Handler handler) throws Exception {
        Size rawMax = pickSize(map.getOutputSizes(ImageFormat.RAW_SENSOR), 0, 0);
        Size jpegMax = pickSize(map.getOutputSizes(ImageFormat.JPEG), 0, 0);
        Size yuvVga = pickSize(map.getOutputSizes(ImageFormat.YUV_420_888), 640, 480);
        Size yuv720 = pickSize(map.getOutputSizes(ImageFormat.YUV_420_888), 1280, 720);
        Size yuv1080 = pickSize(map.getOutputSizes(ImageFormat.YUV_420_888), 1920, 1080);
        Size yuvMax = pickSize(map.getOutputSizes(ImageFormat.YUV_420_888), 0, 0);

        Object[][] cases = new Object[][]{
            {"S1_YUV_VGA", new Object[][]{{ImageFormat.YUV_420_888, yuvVga}}},
            {"S2_YUV_1080p", new Object[][]{{ImageFormat.YUV_420_888, yuv1080}}},
            {"S3_YUV_MAX", new Object[][]{{ImageFormat.YUV_420_888, yuvMax}}},
            {"S4_YUV_VGA_plus_JPEG_MAX", new Object[][]{{ImageFormat.YUV_420_888, yuvVga}, {ImageFormat.JPEG, jpegMax}}},
            {"S5_RAW_MAX_plus_JPEG_MAX", new Object[][]{{ImageFormat.RAW_SENSOR, rawMax}, {ImageFormat.JPEG, jpegMax}}},
            {"S6_RAW_MAX_plus_YUV_720p_plus_JPEG_MAX", new Object[][]{{ImageFormat.RAW_SENSOR, rawMax}, {ImageFormat.YUV_420_888, yuv720}, {ImageFormat.JPEG, jpegMax}}},
            {"S7_RAW_MAX_plus_YUV_MAX_plus_JPEG_MAX", new Object[][]{{ImageFormat.RAW_SENSOR, rawMax}, {ImageFormat.YUV_420_888, yuvMax}, {ImageFormat.JPEG, jpegMax}}},
            {"S8_YUV_VGA_plus_YUV_1080p_plus_RAW_plus_JPEG", new Object[][]{{ImageFormat.YUV_420_888, yuvVga}, {ImageFormat.YUV_420_888, yuv1080}, {ImageFormat.RAW_SENSOR, rawMax}, {ImageFormat.JPEG, jpegMax}}},
            {"S9_TWO_RAW_STREAMS", new Object[][]{{ImageFormat.RAW_SENSOR, rawMax}, {ImageFormat.RAW_SENSOR, rawMax}}},
            {"S10_FIVE_STREAMS_3YUV_RAW_JPEG", new Object[][]{{ImageFormat.YUV_420_888, yuvVga}, {ImageFormat.YUV_420_888, yuv720}, {ImageFormat.YUV_420_888, yuv1080}, {ImageFormat.RAW_SENSOR, rawMax}, {ImageFormat.JPEG, jpegMax}}}
        };

        JSONArray results = new JSONArray();
        for (Object[] c : cases) {
            String name = (String) c[0];
            Object[][] defs = (Object[][]) c[1];
            JSONObject row = new JSONObject();
            row.put("name", name);
            JSONArray streamDesc = new JSONArray();
            List<ImageReader> readers = new ArrayList<>();
            List<Surface> surfaces = new ArrayList<>();
            CameraDevice dev = null;
            CameraCaptureSession sess = null;
            try {
                for (Object[] d : defs) {
                    int fmt = (Integer) d[0];
                    Size sz = (Size) d[1];
                    if (sz == null) throw new RuntimeException("size_unavailable_for_fmt_" + fmt);
                    streamDesc.put(fmtName(fmt) + ":" + sz.getWidth() + "x" + sz.getHeight());
                    ImageReader r = ImageReader.newInstance(sz.getWidth(), sz.getHeight(), fmt, 3);
                    readers.add(r);
                    surfaces.add(r.getSurface());
                }
                row.put("streams", streamDesc);
                long[] openNs = new long[1];
                long[] cfgNs = new long[1];
                String[] err = new String[1];
                dev = openCameraSync(cm, cameraId, handler, openNs);
                sess = createSessionSync(dev, surfaces, handler, cfgNs, err);
                row.put("open_ms", openNs[0] / 1e6);
                row.put("config_ms", cfgNs[0] / 1e6);
                row.put("configured", sess != null);
                if (err[0] != null) row.put("error", err[0]);
            } catch (Throwable t) {
                row.put("configured", false);
                row.put("error", t.getClass().getSimpleName() + ": " + t.getMessage());
            } finally {
                long tc0 = SystemClock.elapsedRealtimeNanos();
                safeClose(sess);
                safeClose(dev);
                for (ImageReader r : readers) safeClose(r);
                row.put("close_ms", (SystemClock.elapsedRealtimeNanos() - tc0) / 1e6);
            }
            results.put(row);
            Log.i(TAG, "16A " + name + " -> configured=" + row.optBoolean("configured") + " cfg_ms=" + row.optDouble("config_ms", -1));
            Thread.sleep(150);
        }
        return results;
    }

    // -------------------------------------------------------------------------
    // 16B: Multi-stream asynchronous callback & image arrival timeline
    // -------------------------------------------------------------------------
    private static class FrameEvents {
        int index;
        String mode;
        long reqExpNs;
        int reqIso;
        long tSubmitNs;
        long tStartedNs;
        long sensorTsNs;
        long frameNumber = -1;
        int partialCount = 0;
        long tFirstPartialNs = -1;
        long tTotalResultNs = -1;
        long actualExpNs = -1;
        int actualIso = -1;
        long actualFrameDurNs = -1;
        int aeState = -1;
        long tRawAvailNs = -1;
        long tYuvAvailNs = -1;
        long tJpegAvailNs = -1;
        double rawCopyMs = -1;
        double yuvCopyMs = -1;
        double jpegCopyMs = -1;
        int rawBytes = -1;
        int yuvYBytes = -1;
        int jpegBytes = -1;
        final List<String> order = Collections.synchronizedList(new ArrayList<>());
    }

    private static JSONObject runAsyncTimeline(CameraManager cm, String cameraId, StreamConfigurationMap map, Handler handler, File outDir) throws Exception {
        Size rawSz = pickSize(map.getOutputSizes(ImageFormat.RAW_SENSOR), 0, 0);
        Size yuvSz = pickSize(map.getOutputSizes(ImageFormat.YUV_420_888), 1280, 720);
        Size jpegSz = pickSize(map.getOutputSizes(ImageFormat.JPEG), 0, 0);

        ImageReader rawReader = ImageReader.newInstance(rawSz.getWidth(), rawSz.getHeight(), ImageFormat.RAW_SENSOR, 6);
        ImageReader yuvReader = ImageReader.newInstance(yuvSz.getWidth(), yuvSz.getHeight(), ImageFormat.YUV_420_888, 6);
        ImageReader jpegReader = ImageReader.newInstance(jpegSz.getWidth(), jpegSz.getHeight(), ImageFormat.JPEG, 6);

        CameraDevice dev = null;
        CameraCaptureSession sess = null;
        JSONObject res = new JSONObject();
        res.put("raw_size", rawSz.getWidth() + "x" + rawSz.getHeight());
        res.put("yuv_size", yuvSz.getWidth() + "x" + yuvSz.getHeight());
        res.put("jpeg_size", jpegSz.getWidth() + "x" + jpegSz.getHeight());

        final Object lock = new Object();
        final Map<Long, FrameEvents> byTs = new HashMap<>();
        // Store pending arrival timestamps in case image arrives BEFORE onCaptureStarted!
        final Map<Long, long[]> pendingRaw = new HashMap<>();
        final Map<Long, long[]> pendingYuv = new HashMap<>();
        final Map<Long, long[]> pendingJpeg = new HashMap<>();
        final AtomicReference<byte[]> savedYuvY = new AtomicReference<>();
        final AtomicReference<byte[]> savedYuvU = new AtomicReference<>();
        final AtomicReference<byte[]> savedYuvV = new AtomicReference<>();
        final AtomicReference<JSONObject> savedYuvMeta = new AtomicReference<>();
        final AtomicReference<byte[]> savedJpeg = new AtomicReference<>();
        final AtomicInteger savedFlag = new AtomicInteger(0);

        try {
            dev = openCameraSync(cm, cameraId, handler, null);
            List<Surface> surfaces = Arrays.asList(rawReader.getSurface(), yuvReader.getSurface(), jpegReader.getSurface());
            String[] err = new String[1];
            sess = createSessionSync(dev, surfaces, handler, null, err);
            if (sess == null) throw new RuntimeException("16B session failed: " + err[0]);

            rawReader.setOnImageAvailableListener(reader -> {
                long tAvail = SystemClock.elapsedRealtimeNanos();
                Image img = reader.acquireNextImage();
                if (img == null) return;
                try {
                    long ts = img.getTimestamp();
                    long tc0 = SystemClock.elapsedRealtimeNanos();
                    ByteBuffer buf = img.getPlanes()[0].getBuffer();
                    byte[] copy = new byte[buf.remaining()];
                    buf.get(copy);
                    long copyNs = SystemClock.elapsedRealtimeNanos() - tc0;
                    synchronized (lock) {
                        FrameEvents fe = byTs.get(ts);
                        if (fe != null) {
                            fe.tRawAvailNs = tAvail;
                            fe.rawCopyMs = copyNs / 1e6;
                            fe.rawBytes = copy.length;
                            fe.order.add("RAW");
                        } else {
                            pendingRaw.put(ts, new long[]{tAvail, copyNs, copy.length});
                        }
                        lock.notifyAll();
                    }
                } finally {
                    img.close();
                }
            }, handler);

            yuvReader.setOnImageAvailableListener(reader -> {
                long tAvail = SystemClock.elapsedRealtimeNanos();
                Image img = reader.acquireNextImage();
                if (img == null) return;
                try {
                    long ts = img.getTimestamp();
                    long tc0 = SystemClock.elapsedRealtimeNanos();
                    Image.Plane[] planes = img.getPlanes();
                    byte[] yPacked = copyPlanePacked(planes[0], img.getWidth(), img.getHeight());
                    byte[] uPacked = copyPlanePacked(planes[1], img.getWidth() / 2, img.getHeight() / 2);
                    byte[] vPacked = copyPlanePacked(planes[2], img.getWidth() / 2, img.getHeight() / 2);
                    long copyNs = SystemClock.elapsedRealtimeNanos() - tc0;
                    if (savedFlag.compareAndSet(0, 1)) {
                        savedYuvY.set(yPacked);
                        savedYuvU.set(uPacked);
                        savedYuvV.set(vPacked);
                        JSONObject ym = new JSONObject();
                        ym.put("timestamp_ns", ts);
                        ym.put("width", img.getWidth());
                        ym.put("height", img.getHeight());
                        ym.put("y_row_stride", planes[0].getRowStride());
                        ym.put("y_pixel_stride", planes[0].getPixelStride());
                        ym.put("u_row_stride", planes[1].getRowStride());
                        ym.put("u_pixel_stride", planes[1].getPixelStride());
                        ym.put("v_row_stride", planes[2].getRowStride());
                        ym.put("v_pixel_stride", planes[2].getPixelStride());
                        savedYuvMeta.set(ym);
                    }
                    synchronized (lock) {
                        FrameEvents fe = byTs.get(ts);
                        if (fe != null) {
                            fe.tYuvAvailNs = tAvail;
                            fe.yuvCopyMs = copyNs / 1e6;
                            fe.yuvYBytes = yPacked.length;
                            fe.order.add("YUV");
                        } else {
                            pendingYuv.put(ts, new long[]{tAvail, copyNs, yPacked.length});
                        }
                        lock.notifyAll();
                    }
                } catch (Exception e) {
                    Log.e(TAG, "YUV listener err", e);
                } finally {
                    img.close();
                }
            }, handler);

            jpegReader.setOnImageAvailableListener(reader -> {
                long tAvail = SystemClock.elapsedRealtimeNanos();
                Image img = reader.acquireNextImage();
                if (img == null) return;
                try {
                    long ts = img.getTimestamp();
                    long tc0 = SystemClock.elapsedRealtimeNanos();
                    ByteBuffer buf = img.getPlanes()[0].getBuffer();
                    byte[] copy = new byte[buf.remaining()];
                    buf.get(copy);
                    long copyNs = SystemClock.elapsedRealtimeNanos() - tc0;
                    if (savedJpeg.get() == null) savedJpeg.set(copy);
                    synchronized (lock) {
                        FrameEvents fe = byTs.get(ts);
                        if (fe != null) {
                            fe.tJpegAvailNs = tAvail;
                            fe.jpegCopyMs = copyNs / 1e6;
                            fe.jpegBytes = copy.length;
                            fe.order.add("JPEG");
                        } else {
                            pendingJpeg.put(ts, new long[]{tAvail, copyNs, copy.length});
                        }
                        lock.notifyAll();
                    }
                } finally {
                    img.close();
                }
            }, handler);

            // Warmup 2 AUTO frames
            for (int w = 0; w < 2; w++) {
                CaptureRequest.Builder wb = dev.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE);
                wb.addTarget(yuvReader.getSurface());
                wb.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO);
                CountDownLatch wl = new CountDownLatch(1);
                sess.capture(wb.build(), new CameraCaptureSession.CaptureCallback() {
                    @Override public void onCaptureCompleted(CameraCaptureSession s, CaptureRequest r, TotalCaptureResult tr) { wl.countDown(); }
                    @Override public void onCaptureFailed(CameraCaptureSession s, CaptureRequest r, CaptureFailure f) { wl.countDown(); }
                }, handler);
                wl.await(5, TimeUnit.SECONDS);
            }

            // Capture 15 frames: 5 AUTO + 10 MANUAL (10 ms, ISO 200)
            List<FrameEvents> frames = new ArrayList<>();
            for (int i = 0; i < 15; i++) {
                final FrameEvents fe = new FrameEvents();
                fe.index = i;
                boolean manual = (i >= 5);
                fe.mode = manual ? "MANUAL" : "AUTO";
                fe.reqExpNs = manual ? 10_000_000L : -1L;
                fe.reqIso = manual ? 200 : -1;

                CaptureRequest.Builder b = dev.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE);
                b.addTarget(rawReader.getSurface());
                b.addTarget(yuvReader.getSurface());
                b.addTarget(jpegReader.getSurface());
                if (manual) {
                    b.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO);
                    b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF);
                    b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, fe.reqExpNs);
                    b.set(CaptureRequest.SENSOR_SENSITIVITY, fe.reqIso);
                    b.set(CaptureRequest.SENSOR_FRAME_DURATION, 33_333_333L);
                } else {
                    b.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO);
                    b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON);
                }
                b.setTag("ch16b_" + i);
                fe.tSubmitNs = SystemClock.elapsedRealtimeNanos();

                sess.capture(b.build(), new CameraCaptureSession.CaptureCallback() {
                    @Override
                    public void onCaptureStarted(CameraCaptureSession s, CaptureRequest r, long timestamp, long frameNumber) {
                        long tNow = SystemClock.elapsedRealtimeNanos();
                        synchronized (lock) {
                            fe.tStartedNs = tNow;
                            fe.sensorTsNs = timestamp;
                            fe.frameNumber = frameNumber;
                            fe.order.add("STARTED");
                            byTs.put(timestamp, fe);
                            // Attach any images that arrived before onCaptureStarted
                            if (pendingRaw.containsKey(timestamp)) {
                                long[] p = pendingRaw.remove(timestamp);
                                fe.tRawAvailNs = p[0]; fe.rawCopyMs = p[1] / 1e6; fe.rawBytes = (int) p[2];
                                fe.order.add("RAW_EARLY");
                            }
                            if (pendingYuv.containsKey(timestamp)) {
                                long[] p = pendingYuv.remove(timestamp);
                                fe.tYuvAvailNs = p[0]; fe.yuvCopyMs = p[1] / 1e6; fe.yuvYBytes = (int) p[2];
                                fe.order.add("YUV_EARLY");
                            }
                            if (pendingJpeg.containsKey(timestamp)) {
                                long[] p = pendingJpeg.remove(timestamp);
                                fe.tJpegAvailNs = p[0]; fe.jpegCopyMs = p[1] / 1e6; fe.jpegBytes = (int) p[2];
                                fe.order.add("JPEG_EARLY");
                            }
                            lock.notifyAll();
                        }
                    }

                    @Override
                    public void onCaptureProgressed(CameraCaptureSession s, CaptureRequest r, CaptureResult partialResult) {
                        long tNow = SystemClock.elapsedRealtimeNanos();
                        synchronized (lock) {
                            fe.partialCount++;
                            if (fe.tFirstPartialNs < 0) {
                                fe.tFirstPartialNs = tNow;
                                fe.order.add("PARTIAL_1");
                            }
                        }
                    }

                    @Override
                    public void onCaptureCompleted(CameraCaptureSession s, CaptureRequest r, TotalCaptureResult tr) {
                        long tNow = SystemClock.elapsedRealtimeNanos();
                        synchronized (lock) {
                            fe.tTotalResultNs = tNow;
                            fe.order.add("TOTAL_RESULT");
                            Long exp = tr.get(CaptureResult.SENSOR_EXPOSURE_TIME);
                            Integer iso = tr.get(CaptureResult.SENSOR_SENSITIVITY);
                            Long fd = tr.get(CaptureResult.SENSOR_FRAME_DURATION);
                            Integer ae = tr.get(CaptureResult.CONTROL_AE_STATE);
                            if (exp != null) fe.actualExpNs = exp;
                            if (iso != null) fe.actualIso = iso;
                            if (fd != null) fe.actualFrameDurNs = fd;
                            if (ae != null) fe.aeState = ae;
                            lock.notifyAll();
                        }
                    }
                }, handler);

                // Wait for all 3 images + TotalCaptureResult
                long deadline = SystemClock.elapsedRealtime() + 5000;
                synchronized (lock) {
                    while ((fe.tTotalResultNs < 0 || fe.tRawAvailNs < 0 || fe.tYuvAvailNs < 0 || fe.tJpegAvailNs < 0)
                            && SystemClock.elapsedRealtime() < deadline) {
                        lock.wait(200);
                    }
                }
                frames.add(fe);
                Thread.sleep(60);
            }

            // Save 1 reference YUV + JPEG frame for offline lab & Chapter 17 real-camera input
            if (savedYuvY.get() != null) {
                writeBytes(new File(outDir, "ref_1280x720_y.bin"), savedYuvY.get());
                writeBytes(new File(outDir, "ref_1280x720_u.bin"), savedYuvU.get());
                writeBytes(new File(outDir, "ref_1280x720_v.bin"), savedYuvV.get());
                res.put("saved_yuv_meta", savedYuvMeta.get());
            }
            if (savedJpeg.get() != null) {
                writeBytes(new File(outDir, "ref_still.jpg"), savedJpeg.get());
            }

            JSONArray arr = new JSONArray();
            for (FrameEvents fe : frames) {
                JSONObject o = new JSONObject();
                o.put("index", fe.index);
                o.put("mode", fe.mode);
                o.put("frame_number", fe.frameNumber);
                o.put("req_exp_ms", fe.reqExpNs > 0 ? fe.reqExpNs / 1e6 : JSONObject.NULL);
                o.put("req_iso", fe.reqIso > 0 ? fe.reqIso : JSONObject.NULL);
                o.put("actual_exp_ms", fe.actualExpNs / 1e6);
                o.put("actual_iso", fe.actualIso);
                o.put("actual_frame_dur_ms", fe.actualFrameDurNs / 1e6);
                o.put("ae_state", fe.aeState);
                o.put("sensor_ts_ns", fe.sensorTsNs);
                o.put("partial_count", fe.partialCount);
                // Latencies relative to sensor SOF timestamp (both REALTIME clock!)
                o.put("submit_to_sof_ms", (fe.sensorTsNs - fe.tSubmitNs) / 1e6);
                o.put("sof_to_started_cb_ms", (fe.tStartedNs - fe.sensorTsNs) / 1e6);
                o.put("sof_to_first_partial_ms", fe.tFirstPartialNs > 0 ? (fe.tFirstPartialNs - fe.sensorTsNs) / 1e6 : JSONObject.NULL);
                o.put("sof_to_total_result_ms", fe.tTotalResultNs > 0 ? (fe.tTotalResultNs - fe.sensorTsNs) / 1e6 : JSONObject.NULL);
                o.put("sof_to_raw_ms", fe.tRawAvailNs > 0 ? (fe.tRawAvailNs - fe.sensorTsNs) / 1e6 : JSONObject.NULL);
                o.put("sof_to_yuv_ms", fe.tYuvAvailNs > 0 ? (fe.tYuvAvailNs - fe.sensorTsNs) / 1e6 : JSONObject.NULL);
                o.put("sof_to_jpeg_ms", fe.tJpegAvailNs > 0 ? (fe.tJpegAvailNs - fe.sensorTsNs) / 1e6 : JSONObject.NULL);
                o.put("raw_copy_ms", fe.rawCopyMs);
                o.put("yuv_copy_ms", fe.yuvCopyMs);
                o.put("jpeg_copy_ms", fe.jpegCopyMs);
                o.put("raw_bytes", fe.rawBytes);
                o.put("yuv_y_bytes", fe.yuvYBytes);
                o.put("jpeg_bytes", fe.jpegBytes);
                JSONArray ord = new JSONArray();
                for (String s : fe.order) ord.put(s);
                o.put("arrival_order", ord);
                arr.put(o);
            }
            res.put("frames", arr);
        } finally {
            safeClose(sess);
            safeClose(dev);
            safeClose(rawReader);
            safeClose(yuvReader);
            safeClose(jpegReader);
        }
        return res;
    }

    // -------------------------------------------------------------------------
    // 16C: Qualcomm YUV_420_888 stride alignment, CPU copy vs HardwareBuffer zero-copy, maxImages test
    // -------------------------------------------------------------------------
    private static JSONObject runStrideAndCopy(CameraManager cm, String cameraId, StreamConfigurationMap map, Handler handler) throws Exception {
        Size[] yuvSizes = map.getOutputSizes(ImageFormat.YUV_420_888);
        Size[] targets = new Size[]{
            pickSize(yuvSizes, 640, 480),
            pickSize(yuvSizes, 1920, 1080),
            pickSize(yuvSizes, 0, 0)
        };

        JSONObject root = new JSONObject();
        JSONArray resArr = new JSONArray();

        for (Size sz : targets) {
            if (sz == null) continue;
            JSONObject entry = new JSONObject();
            entry.put("resolution", sz.getWidth() + "x" + sz.getHeight());
            ImageReader reader = ImageReader.newInstance(sz.getWidth(), sz.getHeight(), ImageFormat.YUV_420_888, 4);
            Size jpegAnchor = pickSize(map.getOutputSizes(ImageFormat.JPEG), 640, 480);
            ImageReader anchorReader = ImageReader.newInstance(jpegAnchor.getWidth(), jpegAnchor.getHeight(), ImageFormat.JPEG, 2);
            CameraDevice dev = null;
            CameraCaptureSession sess = null;

            final List<Double> packedCopyMs = new ArrayList<>();
            final List<Double> bulkCopyMs = new ArrayList<>();
            final List<Double> hwBufMs = new ArrayList<>();
            final AtomicReference<JSONObject> layoutRef = new AtomicReference<>();
            final CountDownLatch doneLatch = new CountDownLatch(8);

            try {
                dev = openCameraSync(cm, cameraId, handler, null);
                sess = createSessionSync(dev, Arrays.asList(reader.getSurface(), anchorReader.getSurface()), handler, null, null);
                if (sess == null) {
                    entry.put("error", "session_config_failed");
                    resArr.put(entry);
                    continue;
                }

                reader.setOnImageAvailableListener(r -> {
                    Image img = r.acquireNextImage();
                    if (img == null) return;
                    try {
                        Image.Plane[] p = img.getPlanes();
                        if (layoutRef.get() == null) {
                            JSONObject lay = new JSONObject();
                            Rect crop = img.getCropRect();
                            lay.put("width", img.getWidth());
                            lay.put("height", img.getHeight());
                            lay.put("crop_rect", new JSONArray(Arrays.asList(crop.left, crop.top, crop.right, crop.bottom)));
                            JSONArray pa = new JSONArray();
                            for (int k = 0; k < p.length; k++) {
                                JSONObject po = new JSONObject();
                                po.put("plane", k);
                                po.put("row_stride", p[k].getRowStride());
                                po.put("pixel_stride", p[k].getPixelStride());
                                po.put("buffer_bytes", p[k].getBuffer().remaining());
                                int expectedW = (k == 0) ? img.getWidth() : (img.getWidth() / 2) * p[k].getPixelStride();
                                po.put("row_padding_bytes", p[k].getRowStride() - expectedW);
                                pa.put(po);
                            }
                            lay.put("planes", pa);
                            layoutRef.set(lay);
                        }

                        // 1) HardwareBuffer zero-copy handle acquisition
                        long th0 = SystemClock.elapsedRealtimeNanos();
                        HardwareBuffer hb = img.getHardwareBuffer();
                        int hbW = -1, hbH = -1, hbFmt = -1;
                        long hbUsage = -1;
                        if (hb != null) {
                            hbW = hb.getWidth();
                            hbH = hb.getHeight();
                            hbFmt = hb.getFormat();
                            hbUsage = hb.getUsage();
                            hb.close();
                        }
                        long th1 = SystemClock.elapsedRealtimeNanos();
                        hwBufMs.add((th1 - th0) / 1e6);
                        if (layoutRef.get() != null && !layoutRef.get().has("hwbuffer_format")) {
                            layoutRef.get().put("hwbuffer_width", hbW);
                            layoutRef.get().put("hwbuffer_height", hbH);
                            layoutRef.get().put("hwbuffer_format", hbFmt);
                            layoutRef.get().put("hwbuffer_usage_hex", Long.toHexString(hbUsage));
                        }

                        // 2) Bulk plane copy (raw ByteBuffer copy)
                        long tb0 = SystemClock.elapsedRealtimeNanos();
                        for (int k = 0; k < 3; k++) {
                            ByteBuffer b = p[k].getBuffer();
                            b.rewind();
                            byte[] raw = new byte[b.remaining()];
                            b.get(raw);
                            b.rewind();
                        }
                        long tb1 = SystemClock.elapsedRealtimeNanos();
                        bulkCopyMs.add((tb1 - tb0) / 1e6);

                        // 3) Stride-aware packed copy (valid pixels only)
                        long tp0 = SystemClock.elapsedRealtimeNanos();
                        copyPlanePacked(p[0], img.getWidth(), img.getHeight());
                        copyPlanePacked(p[1], img.getWidth() / 2, img.getHeight() / 2);
                        copyPlanePacked(p[2], img.getWidth() / 2, img.getHeight() / 2);
                        long tp1 = SystemClock.elapsedRealtimeNanos();
                        packedCopyMs.add((tp1 - tp0) / 1e6);
                    } catch (Exception e) {
                        Log.e(TAG, "16C listener err", e);
                    } finally {
                        img.close();
                        doneLatch.countDown();
                    }
                }, handler);

                for (int i = 0; i < 8; i++) {
                    CaptureRequest.Builder b = dev.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE);
                    b.addTarget(reader.getSurface());
                    b.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO);
                    sess.capture(b.build(), null, handler);
                    Thread.sleep(80);
                }
                doneLatch.await(10, TimeUnit.SECONDS);

                entry.put("layout", layoutRef.get());
                entry.put("samples", packedCopyMs.size());
                entry.put("hwbuffer_median_ms", median(hwBufMs));
                entry.put("bulk_copy_median_ms", median(bulkCopyMs));
                entry.put("stride_packed_copy_median_ms", median(packedCopyMs));
            } finally {
                safeClose(sess);
                safeClose(dev);
                safeClose(reader);
                safeClose(anchorReader);
            }
            resArr.put(entry);
            Thread.sleep(150);
        }
        root.put("yuv_resolutions", resArr);

        // Real maxImages=3 buffer exhaustion test (safely caught & closed in finally!)
        JSONObject exhaust = new JSONObject();
        Size vga = pickSize(yuvSizes, 640, 480);
        Size jpegAnchorEx = pickSize(map.getOutputSizes(ImageFormat.JPEG), 640, 480);
        ImageReader exReader = ImageReader.newInstance(vga.getWidth(), vga.getHeight(), ImageFormat.YUV_420_888, 3);
        ImageReader exAnchor = ImageReader.newInstance(jpegAnchorEx.getWidth(), jpegAnchorEx.getHeight(), ImageFormat.JPEG, 2);
        CameraDevice dev = null;
        CameraCaptureSession sess = null;
        final List<Image> held = new ArrayList<>();
        final AtomicReference<String> exMsg = new AtomicReference<>("none");
        final CountDownLatch exLatch = new CountDownLatch(4);
        try {
            dev = openCameraSync(cm, cameraId, handler, null);
            sess = createSessionSync(dev, Arrays.asList(exReader.getSurface(), exAnchor.getSurface()), handler, null, null);
            exReader.setOnImageAvailableListener(r -> {
                try {
                    Image im = r.acquireNextImage();
                    if (im != null) held.add(im); // intentionally hold without closing to demonstrate maxImages=3 exhaustion!
                } catch (IllegalStateException ise) {
                    exMsg.set(ise.getClass().getSimpleName() + ": " + ise.getMessage());
                } finally {
                    exLatch.countDown();
                }
            }, handler);
            for (int i = 0; i < 5; i++) {
                CaptureRequest.Builder b = dev.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE);
                b.addTarget(exReader.getSurface());
                sess.capture(b.build(), null, handler);
                Thread.sleep(200);
            }
            exLatch.await(12, TimeUnit.SECONDS);
            exhaust.put("max_images", 3);
            exhaust.put("frames_submitted", 5);
            exhaust.put("held_before_exception", held.size());
            exhaust.put("caught_exception", exMsg.get());
        } finally {
            for (Image im : held) {
                try { im.close(); } catch (Exception ignored) {}
            }
            exhaust.put("released_in_finally", held.size());
            safeClose(sess);
            safeClose(dev);
            safeClose(exReader);
            safeClose(exAnchor);
        }
        root.put("max_images_exhaustion_test", exhaust);
        return root;
    }

    // -------------------------------------------------------------------------
    // 16D: Computational photography captureBurst() + Spectra ISP NR/Edge latency
    // -------------------------------------------------------------------------
    private static JSONObject runCompPhotoBursts(CameraManager cm, String cameraId, StreamConfigurationMap map, Handler handler, File outDir) throws Exception {
        JSONObject root = new JSONObject();

        // 16D-1: 3-frame HDR Exposure Bracket via captureBurst() (-2 EV, 0 EV, +2 EV)
        {
            Size yuvSz = pickSize(map.getOutputSizes(ImageFormat.YUV_420_888), 1280, 720);
            Size jpegAnchorHdr = pickSize(map.getOutputSizes(ImageFormat.JPEG), 640, 480);
            ImageReader yuvReader = ImageReader.newInstance(yuvSz.getWidth(), yuvSz.getHeight(), ImageFormat.YUV_420_888, 6);
            ImageReader hdrAnchor = ImageReader.newInstance(jpegAnchorHdr.getWidth(), jpegAnchorHdr.getHeight(), ImageFormat.JPEG, 4);
            CameraDevice dev = null;
            CameraCaptureSession sess = null;
            try {
                dev = openCameraSync(cm, cameraId, handler, null);
                sess = createSessionSync(dev, Arrays.asList(yuvReader.getSurface(), hdrAnchor.getSurface()), handler, null, null);
                final Map<Long, Long> imgArrival = new HashMap<>();
                final Object lk = new Object();
                yuvReader.setOnImageAvailableListener(r -> {
                    long ta = SystemClock.elapsedRealtimeNanos();
                    Image im = r.acquireNextImage();
                    if (im == null) return;
                    try {
                        synchronized (lk) { imgArrival.put(im.getTimestamp(), ta); lk.notifyAll(); }
                    } finally { im.close(); }
                }, handler);

                long[] reqExps = new long[]{2_500_000L, 10_000_000L, 40_000_000L};
                List<CaptureRequest> burst = new ArrayList<>();
                for (int i = 0; i < reqExps.length; i++) {
                    CaptureRequest.Builder b = dev.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE);
                    b.addTarget(yuvReader.getSurface());
                    b.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO);
                    b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF);
                    b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, reqExps[i]);
                    b.set(CaptureRequest.SENSOR_SENSITIVITY, 100);
                    b.set(CaptureRequest.SENSOR_FRAME_DURATION, Math.max(33_333_333L, reqExps[i]));
                    b.setTag(i);
                    burst.add(b.build());
                }
                final JSONArray hdrArr = new JSONArray();
                final CountDownLatch latch = new CountDownLatch(reqExps.length);
                long tBurstSubmit = SystemClock.elapsedRealtimeNanos();
                sess.captureBurst(burst, new CameraCaptureSession.CaptureCallback() {
                    @Override
                    public void onCaptureCompleted(CameraCaptureSession s, CaptureRequest r, TotalCaptureResult tr) {
                        try {
                            int idx = (Integer) r.getTag();
                            long ts = tr.get(CaptureResult.SENSOR_TIMESTAMP);
                            long tRes = SystemClock.elapsedRealtimeNanos();
                            JSONObject o = new JSONObject();
                            o.put("burst_idx", idx);
                            o.put("frame_number", tr.getFrameNumber());
                            o.put("req_exp_ms", reqExps[idx] / 1e6);
                            Long exp = tr.get(CaptureResult.SENSOR_EXPOSURE_TIME);
                            Integer iso = tr.get(CaptureResult.SENSOR_SENSITIVITY);
                            Long fd = tr.get(CaptureResult.SENSOR_FRAME_DURATION);
                            o.put("actual_exp_ms", exp != null ? exp / 1e6 : -1.0);
                            o.put("actual_iso", iso != null ? iso : -1);
                            o.put("actual_frame_dur_ms", fd != null ? fd / 1e6 : -1.0);
                            o.put("sensor_ts_ns", ts);
                            o.put("submit_to_result_ms", (tRes - tBurstSubmit) / 1e6);
                            synchronized (hdrArr) { hdrArr.put(o); }
                        } catch (Exception e) {
                            Log.e(TAG, "HDR burst callback err", e);
                        } finally { latch.countDown(); }
                    }
                }, handler);
                latch.await(15, TimeUnit.SECONDS);
                Thread.sleep(150);
                synchronized (lk) {
                    for (int i = 0; i < hdrArr.length(); i++) {
                        JSONObject o = hdrArr.getJSONObject(i);
                        long ts = o.getLong("sensor_ts_ns");
                        if (imgArrival.containsKey(ts)) {
                            o.put("sof_to_yuv_ms", (imgArrival.get(ts) - ts) / 1e6);
                        }
                    }
                }
                root.put("hdr_bracket_burst", hdrArr);
            } finally {
                safeClose(sess); safeClose(dev); safeClose(yuvReader); safeClose(hdrAnchor);
            }
            Thread.sleep(150);
        }

        // 16D-2: 8-frame Low-Light MFNR RAW Burst via captureBurst()
        {
            Size rawSz = pickSize(map.getOutputSizes(ImageFormat.RAW_SENSOR), 0, 0);
            ImageReader rawReader = ImageReader.newInstance(rawSz.getWidth(), rawSz.getHeight(), ImageFormat.RAW_SENSOR, 10);
            CameraDevice dev = null;
            CameraCaptureSession sess = null;
            try {
                dev = openCameraSync(cm, cameraId, handler, null);
                sess = createSessionSync(dev, Collections.singletonList(rawReader.getSurface()), handler, null, null);
                final Map<Long, Long> imgArrival = new HashMap<>();
                final Object lk = new Object();
                rawReader.setOnImageAvailableListener(r -> {
                    long ta = SystemClock.elapsedRealtimeNanos();
                    Image im = r.acquireNextImage();
                    if (im == null) return;
                    try {
                        synchronized (lk) { imgArrival.put(im.getTimestamp(), ta); lk.notifyAll(); }
                    } finally { im.close(); }
                }, handler);

                int nBurst = 8;
                List<CaptureRequest> burst = new ArrayList<>();
                for (int i = 0; i < nBurst; i++) {
                    CaptureRequest.Builder b = dev.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE);
                    b.addTarget(rawReader.getSurface());
                    b.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO);
                    b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF);
                    b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, 15_000_000L);
                    b.set(CaptureRequest.SENSOR_SENSITIVITY, 800);
                    b.set(CaptureRequest.SENSOR_FRAME_DURATION, 33_333_333L);
                    b.setTag(i);
                    burst.add(b.build());
                }
                final JSONArray mfnrArr = new JSONArray();
                final CountDownLatch latch = new CountDownLatch(nBurst);
                long tBurstSubmit = SystemClock.elapsedRealtimeNanos();
                sess.captureBurst(burst, new CameraCaptureSession.CaptureCallback() {
                    @Override
                    public void onCaptureCompleted(CameraCaptureSession s, CaptureRequest r, TotalCaptureResult tr) {
                        try {
                            int idx = (Integer) r.getTag();
                            long ts = tr.get(CaptureResult.SENSOR_TIMESTAMP);
                            JSONObject o = new JSONObject();
                            o.put("burst_idx", idx);
                            o.put("frame_number", tr.getFrameNumber());
                            o.put("actual_exp_ms", tr.get(CaptureResult.SENSOR_EXPOSURE_TIME) / 1e6);
                            o.put("actual_iso", tr.get(CaptureResult.SENSOR_SENSITIVITY));
                            o.put("sensor_ts_ns", ts);
                            o.put("submit_to_result_ms", (SystemClock.elapsedRealtimeNanos() - tBurstSubmit) / 1e6);
                            synchronized (mfnrArr) { mfnrArr.put(o); }
                        } catch (Exception ignored) {} finally { latch.countDown(); }
                    }
                }, handler);
                latch.await(10, TimeUnit.SECONDS);
                Thread.sleep(200);
                synchronized (lk) {
                    for (int i = 0; i < mfnrArr.length(); i++) {
                        JSONObject o = mfnrArr.getJSONObject(i);
                        long ts = o.getLong("sensor_ts_ns");
                        if (imgArrival.containsKey(ts)) {
                            o.put("sof_to_raw_ms", (imgArrival.get(ts) - ts) / 1e6);
                        }
                    }
                }
                root.put("mfnr_8frame_raw_burst", mfnrArr);
            } finally {
                safeClose(sess); safeClose(dev); safeClose(rawReader);
            }
            Thread.sleep(150);
        }

        // 16D-3: Spectra ISP NR x Edge Latency Ablation (OFF vs FAST vs HIGH_QUALITY)
        {
            Size yuvSz = pickSize(map.getOutputSizes(ImageFormat.YUV_420_888), 1280, 720);
            Size jpegSz = pickSize(map.getOutputSizes(ImageFormat.JPEG), 0, 0);
            ImageReader yuvReader = ImageReader.newInstance(yuvSz.getWidth(), yuvSz.getHeight(), ImageFormat.YUV_420_888, 6);
            ImageReader jpegReader = ImageReader.newInstance(jpegSz.getWidth(), jpegSz.getHeight(), ImageFormat.JPEG, 6);
            CameraDevice dev = null;
            CameraCaptureSession sess = null;
            try {
                dev = openCameraSync(cm, cameraId, handler, null);
                sess = createSessionSync(dev, Arrays.asList(yuvReader.getSurface(), jpegReader.getSurface()), handler, null, null);
                final Map<Long, Long> yuvArr = new HashMap<>();
                final Map<Long, Long> jpegArr = new HashMap<>();
                final Object lk = new Object();
                yuvReader.setOnImageAvailableListener(r -> {
                    long ta = SystemClock.elapsedRealtimeNanos();
                    Image im = r.acquireNextImage();
                    if (im == null) return;
                    try { synchronized (lk) { yuvArr.put(im.getTimestamp(), ta); lk.notifyAll(); } } finally { im.close(); }
                }, handler);
                jpegReader.setOnImageAvailableListener(r -> {
                    long ta = SystemClock.elapsedRealtimeNanos();
                    Image im = r.acquireNextImage();
                    if (im == null) return;
                    try { synchronized (lk) { jpegArr.put(im.getTimestamp(), ta); lk.notifyAll(); } } finally { im.close(); }
                }, handler);

                Object[][] modes = new Object[][]{
                    {"OFF", CameraMetadata.NOISE_REDUCTION_MODE_OFF, CameraMetadata.EDGE_MODE_OFF},
                    {"FAST", CameraMetadata.NOISE_REDUCTION_MODE_FAST, CameraMetadata.EDGE_MODE_FAST},
                    {"HIGH_QUALITY", CameraMetadata.NOISE_REDUCTION_MODE_HIGH_QUALITY, CameraMetadata.EDGE_MODE_HIGH_QUALITY}
                };
                JSONArray ispArr = new JSONArray();
                for (Object[] m : modes) {
                    String mName = (String) m[0];
                    int nrMode = (Integer) m[1];
                    int edgeMode = (Integer) m[2];
                    List<Double> yuvLats = new ArrayList<>();
                    List<Double> jpegLats = new ArrayList<>();
                    for (int k = 0; k < 5; k++) {
                        CaptureRequest.Builder b = dev.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE);
                        b.addTarget(yuvReader.getSurface());
                        b.addTarget(jpegReader.getSurface());
                        b.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO);
                        b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF);
                        b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, 10_000_000L);
                        b.set(CaptureRequest.SENSOR_SENSITIVITY, 400);
                        b.set(CaptureRequest.NOISE_REDUCTION_MODE, nrMode);
                        b.set(CaptureRequest.EDGE_MODE, edgeMode);
                        final AtomicReference<Long> tsRef = new AtomicReference<>();
                        final CountDownLatch cl = new CountDownLatch(1);
                        sess.capture(b.build(), new CameraCaptureSession.CaptureCallback() {
                            @Override public void onCaptureCompleted(CameraCaptureSession s, CaptureRequest r, TotalCaptureResult tr) {
                                tsRef.set(tr.get(CaptureResult.SENSOR_TIMESTAMP));
                                cl.countDown();
                            }
                        }, handler);
                        cl.await(5, TimeUnit.SECONDS);
                        Long ts = tsRef.get();
                        if (ts != null) {
                            long deadline = SystemClock.elapsedRealtime() + 3000;
                            synchronized (lk) {
                                while ((!yuvArr.containsKey(ts) || !jpegArr.containsKey(ts)) && SystemClock.elapsedRealtime() < deadline) {
                                    lk.wait(100);
                                }
                                if (yuvArr.containsKey(ts)) yuvLats.add((yuvArr.get(ts) - ts) / 1e6);
                                if (jpegArr.containsKey(ts)) jpegLats.add((jpegArr.get(ts) - ts) / 1e6);
                            }
                        }
                        Thread.sleep(60);
                    }
                    JSONObject mo = new JSONObject();
                    mo.put("isp_mode", mName);
                    mo.put("samples", jpegLats.size());
                    mo.put("sof_to_yuv_median_ms", median(yuvLats));
                    mo.put("sof_to_jpeg_median_ms", median(jpegLats));
                    ispArr.put(mo);
                }
                root.put("spectra_isp_mode_latency", ispArr);
            } finally {
                safeClose(sess); safeClose(dev); safeClose(yuvReader); safeClose(jpegReader);
            }
        }

        return root;
    }

    private static byte[] copyPlanePacked(Image.Plane plane, int width, int height) {
        ByteBuffer buf = plane.getBuffer();
        buf.rewind();
        int rowStride = plane.getRowStride();
        int pixelStride = plane.getPixelStride();
        byte[] out = new byte[width * height];
        if (pixelStride == 1 && rowStride == width) {
            buf.get(out, 0, out.length);
            return out;
        }
        byte[] rowBuf = new byte[rowStride];
        for (int y = 0; y < height; y++) {
            int rem = buf.remaining();
            int toRead = Math.min(rowStride, rem);
            buf.get(rowBuf, 0, toRead);
            int dstOff = y * width;
            if (pixelStride == 1) {
                System.arraycopy(rowBuf, 0, out, dstOff, width);
            } else {
                for (int x = 0; x < width; x++) {
                    out[dstOff + x] = rowBuf[x * pixelStride];
                }
            }
        }
        return out;
    }

    private static double median(List<Double> vals) {
        if (vals.isEmpty()) return -1.0;
        List<Double> s = new ArrayList<>(vals);
        Collections.sort(s);
        int n = s.size();
        return (n % 2 == 1) ? s.get(n / 2) : 0.5 * (s.get(n / 2 - 1) + s.get(n / 2));
    }

    private static String fmtName(int fmt) {
        switch (fmt) {
            case ImageFormat.RAW_SENSOR: return "RAW_SENSOR";
            case ImageFormat.JPEG: return "JPEG";
            case ImageFormat.YUV_420_888: return "YUV_420_888";
            default: return "FMT_" + fmt;
        }
    }
}
