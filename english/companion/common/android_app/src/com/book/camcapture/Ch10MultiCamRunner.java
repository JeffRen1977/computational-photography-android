package com.book.camcapture;

import android.graphics.ImageFormat;
import android.graphics.Rect;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureFailure;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.CaptureResult;
import android.hardware.camera2.TotalCaptureResult;
import android.hardware.camera2.params.OutputConfiguration;
import android.hardware.camera2.params.RggbChannelVector;
import android.hardware.camera2.params.SessionConfiguration;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.Image;
import android.media.ImageReader;
import android.os.Handler;
import android.os.HandlerThread;
import android.util.Log;
import android.util.Size;
import android.util.SizeF;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Chapter 10 multi-camera physical-stream capture runner using 100% public Android Camera2 APIs:
 *   - Dumps logical + physical camera intrinsics, distortion, poseTranslation, poseRotation, sensorSyncType
 *   - Opens logical camera "0" with OutputConfiguration.setPhysicalCameraId(...) for simultaneous
 *     dual-physical capture (e.g., Wide + Ultrawide, Wide + Telephoto) and logs exact per-physical
 *     CaptureResult SENSOR_TIMESTAMP_ns skew, exposure, ISO, focus distance, and WB gains.
 */
public class Ch10MultiCamRunner {
    private static final String TAG = "Ch10MultiCam";

    public static JSONObject run(CameraManager cm, JSONObject spec, File outDir) throws Exception {
        String logicalId = spec.optString("logical_camera_id", "0");
        int targetW = spec.optInt("width", 2048);
        int targetH = spec.optInt("height", 1536);
        int warmupFrames = spec.optInt("warmup_frames", 8);

        JSONObject root = new JSONObject();
        root.put("logical_camera_id", logicalId);
        root.put("calibration", dumpMultiCamCalibration(cm, logicalId));

        JSONArray pairsSpec = spec.optJSONArray("pairs");
        if (pairsSpec == null) {
            pairsSpec = new JSONArray();
            pairsSpec.put(new JSONObject().put("label", "10A_wide_uw").put("phys_a", "2").put("phys_b", "3").put("count", 5));
            pairsSpec.put(new JSONObject().put("label", "10B_wide_tele").put("phys_a", "2").put("phys_b", "4").put("count", 3));
        }

        HandlerThread ht = new HandlerThread("Ch10MultiCamThread");
        ht.start();
        Handler handler = new Handler(ht.getLooper());
        Executor executor = handler::post;

        JSONArray pairResults = new JSONArray();
        try {
            for (int i = 0; i < pairsSpec.length(); i++) {
                JSONObject ps = pairsSpec.getJSONObject(i);
                String label = ps.getString("label");
                String physA = ps.getString("phys_a");
                String physB = ps.getString("phys_b");
                int count = ps.optInt("count", 3);
                pairResults.put(captureSimultaneousPair(cm, logicalId, label, physA, physB, count, targetW, targetH, warmupFrames, outDir, handler, executor));
            }
        } finally {
            ht.quitSafely();
        }

        root.put("pairs", pairResults);
        return root;
    }

    private static JSONObject dumpMultiCamCalibration(CameraManager cm, String logicalId) throws Exception {
        JSONObject cal = new JSONObject();
        CameraCharacteristics lcc = cm.getCameraCharacteristics(logicalId);
        cal.put("logical_id", logicalId);
        Integer syncType = lcc.get(CameraCharacteristics.LOGICAL_MULTI_CAMERA_SENSOR_SYNC_TYPE);
        cal.put("sensor_sync_type", syncType != null ? syncType : -1);
        cal.put("sensor_sync_type_name",
                syncType == null ? "UNKNOWN" :
                (syncType == CameraCharacteristics.LOGICAL_MULTI_CAMERA_SENSOR_SYNC_TYPE_CALIBRATED ? "CALIBRATED" : "APPROXIMATE"));
        Set<String> physIds = lcc.getPhysicalCameraIds();
        JSONArray pArr = new JSONArray();
        for (String pid : physIds) pArr.put(pid);
        cal.put("physical_ids", pArr);
        cal.put("logical", extractCameraCal(logicalId, lcc));

        JSONObject physMap = new JSONObject();
        for (String pid : physIds) {
            CameraCharacteristics pcc = cm.getCameraCharacteristics(pid);
            physMap.put(pid, extractCameraCal(pid, pcc));
        }
        cal.put("physical", physMap);
        return cal;
    }

    private static JSONObject extractCameraCal(String id, CameraCharacteristics cc) throws Exception {
        JSONObject o = new JSONObject();
        o.put("camera_id", id);
        o.put("timestamp_source", cc.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE));
        o.put("lens_facing", cc.get(CameraCharacteristics.LENS_FACING));
        o.put("min_focus_distance", cc.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE));
        o.put("hyperfocal_distance", cc.get(CameraCharacteristics.LENS_INFO_HYPERFOCAL_DISTANCE));
        o.put("pose_reference", cc.get(CameraCharacteristics.LENS_POSE_REFERENCE));

        Rect active = cc.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE);
        if (active != null) {
            o.put("active_array_size", new JSONArray(Arrays.asList(active.left, active.top, active.right, active.bottom)));
        }
        SizeF physSz = cc.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE);
        if (physSz != null) {
            o.put("physical_size_mm", new JSONArray(Arrays.asList(physSz.getWidth(), physSz.getHeight())));
        }
        putFloatArray(o, "focal_lengths_mm", cc.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS));
        putFloatArray(o, "apertures", cc.get(CameraCharacteristics.LENS_INFO_AVAILABLE_APERTURES));
        putFloatArray(o, "intrinsic_calibration", cc.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION));
        putFloatArray(o, "distortion", cc.get(CameraCharacteristics.LENS_DISTORTION));
        putFloatArray(o, "pose_translation", cc.get(CameraCharacteristics.LENS_POSE_TRANSLATION));
        putFloatArray(o, "pose_rotation", cc.get(CameraCharacteristics.LENS_POSE_ROTATION));

        StreamConfigurationMap map = cc.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
        if (map != null) {
            Size[] jpegs = map.getOutputSizes(ImageFormat.JPEG);
            if (jpegs != null) {
                JSONArray ja = new JSONArray();
                for (Size s : jpegs) ja.put(s.getWidth() + "x" + s.getHeight());
                o.put("jpeg_sizes", ja);
            }
        }
        return o;
    }

    private static void putFloatArray(JSONObject o, String key, float[] arr) throws Exception {
        if (arr == null) return;
        JSONArray a = new JSONArray();
        for (float v : arr) a.put((double) v);
        o.put(key, a);
    }

    private static Size pick43Size(CameraCharacteristics cc, int fmt, int targetW, int targetH) {
        StreamConfigurationMap map = cc.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
        if (map == null) return new Size(targetW, targetH);
        Size[] sizes = map.getOutputSizes(fmt);
        if (sizes == null || sizes.length == 0) return new Size(targetW, targetH);
        // Prefer exact match, else closest 4:3 size <= targetW
        for (Size s : sizes) {
            if (s.getWidth() == targetW && s.getHeight() == targetH) return s;
        }
        Size best = sizes[0];
        double bestDist = Double.MAX_VALUE;
        for (Size s : sizes) {
            double aspect = (double) s.getWidth() / s.getHeight();
            if (Math.abs(aspect - 4.0 / 3.0) > 0.03) continue;
            double dist = Math.abs(s.getWidth() - targetW);
            if (dist < bestDist) {
                bestDist = dist;
                best = s;
            }
        }
        return best;
    }

    private static JSONObject captureSimultaneousPair(
            CameraManager cm, String logicalId, String label, String physA, String physB,
            int count, int targetW, int targetH, int warmupFrames,
            File outDir, Handler handler, Executor executor) throws Exception {

        JSONObject res = new JSONObject();
        res.put("label", label);
        res.put("phys_a", physA);
        res.put("phys_b", physB);

        CameraCharacteristics ccA = cm.getCameraCharacteristics(physA);
        CameraCharacteristics ccB = cm.getCameraCharacteristics(physB);
        Size szA = pick43Size(ccA, ImageFormat.JPEG, targetW, targetH);
        Size szB = pick43Size(ccB, ImageFormat.JPEG, targetW, targetH);
        res.put("size_a", szA.getWidth() + "x" + szA.getHeight());
        res.put("size_b", szB.getWidth() + "x" + szB.getHeight());

        CameraDevice device = openCamera(cm, logicalId, handler);
        ImageReader anchorReader = ImageReader.newInstance(640, 480, ImageFormat.YUV_420_888, 4);
        ImageReader readerA = ImageReader.newInstance(szA.getWidth(), szA.getHeight(), ImageFormat.JPEG, 4);
        ImageReader readerB = ImageReader.newInstance(szB.getWidth(), szB.getHeight(), ImageFormat.JPEG, 4);

        anchorReader.setOnImageAvailableListener(r -> {
            Image img = r.acquireLatestImage();
            if (img != null) img.close();
        }, handler);

        final AtomicReference<byte[]> latestA = new AtomicReference<>();
        final AtomicReference<byte[]> latestB = new AtomicReference<>();
        final AtomicReference<CountDownLatch> imgLatchA = new AtomicReference<>();
        final AtomicReference<CountDownLatch> imgLatchB = new AtomicReference<>();

        readerA.setOnImageAvailableListener(r -> {
            Image img = r.acquireLatestImage();
            if (img != null) {
                latestA.set(readJpegBytes(img));
                img.close();
                CountDownLatch l = imgLatchA.get();
                if (l != null) l.countDown();
            }
        }, handler);
        readerB.setOnImageAvailableListener(r -> {
            Image img = r.acquireLatestImage();
            if (img != null) {
                latestB.set(readJpegBytes(img));
                img.close();
                CountDownLatch l = imgLatchB.get();
                if (l != null) l.countDown();
            }
        }, handler);

        CameraCaptureSession session = null;
        try {
            OutputConfiguration cfgAnchor = new OutputConfiguration(anchorReader.getSurface());
            OutputConfiguration cfgA = new OutputConfiguration(readerA.getSurface());
            cfgA.setPhysicalCameraId(physA);
            OutputConfiguration cfgB = new OutputConfiguration(readerB.getSurface());
            cfgB.setPhysicalCameraId(physB);

            List<OutputConfiguration> configs = Arrays.asList(cfgAnchor, cfgA, cfgB);
            CountDownLatch sessLatch = new CountDownLatch(1);
            AtomicReference<CameraCaptureSession> sessRef = new AtomicReference<>();
            AtomicReference<String> sessErr = new AtomicReference<>();

            SessionConfiguration sc = new SessionConfiguration(
                    SessionConfiguration.SESSION_REGULAR,
                    configs,
                    executor,
                    new CameraCaptureSession.StateCallback() {
                        @Override
                        public void onConfigured(CameraCaptureSession s) {
                            sessRef.set(s);
                            sessLatch.countDown();
                        }

                        @Override
                        public void onConfigureFailed(CameraCaptureSession s) {
                            sessErr.set("onConfigureFailed for simultaneous pair " + physA + "+" + physB);
                            sessLatch.countDown();
                        }
                    });
            device.createCaptureSession(sc);
            if (!sessLatch.await(12, TimeUnit.SECONDS) || sessRef.get() == null) {
                res.put("simultaneous", false);
                res.put("error", sessErr.get() != null ? sessErr.get() : "session timeout");
                return res;
            }
            session = sessRef.get();
            res.put("simultaneous", true);

            // Warm up 3A on logical preview anchor
            CaptureRequest.Builder prev = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
            prev.addTarget(anchorReader.getSurface());
            prev.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO);
            prev.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON);
            prev.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
            prev.set(CaptureRequest.CONTROL_AWB_MODE, CaptureRequest.CONTROL_AWB_MODE_AUTO);
            CountDownLatch warmLatch = new CountDownLatch(warmupFrames);
            session.setRepeatingRequest(prev.build(), new CameraCaptureSession.CaptureCallback() {
                @Override
                public void onCaptureCompleted(CameraCaptureSession s, CaptureRequest req, TotalCaptureResult tr) {
                    warmLatch.countDown();
                }
            }, handler);
            warmLatch.await(6, TimeUnit.SECONDS);

            // Capture synchronized physical pairs!
            JSONArray framesArr = new JSONArray();
            for (int f = 0; f < count; f++) {
                CountDownLatch lA = new CountDownLatch(1);
                CountDownLatch lB = new CountDownLatch(1);
                CountDownLatch lRes = new CountDownLatch(1);
                imgLatchA.set(lA);
                imgLatchB.set(lB);
                latestA.set(null);
                latestB.set(null);
                AtomicReference<TotalCaptureResult> trRef = new AtomicReference<>();

                CaptureRequest.Builder cap = device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE);
                cap.addTarget(readerA.getSurface());
                cap.addTarget(readerB.getSurface());
                cap.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO);
                cap.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON);
                cap.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
                cap.set(CaptureRequest.CONTROL_AWB_MODE, CaptureRequest.CONTROL_AWB_MODE_AUTO);
                cap.set(CaptureRequest.JPEG_QUALITY, (byte) 95);

                session.capture(cap.build(), new CameraCaptureSession.CaptureCallback() {
                    @Override
                    public void onCaptureCompleted(CameraCaptureSession s, CaptureRequest req, TotalCaptureResult tr) {
                        trRef.set(tr);
                        lRes.countDown();
                    }

                    @Override
                    public void onCaptureFailed(CameraCaptureSession s, CaptureRequest req, CaptureFailure fail) {
                        Log.e(TAG, "Capture failed for " + label + " f=" + fail.getReason());
                        lRes.countDown();
                    }
                }, handler);

                boolean okA = lA.await(10, TimeUnit.SECONDS);
                boolean okB = lB.await(10, TimeUnit.SECONDS);
                boolean okR = lRes.await(10, TimeUnit.SECONDS);

                JSONObject frObj = new JSONObject();
                frObj.put("index", f);
                frObj.put("ok_a", okA && latestA.get() != null);
                frObj.put("ok_b", okB && latestB.get() != null);
                if (latestA.get() != null) {
                    String fnA = String.format("%s_f%02d_p%s.jpg", label, f + 1, physA);
                    writeBytes(new File(outDir, fnA), latestA.get());
                    frObj.put("file_a", fnA);
                    frObj.put("bytes_a", latestA.get().length);
                }
                if (latestB.get() != null) {
                    String fnB = String.format("%s_f%02d_p%s.jpg", label, f + 1, physB);
                    writeBytes(new File(outDir, fnB), latestB.get());
                    frObj.put("file_b", fnB);
                    frObj.put("bytes_b", latestB.get().length);
                }

                TotalCaptureResult tr = trRef.get();
                if (okR && tr != null) {
                    frObj.put("logical_result", extractResultMeta(tr));
                    Map<String, TotalCaptureResult> pResMap = tr.getPhysicalCameraTotalResults();
                    JSONObject pmJson = new JSONObject();
                    Long tsA = null, tsB = null;
                    if (pResMap != null) {
                        for (Map.Entry<String, TotalCaptureResult> en : pResMap.entrySet()) {
                            JSONObject m = extractResultMeta(en.getValue());
                            pmJson.put(en.getKey(), m);
                            if (en.getKey().equals(physA)) tsA = en.getValue().get(CaptureResult.SENSOR_TIMESTAMP);
                            if (en.getKey().equals(physB)) tsB = en.getValue().get(CaptureResult.SENSOR_TIMESTAMP);
                        }
                    }
                    frObj.put("physical_results", pmJson);
                    if (tsA != null && tsB != null) {
                        frObj.put("timestamp_skew_ms", (tsA - tsB) / 1e6);
                    }
                }
                framesArr.put(frObj);
                Thread.sleep(120);
            }
            session.stopRepeating();
            res.put("frames", framesArr);
            return res;
        } finally {
            try { if (session != null) session.close(); } catch (Exception ignored) {}
            try { device.close(); } catch (Exception ignored) {}
            try { anchorReader.close(); } catch (Exception ignored) {}
            try { readerA.close(); } catch (Exception ignored) {}
            try { readerB.close(); } catch (Exception ignored) {}
        }
    }

    private static JSONObject extractResultMeta(CaptureResult cr) throws Exception {
        JSONObject m = new JSONObject();
        m.put("SENSOR_TIMESTAMP_ns", cr.get(CaptureResult.SENSOR_TIMESTAMP));
        m.put("SENSOR_EXPOSURE_TIME_ns", cr.get(CaptureResult.SENSOR_EXPOSURE_TIME));
        m.put("SENSOR_SENSITIVITY", cr.get(CaptureResult.SENSOR_SENSITIVITY));
        m.put("LENS_FOCUS_DISTANCE", cr.get(CaptureResult.LENS_FOCUS_DISTANCE));
        m.put("LENS_FOCAL_LENGTH", cr.get(CaptureResult.LENS_FOCAL_LENGTH));
        m.put("CONTROL_AE_STATE", cr.get(CaptureResult.CONTROL_AE_STATE));
        m.put("CONTROL_AF_STATE", cr.get(CaptureResult.CONTROL_AF_STATE));
        RggbChannelVector g = cr.get(CaptureResult.COLOR_CORRECTION_GAINS);
        if (g != null) {
            m.put("COLOR_CORRECTION_GAINS", new JSONArray(Arrays.asList(
                    (double) g.getRed(), (double) g.getGreenEven(), (double) g.getGreenOdd(), (double) g.getBlue())));
        }
        return m;
    }

    private static CameraDevice openCamera(CameraManager cm, String id, Handler handler) throws Exception {
        CountDownLatch latch = new CountDownLatch(1);
        AtomicReference<CameraDevice> devRef = new AtomicReference<>();
        AtomicReference<String> errRef = new AtomicReference<>();
        cm.openCamera(id, new CameraDevice.StateCallback() {
            @Override
            public void onOpened(CameraDevice c) {
                devRef.set(c);
                latch.countDown();
            }

            @Override
            public void onDisconnected(CameraDevice c) {
                c.close();
                errRef.set("disconnected");
                latch.countDown();
            }

            @Override
            public void onError(CameraDevice c, int error) {
                c.close();
                errRef.set("openCamera error=" + error);
                latch.countDown();
            }
        }, handler);
        if (!latch.await(10, TimeUnit.SECONDS) || devRef.get() == null) {
            throw new RuntimeException("Failed to open camera " + id + ": " + errRef.get());
        }
        return devRef.get();
    }

    private static byte[] readJpegBytes(Image img) {
        ByteBuffer buf = img.getPlanes()[0].getBuffer();
        byte[] out = new byte[buf.remaining()];
        buf.get(out);
        return out;
    }

    private static void writeBytes(File f, byte[] data) throws Exception {
        try (FileOutputStream fos = new FileOutputStream(f)) {
            fos.write(data);
        }
    }
}
