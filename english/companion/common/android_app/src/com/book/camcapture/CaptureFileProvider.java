package com.book.camcapture;

import android.content.ContentProvider;
import android.content.ContentValues;
import android.database.Cursor;
import android.database.MatrixCursor;
import android.net.Uri;
import android.os.ParcelFileDescriptor;

import java.io.File;
import java.io.FileNotFoundException;

public class CaptureFileProvider extends ContentProvider {
    @Override
    public boolean onCreate() {
        return true;
    }

    private File resolvePath(Uri uri) {
        File base = getContext().createDeviceProtectedStorageContext().getFilesDir();
        String p = uri.getPath();
        if (p == null) return base;
        while (p.startsWith("/")) p = p.substring(1);
        return new File(base, p);
    }

    @Override
    public ParcelFileDescriptor openFile(Uri uri, String mode) throws FileNotFoundException {
        File f = resolvePath(uri);
        if (!f.isFile()) throw new FileNotFoundException("Not found: " + f.getAbsolutePath());
        return ParcelFileDescriptor.open(f, ParcelFileDescriptor.MODE_READ_ONLY);
    }

    @Override
    public Cursor query(Uri uri, String[] proj, String sel, String[] selArgs, String sort) {
        MatrixCursor mc = new MatrixCursor(new String[]{"name", "bytes"});
        File dir = resolvePath(uri);
        File[] list = dir.listFiles();
        if (list != null) {
            for (File f : list) {
                mc.addRow(new Object[]{f.getName(), f.length()});
            }
        }
        return mc;
    }

    @Override
    public int delete(Uri uri, String sel, String[] selArgs) {
        File target = resolvePath(uri);
        return deleteRecursive(target) ? 1 : 0;
    }

    private boolean deleteRecursive(File f) {
        if (!f.exists()) return false;
        if (f.isDirectory()) {
            File[] kids = f.listFiles();
            if (kids != null) {
                for (File k : kids) deleteRecursive(k);
            }
        }
        return f.delete();
    }

    @Override public String getType(Uri uri) { return "application/octet-stream"; }
    @Override public Uri insert(Uri uri, ContentValues values) { return null; }
    @Override public int update(Uri uri, ContentValues values, String sel, String[] selArgs) { return 0; }
}
