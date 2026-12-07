package org.surfaceinspect.camera;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.bluetooth.BluetoothAdapter;
import android.bluetooth.BluetoothDevice;
import android.bluetooth.BluetoothManager;
import android.bluetooth.BluetoothServerSocket;
import android.bluetooth.BluetoothSocket;
import android.content.pm.PackageManager;
import android.content.res.Configuration;
import android.graphics.Canvas;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Matrix;
import android.graphics.ImageFormat;
import android.graphics.Paint;
import android.graphics.Rect;
import android.graphics.YuvImage;
import android.hardware.Camera;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.os.Build;
import android.os.Bundle;
import android.os.SystemClock;
import android.view.Surface;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.TextView;

import java.io.BufferedOutputStream;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.Closeable;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.ArrayDeque;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.UUID;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.TimeUnit;

@SuppressWarnings("deprecation")
public final class MainActivity extends Activity implements SurfaceHolder.Callback, SensorEventListener {
    private static final UUID SERVICE = UUID.fromString("4a8a9883-7299-4c89-82d8-04c0fd704838");
    private static final int CAMERA_PERMISSIONS = 79;
    private static final int MAX_FRAME_SIZE = 512 * 1024;
    private SurfaceView preview;
    private TextView status;
    private Button action;
    private Camera camera;
    private Link link;
    private boolean surfaceReady;
    private boolean foreground;
    private long lastFrame;
    private int sensorOrientation;
    private int viewRotation = -1;
    private int frameQuarters;
    private boolean frontFacing;
    private SensorManager sensors;
    private float[] attitude;
    private long attitudeTime;
    private View reticle;
    private FrameLayout cameraView;
    private int previewWidth;
    private int previewHeight;
    private Marker[] visibleMarkers = new Marker[0];
    private long markerStamp;
    private int markerQuarters;
    private Bitmap lastImage;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        sensors = getSystemService(SensorManager.class);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        int padding = Math.round(12 * getResources().getDisplayMetrics().density);
        LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        layout.setPadding(padding, padding, padding, padding);
        layout.setBackgroundColor(0xff151c24);
        TextView title = new TextView(this);
        title.setText("Хоббика Скрин");
        title.setTextSize(24);
        title.setTextColor(0xffeef3f8);
        layout.addView(title);

        preview = new SurfaceView(this);
        preview.getHolder().addCallback(this);
        cameraView = new FrameLayout(this);
        cameraView.addOnLayoutChangeListener((view, left, top, right, bottom, a, b, c, d) -> fitPreview());
        cameraView.addView(preview, new FrameLayout.LayoutParams(-1, -1));
        reticle = new View(this) {
            final Paint brush = new Paint(Paint.ANTI_ALIAS_FLAG);
            @Override protected void onDraw(Canvas canvas) {
                if (lastImage != null) {
                    canvas.save();
                    if (frontFacing) {
                        canvas.translate(getWidth(), 0);
                        canvas.scale(-1, 1);
                    }
                    canvas.drawBitmap(lastImage, null, new Rect(0, 0, getWidth(), getHeight()), brush);
                    canvas.restore();
                } else if (!markersCurrent()) return;
                float unit = getResources().getDisplayMetrics().density;
                for (Marker marker : visibleMarkers) {
                    float left = getWidth() * (frontFacing ? 1f-marker.right : marker.left);
                    float right = getWidth() * (frontFacing ? 1f-marker.left : marker.right);
                    float top = getHeight()*marker.top, bottom = getHeight()*marker.bottom;
                    int color = marker.person ? 0xff87ebbb : 0xff87c9ff;
                    brush.setColor(color);
                    brush.setStyle(Paint.Style.STROKE);
                    brush.setStrokeWidth(2 * unit);
                    canvas.drawRoundRect(left, top, right, bottom, 5*unit, 5*unit, brush);
                    brush.setStyle(Paint.Style.FILL);
                    brush.setTextSize(13 * unit);
                    float width = Math.min(brush.measureText(marker.label) + 14 * unit, getWidth());
                    float labelLeft = Math.min(left, getWidth()-width);
                    float labelTop = top >= 24*unit ? top-24*unit : top;
                    canvas.drawRoundRect(labelLeft, labelTop, labelLeft + width, labelTop + 24*unit,
                            4*unit, 4*unit, brush);
                    brush.setColor(0xff11232e);
                    canvas.save();
                    canvas.clipRect(labelLeft, labelTop, labelLeft + width, labelTop + 24*unit);
                    canvas.drawText(marker.label, labelLeft + 7*unit, labelTop + 17*unit, brush);
                    canvas.restore();
                }
            }
        };
        reticle.setContentDescription("Коснитесь рамки человека, чтобы задать имя");
        reticle.setOnTouchListener((view, event) -> {
            if (link == null || !link.recognition || !markersCurrent()) return false;
            if (event.getAction() == MotionEvent.ACTION_UP) {
                float x = event.getX()/view.getWidth(), y = event.getY()/view.getHeight();
                if (frontFacing) x = 1-x;
                Marker best = null;
                for (Marker marker : visibleMarkers)
                    if (marker.person && marker.id != 0 && x >= marker.left && x <= marker.right
                            && y >= marker.top && y <= marker.bottom
                            && (best == null || marker.area() < best.area())) best = marker;
                if (best != null) enterName(best);
                view.performClick();
            }
            return true;
        });
        cameraView.addView(reticle, new FrameLayout.LayoutParams(-1, -1));
        layout.addView(cameraView, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1));

        status = new TextView(this);
        status.setTextColor(0xffdfebf5);
        status.setText("Запустите Bluetooth и выберите телефон в «Хоббика Скрин» на ноутбуке.");
        layout.addView(status);

        action = new Button(this);
        action.setAllCaps(false);
        action.setText("Начать Bluetooth");
        action.setOnClickListener(view -> {
            if (link == null) begin();
            else {
                getPreferences(MODE_PRIVATE).edit().remove("auto_mode").putBoolean("auto_transmit", false).apply();
                stop("Передача остановлена.");
            }
        });
        layout.addView(action);
        setContentView(layout);
    }

    private boolean markersCurrent() {
        return markerQuarters == frameQuarters && SystemClock.elapsedRealtime() - markerStamp < 1000;
    }

    private void enterName(Marker marker) {
        Link connection = link;
        EditText field = new EditText(this);
        field.setSingleLine(true);
        field.setHint("Имя");
        field.setFilters(new android.text.InputFilter[] {new android.text.InputFilter.LengthFilter(40)});
        if (!marker.label.matches("Человек(?: [0-9]+)?")) field.setText(marker.label);
        new AlertDialog.Builder(this).setTitle("Имя человека").setView(field)
                .setNegativeButton("Отмена", null)
                .setPositiveButton("Сохранить", (dialog, which) -> {
                    if (connection != null && connection == link && connection.recognition)
                        connection.names.offer(new Rename(marker.id, field.getText().toString().trim()));
                }).show();
        field.selectAll();
    }


    private void begin() {
        if (link != null) return;
        List<String> needed = new ArrayList<>();
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED)
            needed.add(Manifest.permission.CAMERA);
        if (Build.VERSION.SDK_INT >= 31
                && checkSelfPermission(Manifest.permission.BLUETOOTH_CONNECT) != PackageManager.PERMISSION_GRANTED)
            needed.add(Manifest.permission.BLUETOOTH_CONNECT);
        if (!needed.isEmpty()) {
            requestPermissions(needed.toArray(new String[0]), CAMERA_PERMISSIONS);
            return;
        }
        if (!surfaceReady || !foreground) {
            status.setText("Камера ещё запускается. Повторите через секунду.");
            return;
        }
        BluetoothManager manager = getSystemService(BluetoothManager.class);
        BluetoothAdapter adapter = manager != null ? manager.getAdapter() : null;
        if (adapter == null || !adapter.isEnabled()) {
            status.setText("Включите Bluetooth в настройках телефона.");
            return;
        }
        if (adapter.getBondedDevices().isEmpty()) {
            status.setText("Сначала сопрягите телефон с ноутбуком в настройках Bluetooth.");
            return;
        }
        try {
            link = new Link(adapter);
            lastImage = null;
            visibleMarkers = new Marker[0];
            markerStamp = 0;
            reticle.invalidate();
            if (sensors != null) {
                Sensor rotation = sensors.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR);
                if (rotation == null) rotation = sensors.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR);
                if (rotation != null) sensors.registerListener(this, rotation, SensorManager.SENSOR_DELAY_GAME);
            }
            startCamera();
            status.setText("Ожидаю подключения «Хоббика Скрин» на ноутбуке.");
            action.setText("Остановить передачу");
            link.start();
            getPreferences(MODE_PRIVATE).edit().putBoolean("auto_transmit", true)
                    .putString("auto_mode", "bluetooth").apply();
        } catch (RuntimeException | IOException error) {
            stop("Камера недоступна. Закройте другое приложение камеры и попробуйте снова.");
        }
    }

    @Override public void onRequestPermissionsResult(int request, String[] permissions, int[] results) {
        super.onRequestPermissionsResult(request, permissions, results);
        if (request != CAMERA_PERMISSIONS) return;
        if (results.length == 0) return;
        for (int result : results) {
            if (result != PackageManager.PERMISSION_GRANTED) {
                status.setText("Для передачи нужны разрешения камеры и устройств поблизости.");
                return;
            }
        }
        begin();
    }

    private void startCamera() throws IOException {
        int number = 0;
        Camera.CameraInfo info = new Camera.CameraInfo();
        for (int i = 0; i < Camera.getNumberOfCameras(); i++) {
            Camera.getCameraInfo(i, info);
            if (info.facing == Camera.CameraInfo.CAMERA_FACING_BACK) {
                number = i;
                break;
            }
        }
        Camera.getCameraInfo(number, info);
        camera = Camera.open(number);
        Camera.Parameters parameters = camera.getParameters();
        Camera.Size size = Collections.min(parameters.getSupportedPreviewSizes(),
                Comparator.comparingDouble(candidate -> Math.abs(candidate.width - 640)
                        + Math.abs(candidate.height - 480)
                        + (candidate.width * candidate.height > 400000 ? 1000 : 0)));
        parameters.setPreviewSize(size.width, size.height);
        parameters.setPreviewFormat(ImageFormat.NV21);
        List<String> focus = parameters.getSupportedFocusModes();
        if (focus != null && focus.contains(Camera.Parameters.FOCUS_MODE_CONTINUOUS_VIDEO))
            parameters.setFocusMode(Camera.Parameters.FOCUS_MODE_CONTINUOUS_VIDEO);
        camera.setParameters(parameters);
        sensorOrientation = info.orientation;
        previewWidth = size.width;
        previewHeight = size.height;
        frontFacing = info.facing == Camera.CameraInfo.CAMERA_FACING_FRONT;
        viewRotation = -1;
        orientPreview();
        camera.setPreviewDisplay(preview.getHolder());
        lastFrame = 0;
        camera.setPreviewCallback((data, cameraSource) -> {
            orientPreview();
            Link current = link;
            long time = SystemClock.elapsedRealtime();
            if (data != null && current != null && current.connection != null
                    && time - lastFrame >= current.interval - 9) {
                lastFrame = time;
                float[] orientation = attitude != null && time - attitudeTime <= 160 ? attitude : null;
                current.enqueue(new Frame(data.clone(), size.width, size.height, frameQuarters, time, orientation));

            }
        });
        camera.startPreview();
    }

    private void orientPreview() {
        if (camera == null) return;
        int display = getWindowManager().getDefaultDisplay().getRotation();
        if (display == viewRotation) return;
        int degrees = display == Surface.ROTATION_90 ? 90 : display == Surface.ROTATION_180 ? 180
                : display == Surface.ROTATION_270 ? 270 : 0;
        int rotation = (sensorOrientation + (frontFacing ? degrees : -degrees) + 360) % 360;
        camera.setDisplayOrientation(frontFacing ? (360 - rotation) % 360 : rotation);
        frameQuarters = rotation / 90;
        viewRotation = display;
        fitPreview();
        if (reticle != null) reticle.invalidate();
    }

    private void fitPreview() {
        if (previewWidth == 0 || cameraView.getWidth() == 0 || cameraView.getHeight() == 0) return;
        boolean portrait = frameQuarters % 2 == 1;
        int naturalWidth = portrait ? previewHeight : previewWidth;
        int naturalHeight = portrait ? previewWidth : previewHeight;
        float scale = Math.min((float) cameraView.getWidth() / naturalWidth,
                (float) cameraView.getHeight() / naturalHeight);
        int width = Math.round(scale * naturalWidth), height = Math.round(scale * naturalHeight);
        ViewGroup.LayoutParams previous = preview.getLayoutParams();
        if (previous.width == width && previous.height == height) return;
        preview.setLayoutParams(new FrameLayout.LayoutParams(width, height, Gravity.CENTER));
        reticle.setLayoutParams(new FrameLayout.LayoutParams(width, height, Gravity.CENTER));
    }

    @Override public void onConfigurationChanged(Configuration configuration) {
        super.onConfigurationChanged(configuration);
        orientPreview();
    }

    private void stop(String message) {
        Link current = link;
        link = null;
        if (current != null) {
            Preview paired = current.marked;
            boolean recent = paired != null && SystemClock.elapsedRealtime() - paired.stamp < 1050;
            Preview capture = recent ? paired : current.latest;
            if (capture != null) {
                Bitmap decoded = BitmapFactory.decodeByteArray(capture.jpeg, 0, capture.jpeg.length);
                if (decoded != null) {
                    Matrix rotation = new Matrix();
                    rotation.postRotate(capture.quarters * 90f);
                    lastImage = Bitmap.createBitmap(decoded, 0, 0, decoded.getWidth(), decoded.getHeight(),
                            rotation, true);
                    visibleMarkers = recent ? capture.markers : new Marker[0];
                }
            }
            current.shutdown();
        }
        if (sensors != null) sensors.unregisterListener(this);
        attitude = null;
        if (reticle != null) reticle.invalidate();
        releaseCamera();
        if (action != null) {
            action.setText("Начать Bluetooth");
            action.setEnabled(true);
        }
        if (status != null) status.setText(lastImage == null ? message : message + " Показан последний кадр.");
    }

    private void releaseCamera() {
        if (camera != null) {
            try {
                camera.setPreviewCallback(null);
                camera.stopPreview();
            } finally {
                camera.release();
                camera = null;
            }
        }
    }

    @Override public void surfaceCreated(SurfaceHolder holder) {
        surfaceReady = true;
        if (link != null && camera == null) {
            try {
                startCamera();
            } catch (IOException | RuntimeException error) {
                stop("Не удалось возобновить камеру после поворота.");
            }
        }
        startRememberedTransmission();
    }
    @Override public void surfaceChanged(SurfaceHolder holder, int format, int width, int height) {
        orientPreview();
    }
    @Override public void surfaceDestroyed(SurfaceHolder holder) {
        surfaceReady = false;
        releaseCamera();
    }

    private void startRememberedTransmission() {
        if (foreground && surfaceReady && link == null
                && getPreferences(MODE_PRIVATE).getBoolean("auto_transmit", false)
                && "bluetooth".equals(getPreferences(MODE_PRIVATE).getString("auto_mode", "bluetooth"))) begin();
    }

    @Override protected void onStart() {
        super.onStart();
        foreground = true;
        startRememberedTransmission();
    }

    @Override protected void onStop() {
        foreground = false;
        stop("Передача остановлена.");
        super.onStop();
    }

    @Override public void onSensorChanged(SensorEvent event) {
        float[] rotation = new float[4];
        SensorManager.getQuaternionFromVector(rotation, event.values);
        attitude = rotation;
        attitudeTime = event.timestamp / 1000000L;
    }

    @Override public void onAccuracyChanged(Sensor sensor, int accuracy) {}

    private static void close(Closeable socket) {
        if (socket != null) {
            try { socket.close(); } catch (IOException ignored) {}
        }
    }

    private static final class Frame {
        final byte[] nv21;
        final int width;
        final int height;
        final int quarters;
        final long time;
        final float[] attitude;
        Frame(byte[] nv21, int width, int height, int quarters, long time, float[] attitude) {
            this.nv21 = nv21;
            this.width = width;
            this.height = height;
            this.quarters = quarters;
            this.time = time;
            this.attitude = attitude;
        }
    }

    private static final class Marker {
        final int id;
        final boolean person;
        final float left, top, right, bottom;
        final String label;

        Marker(int id, boolean person, float left, float top, float right, float bottom, String label) {
            this.id = id; this.person = person; this.left = left; this.top = top;
            this.right = right; this.bottom = bottom; this.label = label;
        }
        float area() { return (right-left)*(bottom-top); }
    }

    private static final class Rename {
        final int id;
        final String name;
        Rename(int id, String name) { this.id = id; this.name = name; }
    }

    private static final class Preview {
        final byte[] jpeg;
        final long stamp;
        final int quarters;
        final Marker[] markers;
        Preview(byte[] jpeg, long stamp, int quarters, Marker[] markers) {
            this.jpeg = jpeg; this.stamp = stamp; this.quarters = quarters; this.markers = markers;
        }
    }


    private final class Link extends Thread {
        final BluetoothAdapter adapter;
        final ArrayBlockingQueue<Frame> frames = new ArrayBlockingQueue<>(1);
        final ArrayBlockingQueue<Rename> names = new ArrayBlockingQueue<>(8);
        volatile BluetoothSocket connection;
        volatile BluetoothServerSocket listening;
        volatile boolean running = true;
        volatile int interval = 67;
        volatile boolean recognition;
        final ArrayDeque<Preview> recentFrames = new ArrayDeque<>();
        volatile Preview latest;
        volatile Preview marked;

        Link(BluetoothAdapter adapter) { super("SurfaceInspect Bluetooth"); this.adapter = adapter; }

        void shutdown() {
            running = false;
            interrupt();
            close(connection);
            close(listening);
        }

        void enqueue(Frame frame) {
            if (!frames.offer(frame)) {
                frames.poll();
                frames.offer(frame);
            }
        }

        @Override public void run() {
            try (BluetoothServerSocket server = adapter.listenUsingRfcommWithServiceRecord("SurfaceInspect Camera", SERVICE)) {
                listening = server;
                while (running) {
                    try (BluetoothSocket client = server.accept()) {
                        if (!running || client.getRemoteDevice().getBondState() != BluetoothDevice.BOND_BONDED)
                            continue;
                        frames.clear();
                        names.clear();
                        recentFrames.clear();
                        marked = null;
                        connection = client;
                        report("Ноутбук подключён. Передаю видео по Bluetooth.");
                        send(client);
                    } catch (IOException disconnected) {
                        if (connection == null && running) throw disconnected;
                    } finally {
                        connection = null;
                        recognition = false;
                    }
                    if (running) report("Ожидаю повторное подключение ноутбука.");
                }
            } catch (IOException | SecurityException error) {
                if (running) runOnUiThread(() -> {
                    if (link == Link.this) MainActivity.this.stop(
                            "Не удалось открыть канал Bluetooth. Перезапустите передачу.");
                });
            } catch (InterruptedException stopped) {
                Thread.currentThread().interrupt();
            } finally {
                listening = null;
            }
        }

        void send(BluetoothSocket client) throws IOException, InterruptedException {
            InputStream in = client.getInputStream();
            long deadline = SystemClock.elapsedRealtime() + 900;
            while (running && in.available() < 4 && SystemClock.elapsedRealtime() < deadline)
                Thread.sleep(15);
            boolean telemetry = in.available() >= 4 && in.read() == 'S' && in.read() == 'I'
                    && in.read() == 'Q' && in.read() == '2';
            DataOutputStream out = new DataOutputStream(new BufferedOutputStream(client.getOutputStream(), 16384));
            ByteArrayOutputStream jpeg = new ByteArrayOutputStream(65536);
            byte[] message = new byte[5400];
            int bytesPending = 0, received = 0, lengthBytes = 0, length = 0;
            int quality = 48, byteBudget = 26000;
            double avgDelay = 60;
            interval = 67;
            while (running) {
                while (telemetry && in.available() > 0) {
                    int value = in.read();
                    if (value < 0) throw new IOException("Bluetooth closed");
                    if (bytesPending > 0) {
                        message[received++] = (byte)value;
                        if (--bytesPending == 0) reportMarkers(message, received);
                    } else if (lengthBytes > 0) {
                        length = (length << 8) | value;
                        if (--lengthBytes == 0 && length >= 10 && length <= message.length) {
                            bytesPending = length;
                            received = 0;
                        }
                    } else if (value == 251) {
                        recognition = true;
                    } else if (recognition && value == 242) {
                        lengthBytes = 2;
                        length = 0;
                    }
                }
                Rename rename;
                while (recognition && (rename = names.poll()) != null) {
                    byte[] utf = rename.name.getBytes(StandardCharsets.UTF_8);
                    if (utf.length > 160) continue;
                    out.writeInt(0x53434336);
                    out.writeInt(4 + utf.length);
                    out.writeByte(0);
                    out.writeInt(rename.id);
                    out.write(utf);
                    out.flush();
                }
                Frame frame = frames.poll(250, TimeUnit.MILLISECONDS);
                if (frame == null || SystemClock.elapsedRealtime() - frame.time > 220) continue;
                jpeg.reset();
                YuvImage image = new YuvImage(frame.nv21, ImageFormat.NV21, frame.width, frame.height, null);
                Rect picture = new Rect(0, 0, frame.width, frame.height);
                if (!image.compressToJpeg(picture, quality, jpeg)) continue;
                if (jpeg.size() > byteBudget && quality > 33) {
                    quality = Math.max(33, quality - 4);
                    if (jpeg.size() > byteBudget * 1.3) {
                        jpeg.reset();
                        if (!image.compressToJpeg(picture, quality, jpeg)) continue;
                    }
                }
                if (jpeg.size() > MAX_FRAME_SIZE) continue;
                long sentAt = SystemClock.elapsedRealtime();
                out.writeInt(recognition ? 0x53434d36 : telemetry ? 0x53434d32 : 0x53434d31);
                out.writeInt(jpeg.size());
                out.writeByte(frame.quarters);
                if (telemetry) {
                    out.writeLong(frame.time);
                    for (int i = 0; i < 4; i++) out.writeFloat(frame.attitude == null ? 0f : frame.attitude[i]);
                }
                jpeg.writeTo(out);
                out.flush();
                latest = new Preview(jpeg.toByteArray(), frame.time, frame.quarters, new Marker[0]);
                recentFrames.addLast(latest);
                if (recentFrames.size() > 24) recentFrames.removeFirst();
                long delay = SystemClock.elapsedRealtime() - sentAt;
                avgDelay = avgDelay * .82 + Math.min(delay, 400) * .18;
                if (delay > interval * 1.3) {
                    byteBudget = Math.max(14000, byteBudget - 1600);
                    quality = Math.max(33, quality - 2);
                } else if (avgDelay < 43) {
                    byteBudget = Math.min(30000, byteBudget + 300);
                    if (jpeg.size() < byteBudget * .84) quality = Math.min(55, quality + 1);
                }
                interval = (int) Math.max(67, Math.min(125, avgDelay * 1.12));
            }
        }

        void reportMarkers(byte[] payload, int size) throws IOException {
            DataInputStream input = new DataInputStream(new ByteArrayInputStream(payload, 0, size));
            long stamp = input.readLong();
            int quarters = input.readUnsignedByte();
            int count = input.readUnsignedByte();
            if (count > 28 || quarters > 3) return;
            Marker[] markers = new Marker[count];
            int people = 0;
            for (int i = 0; i < count; i++) {
                if (input.available() < 14) return;
                int id = input.readInt();
                boolean person = input.readUnsignedByte() != 0;
                float l = input.readUnsignedShort()/65535f, t = input.readUnsignedShort()/65535f;
                float r = input.readUnsignedShort()/65535f, b = input.readUnsignedShort()/65535f;
                int labelLength = input.readUnsignedByte();
                if (input.available() < labelLength) return;
                byte[] label = new byte[labelLength];
                input.readFully(label);
                markers[i] = new Marker(id, person, l, t, r, b, new String(label, StandardCharsets.UTF_8));
                if (person) people++;
            }
            String counts = "Люди " + people + "  ·  Объекты " + (count - people);
            for (Preview frame : recentFrames)
                if (frame.stamp == stamp && frame.quarters == quarters) {
                    marked = new Preview(frame.jpeg, stamp, quarters, markers);
                    break;
                }
            runOnUiThread(() -> {
                if (link != Link.this || !recognition || stamp < markerStamp) return;
                markerStamp = stamp;
                markerQuarters = quarters;
                visibleMarkers = markers;
                if (!counts.contentEquals(status.getText())) status.setText(counts);
                reticle.invalidate();
                reticle.postInvalidateDelayed(1010);
            });
        }


        void report(String text) {
            runOnUiThread(() -> {
                if (link == Link.this) status.setText(text);
            });
        }
    }
}
