"""Кадр desktop launcher and built-in camera capture."""

import ctypes
import logging
import sys
from threading import Event, Thread
import tkinter as tk
from tkinter import messagebox, ttk

import cv2

from bluetooth_phone import BluetoothCamera, paired_devices
from frame_ui import FrameWindow
from local_settings import directory, load_settings, save_settings
from ivms import IvmsCamera, choose_window, ivms_windows, valid_regions
from ivms_picker import IvmsPicker


from screen_theme import ACCENT, BACKGROUND, BORDER, INK as TEXT, MUTED, NAME, PANEL, set_button_styles
from stream_picker import edit_streams
from streams import StreamGrid, load_cameras


class Camera:
    def __init__(self, index):
        self.index = index
        self.latest = None
        self.stop = Event()
        self.failed = False
        self.worker = Thread(target=self.read, daemon=True)
        self.worker.start()

    def read(self):
        for backend, tune in ((cv2.CAP_DSHOW, True), (cv2.CAP_DSHOW, False),
                              (cv2.CAP_MSMF, True), (cv2.CAP_MSMF, False)):
            if self.stop.is_set():
                return
            capture = cv2.VideoCapture(self.index, backend)
            try:
                if not capture.isOpened():
                    continue
                if tune:
                    if backend == cv2.CAP_DSHOW:
                        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                    capture.set(cv2.CAP_PROP_FPS, 30)
                    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                misses = 0
                while not self.stop.is_set():
                    ok, frame = capture.read()
                    if ok and frame is not None:
                        misses = 0
                        self.latest = frame
                    else:
                        misses += 1
                        if misses == 6:
                            break
                        self.stop.wait(.02)
            except cv2.error:
                continue
            finally:
                capture.release()
        self.failed = not self.stop.is_set()


class App:
    def __init__(self, root):
        self.root = root
        root.title(NAME)
        root.geometry("760x292")
        root.minsize(690, 265)
        root.configure(bg=BACKGROUND)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.report_callback_exception = self.report_ui_error
        self.camera = None
        self.live_window = None
        self.settings = load_settings()
        self.notice = tk.StringVar(value="YOLO26n · распознавание на ноутбуке")
        source = self.settings.get("camera")
        index = source.get("index", 0) if isinstance(source, dict) else 0
        self.camera_index = tk.StringVar(value=str(index))
        self.style()
        self.layout()
        self.startup = root.after(150, self.launch_saved_camera)

    def report_ui_error(self, kind, error, trace):
        self.notice.set("Не удалось выполнить действие в программе.")
        try:
            path = directory()
            path.mkdir(parents=True, exist_ok=True)
            with (path / "ui-errors.log").open("a", encoding="utf-8") as stream:
                handler = logging.StreamHandler(stream)
                record = logging.LogRecord(__name__, logging.ERROR, __file__, 0,
                                           "Ошибка интерфейса", (), (kind, error, trace))
                handler.emit(record)
        except OSError:
            pass

    def style(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        self.font_family, self.theme_images = set_button_styles(self.root, style)
        style.configure("TRadiobutton", background=BACKGROUND, padding=(5, 3))
        style.configure("TSpinbox", fieldbackground=PANEL, foreground=TEXT, insertcolor=TEXT)
        style.configure("TEntry", fieldbackground=PANEL, foreground=TEXT, insertcolor=TEXT)
        style.configure("TCombobox", fieldbackground=PANEL, foreground=TEXT, arrowcolor=TEXT)
        style.map("TCombobox", fieldbackground=[("readonly", PANEL)], foreground=[("readonly", TEXT)])
        style.configure("Treeview", fieldbackground=PANEL, background=PANEL, foreground=TEXT,
                        rowheight=30, borderwidth=0)
        style.configure("Treeview.Heading", background="#eaeaeb", foreground=TEXT,
                        relief="flat", padding=(8, 6))
        style.map("Treeview", background=[("selected", "#fff1a8")], foreground=[("selected", TEXT)])

    def label(self, parent, text="", size=10, color=TEXT, bg=BACKGROUND, bold=False, **kw):
        family = getattr(self, "font_family", "Segoe UI")
        return tk.Label(parent, text=text, font=(family, size, "bold" if bold else "normal"),
                        fg=color, bg=bg, **kw)

    def layout(self):
        panel = tk.Frame(self.root, bg=BACKGROUND, padx=23, pady=22)
        panel.pack(fill="both", expand=True)
        self.label(panel, NAME, 29, bold=True).pack(anchor="w")
        self.label(panel, "Камеры и распознавание",
                   color=MUTED, wraplength=440, justify="left").pack(anchor="w", pady=(3, 16))
        sources = tk.Frame(panel, bg=BACKGROUND)
        sources.pack(fill="x")
        ttk.Button(sources, text="Камера ноутбука", command=self.open_scanner,
                   style="Accent.TButton").pack(side="left")
        ttk.Spinbox(sources, width=3, values=("0", "1", "2", "3", "4"),
                    textvariable=self.camera_index, state="readonly").pack(side="left", padx=(6, 12))
        ttk.Button(sources, text="Телефон · Bluetooth", command=self.open_phone).pack(side="left")
        ttk.Button(sources, text="iVMS‑4200", command=self.open_ivms).pack(side="left", padx=8)
        ttk.Button(sources, text="Прямые потоки", command=lambda: edit_streams(self)).pack(side="left")
        self.label(panel, textvariable=self.notice, color=MUTED, wraplength=450,
                   justify="left").pack(anchor="w", pady=(15, 0))

    def store_setting(self, key, value):
        self.settings[key] = value
        try:
            save_settings(self.settings)
        except OSError:
            self.notice.set("Не удалось сохранить настройку для следующего запуска")

    def stop_camera(self):
        if self.camera is not None:
            self.camera.stop.set()

    def open_scanner(self):
        index = int(self.camera_index.get())
        self.store_setting("camera", {"type": "local", "index": index})
        self.start_camera(lambda _: Camera(index))

    def start_camera(self, factory, phone=False, source_title=None):
        if self.live_window is not None:
            self.live_window.close()
        self.stop_camera()
        self.live_window = FrameWindow(self, factory, phone=phone, source_title=source_title)

    def launch_saved_camera(self):
        self.startup = None
        source = self.settings.get("camera", {"type": "local", "index": 0})
        if not isinstance(source, dict):
            return
        kind = source.get("type")
        if kind == "local":
            index = source.get("index", 0)
            if isinstance(index, int) and 0 <= index <= 4:
                self.start_camera(lambda _: Camera(index))
        elif kind == "bluetooth":
            try:
                device = next((device for device in paired_devices()
                               if device.address == source.get("address")), None)
            except OSError:
                device = None
            if device is None:
                self.notice.set("Включите Bluetooth и выберите телефон.")
                return
            self.start_camera(lambda _: BluetoothCamera(device, wait_for_phone=True), phone=True)
        elif kind == "ivms":
            self.start_ivms(self.settings.get("ivms_view"))
        elif kind == "rtsp":
            cameras = load_cameras()
            if cameras:
                self.start_streams(cameras)
            else:
                self.notice.set("Добавьте RTSP-адреса в «Прямые потоки».")
        elif kind == "ip":
            self.notice.set("Для телефона выберите Bluetooth или откройте iVMS‑4200.")

    def start_streams(self, cameras):
        self.start_camera(lambda _: StreamGrid(cameras), source_title="Прямые потоки")

    def start_ivms(self, view):
        if not isinstance(view, dict) or not valid_regions(view.get("regions")):
            self.open_ivms()
            return
        size = view.get("size")
        if (not isinstance(size, list) or len(size) != 2
                or not all(isinstance(n, int) and n >= 120 for n in size)):
            self.open_ivms()
            return
        self.start_camera(lambda _: IvmsCamera(view.get("title"), view["regions"], size),
                          source_title="Камеры iVMS‑4200")

    def open_ivms(self):
        saved = self.settings.get("ivms_view")
        windows = ivms_windows()
        source = choose_window(saved.get("title") if isinstance(saved, dict) else "iVMS-4200", windows)
        if source is None:
            messagebox.showinfo("Камеры iVMS‑4200",
                                "Откройте одно окно iVMS‑4200 и запустите нужные камеры в Main View.",
                                parent=self.root)
            return
        IvmsPicker(self, source, saved)

    def open_phone(self):
        dialog = tk.Toplevel(self.root, bg=BACKGROUND)
        dialog.title("Сопряжённый телефон")
        dialog.transient(self.root)
        dialog.resizable(False, False)
        dialog.grab_set()
        panel = tk.Frame(dialog, bg=BACKGROUND, padx=20, pady=17)
        panel.pack(fill="both", expand=True)
        self.label(panel, "Подключить сопряжённый телефон", size=16, bold=True).pack(anchor="w")
        self.label(panel, "На Android откройте «Камера · Хоббика Скрин» и нажмите «Начать Bluetooth».",
                   color=MUTED, wraplength=460, justify="left").pack(anchor="w", pady=(8, 10))
        field = ttk.Combobox(panel, state="readonly", width=48)
        field.pack(fill="x")
        hint = tk.StringVar()
        self.label(panel, textvariable=hint, size=9, color=MUTED, wraplength=460,
                   justify="left").pack(anchor="w", pady=(5, 10))
        devices = []

        def refresh():
            devices.clear()
            try:
                devices.extend(paired_devices())
                hint.set("" if devices else "Windows не видит сопряжённых телефонов. Проверьте Bluetooth и нажмите «Обновить».")
            except OSError:
                hint.set("Не удалось прочитать список Bluetooth. Проверьте, включён ли Bluetooth в Windows.")
            names = [device.name for device in devices]
            values = [f"{device.name} · {device.address & 0xffff:04X}"
                      if names.count(device.name) > 1 else device.name for device in devices]
            field.configure(values=values)
            if devices:
                field.current(0)
            else:
                field.set("")
            direct.configure(state="normal" if devices else "disabled")

        def connect(_=None):
            index = field.current()
            if index < 0:
                return
            device = devices[index]
            dialog.destroy()
            self.store_setting("camera", {"type": "bluetooth", "address": device.address})
            self.start_camera(lambda _: BluetoothCamera(device), phone=True)

        actions = tk.Frame(panel, bg=BACKGROUND)
        actions.pack(fill="x")
        direct = ttk.Button(actions, text="Подключить", command=connect, style="Accent.TButton")
        direct.pack(side="right")
        ttk.Button(actions, text="Обновить", command=refresh).pack(side="right", padx=6)
        dialog.bind("<Return>", connect)
        dialog.bind("<Escape>", lambda _: dialog.destroy())
        refresh()
        field.focus_set()

    def close(self):
        if self.startup is not None:
            self.root.after_cancel(self.startup)
        if self.live_window is not None:
            self.live_window.close()
        if self.camera is not None:
            self.camera.stop.set()
            self.camera.worker.join(timeout=0.35)
        self.root.destroy()


if __name__ == "__main__":
    if sys.platform == "win32":
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    cv2.setNumThreads(2)
    window = tk.Tk()
    App(window)
    window.mainloop()
