"""Local capture of selected video tiles in the iVMS-4200 window."""

import ctypes
from ctypes import wintypes
from hashlib import sha256
from math import isfinite
from threading import Event, Thread
from time import monotonic

import cv2
import numpy as np
from windows_capture import WindowsCapture


class IvmsWindow:
    def __init__(self, handle, title):
        self.handle = handle
        self.title = title


def ivms_windows():
    api = ctypes.WinDLL("user32")
    enum_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    api.EnumWindows.argtypes = [enum_type, wintypes.LPARAM]
    api.IsWindowVisible.argtypes = [wintypes.HWND]
    api.IsIconic.argtypes = [wintypes.HWND]
    api.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    api.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
    api.GetWindow.restype = wintypes.HWND
    api.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    matches = []

    @enum_type
    def visit(handle, _):
        rect = wintypes.RECT()
        if (api.IsWindowVisible(handle) and not api.GetWindow(handle, 4)
                and api.GetWindowRect(handle, ctypes.byref(rect))
                and (api.IsIconic(handle)
                     or (rect.right-rect.left >= 480 and rect.bottom-rect.top >= 270))):
            title = ctypes.create_unicode_buffer(512)
            api.GetWindowTextW(handle, title, len(title))
            value = title.value
            if "ivms-4200" in value.casefold() and not value.casefold().endswith(".exe"):
                matches.append(IvmsWindow(handle, value))
        return True

    api.EnumWindows(visit, 0)
    return matches


def choose_window(title, windows):
    exact = [window for window in windows if window.title == title]
    if len(exact) == 1:
        return exact[0]
    if len(windows) == 1:
        return windows[0]
    return None


def valid_regions(rectangles):
    return (isinstance(rectangles, (list, tuple)) and 1 <= len(rectangles) <= 16
            and all(isinstance(r, (list, tuple)) and len(r) == 4
                    and all(isinstance(n, (int, float)) and isfinite(n) and 0 <= n <= 1 for n in r)
                    and r[2]-r[0] >= .035 and r[3]-r[1] >= .035 for r in rectangles))


def tile_mosaic(frame, regions):
    """Return cropped BGR tiles and their destinations in the preview."""
    h, w = frame.shape[:2]
    sources = []
    for region in regions:
        l, t, r, b = np.rint(np.asarray(region) * (w, h, w, h)).astype(int)
        sources.append(np.ascontiguousarray(frame[t:b, l:r, :3]))
    return mosaic_frames(sources)


def mosaic_frames(sources):
    if len(sources) == 1 and sources[0] is not None:
        return sources[0], ((sources[0], (0., 0., 1., 1.)),)
    columns = 2 if len(sources) <= 4 else 4
    rows = (len(sources)+columns-1) // columns
    panel_width, panel_height = 1040//columns, 560//rows
    out_width, out_height = panel_width * columns, panel_height * rows
    mosaic = np.full((out_height, out_width, 3), (24, 31, 39), dtype=np.uint8)
    tiles = []
    for index, source in enumerate(sources):
        sh, sw = source.shape[:2] if source is not None else (180, 320)
        scale = min((panel_width-12)/sw, (panel_height-27)/sh)
        ow, oh = max(1, round(sw*scale)), max(1, round(sh*scale))
        left = index % columns * panel_width + (panel_width-ow)//2
        top = index // columns * panel_height + 22 + (panel_height-27-oh)//2
        if source is not None:
            mosaic[top:top+oh, left:left+ow] = cv2.resize(source, (ow, oh))
        cv2.putText(mosaic, str(index+1), (index % columns * panel_width + 8, index // columns * panel_height + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, .52, (194, 212, 228), 1, cv2.LINE_AA)
        tiles.append((source, (left/out_width, top/out_height, (left+ow)/out_width, (top+oh)/out_height)))
    return mosaic, tuple(tiles)


class IvmsCamera:
    def __init__(self, title, regions=(), size=None, window=None):
        self.title, self.window = title, window
        self.regions, self.size = regions, size
        self.names = tuple(f"Камера iVMS {i}" for i in range(1, len(regions)+1))
        self.keys = tuple("ivms-" + sha256(repr((title, tuple(region))).encode()).hexdigest()[:16]
                          for region in regions)
        self.latest = self.latest_sample = None
        self.stop = Event()
        self.failed = False
        self.reconnecting = False
        self.reason = ""
        self.frames_received = 0
        self.last_frame_at = self.last_error = None
        self.worker = Thread(target=self.read, daemon=True)
        self.worker.start()

    def read(self):
        while not self.stop.is_set():
            window = self.window or choose_window(self.title, ivms_windows())
            self.window = None
            if window is None:
                self.reconnecting = True
                self.reason = "Откройте живой просмотр iVMS‑4200."
            else:
                try:
                    self.capture(window.handle)
                except (RuntimeError, OSError, ValueError) as error:
                    self.reason = f"Не удалось получить видео из окна iVMS‑4200. {error}"
                    self.reconnecting = True
            self.stop.wait(1.5)

    def capture(self, handle):
        capture = WindowsCapture(window_hwnd=handle, cursor_capture=False)
        arrived = Event()
        last = monotonic()
        started = last
        self.latest_sample = None

        @capture.event
        def on_frame_arrived(frame, control):
            nonlocal last
            now = monotonic()
            if self.stop.is_set():
                control.stop()
                return
            if now - last < .09:
                return
            last = now
            if frame.width < 120 or frame.height < 120:
                return
            if self.size and (abs(frame.width-self.size[0]) > 8 or abs(frame.height-self.size[1]) > 8):
                self.latest_sample = None
                self.reconnecting = True
                self.reason = "Размер окна iVMS изменился. Верните прежний размер или выберите области снова."
                return
            source = frame.frame_buffer
            if self.regions:
                mosaic, tiles = tile_mosaic(source, self.regions)
                self.latest_sample = mosaic, tiles
                self.latest = mosaic
            else:
                self.latest = np.ascontiguousarray(source[:, :, :3])
            self.frames_received += 1
            self.last_frame_at = now
            self.reconnecting = False
            self.reason = ""
            arrived.set()

        @capture.event
        def on_closed():
            self.latest_sample = None

        control = capture.start_free_threaded()
        try:
            while not self.stop.wait(.12) and not control.is_finished():
                now = monotonic()
                if not arrived.is_set() and now-started > 3 and not self.reason:
                    self.reconnecting = True
                    self.reason = "Разверните iVMS‑4200 и откройте живой просмотр."
                if arrived.is_set() and now-last > 2:
                    self.latest_sample = None
                    self.reconnecting = True
                    self.reason = "Жду обновления видео в iVMS‑4200."
        finally:
            if not control.is_finished():
                control.stop()
            control.wait()
        self.latest_sample = None
