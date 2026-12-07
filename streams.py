"""Independent RTSP receive paths and protected camera configuration."""

from threading import Event, Thread
from time import monotonic
from urllib.parse import urlsplit
from uuid import uuid4

import cv2

from ivms import mosaic_frames
from local_settings import directory, load_session, save_session


def camera_entry(name, address, key=None):
    name, address = " ".join(name.split())[:60], address.strip()
    parsed = urlsplit(address)
    if not name or parsed.scheme not in {"rtsp", "rtsps"} or not parsed.hostname or parsed.port == 0:
        raise ValueError("Укажите название и полный RTSP-адрес камеры.")
    if any(ch.isspace() for ch in address):
        raise ValueError("В RTSP-адресе не должно быть пробелов.")
    return {"name": name, "url": address, "id": key or uuid4().hex}


def load_cameras():
    data = load_session(directory() / "direct-cameras.bin") or {}
    entries = data.get("cameras", [])
    cameras = []
    if not isinstance(entries, list):
        return cameras
    for entry in entries[:16]:
        try:
            if all(isinstance(entry[key], str) and entry[key] for key in ("name", "url", "id")):
                cameras.append(camera_entry(entry["name"], entry["url"], entry["id"]))
        except (KeyError, TypeError, ValueError):
            continue
    return cameras


def save_cameras(cameras):
    save_session({"cameras": cameras}, directory() / "direct-cameras.bin")


class RtspFeed:
    def __init__(self, address, stop):
        self.address, self.stop = address, stop
        self.latest = None
        self.worker = Thread(target=self.run, daemon=True)
        self.worker.start()

    def run(self):
        params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 4500, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000]
        while not self.stop.is_set():
            capture = cv2.VideoCapture()
            try:
                if capture.open(self.address, cv2.CAP_FFMPEG, params):
                    last = 0.
                    while not self.stop.is_set():
                        ok, image = capture.read()
                        if not ok or image is None:
                            break
                        now = monotonic()
                        if now - last >= .075:
                            self.latest = image
                            last = now
            except cv2.error:
                pass
            finally:
                capture.release()
                self.latest = None
            self.stop.wait(2)


class StreamGrid:
    def __init__(self, cameras):
        self.stop = Event()
        self.names = tuple(camera["name"] for camera in cameras)
        self.keys = tuple(camera["id"] for camera in cameras)
        self.regions = self.keys
        self.latest = self.latest_sample = None
        self.failed = False
        self.reconnecting = True
        self.reason = "Ожидаю RTSP-потоки…"
        self.feeds = [RtspFeed(camera["url"], self.stop) for camera in cameras]
        self.worker = Thread(target=self.run, daemon=True)
        self.worker.start()

    def run(self):
        previous = ()
        while not self.stop.is_set():
            frames = tuple(feed.latest for feed in self.feeds)
            if len(previous) != len(frames) or any(a is not b for a, b in zip(frames, previous)):
                preview, tiles = mosaic_frames(frames)
                self.latest_sample = preview, tiles
                self.latest = preview
                online = sum(frame is not None for frame in frames)
                self.reconnecting = not online
                self.reason = f"Доступно камер: {online} из {len(self.feeds)}"
                previous = frames
            self.stop.wait(.055)
        for feed in self.feeds:
            feed.worker.join(.25)
