"""Bluetooth Classic camera for the Android companion, using Windows pairing."""

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from queue import SimpleQueue
import select
import socket
import struct
from threading import Event, Thread
from time import monotonic
from uuid import UUID

import cv2
import numpy as np


SERVICE = UUID("4a8a9883-7299-4c89-82d8-04c0fd704838")
PACKET = struct.Struct("!4sIB")
ATTITUDE = struct.Struct("!Q4f")
UPGRADE = b"SIQ2"
TARGETS_CAPABILITY = b"\xfe"
SCENE_CAPABILITY = b"\xfd"
COVERAGE_CAPABILITY = b"\xfc"
ENTITIES_CAPABILITY = b"\xfb"
MAX_JPEG = 512 * 1024


class DeviceSearch(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("authenticated", wintypes.BOOL),
                ("remembered", wintypes.BOOL), ("unknown", wintypes.BOOL),
                ("connected", wintypes.BOOL), ("inquiry", wintypes.BOOL),
                ("timeout", wintypes.BYTE), ("radio", wintypes.HANDLE)]


class DeviceInfo(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("address", ctypes.c_uint64),
                ("device_class", wintypes.ULONG), ("connected", wintypes.BOOL),
                ("remembered", wintypes.BOOL), ("authenticated", wintypes.BOOL),
                ("last_seen", wintypes.WORD * 8), ("last_used", wintypes.WORD * 8),
                ("name", wintypes.WCHAR * 248)]


@dataclass(frozen=True)
class PairedDevice:
    name: str
    address: int
    phone: bool


def paired_devices():
    bluetooth = ctypes.WinDLL("bthprops.cpl", use_last_error=True)
    first = bluetooth.BluetoothFindFirstDevice
    first.argtypes = [ctypes.POINTER(DeviceSearch), ctypes.POINTER(DeviceInfo)]
    first.restype = wintypes.HANDLE
    following = bluetooth.BluetoothFindNextDevice
    following.argtypes = [wintypes.HANDLE, ctypes.POINTER(DeviceInfo)]
    following.restype = wintypes.BOOL
    close = bluetooth.BluetoothFindDeviceClose
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL
    search = DeviceSearch(ctypes.sizeof(DeviceSearch), 1, 1, 0, 1, 0, 0, None)
    item = DeviceInfo()
    item.size = ctypes.sizeof(item)
    handle = first(ctypes.byref(search), ctypes.byref(item))
    if not handle:
        code = ctypes.get_last_error()
        if code in (0, 259, 1168):
            return []
        raise ctypes.WinError(code)
    devices = {}
    try:
        while True:
            if item.address and (item.authenticated or item.remembered):
                name = item.name.strip() or f"Bluetooth …{item.address & 0xffff:04X}"
                major_class = (item.device_class >> 8) & 0x1F
                if major_class != 4:  # Audio/video accessories cannot run the companion.
                    devices[item.address] = PairedDevice(name, item.address, major_class == 2)
            item.size = ctypes.sizeof(item)
            if not following(handle, ctypes.byref(item)):
                break
    finally:
        close(handle)
    return sorted(devices.values(), key=lambda device: (not device.phone, device.name.casefold()))


def connect_service(sock, address, stop):
    winsock = ctypes.WinDLL("ws2_32")
    connect = winsock.connect
    connect.argtypes = [ctypes.c_size_t, ctypes.c_char_p, ctypes.c_int]
    connect.restype = ctypes.c_int
    winsock.WSAGetLastError.restype = ctypes.c_int
    # Native SOCKADDR_BTH is byte packed. Port zero tells Winsock to resolve the service UUID.
    endpoint = struct.pack("<HQ16sI", socket.AF_BLUETOOTH, address, SERVICE.bytes_le, 0)
    sock.setblocking(False)
    if connect(sock.fileno(), endpoint, len(endpoint)) != 0:
        status = winsock.WSAGetLastError()
        if status not in (10035, 10036, 10037):
            raise ctypes.WinError(status)
        deadline = monotonic() + 15
        while not stop.is_set() and monotonic() < deadline:
            _, writable, failed = select.select([], [sock], [sock], .25)
            if writable or failed:
                error = sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
                if error:
                    raise ctypes.WinError(error)
                if writable:
                    break
        else:
            raise TimeoutError
    sock.settimeout(.7)


def read_exact(stream, length, stop, deadline):
    data = bytearray()
    while len(data) < length:
        if stop.is_set() or monotonic() >= deadline:
            raise TimeoutError
        try:
            chunk = stream.recv(min(32768, length - len(data)))
        except socket.timeout:
            continue
        if not chunk:
            raise EOFError
        data.extend(chunk)
    return data


def frames_from(stream, stop):
    while not stop.is_set():
        deadline = monotonic() + 10
        magic, length, quarters = PACKET.unpack(read_exact(stream, PACKET.size, stop, deadline))
        if magic == b"SCC6" and 4 <= length <= 164 and quarters < 4:
            content = read_exact(stream, length, stop, deadline)
            try:
                name = content[4:].decode("utf-8")
            except UnicodeDecodeError:
                continue
            yield "name", struct.unpack_from("!I", content)[0], name
            continue
        if magic == b"SCC4" and length in (1, 5) and quarters < 4:
            action = read_exact(stream, length, stop, deadline)
            if action == b"\x02":
                yield ("start",)
            elif action == b"\x03":
                yield ("scene",)
            elif action == b"\x04":
                yield ("pause",)
            elif action == b"\x05":
                yield ("reset",)
            elif length == 5 and action[0] == 1:
                x, y = struct.unpack("!HH", action[1:])
                yield "select", quarters, x / 65535, y / 65535
            continue
        if magic not in (b"SCM1", b"SCM2", b"SCM3", b"SCM4", b"SCM5", b"SCM6") or not 0 < length <= MAX_JPEG or quarters >= 4:
            raise ValueError("Телефон передаёт видео в неизвестном формате.")
        orientation = None
        elapsed = 0
        if magic != b"SCM1":
            elapsed, *rotation = ATTITUDE.unpack(read_exact(stream, ATTITUDE.size, stop, deadline))
            magnitude = np.linalg.norm(rotation)
            if elapsed and .85 < magnitude < 1.15:
                orientation = elapsed / 1000, np.asarray(rotation) / magnitude
        jpeg = read_exact(stream, length, stop, deadline)
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        if quarters:
            frame = cv2.rotate(frame, (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180,
                                       cv2.ROTATE_90_COUNTERCLOCKWISE)[quarters - 1])
        layout = (elapsed, quarters) if magic in (b"SCM3", b"SCM4", b"SCM5", b"SCM6") else None
        protocol = {b"SCM4": 1, b"SCM5": 2, b"SCM6": 3}.get(magic, 0)
        yield frame, orientation, layout, protocol


def entity_message(layout, entities):
    ordered = sorted(entities, key=lambda e: (not e.person, -e.confidence))[:28]
    body = bytearray(struct.pack("!QBB", *layout, len(ordered)))
    for entity in ordered:
        label = entity.label[:48].encode("utf-8")
        coords = np.rint(np.clip(entity.box, 0, 1) * 65535).astype(int)
        body.extend(struct.pack("!IBHHHHB", max(0, entity.id), int(entity.person), *coords, len(label)))
        body.extend(label)
    return struct.pack("!BH", 242, len(body)) + body


def target_message(layout, width, height, points, numbers):
    elapsed, quarters = layout
    side = max(width, height)
    offset = np.array([(side-width)//2, (side-height)//2])
    size = np.array([width, height])
    body = bytearray(struct.pack("!QB", elapsed, quarters))
    for pixel, number in zip(points, numbers):
        if not number:
            continue
        coordinate = (pixel - offset) / size
        if np.any(coordinate < 0) or np.any(coordinate > 1):
            continue
        x, y = np.rint(coordinate * 65535).astype(int)
        body.extend(struct.pack("!BHH", int(abs(number)) | (64 if number > 0 else 0), x, y))
    return bytes((240, len(body))) + body


def scene_message(layout, width, height, points, numbers, contour, flags, hint, coverage=None):
    targets = target_message(layout, width, height, points, numbers)[2:]
    body = bytearray(targets[:9])
    body.extend((flags, (len(targets) - 9) // 5))
    body.extend(targets[9:])
    outline = () if contour is None else contour
    body.append(len(outline))
    offset = np.array([(max(width, height)-width)//2, (max(width, height)-height)//2])
    for x, y in np.rint(np.clip((np.asarray(outline).reshape(-1, 2) - offset) / (width, height),
                               0, 1) * 65535).astype(int):
        body.extend(struct.pack("!HH", x, y))
    if coverage is not None:
        body.extend(struct.pack("!HBB", *coverage))
    body.extend(hint[:170].encode("utf-8"))
    return struct.pack("!BH", 241, len(body)) + body


class BluetoothCamera:
    def __init__(self, device, wait_for_phone=True):
        self.device = device
        self.wait_for_phone = wait_for_phone
        self.latest = None
        self.latest_packet = None
        self.anchor_notice = None
        self.target_notice = None
        self.scene_notice = None
        self.coverage_notice = None
        self.entity_notice = None
        self.actions = SimpleQueue()
        self.stop = Event()
        self.failed = False
        self.reconnecting = False
        self.reason = ""
        self.worker = Thread(target=self.read, daemon=True)
        self.worker.start()

    def read(self):
        while not self.stop.is_set():
            try:
                self.receive()
                return
            except ValueError as error:
                self.reason = str(error)
                break
            except (OSError, EOFError, cv2.error) as error:
                if getattr(error, "winerror", None) in (10043, 10047):
                    self.reason = "В Windows недоступен Bluetooth Classic. Проверьте адаптер Bluetooth."
                    break
                if self.latest is None and not self.wait_for_phone:
                    break
                self.reconnecting = True
                self.reason = ("Связь прервалась. Переподключаю телефон…"
                               if self.latest is not None else "Жду «Камера · Хоббика Скрин» на телефоне…")
                self.target_notice = None
                self.scene_notice = None
                self.coverage_notice = None
                self.entity_notice = None
                if self.stop.wait(1.5 if self.latest is not None else 2.5):
                    return
        self.reconnecting = False
        if not self.stop.is_set():
            self.reason = self.reason or (
                "Связь с телефоном прервалась. Откройте приложение камеры и подключитесь снова."
                if self.latest is not None else
                "Телефон не ответил. Откройте «Камера · Хоббика Скрин» на Android и нажмите «Начать Bluetooth»."
            )
            self.failed = True

    def receive(self):
        with socket.socket(socket.AF_BLUETOOTH, socket.SOCK_STREAM, socket.BTPROTO_RFCOMM) as stream:
            connect_service(stream, self.device.address, self.stop)
            stream.sendall(UPGRADE + TARGETS_CAPABILITY + SCENE_CAPABILITY + COVERAGE_CAPABILITY + ENTITIES_CAPABILITY)
            sent_notice = self.anchor_notice
            sent_targets = None
            for packet in frames_from(stream, self.stop):
                if isinstance(packet[0], str):
                    self.actions.put(packet)
                    continue
                self.latest_packet = packet
                self.latest = packet[0]
                self.reconnecting = False
                self.reason = ""
                notice = self.anchor_notice
                if notice is not None and notice is not sent_notice:
                    stream.sendall(bytes((notice[0],)))
                    sent_notice = notice
                targets = (self.entity_notice if packet[3] == 3 else self.coverage_notice if packet[3] == 2 else self.scene_notice
                           if packet[3] else self.target_notice)
                if packet[2] is not None and targets is not None and targets is not sent_targets:
                    stream.sendall(targets)
                    sent_targets = targets

    def notify_anchor(self, number, stamp):
        self.anchor_notice = number, stamp

    def publish_targets(self, layout, width, height, pixels, numbers):
        self.target_notice = target_message(layout, width, height, pixels[:18], numbers[:18])

    def publish_scene(self, layout, width, height, pixels, numbers, contour, flags, hint, coverage):
        self.scene_notice = scene_message(layout, width, height, pixels, numbers, contour, flags & 7, hint)
        self.coverage_notice = scene_message(layout, width, height, pixels, numbers, contour, flags, hint, coverage)

    def publish_entities(self, layout, entities):
        self.entity_notice = entity_message(layout, entities)
