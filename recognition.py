"""Local object detection and short-term visual tracking for the live camera."""

from ast import literal_eval
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from scipy.optimize import linear_sum_assignment


LABELS = {
    "person": "Человек", "bicycle": "Велосипед", "car": "Машина", "motorcycle": "Мотоцикл",
    "airplane": "Самолёт", "bus": "Автобус", "train": "Поезд", "truck": "Грузовик", "boat": "Лодка",
    "traffic light": "Светофор", "fire hydrant": "Гидрант", "stop sign": "Знак «Стоп»",
    "parking meter": "Паркомат", "bench": "Скамейка", "bird": "Птица", "cat": "Кошка", "dog": "Собака",
    "horse": "Лошадь", "sheep": "Овца", "cow": "Корова", "elephant": "Слон", "bear": "Медведь",
    "zebra": "Зебра", "giraffe": "Жираф", "backpack": "Рюкзак", "umbrella": "Зонт", "handbag": "Сумка",
    "tie": "Галстук", "suitcase": "Чемодан", "frisbee": "Летающая тарелка", "skis": "Лыжи",
    "snowboard": "Сноуборд", "sports ball": "Мяч", "kite": "Воздушный змей",
    "baseball bat": "Бита", "baseball glove": "Бейсбольная перчатка", "skateboard": "Скейтборд",
    "surfboard": "Доска для сёрфинга", "tennis racket": "Ракетка", "bottle": "Бутылка",
    "wine glass": "Бокал", "cup": "Чашка", "fork": "Вилка", "knife": "Нож", "spoon": "Ложка",
    "bowl": "Миска", "banana": "Банан", "apple": "Яблоко", "sandwich": "Сэндвич", "orange": "Апельсин",
    "broccoli": "Брокколи", "carrot": "Морковь", "hot dog": "Хот-дог", "pizza": "Пицца",
    "donut": "Пончик", "cake": "Торт", "chair": "Стул", "couch": "Диван",
    "potted plant": "Растение", "bed": "Кровать", "dining table": "Стол", "toilet": "Унитаз",
    "tv": "Экран", "laptop": "Ноутбук", "mouse": "Мышь", "remote": "Пульт", "keyboard": "Клавиатура",
    "cell phone": "Телефон", "microwave": "Микроволновка", "oven": "Духовка", "toaster": "Тостер",
    "sink": "Раковина", "refrigerator": "Холодильник", "book": "Книга", "clock": "Часы", "vase": "Ваза",
    "scissors": "Ножницы", "teddy bear": "Плюшевый медведь", "hair drier": "Фен", "toothbrush": "Зубная щётка",
}


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple
    from_pose: bool = False
    caption: str = ""


@dataclass(frozen=True)
class Entity:
    id: int
    person: bool
    label: str
    confidence: float
    box: tuple
    seen: float
    named: bool = False
    fixed: int | None = None


class Detector:
    def __enter__(self):
        import mediapipe as mp

        models = Path(__file__).resolve().parent / "models"
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = 2
        settings.inter_op_num_threads = 1
        settings.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.model = ort.InferenceSession((models / "yolo26n.onnx").read_bytes(), settings,
                                          providers=["CPUExecutionProvider"])
        source = self.model.get_inputs()[0]
        self.input_name = source.name
        self.height, self.width = source.shape[2:]
        self.names = literal_eval(self.model.get_modelmeta().custom_metadata_map["names"])
        self.mp = mp
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=(models / "pose-landmarker-lite.task").read_bytes()),
            num_poses=6, min_pose_detection_confidence=.33, min_pose_presence_confidence=.45)
        self.pose = mp.tasks.vision.PoseLandmarker.create_from_options(options)
        self.last_pose = -1.
        return self

    def __exit__(self, *_):
        self.pose.close()

    def detect_objects(self, frame, person_only=False, person_threshold=.24):
        h, w = frame.shape[:2]
        scale = min(self.width / w, self.height / h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        left, top = (self.width - nw) // 2, (self.height - nh) // 2
        padded = np.full((self.height, self.width, 3), 114, dtype=np.uint8)
        padded[top:top+nh, left:left+nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        tensor = cv2.dnn.blobFromImage(padded, scalefactor=1/255, swapRB=True)
        rows = self.model.run(None, {self.input_name: tensor})[0][0]
        if rows.ndim != 2 or rows.shape[1] != 6:
            raise RuntimeError("Формат модели YOLO26n не соответствует сборке.")
        found = []
        for x1, y1, x2, y2, score, class_id in rows:
            label = self.names.get(int(class_id))
            if (label not in LABELS or (person_only and label != "person")
                    or score < (person_threshold if label == "person" else .33)):
                continue
            box = np.clip(((x1-left)/nw, (y1-top)/nh, (x2-left)/nw, (y2-top)/nh), 0, 1)
            if min(box[2:] - box[:2]) > .012:
                found.append(Detection(label, float(score), tuple(box)))
        return found

    def detect(self, frame, stamp=None, use_pose=True, person_threshold=.24):
        found = self.detect_objects(frame, person_threshold=person_threshold)
        if use_pose and (stamp is None or stamp - self.last_pose >= .32):
            if stamp is not None:
                self.last_pose = stamp
            image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                  data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            for landmarks in self.pose.detect(image).pose_landmarks:
                box = body_box(landmarks)
                if box is None:
                    continue
                candidate = np.asarray(box)
                match = next((i for i, item in enumerate(found) if item.label == "person"
                              and shared_area(np.asarray(item.box), candidate) > .60), None)
                if match is None:
                    found.append(Detection("person", .55, box, True))
                elif found[match].confidence < .34:
                    match_box = found[match].box
                    found[match] = Detection("person", .52, match_box, True)
        return found


def body_box(landmarks):
    visible = {i: point for i, point in enumerate(landmarks)
               if (point.visibility or 0) >= .46 and (point.presence or 0) >= .50
               and -.05 < point.x < 1.05 and -.05 < point.y < 1.05}
    head = [visible[i] for i in (0, 2, 5, 7, 8) if i in visible]
    shoulders = [visible[i] for i in (11, 12) if i in visible]
    lower = [visible[i] for i in (23, 24, 25, 26, 27, 28) if i in visible]
    if not head or not shoulders or not (len(shoulders) == 2 or lower):
        return None
    points = np.array([(p.x, p.y) for p in head + shoulders + lower])
    span = np.ptp(points, axis=0)
    if span[1] < .035:
        return None
    dx = max(.014, span[0] * .20)
    lo = points.min(0) - (dx, max(.015, span[1]*.14))
    hi = points.max(0) + (dx, max(.02, span[1]*(.13 if lower else .75)))
    return tuple(np.clip(np.r_[lo, hi], 0, 1))


def shared_area(a, b):
    inter = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return float(inter / max(1e-8, min(np.prod(a[2:] - a[:2]), np.prod(b[2:] - b[:2]))))


def overlap(a, b):
    common = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return float(common / max(1e-8, np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - common))


def clothing(frame, box):
    """Small color signature from the middle and lower parts of a person's box."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = np.rint(np.asarray(box) * (w, h, w, h)).astype(int)
    width, height = x2-x1, y2-y1
    crop = frame[y1:y2, x1+width//5:x2-width//5]
    if height < 24 or crop.shape[1] < 10:
        return None
    hsv = cv2.cvtColor(cv2.resize(crop, (28, 56)), cv2.COLOR_BGR2HSV)
    charts = []
    for patch in (hsv[15:32], hsv[32:47]):
        hist = cv2.calcHist([patch], [0, 1], None, [16, 5], [0, 180, 0, 256]).ravel()
        light = cv2.calcHist([patch], [2], None, [10], [0, 256]).ravel()
        charts.extend((hist * .40 / hist.sum(), light * .10 / light.sum()))
    return np.concatenate(charts)


def appearance(a, b):
    if a is None or b is None:
        return .37
    return float(np.sqrt(max(0, 1 - np.sqrt(a * b).sum())))


@dataclass
class Track:
    id: int
    label: str
    box: np.ndarray
    confidence: float
    stamp: float
    signature: np.ndarray | None
    velocity: np.ndarray
    name: str = ""
    uncertain: bool = False
    support: float = -1.
    template: tuple | None = None
    caption: str = ""
    observations: int = 1
    reviewed_caption: str = ""
    feature: np.ndarray | None = None
    feature_stamp: float = -1.
    save_name: bool = False
    manual_name: bool = False
    person_number: int = 0
    label_evidence: dict = field(default_factory=dict)

    def predicted(self, stamp):
        return self.box + self.velocity * min(.35, max(0., stamp - self.stamp))


class Tracker:
    def __init__(self, first_id=1):
        self.tracks = {}
        self.next_id = first_id

    def rename(self, number, name):
        track = self.tracks.get(number)
        if track is not None and track.label == "person":
            previous = track.name
            track.name = " ".join(name.split())[:40]
            track.manual_name = True
            track.save_name = bool(track.name)
            return previous, track
        return "", None

    def apply_review(self, number, caption, stamp):
        track = self.tracks.get(number)
        if track is None or track.label == "person" or stamp - track.stamp >= .42:
            return False
        track.reviewed_caption = caption
        return True

    def reorient(self):
        for track in self.tracks.values():
            track.velocity.fill(0)
            track.template = None
            track.support = -1

    def update(self, frame, detections, stamp, descriptors=None):
        descriptors = descriptors or {}
        expired = [key for key, track in self.tracks.items()
                   if stamp - track.stamp > (2.7 if track.label == "person" else .65)]
        for key in expired:
            del self.tracks[key]
        tracks = list(self.tracks.values())
        boxes = [np.asarray(found.box) for found in detections]
        h, w = frame.shape[:2]
        scale = min(1., 400 / max(h, w))
        gray = cv2.cvtColor(cv2.resize(frame, (max(1, round(w*scale)), max(1, round(h*scale)))),
                            cv2.COLOR_BGR2GRAY)
        signatures = [clothing(frame, found.box) if found.label == "person" else None for found in detections]
        costs = np.full((len(tracks), len(detections)), 100.)
        similarities = np.full_like(costs, 1.)
        for row, track in enumerate(tracks):
            predicted = track.predicted(stamp)
            extent = max(.11, np.linalg.norm(predicted[2:] - predicted[:2]))
            age = stamp - track.stamp
            for col, (found, box, signature) in enumerate(zip(detections, boxes, signatures)):
                is_person = track.label == "person"
                if (found.label == "person") != is_person:
                    continue
                shift = np.linalg.norm((box[:2] + box[2:] - predicted[:2] - predicted[2:]) * .5) / extent
                area_ratio = np.prod(box[2:] - box[:2]) / max(1e-8, np.prod(predicted[2:] - predicted[:2]))
                near = overlap(predicted, box)
                if found.from_pose:
                    near = max(near, shared_area(predicted, box) * .72)
                if shift > (.90 if age < .42 else 1.08) or not .32 < area_ratio < 3.1:
                    continue
                if is_person:
                    similarity = appearance(track.signature, signature)
                    descriptor = descriptors.get(col)
                    if track.feature is not None and descriptor is not None:
                        distance = 1 - float(track.feature @ descriptor)
                        if track.name and distance > .45 and (near < .82 or age > .40):
                            continue
                        similarity = .25 * similarity + .75 * distance
                    if (age > .55 and similarity > .46) or (track.name and similarity > .70 and near < .60):
                        continue
                    costs[row, col] = shift * .44 + (1-near) * .14 + similarity * .59
                    similarities[row, col] = similarity
                elif found.label == track.label or (found.caption and found.caption == track.caption) or near > .68:
                    if near >= .13 or shift < .3:
                        costs[row, col] = shift * .65 + (1-near) * .35 + .12 * (found.label != track.label)
        matched = set()
        assigned_tracks = set()
        suppressed = set()
        picked, assigned = linear_sum_assignment(costs)
        for row, col in zip(picked, assigned):
            value = costs[row, col]
            if value >= .80:
                continue
            track = tracks[row]
            neighbors = np.flatnonzero((costs[:, col] < value + .075) & (costs[:, col] < .80))
            uncertain = (track.label == "person" and len(neighbors) > 1
                         and any(tracks[j].name for j in neighbors)
                         and np.ptp(similarities[neighbors, col]) < .12)
            if uncertain:
                suppressed.add(col)
                for j in neighbors:
                    tracks[j].uncertain = True
                continue
            delta = max(.06, stamp - track.stamp)
            instant = (boxes[col] - track.box) / delta
            track.velocity = track.velocity * .55 + np.clip(instant, -1.5, 1.5) * .45
            track.box = boxes[col] * .83 + track.predicted(stamp) * .17
            signature = signatures[col]
            if signature is not None:
                if track.signature is None:
                    track.signature = signature
                elif similarities[row, col] < .63:
                    track.signature = track.signature * .87 + signature * .13
            track.stamp = stamp
            track.support = stamp
            track.confidence = detections[col].confidence
            track.caption = detections[col].caption or track.caption
            track.observations += 1
            track.uncertain = False
            if track.label == "person":
                track.template = torso_template(gray, track.box)
                if col in descriptors:
                    track.feature = descriptors[col]
                    track.feature_stamp = stamp
            else:
                update_object_label(track, detections[col])
            matched.add(col)
            assigned_tracks.add(track.id)
        confirmed = [box for col, box in enumerate(boxes) if detections[col].label == "person"]
        for track in tracks:
            if track.id in assigned_tracks or track.label != "person" or track.uncertain:
                continue
            if stamp-track.stamp < 2.15 and all(shared_area(track.box, box) < .55 for box in confirmed):
                recovered = locate_template(gray, track)
                if recovered is not None:
                    track.box = recovered
                    track.velocity *= .4
                    track.support = stamp
        for col, (found, box, signature) in enumerate(zip(detections, boxes, signatures)):
            if col in matched or col in suppressed:
                continue
            if found.label == "person" and found.confidence < .31:
                continue
            number = self.next_id
            self.next_id += 1
            track = Track(number, found.label, box, found.confidence, stamp, signature,
                          np.zeros(4), template=torso_template(gray, box)
                          if found.label == "person" else None, caption=found.caption,
                          feature=descriptors.get(col), feature_stamp=stamp if col in descriptors else -1.)
            if found.label != "person":
                update_object_label(track, found)
            self.tracks[number] = track
        anonymous = tuple(Entity(-1-col, True, "Человек", detections[col].confidence, tuple(boxes[col]), stamp)
                          for col in sorted(suppressed))
        return self.visible(stamp) + anonymous

    def visible(self, stamp):
        return tuple(Entity(track.id, track.label == "person",
                            (track.name or (f"Человек {track.person_number}" if track.person_number else "Человек"))
                            if track.label == "person" else
                            (track.caption or track.reviewed_caption or
                             (LABELS.get(track.label, "Предмет") if track.confidence >= .52
                              or max(track.label_evidence.values(), default=0) >= 1.0 else "Предмет")),
                            track.confidence, tuple(np.clip(track.box, 0, 1)), track.stamp, bool(track.name))
                     for track in self.tracks.values() if not track.uncertain
                     and stamp - max(track.support, track.stamp) < (.58 if track.label == "person" else .42))


def update_object_label(track, detection):
    evidence = {label: score * .74 for label, score in track.label_evidence.items() if score > .15}
    evidence[detection.label] = evidence.get(detection.label, 0) + detection.confidence
    track.label_evidence = evidence
    winner = max(evidence, key=evidence.get)
    if evidence[winner] >= evidence.get(track.label, 0) + .18:
        track.label = winner


def torso_template(gray, box):
    h, w = gray.shape
    x, y, r, b = box
    dx, dy = r-x, b-y
    inner = np.array([x+.18*dx, y+.19*dy, r-.18*dx, y+.62*dy])
    l, t, r, b = np.rint(np.clip(inner, 0, 1) * (w, h, w, h)).astype(int)
    patch = gray[t:b, l:r]
    if min(patch.shape) < 10 or np.std(patch) < 4:
        return None
    return patch.copy(), (l/w-x, t/h-y)


def locate_template(gray, track):
    if track.template is None:
        return None
    image, (dx, dy) = track.template
    h, w = gray.shape
    ph, pw = image.shape
    x, y = np.rint((track.box[:2] + (dx, dy)) * (w, h)).astype(int)
    margin = max(6, min(28, round(max(pw, ph)*.23)))
    l, t = max(0, x-margin), max(0, y-margin)
    clip = gray[t:min(h,y+ph+margin), l:min(w,x+pw+margin)]
    if clip.shape[0] < ph or clip.shape[1] < pw:
        return None
    _, score, _, (a, b) = cv2.minMaxLoc(cv2.matchTemplate(clip, image, cv2.TM_CCOEFF_NORMED))
    if score < .79 or cv2.absdiff(clip[b:b+ph, a:a+pw], image).mean() > 23:
        return None
    shift = ((l+a-x)/w, (t+b-y)/h)
    return np.clip(track.box + (*shift, *shift), 0, 1)
