"""Local image embeddings and user-confirmed object examples."""

from contextlib import closing
from pathlib import Path
import sqlite3

import cv2
import numpy as np

from local_settings import directory
from recognition import Detection, overlap, shared_area


class Embedder:
    def __enter__(self):
        import mediapipe as mp

        model = Path(__file__).resolve().parent / "models" / "mobilenet-v3-small.tflite"
        options = mp.tasks.vision.ImageEmbedderOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=model.read_bytes()), l2_normalize=True)
        self.mp = mp
        self.embedder = mp.tasks.vision.ImageEmbedder.create_from_options(options)
        return self

    def __exit__(self, *_):
        self.embedder.close()

    def features(self, crop):
        sample = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                              data=cv2.cvtColor(sample, cv2.COLOR_BGR2RGB))
        return np.asarray(self.embedder.embed(image).embeddings[0].embedding, dtype="<f4")


def crop_object(frame, box, people):
    h, w = frame.shape[:2]
    l, t, r, b = np.rint(np.clip(box, 0, 1) * (w, h, w, h)).astype(int)
    if min(r-l, b-t) < 24:
        raise ValueError("Выделите область предмета покрупнее.")
    crop = frame[t:b, l:r].copy()
    masked = np.zeros(crop.shape[:2], bool)
    for person in people:
        x1, y1, x2, y2 = np.rint(np.clip(person, 0, 1) * (w, h, w, h)).astype(int)
        x1, y1, x2, y2 = max(l,x1), max(t,y1), min(r,x2), min(b,y2)
        if x1 < x2 and y1 < y2:
            masked[y1-t:y2-t, x1-l:x2-l] = True
    if masked.mean() > .18:
        raise ValueError("Человек перекрывает выбранную область. Покажите предмет отдельно.")
    crop[masked] = 112
    return crop


class Examples:
    def __init__(self, path=None):
        self.path = path or directory() / "objects-v1.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("CREATE TABLE IF NOT EXISTS examples (label TEXT, key TEXT, features BLOB)")

    def add(self, label, feature):
        self.add_all(label, [feature])

    def add_all(self, label, features):
        key = label.casefold()
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.executemany("INSERT INTO examples VALUES (?, ?, ?)",
                             ((label, key, feature.tobytes()) for feature in features))
            conn.execute("DELETE FROM examples WHERE key=? AND rowid NOT IN "
                         "(SELECT rowid FROM examples WHERE key=? ORDER BY rowid DESC LIMIT 16)", (key, key))
            conn.execute("DELETE FROM examples WHERE rowid NOT IN "
                         "(SELECT rowid FROM examples ORDER BY rowid DESC LIMIT 256)")

    def read(self):
        with closing(sqlite3.connect(self.path)) as conn:
            return [(label, np.frombuffer(blob, dtype="<f4")) for label, blob in
                    conn.execute("SELECT label, features FROM examples ORDER BY rowid DESC")]


def identify(examples, vector, minimum=.85):
    summary = {}
    for label, reference in examples:
        if vector.shape != reference.shape:
            continue
        score = float(reference @ vector)
        key = label.casefold()
        if score > summary.get(key, (-1., ""))[0]:
            summary[key] = score, label
    ranked = sorted(summary.values(), reverse=True)
    if ranked and ranked[0][0] >= minimum and (len(ranked) == 1 or ranked[0][0]-ranked[1][0] >= .045):
        return ranked[0]
    return None


def proposals(frame):
    h, w = frame.shape[:2]
    scale = 320 / max(h, w)
    dw, dh = max(1, round(w*scale)), max(1, round(h*scale))
    gray = cv2.cvtColor(cv2.resize(frame, (dw, dh)), cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 48, 118)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        x,y,w,h = cv2.boundingRect(contour)
        if min(w,h) >= 22 and .018 < w*h/(dw*dh) < .62:
            boxes.append((x/dw, y/dh, (x+w)/dw, (y+h)/dh))
        if len(boxes) == 5:
            break
    return boxes


def apply_examples(frame, detections, examples, embedder):
    people = [np.asarray(d.box) for d in detections if d.label == "person"]
    found = []
    checked = 0
    for detection in detections:
        label, box = "", np.asarray(detection.box)
        if (checked < 10 and detection.label != "person"
                and not any(shared_area(box, p) > .55 for p in people)):
            checked += 1
            try:
                crop = crop_object(frame, box, people)
                result = identify(examples, embedder.features(crop))
                if result:
                    label = result[1]
            except ValueError:
                pass
        found.append(Detection(detection.label, detection.confidence, detection.box, detection.from_pose, label))
    for box in proposals(frame):
        shape = np.asarray(box)
        if any(shared_area(shape, p) > .15 for p in people) or any(
                overlap(shape, np.asarray(d.box)) > .30 for d in found):
            continue
        try:
            result = identify(examples, embedder.features(crop_object(frame, box, [])), minimum=.89)
        except ValueError:
            continue
        if result:
            confidence, label = result
            found.append(Detection(f"custom:{label.casefold()}", confidence, box, caption=label))
    return found
