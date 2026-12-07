"""Local person re-identification and user-confirmed names."""

from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from itertools import count
from pathlib import Path
import sqlite3

import cv2
import numpy as np
import onnxruntime as ort

from local_settings import directory
from recognition import shared_area


class PersonEncoder:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        model = Path(__file__).with_name("models") / "yolo26n-reid.onnx"
        self.session = ort.InferenceSession(model.read_bytes(), options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    def describe(self, frame, detections):
        people = [(i, np.asarray(d.box)) for i, d in enumerate(detections)
                  if d.label == "person" and d.confidence >= .40]
        h, w = frame.shape[:2]
        crops = {}
        for i, box in people[:12]:
            if any(i != j and shared_area(box, other) > .30 for j, other in people):
                continue
            l, t, r, b = np.rint(np.clip(box, 0, 1) * (w, h, w, h)).astype(int)
            if b-t >= 68 and r-l >= 34:
                crops[i] = cv2.resize(frame[t:b, l:r], (128, 224), interpolation=cv2.INTER_LINEAR)
        if not crops:
            return {}
        batch = cv2.dnn.blobFromImages(list(crops.values()), scalefactor=1/255, swapRB=True)
        features = self.session.run(None, {self.input: batch})[0].astype("<f4", copy=False)
        lengths = np.linalg.norm(features, axis=1)
        return {i: v / norm for i, v, norm in zip(crops, features, lengths) if norm > 0 and np.isfinite(norm)}


@dataclass
class SessionPerson:
    samples: list
    seen: float
    name: str = ""


class SessionPeople:
    """Keep temporary numbers across tracking gaps using local ReID features."""

    def __init__(self, numbers=None):
        self.people = {}
        self.votes = {}
        self.numbers = numbers if numbers is not None else count(1)

    def update(self, tracker, stamp):
        self.people = {number: person for number, person in self.people.items()
                       if stamp - person.seen <= 15 * 60}
        tracks = [track for track in tracker.tracks.values() if track.label == "person"
                  and not track.uncertain and stamp - track.stamp < .55]
        active = set()
        for track in tracks:
            number = track.person_number
            person = self.people.get(number)
            if person is None:
                track.person_number = 0
                continue
            active.add(number)
            person.seen = track.stamp
            if track.name or track.manual_name:
                person.name = track.name
            if track.feature_stamp == stamp and track.feature is not None:
                similarity = max(float(track.feature @ sample) for sample in person.samples)
                if .82 <= similarity < .985:
                    person.samples = [person.samples[0], *person.samples[1:][-2:], track.feature]

        available = {number: person for number, person in self.people.items()
                     if number not in active and stamp - person.seen >= .55}
        proposed = defaultdict(list)
        for track in tracks:
            if track.person_number or track.feature_stamp != stamp or track.feature is None:
                continue
            ranked = sorted(((max(float(track.feature @ sample) for sample in person.samples), number)
                             for number, person in available.items()), reverse=True)
            best, number = ranked[0] if ranked else (0., 0)
            runner_up = ranked[1][0] if len(ranked) > 1 else 0.
            if best >= .77 and best - runner_up >= .09:
                proposed[number].append(track)
            elif best < .68 and not any(
                    float(track.feature @ sample) >= .77
                    for current in active for sample in self.people[current].samples):
                proposed[0].append(track)
            else:
                self.votes.pop(track.id, None)

        for number, candidates in proposed.items():
            if number and len(candidates) > 1:
                for track in candidates:
                    self.votes.pop(track.id, None)
                continue
            for track in candidates:
                previous, count = self.votes.get(track.id, (-1, 0))
                count = count + 1 if number == previous else 1
                if count < 2 or track.observations < 2:
                    self.votes[track.id] = number, count
                    continue
                self.votes.pop(track.id, None)
                if number:
                    for previous_track in tracker.tracks.values():
                        if previous_track.person_number == number:
                            previous_track.person_number = 0
                    track.person_number = number
                    person = self.people[number]
                    person.seen = stamp
                    if not track.manual_name and not track.name:
                        track.name = person.name
                else:
                    track.person_number = next(self.numbers)
                    self.people[track.person_number] = SessionPerson([track.feature], stamp, track.name)
        self.votes = {key: value for key, value in self.votes.items() if key in tracker.tracks}


class PeopleMemory:
    def __init__(self, path=None):
        self.path = path or directory() / "people-v1.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS people (name TEXT, key TEXT, feature BLOB)")
            self.profiles = defaultdict(list)
            for name, key, feature in db.execute("SELECT name, key, feature FROM people ORDER BY rowid DESC"):
                vector = np.frombuffer(feature, dtype="<f4")
                if vector.shape == (512,):
                    self.profiles[key].append((name, vector))
        self.votes = {}

    def save(self, name, vector):
        key = name.casefold()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT INTO people VALUES (?, ?, ?)", (name, key, vector.tobytes()))
            db.execute("DELETE FROM people WHERE key=? AND rowid NOT IN "
                       "(SELECT rowid FROM people WHERE key=? ORDER BY rowid DESC LIMIT 8)", (key, key))
        self.profiles[key] = [(name, vector)] + self.profiles[key][:7]

    def forget(self, name):
        key = name.casefold()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM people WHERE key=?", (key,))
        self.profiles.pop(key, None)
        self.votes.clear()

    def match(self, vector):
        scores = sorted(max((float(vector @ sample), name) for name, sample in samples)
                        for samples in self.profiles.values() if samples)
        if not scores or scores[-1][0] < .78:
            return None
        if len(scores) > 1 and scores[-1][0] - scores[-2][0] < .09:
            return None
        return scores[-1][1]

    def update(self, tracker, stamp):
        tracks = [t for t in tracker.tracks.values() if t.label == "person" and not t.uncertain
                  and stamp - t.stamp < .55]
        occupied = {t.name.casefold() for t in tracks if t.name}
        proposals = defaultdict(list)
        for track in tracks:
            if track.feature_stamp != stamp or track.feature is None:
                continue
            if track.save_name:
                self.save(track.name, track.feature)
                track.save_name = False
            if not track.name and not track.manual_name and track.observations >= 2:
                name = self.match(track.feature)
                if name and name.casefold() not in occupied:
                    proposals[name.casefold()].append((name, track))
                    continue
            self.votes.pop(track.id, None)
        for options in proposals.values():
            if len(options) != 1:
                for _, track in options:
                    self.votes.pop(track.id, None)
                continue
            name, track = options[0]
            old_name, count = self.votes.get(track.id, ("", 0))
            count = count + 1 if old_name == name else 1
            if count >= 2:
                track.name = name
                self.votes.pop(track.id, None)
            else:
                self.votes[track.id] = name, count
        self.votes = {key: value for key, value in self.votes.items() if key in tracker.tracks}
