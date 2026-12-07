"""Camera-specific, confirmed references for stationary equipment."""

from collections import defaultdict
from contextlib import closing
import json
import sqlite3

import numpy as np

from local_settings import directory
from object_examples import crop_object
from recognition import Entity, overlap


class FixedObjects:
    def __init__(self, path=None):
        self.path = path or directory() / "fixed-objects.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS zones (id INTEGER PRIMARY KEY, camera TEXT, "
                       "label TEXT, box TEXT, features BLOB)")

    def save(self, camera, name, box, feature, zone=None):
        bounds = tuple(float(value) for value in np.clip(box, 0, 1))
        if not (bounds[2] > bounds[0] and bounds[3] > bounds[1]):
            raise ValueError("Выделите область оборудования.")
        payload = (name, json.dumps(bounds), feature.tobytes())
        with closing(sqlite3.connect(self.path)) as db, db:
            if zone is None:
                db.execute("INSERT INTO zones (camera,label,box,features) VALUES (?,?,?,?)", (camera, *payload))
            else:
                db.execute("UPDATE zones SET label=?, box=?, features=? WHERE id=? AND camera=?",
                           (*payload, zone, camera))

    def remove(self, camera, zone):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM zones WHERE id=? AND camera=?", (zone, camera))

    def read(self):
        result = defaultdict(list)
        with closing(sqlite3.connect(self.path)) as db:
            for zone, camera, label, box, features in db.execute(
                    "SELECT id,camera,label,box,features FROM zones ORDER BY id"):
                result[camera].append((zone, label, tuple(json.loads(box)), np.frombuffer(features, dtype="<f4")))
        return result


def recognize_fixed(frame, zones, entities, embedder, previous, stamp):
    people = [entity.box for entity in entities if entity.person]
    output = []
    for zone, label, box, reference in zones:
        try:
            vector = embedder.features(crop_object(frame, box, people))
            score = float(vector @ reference) if reference.shape == vector.shape else 0
        except ValueError:
            score = 0
        if score >= .84:
            output.append(Entity(100_000_000 + zone, False, label, score, box, stamp, fixed=zone))
        elif zone in previous and stamp - previous[zone].seen < 2.5:
            output.append(previous[zone])
    return {entity.fixed: entity for entity in output}


def merge_fixed(entities, fixed):
    return tuple(entity for entity in entities if entity.person or not any(
        overlap(np.asarray(entity.box), np.asarray(mark.box)) > .52
        for mark in fixed.values())) + tuple(fixed.values())
