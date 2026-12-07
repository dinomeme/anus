"""Small-person verification and camera-specific scan scheduling."""

from dataclasses import replace
import json
from time import monotonic

import numpy as np

from local_settings import atomic_write, directory
from recognition import overlap, shared_area

REGIONS = ((0., 0., .64, .66), (.36, 0., 1., .66),
           (0., .34, .64, 1.), (.36, .34, 1., 1.))


def inspect_region(detector, frame, index, threshold=.40):
    h, w = frame.shape[:2]
    l, t, r, b = REGIONS[index]
    left, top, right, bottom = (round(l*w), round(t*h), round(r*w), round(b*h))
    zoom = frame[top:bottom, left:right]
    if min(zoom.shape[:2]) < 64:
        return []
    people = []
    for item in detector.detect_objects(zoom, person_only=True, person_threshold=threshold):
        x1, y1, x2, y2 = item.box
        edge = ((l > 0 and x1 < .012) or (r < 1 and x2 > .988)
                or (t > 0 and y1 < .012) or (b < 1 and y2 > .988))
        if edge or (x2-x1)*(right-left) < 9 or (y2-y1)*(bottom-top) < 13:
            continue
        box = ((left+x1*(right-left))/w, (top+y1*(bottom-top))/h,
               (left+x2*(right-left))/w, (top+y2*(bottom-top))/h)
        people.append(replace(item, box=box))
    return people


def same_person(a, b):
    a, b = np.asarray(a), np.asarray(b)
    area = np.prod(a[2:]-a[:2]) / max(1e-8, np.prod(b[2:]-b[:2]))
    return overlap(a, b) >= .36 or (.47 < area < 2.15 and shared_area(a, b) >= .72)


def combine_people(found, fresh, recent=()):
    people = [hit for hit in found if hit.label == "person"]
    result = [hit for hit in found if hit.label != "person"]
    support = (*fresh, *recent)
    for hit in people:
        if .22 <= hit.confidence < .31 and any(detail.confidence >= .48 and same_person(hit.box, detail.box)
                                                for detail in support):
            hit = replace(hit, confidence=.32)
        if hit.confidence >= .24:
            result.append(hit)
    for detail in sorted(fresh, key=lambda item: item.confidence, reverse=True):
        if detail.confidence >= .65 and not any(hit.label == "person" and hit.confidence >= .31
                                               and same_person(hit.box, detail.box)
                                               for hit in result):
            result.append(detail)
    return result


class CameraProfiles:
    """Store only per-camera statistics, without frames or person descriptors."""

    def __init__(self, path=None):
        self.path = path or directory() / "workshop-people.json"
        self.changed = False
        self.last_save = monotonic()
        try:
            saved = json.loads(self.path.read_bytes())
        except (OSError, ValueError):
            saved = {}
        self.data = saved if isinstance(saved, dict) else {}

    def load_camera(self, key):
        row = self.data.get(key, {})
        if not isinstance(row, dict):
            return [0.] * 4
        weights = row.get("regions")
        if not isinstance(weights, list) or len(weights) != 4:
            return [0.] * 4
        return [float(weight) if isinstance(weight, (int, float)) and 0 <= weight <= 16 else 0.
                for weight in weights]

    def learn(self, key, weights, region, count):
        weights[region] = min(16., weights[region]*.93 + min(3, count))
        self.data[key] = {"regions": [round(w, 3) for w in weights]}
        self.changed = True

    def flush(self, force=False):
        if not self.changed or (not force and monotonic() - self.last_save < 20):
            return
        try:
            atomic_write(self.path, json.dumps(self.data).encode())
        except OSError:
            self.last_save = monotonic()
            return
        self.changed = False
        self.last_save = monotonic()


class WorkshopPeople:
    def __init__(self, key, profiles):
        self.key, self.profiles = key, profiles
        self.weights = profiles.load_camera(key)
        self.scan_times = [float("-inf")] * len(REGIONS)
        self.last_scan = float("-inf")
        self.last_industrial = float("-inf")
        self.industrial = ()
        self.saved_at = float("-inf")
        self.sweeps = 0
        self.recent = ()

    def scan(self, detector, frame, found, stamp):
        self.recent = tuple((when, hit) for when, hit in self.recent if stamp - when < 1.7)
        coverage = self.sweeps % 3 != 2
        weak = [hit for hit in found if hit.label == "person" and .17 <= hit.confidence < .50]

        def priority(index):
            if coverage:
                return -self.scan_times[index]
            l, t, r, b = REGIONS[index]
            candidates = sum(l < (hit.box[0]+hit.box[2])*.5 < r and t < (hit.box[1]+hit.box[3])*.5 < b
                             for hit in weak)
            return self.weights[index] + 2.5*min(3, candidates)

        index = max(range(len(REGIONS)), key=priority)
        details = inspect_region(detector, frame, index)
        self.scan_times[index] = self.last_scan = stamp
        self.sweeps += 1
        count = sum(hit.confidence >= .60 and any(
            person.label == "person" and person.confidence >= .62 and same_person(person.box, hit.box)
            for person in found) for hit in details)
        if count and stamp - self.saved_at >= 3:
            self.profiles.learn(self.key, self.weights, index, count)
            self.saved_at = stamp
        self.recent = (*self.recent, *((stamp, hit) for hit in details if hit.confidence >= .50))
        return details

    def combine(self, found, details, stamp):
        self.recent = tuple((when, hit) for when, hit in self.recent if stamp - when < 1.7)
        industrial = self.industrial if stamp - self.last_industrial < 1.4 else ()
        return combine_people(found, details, (*industrial, *(hit for _, hit in self.recent)))

    def confirm_with_industrial(self, people, stamp):
        self.industrial, self.last_industrial = people, stamp
