"""Local person confirmation using the pinned Constructelligence ONNX export."""

import logging
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from recognition import Detection


class IndustrialPeople:
    def __init__(self):
        model = Path(__file__).with_name("models") / "buildvision-hazards-v0.3.onnx"
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = None
        try:
            session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
            if session.get_inputs()[0].shape != [1, 3, 640, 640] or session.get_outputs()[0].shape != [1, 18, 8400]:
                raise ValueError("Unexpected Constructelligence model layout")
            self.session = session
        except Exception:
            logging.getLogger(__name__).warning("Industrial model unavailable", exc_info=True)

    def detect(self, frame):
        h, w = frame.shape[:2]
        scale = 640 / max(w, h)
        width, height = max(1, round(w * scale)), max(1, round(h * scale))
        left, top = (640 - width) // 2, (640 - height) // 2
        canvas = np.full((640, 640, 3), 114, np.uint8)
        canvas[top:top+height, left:left+width] = cv2.resize(frame, (width, height))
        blob = cv2.dnn.blobFromImage(canvas, 1/255, swapRB=True)
        try:
            raw = self.session.run(None, {"images": blob})[0][0].T
        except Exception:
            logging.getLogger(__name__).warning("Industrial inference disabled", exc_info=True)
            self.session = None
            return ()
        people = raw[raw[:, 4] >= .60]
        centers, sizes = people[:, :2], people[:, 2:4]
        corners = centers - sizes * .5
        scores = people[:, 4].tolist()
        selected = cv2.dnn.NMSBoxes(np.c_[corners, sizes].tolist(), scores, .59, .47)
        offset = np.array([left, top, left, top])
        dimensions = np.array([width, height, width, height])
        return tuple(Detection(label="person", confidence=scores[i], box=tuple(np.clip(
            (np.r_[corners[i], corners[i]+sizes[i]]-offset) / dimensions, 0, 1)))
                     for i in np.asarray(selected, dtype=int).reshape(-1))
