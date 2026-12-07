# -*- mode: python ; coding: utf-8 -*-

from importlib.util import find_spec
from pathlib import Path


project = Path(SPECPATH)
mediapipe = Path(find_spec("mediapipe").origin).parent

analysis = Analysis(
    [str(project / "app.py")],
    binaries=[(str(mediapipe / "tasks" / "c" / "libmediapipe.dll"), "mediapipe/tasks/c")],
    datas=[(str(project / "models" / name), "models")
           for name in ("yolo26n.onnx", "yolo26n-reid.onnx", "pose-landmarker-lite.task",
                        "mobilenet-v3-small.tflite", "buildvision-hazards-v0.3.onnx")]
          + [(str(project / "assets" / name), "assets") for name in ("Inter-Regular.ttf", "Inter-Bold.ttf")],
    hooksconfig={"matplotlib": {"backends": ["Agg"]}},
)

archive = PYZ(analysis.pure)
executable = EXE(
    archive,
    analysis.scripts,
    analysis.binaries,
    analysis.datas,
    [],
    name="HobbykaScreen",
    console=False,
)
