from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
from mediapipe.tasks.python import BaseOptions, vision
from mediapipe.tasks.python.vision import FaceLandmarksConnections as C

WEIGHTS = Path(__file__).resolve().parents[2] / "weights"
MIN_FACE_PX = 80
CROP_PAD = 0.8
EP_SIZE = 512
EP_MEAN = np.array([143.55267075, 132.96705975, 126.94924335], np.float32)
EP_STD = np.array([60.2625333, 60.32740275, 59.30988645], np.float32)
EP_SKIN, EP_TEETH = 1, 7
INNER_MOUTH = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]


def _ids(connections):
    return sorted({i for c in connections for i in (c.start, c.end)})


REGIONS = {
    "oval": _ids(C.FACE_LANDMARKS_FACE_OVAL),
    "left_eye": _ids(C.FACE_LANDMARKS_LEFT_EYE),
    "right_eye": _ids(C.FACE_LANDMARKS_RIGHT_EYE),
    "left_iris": _ids(C.FACE_LANDMARKS_LEFT_IRIS),
    "right_iris": _ids(C.FACE_LANDMARKS_RIGHT_IRIS),
    "left_brow": _ids(C.FACE_LANDMARKS_LEFT_EYEBROW),
    "right_brow": _ids(C.FACE_LANDMARKS_RIGHT_EYEBROW),
    "lips": _ids(C.FACE_LANDMARKS_LIPS),
}


NOSE_TIP = 1
HIDDEN_EYE_RATIO = 0.4


def visible_eyes(points):
    """Names of the eyes whose landmarks can be trusted. On a face turned far to the side the nose tip sits almost
    over the far eye, which is then hidden and its landmarks are guesses."""
    left, right = points[REGIONS["left_eye"]].mean(0), points[REGIONS["right_eye"]].mean(0)
    axis = (right - left) / max(float(np.linalg.norm(right - left)), 1e-6)
    to_left, to_right = (points[NOSE_TIP] - left) @ axis, (right - points[NOSE_TIP]) @ axis
    if to_left < HIDDEN_EYE_RATIO * to_right:
        return ["right"]
    if to_right < HIDDEN_EYE_RATIO * to_left:
        return ["left"]
    return ["left", "right"]


@dataclass
class FaceMasks:
    box: tuple
    skin: np.ndarray
    iris: np.ndarray
    sclera: np.ndarray
    teeth: np.ndarray


class FaceParser:
    def __init__(self, min_face_px=MIN_FACE_PX):
        self.min_face_px = min_face_px
        self.detector = cv2.FaceDetectorYN.create(str(WEIGHTS / "yunet.onnx"), "", (320, 320), 0.8)
        options = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(WEIGHTS / "face_landmarker.task")), num_faces=1)
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = 1
        session_options.inter_op_num_threads = 1
        self.segmenter = ort.InferenceSession(str(WEIGHTS / "easyportrait_fp_512.onnx"), session_options, providers=["CPUExecutionProvider"])

    def segment(self, crop_rgb8):
        bgr = cv2.resize(crop_rgb8[..., ::-1], (EP_SIZE, EP_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)
        x = ((bgr - EP_MEAN) / EP_STD).transpose(2, 0, 1)[None]
        labels = self.segmenter.run(None, {"image": x})[0].argmax(1)[0].astype(np.uint8)
        return cv2.resize(labels, (crop_rgb8.shape[1], crop_rgb8.shape[0]), interpolation=cv2.INTER_NEAREST)

    def detect(self, rgb8):
        h, w = rgb8.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(cv2.cvtColor(rgb8, cv2.COLOR_RGB2BGR))
        return [tuple(int(v) for v in f[:4]) for f in (faces if faces is not None else []) if f[2] >= self.min_face_px]

    def parse(self, rgb8, boxes=None):
        h, w = rgb8.shape[:2]
        results = []
        for x, y, fw, fh in self.detect(rgb8) if boxes is None else boxes:
            pad = int(max(fw, fh) * CROP_PAD)
            x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(w, x + fw + pad), min(h, y + fh + pad)
            crop = np.ascontiguousarray(rgb8[y0:y1, x0:x1])
            if crop.dtype != np.uint8:
                crop = (crop * 255).astype(np.uint8)
            found = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
            if not found.face_landmarks:
                continue
            pts = np.array([[p.x * crop.shape[1], p.y * crop.shape[0]] for p in found.face_landmarks[0]], np.float32)
            results.append(self._masks(crop, pts, (x0, y0, x1, y1), fw))
        return results

    def _masks(self, crop, pts, box, face_px):
        shape = crop.shape[:2]

        def hull(names):
            m = np.zeros(shape, np.uint8)
            for name in names:
                cv2.fillConvexPoly(m, cv2.convexHull(pts[REGIONS[name]].astype(np.int32)), 255)
            return m

        def poly(ids):
            m = np.zeros(shape, np.uint8)
            cv2.fillPoly(m, [pts[ids].astype(np.int32)], 255)
            return m

        sides = visible_eyes(pts)
        eyes = np.maximum.reduce([hull([f"{side}_eye"]) for side in sides])
        iris = cv2.bitwise_and(hull([f"{side}_iris" for side in sides]), eyes)
        sclera = cv2.subtract(eyes, iris)
        labels = self.segment(crop)
        oval = hull(["oval"])
        teeth = cv2.bitwise_and(poly(INNER_MOUTH), ((labels == EP_TEETH) * 255).astype(np.uint8))
        grow = max(3, face_px // 25)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow))
        exclude = cv2.dilate(hull(["left_eye", "right_eye", "left_brow", "right_brow", "lips"]), kernel, iterations=2)
        skin = cv2.bitwise_and(((labels == EP_SKIN) * 255).astype(np.uint8), cv2.dilate(oval, kernel))
        skin = cv2.subtract(cv2.erode(skin, kernel), exclude)
        skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, kernel)
        feather = int(np.clip(face_px / 15, 7, 15)) | 1
        soft = lambda m, k=feather: cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), k / 3)
        return FaceMasks(box=box, skin=soft(skin), iris=soft(iris, 3), sclera=soft(sclera, 3), teeth=soft(teeth, 3))
