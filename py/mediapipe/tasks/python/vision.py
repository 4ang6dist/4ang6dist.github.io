# -*- coding: utf-8 -*-
"""ブラウザ版 MediaPipe への橋渡し。rpc はブラウザ側（worker.js）が用意する、結果が出るまで待つ呼び出し"""
import json
import numpy as np


class RunningMode:
    IMAGE = "IMAGE"


class _Lm:
    __slots__ = ("x", "y", "z", "visibility", "presence")

    def __init__(self, d):
        self.x, self.y, self.z = d[0], d[1], d[2]
        self.visibility = d[3] if len(d) > 3 else 0.0
        self.presence = d[4] if len(d) > 4 else 0.0


class _Mask:
    def __init__(self, a):
        self._a = a

    def numpy_view(self):
        return self._a


class _Res:
    pass


def _rpc(kind, opts, image):
    import webbridge
    a = image.numpy_view()
    h, w = a.shape[:2]
    rgba = np.empty((h, w, 4), np.uint8)
    rgba[..., :3] = a[..., :3]
    rgba[..., 3] = 255
    return webbridge.call(kind, {"w": w, "h": h, "opts": opts}, rgba.tobytes())


class _Opts:
    def __init__(self, **kw):
        self.kw = {k: v for k, v in kw.items() if k not in ("base_options",) and isinstance(v, (int, float, bool, str))}


class PoseLandmarkerOptions(_Opts):
    pass


class FaceLandmarkerOptions(_Opts):
    pass


class ImageSegmenterOptions(_Opts):
    pass


def _lms(lst):
    return [[_Lm(p) for p in one] for one in (lst or [])]


class PoseLandmarker:
    def __init__(self, o):
        self.o = o.kw

    @classmethod
    def create_from_options(cls, o):
        return cls(o)

    def detect(self, image):
        meta, _ = _rpc("pose", self.o, image)
        r = _Res()
        r.pose_landmarks = _lms(meta.get("landmarks"))
        r.pose_world_landmarks = _lms(meta.get("world"))
        return r


class FaceLandmarker:
    def __init__(self, o):
        self.o = o.kw

    @classmethod
    def create_from_options(cls, o):
        return cls(o)

    def detect(self, image):
        meta, _ = _rpc("face", self.o, image)
        r = _Res()
        r.face_landmarks = _lms(meta.get("landmarks"))
        return r


class ImageSegmenter:
    def __init__(self, o):
        self.o = o.kw

    @classmethod
    def create_from_options(cls, o):
        return cls(o)

    def segment(self, image):
        meta, b = _rpc("segment", self.o, image)
        r = _Res()
        r.category_mask = _Mask(np.frombuffer(b, np.uint8).reshape(meta["h"], meta["w"]))
        return r
