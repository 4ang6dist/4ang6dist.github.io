# -*- coding: utf-8 -*-
"""Web 版の判定（簡易版：距離・向き）。viewer_server.py の judge_bytes（lite）と App.judge と同じ流れ。
※ 人物の確かめ（person_check：CLIP）は、まだ Web 版に入れていない"""
import json
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

import learned_np
import portrait_classifier as pc
import webbridge
from ultralytics import YOLO

_model = YOLO("yolo11s-pose.onnx", backend=webbridge.yolo)
_learned = learned_np.load(Path(__file__).resolve().parent / "learned.json")
pc._load_learned = lambda: _learned


def taken_at(full_raw) -> str:
    """写真に記録された撮影日時（viewer_server.py の taken_at と同じ）"""
    try:
        ex = full_raw.getexif().get_ifd(0x8769)
        dt = ex.get(36867) or ex.get(36868) or full_raw.getexif().get(306) or ""
        sub = str(ex.get(37521) or "").strip()
        return f"{dt}.{sub}" if dt and sub else str(dt)
    except Exception:
        return ""


def judge(data) -> str:
    data = data.to_bytes() if hasattr(data, "to_bytes") else bytes(data)
    with Image.open(BytesIO(data)) as raw:
        taken = taken_at(raw)
        full = ImageOps.exif_transpose(raw).convert("RGB")
    small = full.copy()
    small.thumbnail((pc.MAX_SIDE, pc.MAX_SIDE), Image.Resampling.LANCZOS)
    img = cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2BGR)
    v = pc.analyze(_model, img, 640)
    meas = dict(v.meas or {})
    meas.setdefault("rule_o", v.o)
    meas.setdefault("rule_d", v.d)
    o, d = pc.apply_learned(meas, v.o, v.d)
    why = list(meas.get("why") or [])
    if str(d) != v.d:
        why.append(f"{v.d} → {d}：これまでの正解から学習した判定で直した")
    return json.dumps({"ok": True, "lite": True, "rule_o": v.o, "rule_d": v.d, "o": str(o), "d": str(d), "cells": v.cells,
                       "why": why, "g": "", "taken": taken, "ov": meas.get("ov"),
                       "meas": {k: x for k, x in meas.items() if k != "ov"}}, ensure_ascii=False, default=float)
