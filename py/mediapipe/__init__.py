# -*- coding: utf-8 -*-
"""Web 版の代わりの MediaPipe（2026-11-18）。
ブラウザの中の Python には MediaPipe が無いので、同じ版（1.0.1）のブラウザ版 MediaPipe に頼んで結果を受け取る。
portrait_classifier.py が使う範囲（Image・ImageFormat と、tasks.python.vision の 3 つのモデル）だけを用意する。"""
import numpy as np


class ImageFormat:
    SRGB = 1


class Image:
    def __init__(self, image_format=ImageFormat.SRGB, data=None):
        self._a = np.ascontiguousarray(data)

    def numpy_view(self):
        return self._a

    @property
    def width(self):
        return self._a.shape[1]

    @property
    def height(self):
        return self._a.shape[0]
