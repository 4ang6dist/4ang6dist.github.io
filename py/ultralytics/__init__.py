# -*- coding: utf-8 -*-
"""Web 版の代わりの YOLO（2026-11-18）。
ブラウザの中の Python には Ultralytics が無いので、同じ ONNX のモデルを OpenCV の dnn で動かし、
前処理（縦横比を保った縮小・灰色の余白）と後処理（重なりの整理・元の大きさへの戻し）を Ultralytics 8.4 と同じにする。
portrait_classifier.py が使う範囲（predict(...)[0] の boxes.xyxy / boxes.conf / keypoints.data）だけを用意する。"""
import cv2
import numpy as np

STRIDE = 32
IOU = 0.7
MAX_DET = 300
MAX_NMS = 30000


class _Arr:
    """Ultralytics の結果の .cpu().numpy() の形に合わせる"""
    def __init__(self, a):
        self.a = a

    def cpu(self):
        return self

    def numpy(self):
        return self.a

    def __getitem__(self, i):
        return _Arr(self.a[i])

    def __len__(self):
        return len(self.a)

    def __float__(self):
        return float(self.a.reshape(-1)[0])


class _Box:
    def __init__(self, xyxy, conf):
        self.xyxy = _Arr(xyxy[None])
        self.conf = _Arr(np.array([conf], np.float32))


class _Boxes:
    def __init__(self, xyxy, conf):
        self.xyxy, self.conf = _Arr(xyxy), _Arr(conf)

    def __len__(self):
        return len(self.xyxy.a)

    def __iter__(self):
        return (_Box(b, c) for b, c in zip(self.xyxy.a, self.conf.a))


class _Kps:
    def __init__(self, data):
        self.data = _Arr(data)


class _Result:
    def __init__(self, xyxy, conf, kps):
        self.boxes = _Boxes(xyxy, conf)
        self.keypoints = _Kps(kps)


def _letterbox(img, imgsz):
    h, w = img.shape[:2]
    r = min(imgsz / h, imgsz / w)
    nw, nh = round(w * r), round(h * r)
    dw, dh = (imgsz - nw) % STRIDE / 2, (imgsz - nh) % STRIDE / 2
    if (w, h) != (nw, nh):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    return cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))


def _nms(boxes, scores, thr):
    """torchvision.ops.nms と同じ（確信度の高い順に、重なりが thr を超えるものを外す）"""
    order = np.argsort(-scores, kind="stable")
    x1, y1, x2, y2 = boxes.T
    area = (x2 - x1) * (y2 - y1)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        iw = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        ih = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = iw * ih
        iou = inter / (area[i] + area[rest] - inter)
        order = rest[iou <= thr]
    return np.array(keep, int)


class YOLO:
    def __init__(self, path, task="pose", backend=None):
        self.path = str(path)
        self.run = backend   # 推論だけ別のもの（ブラウザの GPU など）でする時の関数：run(入力) → 出力
        if backend is None:
            with open(self.path, "rb") as f:   # 日本語のパス対策：中身を渡す
                self.net = cv2.dnn.readNetFromONNX(np.frombuffer(f.read(), np.uint8))

    def _infer(self, blob):
        if self.run is not None:
            return self.run(blob)
        self.net.setInput(blob)
        return self.net.forward()

    def predict(self, img, imgsz=640, conf=0.25, **kw):
        imgsz = int(np.ceil(imgsz / STRIDE) * STRIDE)
        lb = _letterbox(img, imgsz)
        blob = np.ascontiguousarray(lb[:, :, ::-1].transpose(2, 0, 1))[None].astype(np.float32) / 255.0
        p = np.asarray(self._infer(blob))[0].T          # (候補, 4+1+51)
        p = p[p[:, 4] > conf]
        if len(p):
            xy, wh = p[:, :2], p[:, 2:4] / 2
            p = p.copy()
            p[:, :4] = np.concatenate([xy - wh, xy + wh], 1)
            p = p[np.argsort(-p[:, 4], kind="stable")[:MAX_NMS]]
            p = p[_nms(p[:, :4], p[:, 4], IOU)[:MAX_DET]]
        H, W = img.shape[:2]
        h1, w1 = lb.shape[:2]
        g = min(h1 / H, w1 / W)
        px, py = round((w1 - round(W * g)) / 2 - 0.1), round((h1 - round(H * g)) / 2 - 0.1)
        box = p[:, :4].astype(np.float32).copy()
        box[:, [0, 2]] = np.clip((box[:, [0, 2]] - px) / g, 0, W)
        box[:, [1, 3]] = np.clip((box[:, [1, 3]] - py) / g, 0, H)
        kps = p[:, 5:].reshape(-1, 17, 3).astype(np.float32).copy()
        kps[..., 0] = np.clip((kps[..., 0] - px) / g, 0, W)
        kps[..., 1] = np.clip((kps[..., 1] - py) / g, 0, H)
        return [_Result(box, p[:, 4].astype(np.float32), kps)]
