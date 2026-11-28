# -*- coding: utf-8 -*-
"""Web 版：学習した補正（scikit-learn の HistGradientBoostingClassifier）を numpy だけで計算する。
ブラウザの中の scikit-learn は版が違い、そのままでは読めないため、木の形を JSON に書き出して同じ計算をする（tools/export_learned.py）"""
import json
import numpy as np


class Hgb:
    def __init__(self, d):
        self.classes_ = np.array(d["classes"], dtype=object)
        self.base = np.array(d["baseline"], float)
        self.trees = [[{k: np.array(v) for k, v in t.items()} for t in it] for it in d["trees"]]

    def _raw(self, x):
        raw = self.base.copy()
        for it in self.trees:
            for k, t in enumerate(it):
                i = 0
                while not t["leaf"][i]:
                    v = x[t["f"][i]]
                    if np.isnan(v):
                        i = t["l"][i] if t["ml"][i] else t["r"][i]
                    else:
                        i = t["l"][i] if v <= t["thr"][i] else t["r"][i]
                raw[k] += t["val"][i]
        return raw

    def predict_proba(self, X):
        out = []
        for x in np.asarray(X, float):
            r = self._raw(x)
            if len(r) == 1:
                p = 1 / (1 + np.exp(-r[0]))
                out.append([1 - p, p])
            else:
                e = np.exp(r - r.max())
                out.append(e / e.sum())
        return np.array(out)


def load(path):
    d = json.loads(open(path, encoding="utf-8").read())
    m = {"version": d.get("version")}
    for task, t in d["tasks"].items():
        m[task] = {"adopted": t["adopted"], "tau": t["tau"], "clf": Hgb(t)}
    return m
