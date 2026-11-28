# -*- coding: utf-8 -*-
from . import vision  # noqa: F401


class BaseOptions:
    def __init__(self, model_asset_buffer=None, model_asset_path=None, **kw):
        pass   # モデルはブラウザ側で読む（種類はオプションの種類で決まる）
