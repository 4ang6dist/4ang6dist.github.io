#!/usr/bin/env python3
"""
ポートレート写真 一括判定ツール
  - 人物の向き（前 / 後 / 右 / 左）
  - 撮影距離（顎上 / 鎖骨上 / 胸上 / 膝上 / 全身 / 風景）
を判定し、サムネイル付きの HTML レポート（集計表・絞り込み・正解付け機能付き）と
result.json（Lightroom 連携・学習用のデータ）に書き出す。

使い方:
    python portrait_classifier.py <画像フォルダ> [--recursive] [--open]
    python portrait_classifier.py <画像フォルダ> --serve   （正解付けモード）

・完全ローカル動作（初回のみ yolo11s-pose.pt を自動ダウンロード。以後オフライン可）
・画像は AI 処理前に長辺 1024px 以下へ縮小
・CPU のみで動作（YOLOv8n-pose + OpenCV Haar Cascade）

【左右の定義】
  キーポイント名は COCO 準拠で「被写体本人から見た左右」。
  仕様どおり「左耳・左目が見えて右側が見えない」= 左 とする。
  このとき顔（鼻）は画像の左側を向いている（＝撮影者から見て左向き）。
"""

import argparse
import base64
import html
import json
import os
import sys
import threading
import time
from datetime import datetime
from urllib.parse import quote
from itertools import combinations
from typing import NamedTuple, Optional
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
os.environ.setdefault("YOLO_AUTOINSTALL", "False")   # 足りない部品を勝手にダウンロードしない
from ultralytics import YOLO

# ---------------------------------------------------------------- 設定値
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MAX_SIDE = 1024          # AI 処理前の最大長辺(px)
THUMB_H = 240            # レポートに埋め込むサムネイルの高さ(px)
PERSON_CONF = 0.25       # 人物検出の信頼度しきい値
KP_CONF = 0.5            # キーポイントを「検出あり」とみなす信頼度
BACK_FACE_CONF = 0.5     # 目・鼻がすべてこれ未満なら後ろ向き
NO_HEAD_CONF = 0.3       # 顔パーツも肩もこれ未満なら「頭部がフレーム外」
FRONT_EYE_CONF = 0.7     # 両目がこれ以上なら目と鼻の位置関係で向きを判定
FRONT_YAW_TH = 0.17      # 鼻のずれ（両目の中点から / 両目間距離）がこれ未満なら正面
SIDE_SCORE_TH = 0.6      # 左右パーツ信頼度差がこれ以上なら横向き
EAR_GAP_TH = 1.35        # 片耳のみ見える時、耳〜同じ側の目の距離 / 両目間距離がこれ以上なら横向き
EAR_YAW_TH = 0.15        # その際に必要な鼻のずれ（同じ向き）
SH_CROSS_TH = 1.0        # 肩の左右反転量（顔縦幅比）がこれを超えたら後ろ向き
NARROW_SH = 0.9         # 肩幅が顔縦幅のこの倍未満なら体が横向き（顔が正面でも横向き扱い）

# 顔縦幅（額〜顎）の推定係数：各キーポイント間距離 × 係数
K_FACE_SPAN = 1.2        # 耳を含む顔パーツ間の最大距離（耳-耳 ≒14cm, 耳-鼻 ≒11cm）
ANKLE_IN_CONF = float(os.environ.get("PJ_ANKLE_IN", "0.7"))     # 足首がこれ以上なら「足元まで写っている」
ANKLE_OUT_CONF = float(os.environ.get("PJ_ANKLE_OUT", "0.3"))    # 両足首がこれ未満なら「足元は写っていない」
KNEE_BELOW_MARGIN = 0.2  # 足首が写っていなくても、画面の下端が膝よりこれ（肩→腰＝1）より下なら全身のまま（2026-10-15 ユーザー判断）
HEADLESS_ORIENT = "後"    # 頭が画面外の下半身カットの向き（骨格から前後を判別できないので初期値）
HEADLESS_DIST = "判定不可"  # 同・距離（v2：頭が無く大きさを測れないので星を付けない。旧版は 1.5膝上）
CHEST_MAX_CUT = 0.85     # 膝上と判定しても、画面の下端が肩→腰のこの割合より上なら胸上
CLAV_MAX_CUT = 0.30      # 胸上と判定しても、画面の下端が肩→腰のこの割合より上（肩のすぐ下）なら鎖骨上
# v2：膝上と判定しても、膝が画面に写っていなければ胸上（腰や太ももの上で切れた立ち姿）。
# 座って膝が写っている写真は膝上のまま（ユーザーの基準＝画面の下端で体のどこまで写っているか）
KNEE_OUT_MAX_CUT = 1.5   # 画面の下端がこれより上（肩→腰=1、膝≒2）のときだけ判定する（膝の近くまで写る立ち姿は膝上のまま）
KNEE_OUT_MARGIN = 0.2    # 膝の推定位置が画面の下端のこの長さ手前より下なら「膝は写っていない」
SEATED_KNEE = 1.5        # v2：肩→膝がこれ未満（肩→腰=1。立っていれば約1.7〜1.8）なら座っている
SEATED_KNEE_VIS = float(os.environ.get("PJ_SEATED_KNEE_VIS", "0.5"))   # 座りの決まりは、膝がこの確信度以上で画面の中に写っている時だけ（2026-10-16：立ち姿で膝の推定がずれて座りと誤認したため）
SEATED_MIN_CELLS = 1.3   # v2：座っていて顔がこのマス数以上なら膝上ではなく胸上
HEAD_SEG_MODE = os.environ.get("PJ_HEAD_SEG", "fb")   # v2：頭を直接測る（"max"＝縦横の大きい方、"v"＝縦だけ、"fb"＝両目が見えない時だけ縦横の大きい方、""＝使わない）
SEG_DISAGREE = float(os.environ.get("PJ_SEG_DISAGREE", "0"))   # v2：推定÷直接測った高さ がこれを超えたら直接測った値を使う（0＝使わない）
HEAD_OUT_TOP = 0.02      # v2：推定した頭の範囲が画面の上下にこの割合よりはみ出したら、見えている部分で数える
SKIN_CHIN = float(os.environ.get("PJ_SKIN_CHIN", "0.40"))         # v2：顔の肌が画面のこの割合以上なら顎上（2026-10-15 0.25→0.40：襟元まで写るアップは鎖骨上）
SKIN_CLAV = float(os.environ.get("PJ_SKIN_CLAV", "0.18"))         # v2：この割合以上なら少なくとも鎖骨上（0.15 では胸上を巻き込んだ）
SKIN_CHECK_MIN_CELLS = 1.0  # v2：顔の肌の割合を調べるのは、頭が1マス以上の写真だけ（遠い写真は調べない＝速さのため）
EYES_NOT_BACK = os.environ.get("PJ_EYES_NOT_BACK", "0") == "1"   # v2：両目と鼻が見えれば「後」にしない（試したが悪化したので無効）
EYES_NOT_BACK_CONF = 0.6
NO_SH_FLIP_CONF = 0.5     # 肩がほとんど写っていない（両肩の確かさがこれ未満）時は、3 次元の角度で左右を反対にしない（YOLO のまま）
                          # （2026-11-28 0195：顔の超アップで YOLO は右（正しい）、MediaPipe の角度で左にしていた。
                          #   答えの写真で、肩が写っていない時に左右を反対にした 2 枚はどちらも YOLO が正しかった。肩が写っていれば角度は 26 対 7 で当たる）
BIG_FACE_NOT_BACK = 0.20   # 「後」でも、顔の点のモデルが大きな顔（写真の長辺の 20% 以上）を見つけたら、3 次元の角度で前・左・右を決め直す
UPSIDE_FACE = os.environ.get("PJ_UPSIDE_FACE", "1") == "1"   # 決め直しても「後」のままで、その顔が逆さま（頭頂が下）なら、体の角度を使わず顔の点だけで決める（体のモデルは逆さまの人を後ろ姿と読み違える。2026-12-30）
UPSIDE_FRONT = (0.3, 0.7)   # 逆さまの顔で「前」とする鼻先の位置（顔の幅の中の割合。0＝画面の左端）。答えが前の写真は 0.325・0.489・0.66、右の写真は 0.99
UPSIDE_FACE_DEG = 135.0  # 顎 → 頭頂の向きが真上からこれ以上回っていれば逆さま（180 が真っ逆さま）
                           # （2026-11-28 0221：仰向け＋手前の手で YOLO の目・鼻が弱く「後」になった。答えの写真 101 枚で正しい「後」は 1 枚も変わらない）
LOW_CONF = 0.15         # v2：人が見つからない時、この確信度まで下げて探す
LOW_MIN_KP = 12          # v2：その時は、はっきり見える骨格の点がこの数以上ある人だけ採用
CLOSEUP_SKIN_RATIO = 0.10 # v2：人が見つからない写真で、顔の肌が画面のこの割合以上なら顔のパーツの超アップ（人物なしの写真は最大 0.6%）
BACK_EAR_HEAD = os.environ.get("PJ_BACK_EAR", "1") == "1"   # 後ろ姿は「頭頂（髪の上端）〜耳の高さ」の 2 倍を頭の高さにする（2026-10-15）
BACK_EAR_K = float(os.environ.get("PJ_BACK_EAR_K", "2.0"))   # 耳は頭頂〜顎のほぼ中ほど
HAT_IN_HEAD = os.environ.get("PJ_HAT", "1") == "1"   # 帽子も頭に含める（帽子のてっぺん〜顎。2026-10-16 ユーザーの決まり）
HAT_MAX_ABOVE = 1.0   # 帽子のてっぺんは、額から（額〜顎）× これより上は数えない（後ろの物を帽子と読み違えないため）
HAT_MIN_FACE = 40     # 顔の幅がこの画素（長辺 1024 の写真で）未満の小さい顔は、まわりの景色を帽子と読み違えるので帽子を見ない
HAT_MIN_SHARE = 0.4   # 額から上へ、顔の幅のこの割合以上が髪・顔・服・その他（帽子）の行が続く所まで帽子とみなす
DISPLAY_CLOSEUP_CONF = 0.7   # 顔のアップで体の点を表示する確信度（表示だけ。判定には使わない）
HEAD_FIRST = os.environ.get("PJ_HEAD_FIRST", "1") == "1"   # 距離は頭のマス数を主にする（2026-10-16 ユーザーの方針）
SEG_CAP_EST = float(os.environ.get("PJ_SEG_CAP_EST", "3"))   # 髪と顔の範囲で測った頭が、顔の点からの見積もりのこの倍を超える時は、見積もりのこの倍までにする（0＝使わない。2026-10-16：暗い影の顔で頭が 7 倍に出ていた）
LYING_FACE_CELL = os.environ.get("PJ_LYING_FACE_CELL", "1") == "1"   # 寝ている人の顔のアップ（縦長の写真で頭が横向き）は横のマスで数える
# 寝ている顔の大写しで肩が写っていたら鎖骨上にする決まり（2026-11-28 やめた：答えを見直すと、肩口が写っていても全部顎上だった。11 枚）
MAIN_NEEDS_POINTS = os.environ.get("PJ_MAIN_NEEDS_POINTS", "1") == "1"   # 骨格の点が 1 つも無い枠より、顔がはっきりした人物を主役にする（2026-11-28）
LYING_FACE_SH_CLAV = os.environ.get("PJ_LYING_FACE_SH_CLAV", "0") == "1"
LYING_FACE_SH = 0.2     # 肩の確信度がこれ以上なら「肩が写っている」（寝ている顔のアップは肩の点が弱く出る。0.5 では見落とした）
LYING_CROWN_CUT_CHIN = os.environ.get("PJ_LYING_CROWN_CUT_CHIN", "0") == "1"   # 頭頂が切れていたら肩があっても顎上（試したが外れたので今は使わない）
LYING_FACE_MIN = 1.75   # 横のマスで数えてこれ以上（胸上より近い）の時だけ「顔のアップ」とみなす（寝そべりの全身は今のまま）
HEAD_FIRST_MARGIN = float(os.environ.get("PJ_HEAD_FIRST_MARGIN", "0.15"))   # 体の写り方で 1 段動かすのは、頭が境目からこの割合以内の時だけ
HEAD_FIRST_MARGIN_LAND = float(os.environ.get("PJ_HEAD_FIRST_MARGIN_LAND", "0.25"))
# 横長の写真でも、全身と風景の境目（0.35 マス）だけは縦と同じ 15% 以内（2026-12-02：海辺の小さな全身 3 枚が全身に動かされていた。
# 答えのある横写真 79 枚で 72 → 75 枚、悪くなった写真なし）
HEAD_FIRST_MARGIN_LAND_SCENE = float(os.environ.get("PJ_HEAD_FIRST_MARGIN_LAND_SCENE", "0.15"))   # 横長の写真は 25% 以内（2026-10-16：見直し 88 枚で 52 → 57 枚、全体 664 → 669 / 700 枚）
ROLL_NOMESH_EST = os.environ.get("PJ_ROLL_NOMESH_EST", "1") == "1"   # 傾いた顔で顔の点のモデルが顔を見つけられない時は、髪と顔の範囲ではなく顔の点からの見積もりの長さを傾きに沿って数える（2026-10-16 採用：見上げた横顔で首や垂れた髪まで頭に入っていた）
ROLL_SEG_DEG = float(os.environ.get("PJ_ROLL_SEG", "45"))   # 目を結ぶ線がこの角度以上傾いた顔（寝そべり等）は顔を起こして頭を測る（0＝使わない。2026-10-15）
SHARP_MAIN = os.environ.get("PJ_SHARP_MAIN", "1") == "1"   # 手前で切れたボケた人より、ピントの合った全身の人を主役にする（2026-10-15）
SHARP_MAIN_RATIO = 3.0
SHARP_ANY = os.environ.get("PJ_SHARP_ANY", "1") == "1"   # 主役が端で切れていなくても、ピントがずっと合った別の人を主役にする（2026-10-16）
SHARP_ANY_RATIO = float(os.environ.get("PJ_SHARP_ANY_RATIO", "2.5"))   # その時のくっきり度の倍率
LOW_MP = os.environ.get("PJ_LOW_MP", "1") == "1"         # 低い確信度の人を MediaPipe で確かめて採用（2026-10-16）
MP_FALLBACK = os.environ.get("PJ_MP_FALLBACK", "1") == "1"   # 誰も見つからなければ MediaPipe で写真全体から探す（2026-10-16）
CHIN_MAX_CUT = 0.2   # 顎上でも、画面の下端が肩よりこれ（肩→腰＝1）以上下なら鎖骨上（2026-10-16。答えで外れ 0 枚）
MESH_PROFILE = os.environ.get("PJ_MESH_PROFILE", "1") == "1"   # 横顔も顔の点のモデルで頭を測る（2026-10-16 採用：髪と顔の範囲だと暗い服や手・膝まで頭に入るため）
MESH_PROFILE_SCALE = float(os.environ.get("PJ_MESH_PROFILE_SCALE", "1.0"))
MESH_DISPLAY = os.environ.get("PJ_MESH_DISPLAY", "1") == "1"   # 両目が見える顔は、表示する頭の枠とマス数を顔の点のモデルの実測にする（判定は見積もりのまま）
MESH_ALL = os.environ.get("PJ_MESH_ALL", "0") == "1"   # 両目が見える普通の顔も、顔の点のモデルで頭頂〜顎を測る（試し中）
MESH_SCALE = float(os.environ.get("PJ_MESH_SCALE", "1.0"))   # 顔の点のモデルで測った頭の長さに掛ける倍率（境目と合わせるため。試し中）
CROWN_RATIO = 0.39   # 頭頂が見切れた時：額（10 番）から頭頂までは（額〜顎）のこの倍（頭頂が写っている 315 枚の中央値）
HAIR_MAX_ABOVE = float(os.environ.get("PJ_HAIR_MAX", "0.5"))   # 顔の点で測る時、頭頂は額（10 番）から「額〜顎」のこの倍まで上
ROLL_BODY_RULE = os.environ.get("PJ_ROLL_BODY", "1") == "1"   # 傾いた顔は体の写り方で 1 段まで直す（2026-10-15）
HEADROOM_TOP = float(os.environ.get("PJ_HEADROOM", "0.5"))   # 人物の上端がこの割合より下なら、足首が無くても全身のまま（0＝使わない。2026-10-15）
KNEE_OUT_RULE = os.environ.get("PJ_KNEE_OUT", "0") == "1"   # v2：膝上でも膝が写っていなければ胸上（2026-10-15 廃止：太ももで切れた立ち姿は膝上＝膝より上で切った写真）
SEATED_RULE = os.environ.get("PJ_SEATED", "0") == "1"   # v2：座っていて肩〜膝が短く顔が大きめなら胸上（2026-10-16 やめた：見直しで 6 枚中 5 枚が膝上）
LANDSCAPE_SCENE = float(os.environ.get("PJ_LANDSCAPE_SCENE", "0.30"))   # 横長の写真は、全身と風景の境目だけ長辺の 6 等分で数え、これ未満なら風景（0 で使わない。2026-10-16 試し入れ）
KNEES_SHOWN_CONF = float(os.environ.get("PJ_KNEES", "0"))   # 胸上でも、膝がこの確信度以上で画面の中に写っていれば膝上（0＝使わない。試し中）
KNEES_SHOWN_MARGIN = 0.1   # 同・画面の下端が膝よりこれ（肩→腰＝1）以上下
CHEST_TILT_SKIP = float(os.environ.get("PJ_CHEST_TILT", "0"))   # 体がこの角度以上傾いていたら「肩より下が長い → 胸上」を使わない（0＝使う。試し中）
LYING_SIDE_DEG = float(os.environ.get("PJ_LYING_SIDE", "60"))   # 体がこの角度以上横倒しなら、向きは頭がある側（0＝使わない）
MEASURED_CHEST = os.environ.get("PJ_MEASURED_CHEST", "1") == "1"   # 胸上と膝上の境目だけ実測の頭で決める（2026-10-16 採用。見直し 29 枚中 28 枚が膝上）
MEASURED_CHEST_MIN = float(os.environ.get("PJ_MEASURED_CHEST_MIN", "1.75"))
LYING_FACE = os.environ.get("PJ_LYING_FACE", "0") == "1"   # 顔が横倒しでも寝ている人とみなす（試し中）
# 体の傾きが半分（30°）くらいでも、顔が同じ側に横倒しで、人物の枠が平たい（高さが横幅の半分未満）なら寝ている人（2026-11-28 0150：仰向けで頭が少し上がった写真）。
# 枠の平たさを足したのは、体が斜めなだけの写真（寄りかかり・首をかしげた横顔）で 5 枚悪くなったため（その 5 枚は 0.62 以上）
LYING_FACE_KEEP = os.environ.get("PJ_LYING_FACE_KEEP", "1") == "1"
LYING_HALF_DEG = 30.0
LYING_FLAT_BOX = 0.5
# 肩が写っていない顔の大写し（体の傾きを測れない）で、顔が大きく横倒しなら寝ている人とし、頭のてっぺんの側を向きにする（2026-11-28 0161）
LYING_FACE_CLOSE = os.environ.get("PJ_LYING_FACE_CLOSE", "1") == "1"
LYING_CLOSE_DEG = 75.0   # 顔の傾きがこれ以上（地面に寝た0161 は 81°。机に伏せた 0245 は 70°、首をかしげた 0232 は 62°）
# 肩が片方しか見えない時も、顔の大写しとして頭頂の側で向きを決める（2026-12-12 寝転んだ顔 2026-11-23_0162 は片方の肩を 0.53 で拾い「左」になった）
LYING_CLOSE_ONE_SH = os.environ.get("PJ_LYING_CLOSE_ONE_SH", "1") == "1"
LYING_MP = os.environ.get("PJ_LYING_MP", "1") == "1"   # YOLO の点では寝ていると分からない時、体のモデル（MediaPipe）の傾きでも見分ける（仰向けの横顔。2026-12-30）
LYING_MP_VIS = 0.3       # その時の、両肩の見え具合の下限
LYING_MP_UP = 45.0       # 頭が上になるように写真を回して測り直した時、体と顔がこの角度以内でまっすぐ立つこと（立っている人を横倒しと読み違えた時は、回すと崩れる）
# 写真を回して距離を測る時も、回さない写真で決めた「寝ている人」「大きな顔で後から直した」の印を引き継ぐ（学習した判定で向きを上書きしないように。2026-11-28 0161・0297）
KEEP_FLAGS_ROT = os.environ.get("PJ_KEEP_FLAGS_ROT", "1") == "1"
ROLL_CLAV_BELOW = 0.4    # 傾いた顔：肩より先（体の向きに沿って）が顔縦幅のこの倍未満なら顎上
ROLL_CHEST_BELOW = 1.1   # 同・この倍以上なら胸上（その間は鎖骨上）   # ピント（くっきり度）がこの倍以上
SEG_MIN_FACE_PX = 150# v2：顔の肌がこの画素数（切り出した人物の中で）未満なら頭の直接測定は使わない
CLOSEUP_MIN_H = 0.85    # v2：人物の枠が画面の高さのこの割合以上
CLOSEUP_MIN_W = 0.8      #     かつ幅のこの割合以上
CLOSEUP_MAX_SH = 0.5     #     かつ肩の確信度がこれ未満なら、頭が画面いっぱいの超アップ（顎上）
WAIST_UP_MAX_CONF = 0.3# v2：腰・膝の確信度がこれ未満なら「見えていない」
WAIST_UP_BELOW_SH = 2.0  # v2：肩より下の長さ（顔縦幅の倍数）がこれ未満なら胸上どまり
ROTATE_MIN_TILT = 30     # v2：回した向きで、人物の傾きがこれ以下なら「まっすぐ立った」とみなす
ROTATE_MIN_AREA_RATIO = 0.4  # v2：回した向きの人物の枠が、元の向きの枠のこの割合より小さければ別の物とみなす
ROTATE_START_TILT = 60  # v2：そのままの向きで人物がこれより傾いている時だけ回すことを考える（見上げた顔などは回さない）
ROTATE_KEEP_SCORE = 2.0  # v2：傾きを測れなくても「確信度×はっきり見える骨格の点の数」がこれ以上なら回さない
# （上の3つとROTATE_GAINは、普通の写真 400 枚で誤って回すことが 0 枚になるように決めた。横倒しの写真の一部は回せない）
ROTATE_MIN_SCORE = 2.0   # v2：回した向きで採用する最低の「確信度×骨格の点の数」（顔のアップは点が少ない）
ROTATE_GAIN = 1.3       # v2：回した方がこの倍以上はっきり人と分かる時だけ回す
CONFIRM_MAX_CONF = 0.75 # v2：主役の確信度がこれ未満の時だけ MediaPipe で確かめて、別の人物に切り替えることがある
CONFIRM_KEEP_FACE = os.environ.get("PJ_KEEP_FACE", "1") == "1"   # 主役の枠に顔の肌が写っていれば切り替えない
WEAK_MAX_CONF = 0.35    # v2：人物の確信度がこれ未満で
WEAK_MP_CONF = 0.4       # v2：確信度がこれ未満で MediaPipe でも骨格が取れなければ誤検出とみなす
WEAK_MAX_KP = 5          #     はっきり見える骨格の点がこれ未満なら誤検出とみなす（本物の人物 2,063 枚中 2 枚だけ該当）
ROT_ONLY_MIN_CONF = float(os.environ.get("PJ_ROT_ONLY_MIN_CONF", "0.6"))   # 写真を回した時にだけ見つかった人は、確信度がこれ未満で MediaPipe でも骨格が取れなければ人物とみなさない（公衆電話を 0.43 で人と読んだ。本物の人は 0.79・0.87。2026-12-30）
WEAK_SWITCH = os.environ.get("PJ_WEAK_SWITCH", "1") == "1"   # 主役が誤検出らしい時、ほかの確かな人物を主役にする（2026-12-12）
WEAK_SWITCH_MIN_KP = 6   # その人の、はっきり見える骨格の点の数の下限（0046 は 7、誤った寝転んだ顔の大写しは 4）
RETRY_IMGSZ = 960      # v2：人物が見つからない時に、この解像度で探し直す
RETRY_MIN_CONF = 0.6     # 探し直しで人物とみなす確信度
RETRY_MIN_KP = 10        # 同・はっきり見えている骨格の点（17点中）の数
KNEE_SEEN_VIS = 0.5     # 膝の見え具合がこれ以上なら「膝は写っている」とみなして変えない
SCENE_MAX_BODY_H = float(os.environ.get("PJ_SCENE_H", "0.35"))  # 全身の人物の背丈が画面の高さのこの割合未満なら「風景」
SCENE_LONG_SIDE = os.environ.get("PJ_SCENE_LONG", "1") == "1"   # 体が横倒し（寝そべり）の時は、横幅で風景かを見る
SCENE_LYING_MIN_W = 0.7  # 寝そべりの全身は、体が写真の横幅のこの割合未満なら「風景」
SH_LEVEL = 0.35          # v2：左右の肩の高さの差が顔縦幅のこの倍未満なら「肩が水平」
CHEST_BELOW_SH = float(os.environ.get("PJ_CHEST_BELOW", "0.55"))  # 肩より下が顔縦幅のこの倍以上写っていれば鎖骨上ではなく胸上（2026-10-15 0.85→0.55：胸元まで写れば胸上）
K_EYE_DIST = 2.5         # 両目間距離（≒6.3cm）
K_SHOULDER = 0.55        # 両肩キーポイント間距離（≒35cm）
K_EAR_SHOULDER = 1.0     # 耳/目〜肩の縦距離
K_BODY_HEIGHT = 1 / 8.0  # 全身が写っているときの人物枠の高さ
K_BOX_WIDTH = 0.4        # 上半身のみ写っているときの人物枠の横幅（≒肩幅 45cm）
K_TOP_TO_SHOULDER = 1.6  # 頭頂〜肩の高さ（≒30cm）÷ 顔縦幅（≒19cm）

# COCO 17 キーポイント index
NOSE, L_EYE, R_EYE, L_EAR, R_EAR, L_SH, R_SH = 0, 1, 2, 3, 4, 5, 6
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 11, 12, 13, 14, 15, 16
L_ELB, R_ELB, L_WRI, R_WRI = 7, 8, 9, 10
HEAD_TOP_ON = False          # v2：横顔・後ろ向きで「枠の上端〜鼻」からも頭の高さを測る（試したが悪化したので使わない）
HEAD_TOP_NOSE_RATIO = 0.564  # 正面の写真 781 枚で測った（鼻の高さ−枠の上端）÷ 頭の高さ の中央値

# 距離の物差し：画像を縦に GRID 等分したマス目で、頭（頭頂〜顎）が縦に何マス分あるか。
# 区分名の数字はその代表値（顎上 5〜6 / 鎖骨上 4 / 胸上 2 / 膝上 1.5 / 全身 0.5 / 風景 0.2 マス）で、
# 境目は隣り合う代表値の中間。
GRID = 6
K_HEAD = 1.56            # 頭頂〜顎の高さ ÷ 顔縦幅の推定値（サンプル写真の区分から逆算）
DISTANCE_BINS = [(float(os.environ.get("PJ_CHIN_CELLS", "4.5")), "5顎上"), (3.0, "4鎖骨上"), (1.75, "2胸上"),
                 (1.0, "1.5膝上"), (0.35, "0.5全身"), (0, "0.2風景")]  # (下限マス, 区分)

def _load_face_cascade():
    """超アップ補助用の Haar 顔検出器。
    OpenCV は日本語パスのファイルを開けないため、XML をメモリ経由で読み込む。
    OpenCV 5 以降など使えない環境では None（補助なしで動作）。"""
    if not hasattr(cv2, "CascadeClassifier"):
        return None
    xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not xml.exists():
        return None
    fs = cv2.FileStorage(xml.read_text(encoding="utf-8"),
                         cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    cascade = cv2.CascadeClassifier()
    return cascade if cascade.read(fs.getFirstTopLevelNode()) else None


_face_cascade = _load_face_cascade()


# ---------------------------------------------------------------- 体・頭の3次元の向き（MediaPipe）
# YOLO の骨格は平面の座標しかなく「体だけ斜め」を見分けられないため、
# MediaPipe Pose の3次元の骨格から左右の肩・耳を結ぶ線の回転角を求めて向きを判定する。
MP_MODEL = Path(__file__).resolve().parent / "models" / "pose_landmarker_heavy.task"
MP_BODY_DEG = 60         # 体の回転角 ÷ これ ＋ 頭の回転角 ÷ MP_HEAD_DEG が ±1 を超えたら横向き
MP_HEAD_DEG = 40
FACE_TURN_BODY = 20     # 体がこの角度以内（ほぼ正面）で、
FACE_TURN_MIN_CELLS = 0.35   # 頭がこのマス数未満の小さい人（風景）は、顔の向きの角度が当てにならないので使わない（2026-10-16）
FACE_TURN_DEG = 20      # 顔がこの角度以上左右を向いていれば、その側（2026-10-16 ユーザーの決まり。顔の向き 46 枚の見直しで 20° を選択）
MP_BACK_DEG = 150        # 体の回転角の絶対値がこれを超えたら後ろ向き
_mp_landmarker = None


def _get_mp_landmarker():
    """初回だけ読み込む。MediaPipe やモデルが無い環境では False（従来の判定だけで動く）"""
    global _mp_landmarker
    if _mp_landmarker is None:
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import vision, BaseOptions
            opts = vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=MP_MODEL.read_bytes()),  # 日本語パス対策
                running_mode=vision.RunningMode.IMAGE, num_poses=1,
                min_pose_detection_confidence=0.3)
            _mp_landmarker = (mp, vision.PoseLandmarker.create_from_options(opts))
        except Exception as e:
            print(f"※ MediaPipe を使えないため、従来の向き判定だけで動作します（{e}）")
            _mp_landmarker = False
    return _mp_landmarker


class MpPose(NamedTuple):
    body: float   # 体の回転角（左右の肩）。0°＝正面、負＝左、正＝右、±180°＝背中
    head: float   # 頭の回転角（左右の耳）
    cut: Optional[float]  # 画面の下端の位置（肩→腰の長さを1とした、肩からの距離。1＝腰、~2＝膝）
    knee: Optional[float] = None  # 膝の位置（同じ単位。画面の外でも MediaPipe が推定する）
    knee_vis: float = 0.0         # 膝の見え具合（MediaPipe の visibility、0〜1）
    toe_gap: Optional[float] = None  # つま先〜画面下端の余白（同じ単位。負ならつま先は画面の外）
    toe_vis: float = 0.0             # つま先の見え具合
    lie: Optional[tuple] = None         # 画面での傾き（腰→肩, 肩→耳, 口→目）と肩の見え具合。0＝上、+90＝右、-90＝左（寝ている人の見分け用）


def mp_pose(img: np.ndarray, box) -> Optional[MpPose]:
    """主役の人物部分に MediaPipe をかけ、体・頭の回転角と画面の切れ位置を求める。
    MediaPipe は画面の外や物の陰の腰も推定するので、花束などで下半身が隠れていても切れ位置を測れる"""
    lm = _get_mp_landmarker()
    if not lm:
        return None
    mp, det = lm
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * 0.2, (y2 - y1) * 0.1
    ox, oy = int(max(0, x1 - px)), int(max(0, y1 - py))
    crop = img[oy:int(min(H, y2 + py)), ox:int(min(W, x2 + px))]
    res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop[:, :, ::-1])))
    if not res.pose_world_landmarks:
        return None
    w = res.pose_world_landmarks[0]
    ang = lambda a, b: float(np.degrees(np.arctan2(w[a].z - w[b].z, w[a].x - w[b].x)))
    p = res.pose_landmarks[0]  # 切り出し画像内の位置（0〜1、画面外は範囲外の値）
    sh_y = oy + (p[11].y + p[12].y) / 2 * crop.shape[0]
    hip_y = oy + (p[23].y + p[24].y) / 2 * crop.shape[0]
    cut = (H - sh_y) / (hip_y - sh_y) if hip_y - sh_y > 1 else None
    knee_y = oy + (p[25].y + p[26].y) / 2 * crop.shape[0]
    knee = (knee_y - sh_y) / (hip_y - sh_y) if hip_y - sh_y > 1 else None
    knee_vis = float((p[25].visibility + p[26].visibility) / 2)
    # v2：つま先（MediaPipe の 31・32 番）。下にある方のつま先〜画面下端の余白（肩→腰=1。負なら画面の外）
    toe_y = oy + max(p[31].y, p[32].y) * crop.shape[0]
    toe_gap = (H - toe_y) / (hip_y - sh_y) if hip_y - sh_y > 1 else None
    toe_vis = float(max(p[31].visibility, p[32].visibility))
    pt = lambda a, b: np.array([(p[a].x + p[b].x) / 2 * crop.shape[1], (p[a].y + p[b].y) / 2 * crop.shape[0]])
    tilt = lambda top, bottom: float(np.degrees(np.arctan2(top[0] - bottom[0], bottom[1] - top[1])))
    lie = (tilt(pt(11, 12), pt(23, 24)), tilt(pt(7, 8), pt(11, 12)), tilt(pt(2, 5), pt(9, 10)),
           float(min(p[11].visibility, p[12].visibility)))
    return MpPose(ang(11, 12), ang(7, 8), cut, knee, knee_vis, toe_gap, toe_vis, lie)


def lying_side(angles: Optional[MpPose]) -> Optional[str]:
    """体（腰→肩・肩→耳）も顔（口→目）も同じ側へ横倒しなら、画面で頭がある側（左・右）。そうでなければ None（2026-12-30）"""
    if angles is None or angles.lie is None or angles.lie[3] < LYING_MP_VIS:
        return None
    t = angles.lie[:3]
    if not all(LYING_SIDE_DEG <= abs(a) <= 180 - LYING_SIDE_DEG for a in t) or len({a > 0 for a in t}) != 1:
        return None
    return "右" if t[0] > 0 else "左"


def lying_confirmed(img: np.ndarray, box, side: str) -> bool:
    """寝ている人（頭が画面の side 側）を、頭が上になるように写真を 90° 回して測り直し、体も顔もまっすぐ立つかを確かめる"""
    x1, y1, x2, y2 = box
    H, W = img.shape[:2]
    if side == "右":   # 反時計回りに 90°
        k, b = 1, (y1, W - x2, y2, W - x1)
    else:              # 時計回りに 90°
        k, b = 3, (H - y2, x1, H - y1, x2)
    a = mp_pose(np.ascontiguousarray(np.rot90(img, k)), b)
    return a is not None and all(abs(t) <= LYING_MP_UP for t in a.lie[:3])


def weak_detection(result, main, img=None) -> bool:
    """v2：主役の検出が「確信度が低い かつ はっきり見える骨格の点が少ない」＝誤検出らしいか"""
    box, kp = main
    confs = [float(b.conf) for b in result.boxes if np.allclose(b.xyxy[0].cpu().numpy(), box)]
    if not confs:
        return False
    if confs[0] < WEAK_MAX_CONF and int((kp[:, 2] > 0.5).sum()) < WEAK_MAX_KP:
        return True
    # 確信度が低めで、MediaPipe でも人の骨格が取れない（床の模様などの誤検出）
    # （骨格の点がたくさん取れている時は、小さく写った本物の人なので捨てない）
    return (confs[0] < WEAK_MP_CONF and int((kp[:, 2] > 0.5).sum()) < LOW_MIN_KP
            and img is not None and mp_pose(img, box) is None)


def waist_up_by_yolo(kp, face_h: float, img_h: int) -> bool:
    """v2：YOLO の骨格で、腰・膝が見えず、肩より下が顔縦幅の WAIST_UP_BELOW_SH 倍未満しか写っていないか"""
    c = kp[:, 2]
    sh = [kp[i, 1] for i in (L_SH, R_SH) if c[i] >= KP_CONF]
    if not sh or face_h <= 0:
        return False
    return (max(c[L_HIP], c[R_HIP]) < WAIST_UP_MAX_CONF and max(c[L_KNEE], c[R_KNEE]) < WAIST_UP_MAX_CONF
            and (img_h - np.mean(sh)) / face_h < WAIST_UP_BELOW_SH)


def knee_out_of_frame(label: str, angles: Optional[MpPose]) -> bool:
    """v2：膝上の判定だが、膝が画面に写っていない（→胸上に直す）か"""
    return (label == "1.5膝上" and angles is not None and angles.cut is not None and angles.knee is not None
            and angles.cut < KNEE_OUT_MAX_CUT and angles.knee > angles.cut - KNEE_OUT_MARGIN
            and angles.knee_vis < KNEE_SEEN_VIS)


SEG_MODEL = Path(__file__).resolve().parent / "models" / "selfie_multiclass_256x256.tflite"
_segmenter = None

# 速さ：1 枚の判定の中で、同じ画像に同じモデルを何度もかけないよう、結果を使い回す（結果は変わらない。2026-10-18）
_MEMO = None   # analyze の間だけ {鍵: 結果}


def _memo_key(*parts):
    import hashlib
    h = hashlib.md5()
    for x in parts:
        if isinstance(x, np.ndarray):
            h.update(np.ascontiguousarray(x).tobytes()); h.update(str(x.shape).encode())
        else:
            h.update(repr(x).encode())
    return h.hexdigest()


class _Memo:
    """MediaPipe のモデル（segment / detect）を包み、analyze の間は同じ画像の結果を使い回す"""
    def __init__(self, o):
        self.o = o

    def __getattr__(self, a):
        return getattr(self.o, a)

    def _call(self, name, img):
        if _MEMO is None:
            return getattr(self.o, name)(img)
        k = _memo_key(name, id(self.o), img.numpy_view())
        if k not in _MEMO:
            _MEMO[k] = getattr(self.o, name)(img)
        return _MEMO[k]

    def segment(self, img):
        return self._call("segment", img)

    def detect(self, img):
        return self._call("detect", img)


def _predict(model, im, **kw):
    """YOLO：analyze の間は、同じ画像・同じ設定の結果を使い回す"""
    if _MEMO is None:
        return model.predict(im, **kw)
    k = _memo_key("yolo", id(model), im, sorted(kw.items()))
    if k not in _MEMO:
        _MEMO[k] = model.predict(im, **kw)
    return _MEMO[k]


def _get_segmenter():
    """v2：写真を 髪・顔の肌・体の肌・服・背景 に塗り分ける MediaPipe のモデル（無ければ False）"""
    global _segmenter
    if _segmenter is None:
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import vision, BaseOptions
            opts = vision.ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_buffer=SEG_MODEL.read_bytes()),
                running_mode=vision.RunningMode.IMAGE, output_category_mask=True)
            _segmenter = (mp, _Memo(vision.ImageSegmenter.create_from_options(opts)))
        except Exception:
            _segmenter = False
    return _segmenter


def head_out_of_frame(kp: np.ndarray, face_h: float, img_h: int) -> bool:
    """v2：目・耳・鼻から推定した頭の範囲（頭頂〜顎）が、画面の上または下にはみ出しているか"""
    pts = [kp[i, 1] for i in (NOSE, L_EYE, R_EYE, L_EAR, R_EAR) if kp[i, 2] >= KP_CONF]
    if not pts:
        return False
    hh, cy = face_h * K_HEAD, float(np.mean(pts))
    m = HEAD_OUT_TOP * img_h
    return cy - 0.6 * hh < -m or cy + 0.4 * hh > img_h + m


def face_skin_ratio(img: np.ndarray) -> float:
    """v2：写真全体のうち「顔の肌」と塗り分けられた割合（人が見つからない超アップの見分け用）"""
    sg = _get_segmenter()
    if not sg:
        return 0.0
    mp, seg = sg
    mask = np.squeeze(seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB,
                                           data=np.ascontiguousarray(img[:, :, ::-1]))).category_mask.numpy_view())
    return float((mask == 3).mean())


def seg_head(img: np.ndarray, box) -> Optional[tuple]:
    """v2：主役の人物の枠の中で「髪＋顔の肌」を頭とみなし、（頭頂〜顎の高さ, 頭の幅）を画素数で返す。
    顎＝顔の肌のいちばん下。顔の肌がほとんど見えない（後ろ姿など）時は None"""
    sg = _get_segmenter()
    if not sg:
        return None
    mp, seg = sg
    H, W = img.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    px, py = int((x2 - x1) * 0.1), int((y2 - y1) * 0.05)
    ox, oy = max(0, x1 - px), max(0, y1 - py)
    crop = np.ascontiguousarray(img[oy:min(H, y2 + py), ox:min(W, x2 + px), ::-1])
    if crop.size == 0:
        return None
    mask = np.squeeze(seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop)).category_mask.numpy_view())
    face = mask == 3
    if face.sum() < SEG_MIN_FACE_PX:
        return None
    fy, fx = np.nonzero(face)
    chin = np.percentile(fy, 99)                              # 顔の肌の下端＝顎
    fx1, fx2 = np.percentile(fx, 1), np.percentile(fx, 99)
    head = (mask == 1) | face
    # 顔の左右に少し広げた範囲の中で、顔の上にある髪をたどって頭頂を探す
    band = head[:, max(0, int(fx1 - (fx2 - fx1) * 0.5)):int(fx2 + (fx2 - fx1) * 0.5) + 1]
    rows = np.nonzero(band[: int(chin) + 1].any(axis=1))[0]
    if len(rows) == 0:
        return None
    top = rows[0]
    hh = chin - top
    if hh <= 0:
        return None
    # 頭の幅：頭頂〜顎の間で、髪＋顔が占める幅（行ごとの幅の大きい方から1割の値）
    widths = [np.ptp(np.nonzero(r)[0]) for r in band[top:int(chin) + 1] if r.any()]
    hw = float(np.percentile(widths, 90)) if widths else 0.0
    cols = np.nonzero(band[top:int(chin) + 1].any(axis=0))[0]
    bx = max(0, int(fx1 - (fx2 - fx1) * 0.5)) + ox
    rect = [bx + cols[0], oy + top, bx + cols[-1], oy + chin] if len(cols) else None   # 画面に表示する頭の範囲
    return float(hh), hw, rect


FACE_MODEL = Path(__file__).resolve().parent / "models" / "face_landmarker.task"
_face_lm = None


def _get_face_landmarker():
    """顔の点（約 470 点）を取る MediaPipe のモデル。無ければ False"""
    global _face_lm
    if _face_lm is None:
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import vision, BaseOptions
            opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_buffer=FACE_MODEL.read_bytes()),
                                                running_mode=vision.RunningMode.IMAGE, num_faces=3,
                                                min_face_detection_confidence=0.3)
            _face_lm = (mp, _Memo(vision.FaceLandmarker.create_from_options(opts)))
        except Exception:
            _face_lm = False
    return _face_lm


HAIR_MAX_ABOVE_FLIP = float(os.environ.get("PJ_HAIR_MAX_FLIP", "0.6"))   # 顔の点が顔を上下さかさまに読んだ顔を取り直した時の頭頂の抑え（2026-12-02：0.5 だと頭頂が手前で止まった）


FACE_NEAR_MAX = float(os.environ.get("PJ_FACE_NEAR_MAX", "1.5"))


def mesh_head_upright(rot: np.ndarray, cx: float, cy: float, eye_d: float, valid: Optional[np.ndarray] = None,
                      hair_max: float = HAIR_MAX_ABOVE) -> Optional[tuple]:
    """まっすぐに起こした写真で、顔の点の顎先と顔の左右の端を取り、顔の幅の範囲で髪の上端（頭頂）を探す。
    （頭頂〜顎の長さ, [左, 頭頂, 右, 顎]（起こした写真の座標））。垂れた髪や首を頭に入れないため"""
    fl, sg = _get_face_landmarker(), _get_segmenter()
    if not fl or not sg:
        return None
    mp, det = fl
    mps, seg = sg
    H, W = rot.shape[:2]
    x1, x2 = max(0, int(cx - 4 * eye_d)), min(W, int(cx + 4 * eye_d))
    y1, y2 = max(0, int(cy - 4 * eye_d)), min(H, int(cy + 4 * eye_d))
    crop = np.ascontiguousarray(rot[y1:y2, x1:x2, ::-1])
    if crop.shape[0] < 32 or crop.shape[1] < 32:
        return None
    res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
    if not res.face_landmarks:
        return None
    ch, cw = crop.shape[:2]
    # 目の間（切り出しのほぼ真ん中）にいちばん近い顔
    lm = min(res.face_landmarks, key=lambda f: (f[168].x * cw - (cx - x1)) ** 2 + (f[168].y * ch - (cy - y1)) ** 2)
    if FACE_NEAR_MAX > 0:
        # 主役の顔を見落とし、後ろの人の顔だけが見つかることがある。骨格から分かる顔の位置から、見つけた顔の大きさ（額〜顎）の
        # FACE_NEAR_MAX 倍より離れていれば別の人の顔とみなし、使わない（2026-12-30 後ろの自転車の人の頭を測った A7V05513）
        size = float(np.hypot((lm[10].x - lm[152].x) * cw, (lm[10].y - lm[152].y) * ch))
        if np.hypot(lm[168].x * cw - (cx - x1), lm[168].y * ch - (cy - y1)) > FACE_NEAR_MAX * max(size, 1.0):
            return None
    chin = lm[152].y * ch
    xs = [q.x * cw for q in lm]
    left, right = max(0.0, min(xs)), min(float(cw - 1), max(xs))   # 顔の点すべての左右の端（横顔でも鼻先まで入る）
    fore = lm[10].y * ch
    if right - left < 8 or chin <= fore:
        return None
    mask = np.squeeze(seg.segment(mps.Image(image_format=mps.ImageFormat.SRGB, data=crop)).category_mask.numpy_view())
    band = ((mask == 1) | (mask == 3))[: int(fore) + 1, int(left):int(right) + 1]
    rows = np.nonzero(band.sum(axis=1) >= 3)[0]
    top = float(rows[0]) if len(rows) else fore
    top = max(top, fore - hair_max * (chin - fore))   # 膨らんだ髪・広がった髪は頭に入れない（頭頂は額からこの範囲まで）
    if HAT_IN_HEAD and right - left >= HAT_MIN_FACE:
        # 帽子：塗り分けでは服（4）かその他（5）になる。額から上へ、顔の幅の多くが髪・顔・服・その他の行が続く所までを頭とし、
        # その中に服・その他（帽子）があれば、そこまでを頭頂とする
        wide = ((mask == 1) | (mask == 3) | (mask == 4) | (mask == 5))[: int(fore) + 1, int(left):int(right) + 1]
        hatpx = ((mask == 4) | (mask == 5))[: int(fore) + 1, int(left):int(right) + 1]
        need = HAT_MIN_SHARE * wide.shape[1]
        r = int(fore)
        while r > 0 and wide[r - 1].sum() >= need:
            r -= 1
        lim = fore - HAT_MAX_ABOVE * (chin - fore)
        hat_top = max(float(r), lim)
        if hat_top < top and hatpx[int(hat_top):int(top) + 1].sum() >= 0.1 * wide.shape[1] * max(1.0, top - hat_top):
            top = hat_top
    if valid is not None:
        # 見切れた頭は補う（2026-10-15 ユーザー方針）：頭頂が画面の上で切れていたら、額から（額〜顎）× CROWN_RATIO 上を頭頂とみなす。
        # 顎が切れている時は、顔の点のモデルが推定した画面の外の顎先をそのまま使う
        col = int(min(max((left + right) / 2, 0), cw - 1))
        vrows = np.nonzero(valid[y1:y2, x1 + col] > 0)[0]
        if len(vrows) and top <= vrows[0] + 2:
            top = min(top, fore - CROWN_RATIO * (chin - fore))
    if top <= 1 and y1 == 0:
        top = 0.0   # 頭が画面の上で切れている（見えている部分で数える）
    # 残った傾き：額の中央（10）→顎先（152）の線が真下を向くまでの角度（横顔でも使えるよう目の線ではなく顔の縦の線で測る）
    a, b = lm[10], lm[152]
    resid = float(np.degrees(np.arctan2(-(b.x - a.x) * cw, (b.y - a.y) * ch)))
    face_pts = [(x1 + (lm[i].x + lm[j].x) / 2 * cw, y1 + (lm[i].y + lm[j].y) / 2 * ch)   # 両目の中心と鼻先（表示用）
                for i, j in ((33, 133), (362, 263), (1, 1))]
    return chin - top, [x1 + left, y1 + top, x1 + right, y1 + chin], resid, face_pts


# 顔の点の鼻が、骨格の鼻と目の線の反対側なら、顔を上下さかさまに読んだとみなして取り直す（2026-12-02 採用：
# 寝ていて手で顎が隠れた顔で、生え際を顎・手を頭頂と読んでいた。答えのある 1,503 枚で 4 枚よくなり、悪くなった写真なし）
MESH_NOSE_SIDE = os.environ.get("PJ_MESH_NOSE_SIDE", "1") == "1"


def _nose_side_ok(got, kp) -> bool:
    """顔の点の鼻先が、骨格の鼻と同じく両目の線の同じ側にあるか（骨格の鼻が無い・顔の点が無い時は確かめない）"""
    if not MESH_NOSE_SIDE or got is None or not got[4] or kp[NOSE, 2] < KP_CONF:
        return True
    (ax, ay), (bx, by), (nx, ny) = got[4][0], got[4][1], got[4][2]
    ex, ey = (ax + bx) / 2, (ay + by) / 2
    return (nx - ex) * (kp[NOSE, 0] - ex) + (ny - ey) * (kp[NOSE, 1] - ey) > 0


def seg_head_upright(img: np.ndarray, box, kp: np.ndarray, roll: float, _retry: bool = True,
                     _mesh_only: bool = False, center=None, size: Optional[float] = None, est_len: Optional[float] = None,
                     hair_max: Optional[float] = None) -> Optional[tuple]:
    """横倒し・かしげた顔：目を結ぶ線が水平になるよう写真を回してから頭（頭頂〜顎）の長さを測る。
    縦横の大きい方で測ると、横に広がった髪や首まで頭に入って大きく出すぎるため。
    （頭頂〜顎の長さ（画素）, 表示用の頭の範囲（元の写真の座標））を返す"""
    H, W = img.shape[:2]
    c = center if center is not None else (float((kp[L_EYE, 0] + kp[R_EYE, 0]) / 2), float((kp[L_EYE, 1] + kp[R_EYE, 1]) / 2))
    M = cv2.getRotationMatrix2D(c, roll, 1.0)
    cs, sn = abs(M[0, 0]), abs(M[0, 1])
    nW, nH = int(H * sn + W * cs), int(H * cs + W * sn)
    M[0, 2] += nW / 2 - c[0]
    M[1, 2] += nH / 2 - c[1]
    rot = cv2.warpAffine(img, M, (nW, nH), borderValue=(0, 0, 0))
    corners = np.array([[box[0], box[1], 1], [box[2], box[1], 1], [box[0], box[3], 1], [box[2], box[3], 1]]) @ M.T
    rb = [corners[:, 0].min(), corners[:, 1].min(), corners[:, 0].max(), corners[:, 1].max()]
    eye_d = size if size is not None else float(np.hypot(kp[L_EYE, 0] - kp[R_EYE, 0], kp[L_EYE, 1] - kp[R_EYE, 1]))
    valid = cv2.warpAffine(np.full((H, W), 255, np.uint8), M, (nW, nH), borderValue=0)   # 元の写真が写っている範囲
    mh = mesh_head_upright(rot, nW / 2, nH / 2, max(eye_d, 8.0), valid, hair_max if hair_max is not None else HAIR_MAX_ABOVE)
    if mh is None and _mesh_only:
        return None
    if _retry:
        # 顔の点で傾きを測り直しながら、顔が真っすぐになるまで回し直す（最大 3 回）。
        # 人物の骨格の目の点がずれている（手が顔にかかっている等）と最初の起こし方が大きく違うので、角度を変えた所からも試す。
        # どこからも真っすぐにならなければ、顔の点は当てにならないとして髪と顔の範囲で測る
        flipped = [False]   # 顔の点が顔を上下さかさまに読んだ結果を外したか
        def refine(r):
            hm = HAIR_MAX_ABOVE_FLIP if flipped[0] else None
            for _ in range(3):
                got = seg_head_upright(img, box, kp, r, _retry=False, _mesh_only=True, center=center, size=size, hair_max=hm)
                if got is None:
                    return None
                if abs(got[3] - r) <= 5:
                    return got
                r = got[3]
            return None
        # 顔の点の鼻が骨格の鼻と反対側（顔を上下さかさまに読んだ）なら、その結果は使わず、さかさまに回した所からも試す（2026-12-02）
        for off in ((0, 30, -30, 60, -60, 90) + ((180, 150, -150) if MESH_NOSE_SIDE else ())):
            got = refine(roll + off)
            if got is not None and not _nose_side_ok(got, kp):
                flipped[0] = True
                continue
            if got is not None:
                # 真横・まっすぐ・逆さまに近い（12° 以内）顔は、ちょうどその向きとみなす（手が顔にかかる等で傾きの測り方がぶれるため）
                snap = round(got[3] / 90) * 90
                if 0 < abs(got[3] - snap) <= 12:
                    fixed = seg_head_upright(img, box, kp, snap, _retry=False, _mesh_only=True, center=center, size=size,
                                             hair_max=HAIR_MAX_ABOVE_FLIP if flipped[0] else None)
                    if fixed is not None and _nose_side_ok(fixed, kp):
                        return fixed[:3] + (float(snap),) + fixed[4:]
                return got
        mh = None
    face_pts = None
    if mh is not None:
        length = mh[0]
        x1, y1, x2, y2 = mh[1]
        face_pts = mh[3]
    else:
        sh = seg_head(rot, rb)
        if est_len and (sh is None or sh[2] is None or est_len < sh[0]):
            # 顔の点のモデルで顔が見つからない（真上を見上げた横顔など）：髪と顔の範囲で測ると首や垂れた髪まで入って
            # 大きく出るので、顔の点（目・鼻・耳）から見積もった頭の長さのほうが短ければ、それを傾きに沿って置く
            length = float(est_len)
            fp = [kp[i, :2] for i in (NOSE, L_EYE, R_EYE, L_EAR, R_EAR) if kp[i, 2] >= KP_CONF]   # 表示の枠は顔の点の真ん中に置く
            ex, ey = (np.array([*np.mean(fp, axis=0), 1.0]) @ M.T) if fp else (nW / 2, nH / 2)
            x1, y1, x2, y2 = ex - 0.4 * length, ey - 0.5 * length, ex + 0.4 * length, ey + 0.5 * length
            face_pts = "est"
        else:
            if sh is None or sh[2] is None:
                return None
            length = sh[0]
            x1, y1, x2, y2 = sh[2]
    Mi = cv2.invertAffineTransform(M)
    back = np.array([[x1, y1, 1], [x2, y1, 1], [x1, y2, 1], [x2, y2, 1]], dtype=float) @ Mi.T
    rect = [max(0.0, back[:, 0].min()), max(0.0, back[:, 1].min()), min(W, back[:, 0].max()), min(H, back[:, 1].max())]
    poly = [back[0, :2].tolist(), back[1, :2].tolist(), back[3, :2].tolist(), back[2, :2].tolist()]   # 傾いたままの頭の範囲
    by_est = face_pts == "est"
    if by_est:
        face_pts = None
    if face_pts is not None:   # 起こした写真の座標 → 元の写真の座標
        face_pts = (np.array([[x, y, 1] for x, y in face_pts], dtype=float) @ Mi.T).tolist()
    if mh is not None:
        roll = roll + mh[2]   # 顔の点で見た本当の傾き
    return float(length), rect, poly, float(roll), face_pts, by_est


def back_ear_head(img: np.ndarray, kp: np.ndarray, box) -> Optional[tuple]:
    """後ろ姿の頭の高さ：髪の上端（頭頂）から耳の高さまでの BACK_EAR_K 倍（画素）と、表示用の頭の範囲を返す。
    後ろ姿は顔の肌がほとんど写らず、直接測る方法では耳や首の小さな肌を顔とみなして頭を小さく測るため"""
    ears = [i for i in (L_EAR, R_EAR) if kp[i, 2] >= KP_CONF]
    sh = [i for i in (L_SH, R_SH) if kp[i, 2] >= KP_CONF]
    if not ears:
        return None
    sg = _get_segmenter()
    if not sg:
        return None
    mp, seg = sg
    H, W = img.shape[:2]
    ex, ey = float(np.mean([kp[i, 0] for i in ears])), float(np.mean([kp[i, 1] for i in ears]))
    half = 0.3 * abs(kp[L_SH, 0] - kp[R_SH, 0]) if len(sh) == 2 else 0.15 * (box[2] - box[0])
    x1, x2 = max(0, int(ex - half)), min(W, int(ex + half) + 1)
    y2 = min(H, int(ey) + 1)
    if x2 - x1 < 4 or y2 < 4:
        return None
    # 頭のまわりだけ切り出して髪を探す（上は画面の上端まで）
    cx1, cx2 = max(0, int(ex - 3 * half)), min(W, int(ex + 3 * half) + 1)
    crop = np.ascontiguousarray(img[0:y2, cx1:cx2, ::-1])
    fl = _get_face_landmarker()
    if fl:
        # 顔の点のモデルで顔が見つかる＝実は顔がこちらを向いている（寝そべり等で骨格を後ろ姿と読み違えた）ので使わない
        fy1 = max(0, int(ey - 3 * half))
        face_crop = np.ascontiguousarray(img[fy1:min(H, int(ey + 3 * half)), cx1:cx2, ::-1])
        for k in (0, 1, 3, 2):   # 横倒し・逆さまの顔も探す
            if face_crop.size and fl[1].detect(fl[0].Image(image_format=fl[0].ImageFormat.SRGB,
                                                           data=np.ascontiguousarray(np.rot90(face_crop, k)))).face_landmarks:
                return None
    mask = np.squeeze(seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop)).category_mask.numpy_view())
    band = (mask == 1)[:, x1 - cx1:x2 - cx1]
    rows = np.nonzero(band.sum(axis=1) >= 3)[0]
    if len(rows) == 0:
        return None
    top = int(rows[0])
    if top <= 1:
        return None   # 頭が画面の上で切れている（見えている部分で数える決まりなので使わない）
    hh = BACK_EAR_K * (ey - top)
    if hh <= 0:
        return None
    return hh, [ex - 0.4 * hh, top, ex + 0.4 * hh, top + hh]


BACK_FACE_MIN_W = 80   # 後ろ姿でも、顔の点のモデルでこの幅（画素）以上の顔がはっきり見つかれば、こちらを向いているとみなす（2026-10-16 ）


def back_face_orientation(img: np.ndarray, kp: np.ndarray, box) -> Optional[str]:
    """後ろ姿と判定した人で、顔がこちらを向いていれば 前・左・右 を返す（見つからなければ None）。
    鼻先が顔の左右の端のどこにあるかで向きを決める（左寄り＝左。左右の答えのある写真で 79 対 2 で確かめた）"""
    fl = _get_face_landmarker()
    if not fl:
        return None
    mp, det = fl
    H, W = img.shape[:2]
    pts = [kp[i, :2] for i in (NOSE, L_EYE, R_EYE, L_EAR, R_EAR) if kp[i, 2] >= 0.2]
    if not pts:
        return None
    c = np.mean(pts, axis=0)
    sh = abs(kp[L_SH, 0] - kp[R_SH, 0]) if min(kp[L_SH, 2], kp[R_SH, 2]) >= 0.3 else (box[2] - box[0]) * 0.4
    r = max(40.0, 0.9 * sh)
    x1, y1, x2, y2 = int(max(0, c[0] - r)), int(max(0, c[1] - r)), int(min(W, c[0] + r)), int(min(H, c[1] + r))
    crop = np.ascontiguousarray(img[y1:y2, x1:x2, ::-1])
    if crop.shape[0] < 32 or crop.shape[1] < 32:
        return None
    res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
    if not res.face_landmarks:
        return None
    lm = res.face_landmarks[0]
    l, rr, n = lm[234].x, lm[454].x, lm[1].x
    w = abs(rr - l) * crop.shape[1]
    if w < BACK_FACE_MIN_W:
        return None   # 小さい顔は、後頭部や髪を顔と読み違えやすい
    q = (n - min(l, rr)) / abs(rr - l)
    if not 0.2 <= q <= 0.9:
        return None   # 鼻先が顔の外：顔の点が崩れている
    return "左" if q < 0.3 else "右" if q > 0.7 else "前"


def big_face_size(img: np.ndarray) -> float:
    """顔の点のモデルで見つけた、いちばん大きな顔の大きさ（写真の長辺に対する割合）。横倒し・逆さまの顔も回して探す。無ければ 0"""
    fl = _get_face_landmarker()
    if not fl:
        return 0.0
    mp, det = fl
    H, W = img.shape[:2]
    best = 0.0
    for k in range(4):
        a = np.ascontiguousarray(np.rot90(img, k)[:, :, ::-1])
        h, w = a.shape[:2]
        for f in det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=a)).face_landmarks:
            xs = [q.x for q in f]; ys = [q.y for q in f]
            best = max(best, max((max(xs) - min(xs)) * w, (max(ys) - min(ys)) * h) / max(H, W))
    return float(best)


def upside_face_orientation(img: np.ndarray) -> Optional[str]:
    """いちばん大きな顔が逆さま（頭頂が画面の下）なら、鼻先が顔の輪郭のどこにあるかで前・左・右を返す。
    左右は画面で鼻が寄っている側。逆さまでない時・顔の点が崩れている時は None"""
    fl = _get_face_landmarker()
    if not fl:
        return None
    mp, det = fl
    best = None
    for k in range(4):
        a = np.ascontiguousarray(np.rot90(img, k)[:, :, ::-1])
        h, w = a.shape[:2]
        for f in det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=a)).face_landmarks:
            xs = [q.x for q in f]; ys = [q.y for q in f]
            size = max((max(xs) - min(xs)) * w, (max(ys) - min(ys)) * h)
            if best is None or size > best[0]:
                P = np.array([[f[i].x * w, f[i].y * h] for i in (10, 152, 234, 454, 1)])   # 額の上・顎・輪郭の両端・鼻先
                for _ in range(k):
                    P = np.stack([-P[:, 1], P[:, 0]], axis=1)   # 回した写真の点を元の写真の向きへ戻す（平行移動は使わないので省く）
                best = (size, P)
    if best is None:
        return None
    top, chin, e1, e2, nose = best[1]
    up = top - chin
    if abs(float(np.degrees(np.arctan2(up[0], -up[1])))) < UPSIDE_FACE_DEG:
        return None
    if e1[0] > e2[0]:
        e1, e2 = e2, e1   # e1＝画面の左側の端
    v = e2 - e1
    n2 = float(v @ v)
    q = float((nose - e1) @ v) / n2 if n2 > 0 else -1.0
    if not 0.0 <= q <= 1.0:
        return None   # 鼻先が顔の外：顔の点が崩れている
    return "左" if q < UPSIDE_FRONT[0] else "右" if q > UPSIDE_FRONT[1] else "前"


def orientation_by_angles(rule_o: str, angles: Optional[MpPose]) -> str:
    """骨格ルールの判定を3次元の角度で上書きする（後ろ姿の判定や角度が取れない時は骨格ルールのまま）"""
    if angles is None or rule_o not in ("前", "左", "右"):
        return rule_o
    body, head = angles.body, angles.head
    if abs(body) > MP_BACK_DEG:
        return "後"
    s = body / MP_BODY_DEG + head / MP_HEAD_DEG
    o = "左" if s <= -1 else "右" if s >= 1 else "前"
    if o == "前" and abs(body) <= FACE_TURN_BODY and abs(head) >= FACE_TURN_DEG:
        o = "右" if head > 0 else "左"   # 体は正面でも、顔が左右を向いていればその側
    return o


# ---------------------------------------------------------------- 画像読み込み
def load_image(path: Path) -> np.ndarray:
    """EXIF 回転を補正し、長辺 MAX_SIDE 以下に縮小した BGR 画像を返す（日本語パス対応）"""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)  # 縮小のみ
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------- 主被写体の選択
def mp_find_person(img: np.ndarray):
    """人物検出で誰も見つからない時、MediaPipe で写真全体から人を探す（小さく写った人）。
    見つかれば人物検出と同じ形（枠, 17 点の骨格）で返す"""
    lm = _get_mp_landmarker()
    if not lm:
        return None
    mp, det = lm
    H, W = img.shape[:2]
    res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img[:, :, ::-1])))
    if not res.pose_landmarks:
        return None
    q = res.pose_landmarks[0]
    if sum(l.visibility > 0.5 for l in q) < 12:
        return None
    idx = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]   # MediaPipe の点 → 人物検出の 17 点
    kp = np.array([[q[i].x * W, q[i].y * H, q[i].visibility] for i in idx], dtype=np.float32)
    xs, ys = [l.x * W for l in q if l.visibility > 0.3], [l.y * H for l in q if l.visibility > 0.3]
    if not xs:
        return None
    hgt = max(ys) - min(ys)
    box = np.array([max(0, min(xs) - 0.1 * hgt), max(0, min(ys) - 0.12 * hgt), min(W, max(xs) + 0.1 * hgt), min(H, max(ys) + 0.05 * hgt)], dtype=np.float32)
    return box, kp


def prefer_sharp_person(result, main, img: np.ndarray):
    """いちばん大きい人が画面の端で切れていて体の点が少ない時、体の点がそろってピントの合った別の人がいれば、その人を主役にする。
    （手前を横切る人・座っている人など、ボケて切れた別人を主役にしてしまう対策。撮影者はモデルにピントを合わせる）"""
    if main is None or result.boxes is None or len(result.boxes) < 2:
        return main
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    def sharp(b):
        x1, y1, x2, y2 = [int(v) for v in b]
        roi = gray[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
        return float(cv2.Laplacian(roi, cv2.CV_64F).var()) if roi.size else 0.0

    mb, mk = main
    cut = mb[3] >= 0.98 * H or mb[0] <= 0.02 * W or mb[2] >= 0.98 * W
    if not SHARP_ANY and (not cut or int((mk[:, 2] > 0.5).sum()) >= 12):
        return main
    ms = sharp(mb)
    best = None
    for b, c, k in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy(), result.keypoints.data.cpu().numpy()):
        if np.allclose(b, mb) or c < 0.5 or int((k[:, 2] > 0.5).sum()) < 12:
            continue
        if sharp(b) >= (SHARP_MAIN_RATIO if cut else SHARP_ANY_RATIO) * max(ms, 1.0):
            area = (b[2] - b[0]) * (b[3] - b[1])
            if best is None or area > best[0]:
                best = (area, b, k)
    return main if best is None else (best[1], best[2])



def pick_main_person(result):
    """最も面積の大きい人物の (bbox[x1,y1,x2,y2], keypoints[17,3]) を返す"""
    if result.boxes is None or len(result.boxes) == 0 or result.keypoints is None:
        return None
    boxes = result.boxes.xyxy.cpu().numpy()
    kps = result.keypoints.data.cpu().numpy()  # (N, 17, 3) = x, y, conf
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    i = int(np.argmax(areas))
    if MAIN_NEEDS_POINTS and not (kps[i, :, 2] >= KP_CONF).any():
        # いちばん大きな枠に、はっきりした骨格の点が 1 つも無い（手前に突き出した足だけを人と拾った時など）：
        # 顔（鼻・両目）がはっきり写っている人物があれば、その中でいちばん大きいものを主役にする（2026-11-28 ブランコの写真 2026-11-01_0077）
        face = [j for j in range(len(boxes)) if min(kps[j, 0, 2], kps[j, 1, 2], kps[j, 2, 2]) >= KP_CONF]
        if face:
            i = max(face, key=lambda j: areas[j])
    return boxes[i], kps[i]


def confirm_main_person(result, main, img):
    """v2：一番大きい「人物」を MediaPipe で確かめる。骨格が取れず、他の人物候補で取れるならそちらを主役にする
    （街灯の飾りなどを人と見間違え、本物の人物が小さく写っている写真のため。候補が1人なら変えない）"""
    if main is None or len(result.boxes) < 2:
        return main
    boxes = result.boxes.xyxy.cpu().numpy()
    kps = result.keypoints.data.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    m = int(np.argmax(areas))
    # はっきり人と分かる主役（後ろ姿などで MediaPipe が取れないだけ）は変えない
    if confs[m] >= CONFIRM_MAX_CONF or mp_pose(img, main[0]) is not None:
        return main
    if CONFIRM_KEEP_FACE and seg_head(img, main[0]) is not None:
        # 枠の中に顔の肌が写っている＝本物の人（横顔で体が切れていて骨格が取れないだけ）なので変えない
        # （2026-10-04：木にもたれた横顔の主役が、後ろでぼけている人に切り替わっていた）
        return main
    for i in np.argsort(-areas)[1:]:
        ix = max(0.0, min(boxes[m, 2], boxes[i, 2]) - max(boxes[m, 0], boxes[i, 0]))
        iy = max(0.0, min(boxes[m, 3], boxes[i, 3]) - max(boxes[m, 1], boxes[i, 1]))
        if ix * iy > 0.3 * areas[i]:
            continue   # 主役と重なる枠（同じ人を二重に拾ったもの）は使わない
        if mp_pose(img, boxes[i]) is not None:
            return boxes[i], kps[i]
    return main


# ---------------------------------------------------------------- 顔縦幅の推定
def head_top_estimate(kp: np.ndarray, box: np.ndarray) -> float:
    """v2：横顔・後ろ向きで顔のパーツが一部しか見えない時の予備。
    人物の枠の上端を頭のてっぺんとみなし、鼻までの高さから顔縦幅を求める（正面の写真で測った比率）。
    両目が見えている時・鼻が見えない時・手が頭より上にある時は 0（使わない）"""
    c = kp[:, 2]
    if c[NOSE] < KP_CONF or (c[L_EYE] >= KP_CONF and c[R_EYE] >= KP_CONF):
        return 0.0
    if any(c[i] >= 0.3 and kp[i, 1] < kp[NOSE, 1] for i in (L_ELB, R_ELB, L_WRI, R_WRI)):
        return 0.0
    span = kp[NOSE, 1] - box[1]
    return float(span / HEAD_TOP_NOSE_RATIO / K_HEAD) if span > 0 else 0.0


def estimate_face_height(kp: np.ndarray, box: np.ndarray) -> float:
    vis = lambda i: kp[i, 2] >= KP_CONF
    dist = lambda a, b: float(np.linalg.norm(kp[a, :2] - kp[b, :2]))

    face_pts = [i for i in (NOSE, L_EYE, R_EYE, L_EAR, R_EAR) if vis(i)]
    ears = [i for i in (L_EAR, R_EAR) if vis(i)]

    # 1) 顔パーツから直接推定
    if ears and len(face_pts) >= 2:
        est = K_FACE_SPAN * max(dist(a, b) for a, b in combinations(face_pts, 2))
        return max(est, head_top_estimate(kp, box)) if HEAD_TOP_ON else est
    if vis(L_EYE) and vis(R_EYE):
        return K_EYE_DIST * dist(L_EYE, R_EYE)

    # 2) 顔が取れない（後ろ向き等）→ 肩・全身から推定
    body_est = []
    if vis(L_SH) and vis(R_SH):
        body_est.append(K_SHOULDER * dist(L_SH, R_SH))
    head_pts = [i for i in (L_EAR, R_EAR, L_EYE, R_EYE, NOSE) if vis(i)]
    sh_pts = [i for i in (L_SH, R_SH) if vis(i)]
    if head_pts and sh_pts:
        head_x, head_y = np.mean([kp[i, 0] for i in head_pts]), np.mean([kp[i, 1] for i in head_pts])
        sh_x, sh_y = np.mean([kp[i, 0] for i in sh_pts]), np.mean([kp[i, 1] for i in sh_pts])
        # v2：縦と横の大きい方（寝そべり・体を倒した構図では頭〜肩が横に並ぶ）
        span = max(sh_y - head_y, abs(sh_x - head_x))
        if span > 0:
            body_est.append(K_EAR_SHOULDER * span)
    if vis(L_ANK) or vis(R_ANK):
        # v2：縦と横の大きい方（横たわった全身は人物枠が横長になる）
        body_est.append(K_BODY_HEIGHT * max(box[3] - box[1], box[2] - box[0]))
    if not any(vis(i) for i in (L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK)):
        # 上半身のアップ（背中越し等）は肩キーポイントが内側に寄りがちなので枠の横幅も使う
        body_est.append(K_BOX_WIDTH * (box[2] - box[0]))
        # 後頭部のアップは頭頂がほぼ画面上端にあるので、肩の高さ（画面上端〜肩）からも推定
        # v2：人物が画面の上端に接している時だけ（遠くの小さな後ろ姿で頭を巨大に見積もらないように）
        if sh_pts and box[1] < 0.1 * (box[3] - box[1]):
            body_est.append(np.mean([kp[i, 1] for i in sh_pts]) / K_TOP_TO_SHOULDER)
    if body_est:
        return max(body_est)  # 横向きで肩幅が縮む等の過小評価を避ける

    # 3) 最終手段：人物枠の高さから粗推定
    return K_BODY_HEIGHT * (box[3] - box[1])


# ---------------------------------------------------------------- 向き判定
# 向きの決め方を変えたら、図解（orientation_doc.html）の文と図も直す（数値は orientation_doc.py が自動で入れる）
def classify_orientation(kp: np.ndarray, face_h: float) -> str:
    c = kp[:, 2]
    face_conf = max(c[NOSE], c[L_EYE], c[R_EYE])
    sh_ok = c[L_SH] >= KP_CONF and c[R_SH] >= KP_CONF
    eyes_ok = c[L_EYE] >= FRONT_EYE_CONF and c[R_EYE] >= FRONT_EYE_CONF

    # 後ろ：顔パーツ（目・鼻）が非検出
    if face_conf < BACK_FACE_CONF:
        return "後"
    # 後ろ：肩の左右がはっきり反転（正面なら本人の左肩は画像右側）かつ両目が揃っていない
    # （後頭部にも鼻などを誤検出することがあるため、肩の並びを優先する。
    #   横向きの人は肩が重なって僅かに反転するだけなので、反転量が顔の縦幅以上の時のみ）
    if (sh_ok and not eyes_ok
            and kp[R_SH, 0] - kp[L_SH, 0] > SH_CROSS_TH * face_h):
        return "後"

    if eyes_ok:
        # 両目が見えている：鼻が両目の中点からどれだけずれているかで判定
        # （髪で片耳が隠れても誤って横向きにならない）
        # ずれは両目を結ぶ線の方向で測る（首をかしげたポーズで傾きを横向きと誤認しないため）
        eye_mid = (kp[L_EYE, :2] + kp[R_EYE, :2]) / 2
        eye_vec = kp[L_EYE, :2] - kp[R_EYE, :2]
        eye_len2 = float(eye_vec @ eye_vec)
        yaw = float((kp[NOSE, :2] - eye_mid) @ eye_vec) / eye_len2 if eye_len2 > 0 else 0.0
        eye_dist = abs(kp[L_EYE, 0] - kp[R_EYE, 0])
        if c[NOSE] >= KP_CONF and abs(yaw) >= FRONT_YAW_TH:
            return "左" if yaw < 0 else "右"
        # 片耳だけ見えていて、その耳が同じ側の目から大きく離れている → 顔は反対側へ回っている
        # （耳は誤検出しやすいので、鼻のずれの向きと一致する場合のみ採用）
        if eye_dist > 0 and c[NOSE] >= KP_CONF and abs(yaw) >= EAR_YAW_TH:
            if (c[L_EAR] >= KP_CONF > c[R_EAR] and yaw < 0
                    and abs(kp[L_EAR, 0] - kp[L_EYE, 0]) / eye_dist >= EAR_GAP_TH):
                return "左"
            if (c[R_EAR] >= KP_CONF > c[L_EAR] and yaw > 0
                    and abs(kp[R_EAR, 0] - kp[R_EYE, 0]) / eye_dist >= EAR_GAP_TH):
                return "右"
    else:
        # 片目しか見えない：左右パーツの信頼度差で判定
        score = (c[L_EYE] + c[L_EAR]) - (c[R_EYE] + c[R_EAR])
        if score >= SIDE_SCORE_TH:
            return "左"
        if score <= -SIDE_SCORE_TH:
            return "右"

    # 正面候補：肩幅が十分広いか確認（狭ければ体が横を向いている）
    # 顔だけこちらを向いていても、体が横向きなら体の向きを優先する
    if sh_ok and face_h > 0:
        sw = abs(kp[L_SH, 0] - kp[R_SH, 0])
        if sw < NARROW_SH * face_h and c[NOSE] >= KP_CONF:
            mid = (kp[L_SH, 0] + kp[R_SH, 0]) / 2
            return "左" if kp[NOSE, 0] < mid else "右"
    return "前"


# ---------------------------------------------------------------- 距離区分
def head_cells(face_h: float, img_h: int) -> float:
    """頭（頭頂〜顎）が縦に何マス分あるか（画面からはみ出す分は数えない）"""
    return min(GRID, face_h * K_HEAD / (img_h / GRID))


def _bin_range(label: str) -> str:
    """区分の頭のマス数の範囲（「3〜4.5 マス」など。理由の表示用）"""
    los = [lo for lo, d in DISTANCE_BINS]
    for i, (lo, d) in enumerate(DISTANCE_BINS):
        if d == label:
            if i == 0:
                return f"{lo:g} マス以上"
            return f"{lo:g}〜{los[i - 1]:g} マス" if lo > 0 else f"{los[i - 1]:g} マス未満"
    return ""


def classify_distance(cells: float) -> str:
    for lower, label in DISTANCE_BINS:
        if cells >= lower:
            return label
    return "0.2風景"


# 距離の決め方を変えたら、図解（distance_doc.html）の文と図も直す（数値は distance_doc.py が自動で入れる）
def head_first(frame_label: str, why: list, img_h: int, img_w: int, roll_poly, head_seg, back_rect, face_h: float, kp=None) -> tuple:
    """頭のマス数で区分を決め、体の写り方（これまでの決まりの区分 frame_label）は境目に近い時だけ 1 段まで使う。
    頭＝実測した頭の枠の長いほうの辺。マス＝写真の長辺の 6 等分（縦長は縦、横長は横のマス）"""
    axis_h = False   # 頭の向き（頭頂→顎）が横に近いか
    if roll_poly is not None:
        P = np.array(roll_poly, dtype=float)
        L, how = max(np.hypot(*(P[1] - P[0])), np.hypot(*(P[2] - P[1]))), "顔の点のモデルで測った頭の枠"
        ax = P[2] - P[1]   # 枠の縦の辺＝頭頂→顎の向き
        axis_h = abs(ax[0]) > abs(ax[1])
    elif head_seg is not None and head_seg[2] is not None:
        r = head_seg[2]
        L, how = max(r[2] - r[0], r[3] - r[1]), "髪と顔の範囲で測った頭の枠"
        if SEG_CAP_EST > 0 and face_h and L > SEG_CAP_EST * face_h * K_HEAD:
            L, how = SEG_CAP_EST * face_h * K_HEAD, f"髪と顔の範囲が広すぎるので、顔の点から見積もった頭の {SEG_CAP_EST:g} 倍"
    elif back_rect is not None:
        r = back_rect
        L, how = max(r[2] - r[0], r[3] - r[1]), "頭頂〜耳の高さから測った頭の枠"
    else:
        L, how = face_h * K_HEAD, "顔の点（目・鼻・耳）から見積もった頭"
    side = "横" if img_w > img_h else "縦"
    hc = min(GRID, float(L) / (max(img_h, img_w) / GRID))
    lying_face = False
    if LYING_FACE_CELL and axis_h and img_h > img_w and float(L) / (img_w / GRID) >= LYING_FACE_MIN:
        hc, side, lying_face = min(GRID, float(L) / (img_w / GRID)), "横", True   # 寝ている人の顔のアップ：横のマスで数える
    head_label = classify_distance(hc)
    crown_cut = False
    if lying_face and roll_poly is not None:
        P = np.array(roll_poly, dtype=float)   # 頭の枠が画面の外へはみ出している＝頭頂が切れている（見えない頭頂は補って測っている）
        crown_cut = bool((P[:, 0] < -2).any() or (P[:, 0] > img_w + 2).any() or (P[:, 1] < -2).any() or (P[:, 1] > img_h + 2).any())
    if (LYING_FACE_SH_CLAV and lying_face and head_label == "5顎上" and not (LYING_CROWN_CUT_CHIN and crown_cut) and kp is not None
            and max(kp[L_SH, 2], kp[R_SH, 2]) >= LYING_FACE_SH):
        head_label = "4鎖骨上"   # 顎上かどうかは肩が写っているかで決める（頭頂が切れるほど寄った写真は肩があっても顎上）
    order = [d for _, d in DISTANCE_BINS]
    where = "頭が横向きの顔のアップなので横のマス" if lying_face else f"写真の長辺（{side}）の 6 等分"
    out = [f"頭 {hc:.2f} マス（{how}の長いほうの辺を、{where}で数えた）",
           f"頭の大きさから {head_label}（{_bin_range(head_label)}）" + ("。頭は顎上の大きさだが、肩が写っているので鎖骨上" if lying_face and classify_distance(hc) == "5顎上" and head_label == "4鎖骨上" else "")]
    label = head_label
    if frame_label in order and frame_label != head_label:
        i, j = order.index(head_label), order.index(frame_label)
        k = i + (1 if j > i else -1)                       # 体の写り方の側へ 1 段
        b = DISTANCE_BINS[min(i, k)][0]                     # その 2 つの区分の境目（マス）
        margin = HEAD_FIRST_MARGIN_LAND if img_w > img_h else HEAD_FIRST_MARGIN
        if img_w > img_h and order[min(i, k)] == "0.5全身":   # 全身と風景の境目
            margin = HEAD_FIRST_MARGIN_LAND_SCENE
        if b > 0 and abs(hc - b) / b <= margin:
            label = order[k]
            out.append(f"{head_label} → {label}：頭が境目 {b:g} マスに近く、体の写り方では {frame_label}")
        else:
            out.append(f"（参考）体の写り方では {frame_label}。頭が境目から離れているので頭の大きさのとおり")
    out += ["（参考）" + w for w in (why or [])]
    return label, hc, out


def _note(why: Optional[list], old: str, new: str, reason: str) -> str:
    """距離の区分を変えた時、その理由を why（判定シートに書く「距離の判断」）に足す"""
    if why is not None and new != old:
        why.append(f"{old} → {new}：{reason}")
    return new


def adjust_by_framing(label: str, kp: np.ndarray, face_h: float, img_h: int, why: Optional[list] = None,
                      angles=None, rolled: bool = False, top_frac: Optional[float] = None) -> str:
    """顔比率だけだと境目で揺れるので、写真の切れ位置で補正する"""
    # 2026-10-15：「足首は写っているが足先が切れている → 膝上」は外した（ユーザー判断：足首まで写っていれば全身。見直し 40 枚すべて全身）
    ankle = max(kp[L_ANK, 2], kp[R_ANK, 2])
    if label == "0.5全身" and ankle < ANKLE_OUT_CONF:
        if HEADROOM_TOP > 0 and top_frac is not None and top_frac >= HEADROOM_TOP:
            # 人物の上に空間を大きく取った構図（人が画面の下の方）：足元を見せない意図があるので全身のまま（2026-10-15 ユーザー）
            if why is not None:
                why.append(f"足首は写っていないが、人物の上に空間を大きく取っている（人物の上端が画面の上から {top_frac:.0%}）ので 0.5全身 のまま")
            return label
        if (angles is not None and angles.cut is not None and angles.knee is not None
                and angles.cut > angles.knee + KNEE_BELOW_MARGIN):
            # 2026-10-15：スカートなどで足首が見えなくても、膝よりはっきり下まで写っていれば全身（見直し 66 枚で決めた）
            if why is not None:
                why.append("足首は写っていないが、膝より下まで写っているので 0.5全身 のまま")
            return label
        return _note(why, label, "1.5膝上", "足元が写っていない（膝のあたりで切れている）")   # 座り・寄りの横顔など
    if label == "1.5膝上" and ankle >= ANKLE_IN_CONF:
        return _note(why, label, "0.5全身", "足元まで写っている")
    sh = [kp[i, 1] for i in (L_SH, R_SH) if kp[i, 2] >= KP_CONF]
    tilted = CHEST_TILT_SKIP > 0 and (lambda t: t is not None and CHEST_TILT_SKIP <= abs(t) <= 180 - CHEST_TILT_SKIP)(subject_tilt(kp))
    if label == "4鎖骨上" and sh and face_h > 0 and not rolled and not tilted:   # 顔や体が横倒し（寝そべり）だと縦で測る意味がない
        below = (img_h - np.mean(sh)) / face_h  # 肩より下に写っている長さ（顔縦幅単位）
        if below >= CHEST_BELOW_SH:
            return _note(why, label, "2胸上", "肩より下が長く写っている")
    return label


# ---------------------------------------------------------------- 1枚処理
class Verdict(NamedTuple):
    o: str                      # 向き
    d: str                      # 距離区分
    cells: object = ""          # 頭の縦マス数（測れない時は ""）
    meas: Optional[dict] = None  # 学習用の数値（名前付き。ルールの判定 rule_o / rule_d も含む）


def measurements(kind: str, img_h: int, img_w: int, n_person: int, main=None, face_h=None,
                 angles=None, yolo_o=None) -> dict:
    """学習に使う数値を名前付きで集める。取れない値は None（学習側で欠損として扱う）"""
    m = {"kind": kind, "n_person": n_person}
    if main is None:
        return m
    box, kp = main
    c = kp[:, 2]
    m.update(box_h=(box[3] - box[1]) / img_h, box_w=(box[2] - box[0]) / img_w,
             box_top=box[1] / img_h, box_bottom=box[3] / img_h,
             c_sh=max(c[L_SH], c[R_SH]), c_hip=max(c[L_HIP], c[R_HIP]),
             c_knee=max(c[L_KNEE], c[R_KNEE]), c_ank=max(c[L_ANK], c[R_ANK]))
    if face_h:
        names = ["yaw", "c_nose", "c_leye", "c_reye", "c_lear", "c_rear", "eye_diff", "ear_diff",
                 "sh_dx", "hip_dx", "nose_sh", "torso_shift", "elb_dx", "wr_dx"]
        m.update(zip(names, orientation_features(kp, face_h)))
        m["face_h"] = face_h / img_h
        m["cells"] = head_cells(face_h, img_h)
        sh = [kp[i, 1] for i in (L_SH, R_SH) if c[i] >= KP_CONF]
        m["below_sh"] = (img_h - np.mean(sh)) / face_h if sh else None
        ank = [kp[i, 1] for i in (L_ANK, R_ANK) if c[i] >= ANKLE_OUT_CONF]
        m["ank_gap"] = (img_h - max(ank)) / face_h if ank else None
    m["yolo_o"] = yolo_o
    m["mp_ok"] = angles is not None
    if angles is not None:
        m.update(mp_body=angles.body, mp_head=angles.head, mp_cut=angles.cut,
                 mp_knee=angles.knee, mp_knee_vis=angles.knee_vis,
                 mp_toe_gap=angles.toe_gap, mp_toe_vis=angles.toe_vis)   # v2：膝の位置（学習の数値 NUM_KEYS には入れない）
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in m.items()}


def orientation_features(kp: np.ndarray, face_h: float) -> list:
    """向きの学習に使う骨格の数値（顔縦幅で正規化）。学習方式の試算で効果があった組み合わせ"""
    c = kp[:, 2]
    fh = max(face_h, 1.0)
    ev = kp[L_EYE, :2] - kp[R_EYE, :2]
    em = (kp[L_EYE, :2] + kp[R_EYE, :2]) / 2
    yaw = float((kp[NOSE, :2] - em) @ ev) / float(ev @ ev) if ev @ ev > 0 else 0.0
    shm = (kp[L_SH, :2] + kp[R_SH, :2]) / 2
    hipm = (kp[L_HIP, :2] + kp[R_HIP, :2]) / 2
    hip_ok = min(c[L_HIP], c[R_HIP]) > 0.5
    f = [np.clip(yaw, -2, 2), c[NOSE], c[L_EYE], c[R_EYE], c[L_EAR], c[R_EAR],
         c[L_EYE] - c[R_EYE], c[L_EAR] - c[R_EAR],
         (kp[L_SH, 0] - kp[R_SH, 0]) / fh,
         (kp[L_HIP, 0] - kp[R_HIP, 0]) / fh * hip_ok,
         (kp[NOSE, 0] - shm[0]) / fh,
         (shm[0] - hipm[0]) / fh * hip_ok,
         (kp[7, 0] - kp[8, 0]) / fh * (min(c[7], c[8]) > 0.5),     # 肘
         (kp[9, 0] - kp[10, 0]) / fh * (min(c[9], c[10]) > 0.5)]   # 手首
    return [round(float(v), 4) for v in np.nan_to_num(np.array(f, dtype=np.float64))]


def face_sideways(kp: np.ndarray, tl: float) -> bool:
    """顔が横倒しで、頭のてっぺん（鼻 → 両目の中心）が体の傾き tl と同じ側を向いているか（2026-11-28）"""
    if min(kp[NOSE, 2], kp[L_EYE, 2], kp[R_EYE, 2]) < KP_CONF:
        return False
    up = (kp[L_EYE, :2] + kp[R_EYE, :2]) / 2 - kp[NOSE, :2]
    if np.hypot(*up) < 1:
        return False
    ang = float(np.degrees(np.arctan2(up[0], -up[1])))   # 0＝頭頂が上、+90＝右、-90＝左
    return LYING_SIDE_DEG <= abs(ang) <= 180 - LYING_SIDE_DEG and (ang > 0) == (tl > 0)


def subject_tilt(kp: np.ndarray, use_face: bool = True) -> Optional[float]:
    """v2：人物の傾き（度）。0＝まっすぐ立つ、+90＝頭が右、-90＝頭が左、±180＝逆さま。測れなければ None"""
    c = kp[:, 2]
    mid = lambda a, b: (kp[a, :2] + kp[b, :2]) / 2 if c[a] >= KP_CONF and c[b] >= KP_CONF else None
    top, bottom = mid(L_SH, R_SH), mid(L_HIP, R_HIP)
    if top is None or bottom is None:          # 腰が無ければ 鼻→肩 で測る
        top = kp[NOSE, :2] if c[NOSE] >= KP_CONF else None
        bottom = mid(L_SH, R_SH)
    if (top is None or bottom is None) and use_face:   # 顔のアップ：鼻→目（目は鼻より上にある）で測る
        eyes = [kp[i, :2] for i in (L_EYE, R_EYE) if c[i] >= KP_CONF]
        top = np.mean(eyes, axis=0) if eyes else None
        bottom = kp[NOSE, :2] if c[NOSE] >= KP_CONF else None
    if top is None or bottom is None:
        return None
    u = top - bottom
    if np.hypot(*u) < 1:
        return None
    return float(np.degrees(np.arctan2(u[0], -u[1])))


def upright_rotation(model: YOLO, img: np.ndarray, imgsz: int) -> int:
    """v2：人物が横倒し・逆さまに写っていたら、まっすぐ立つように回す回数（反時計回り90°単位 0〜3）を返す。
    そのままで人が見つからない時は、90°・270°回して、はっきり人と分かる向きを探す"""
    def look(k):
        """k 回（反時計回り90°）回した写真で主役を探し、（まっすぐ立っているか, 確信度×骨格の点の数）を返す"""
        im = np.ascontiguousarray(np.rot90(img, k)) if k else img
        r = _predict(model, im, imgsz=imgsz, conf=PERSON_CONF, device="cpu", verbose=False)[0]
        main = pick_main_person(r)
        if SHARP_MAIN:
            main = prefer_sharp_person(r, main, im)   # 手前のボケた別人の傾きで回さない
        if main is None:
            return None
        t = subject_tilt(main[1])
        conf = max((float(b.conf) for b in r.boxes if np.allclose(b.xyxy[0].cpu().numpy(), main[0])), default=0.0)
        b = main[0]
        area = float((b[2] - b[0]) * (b[3] - b[1])) / (im.shape[0] * im.shape[1])   # 人物の枠の面積（画面に対する割合）
        return (t is not None and abs(t) <= ROTATE_MIN_TILT), conf * int((main[1][:, 2] > 0.5).sum()), t, area

    first = look(0)
    if first is not None and ((first[2] is not None and abs(first[2]) <= ROTATE_START_TILT)
                              or (first[2] is None and first[1] >= ROTATE_KEEP_SCORE)):
        return 0          # まっすぐ写っている（傾きを測れなくても、はっきり人と分かる）ならそのまま
    # 横倒し・逆さま・人がはっきりしない：4つの向きで探し、まっすぐ立って一番はっきり人と分かる向きを使う
    best, best_score = 0, (first[1] if first is not None else 0.0)
    for k in (1, 2, 3):
        r = look(k)
        # 回した向きで見つかった人が、元の向きの人よりずっと小さければ別の物（窓の中の物など）なので使わない
        same_size = first is None or r is None or r[3] >= ROTATE_MIN_AREA_RATIO * first[3]
        if r is not None and r[0] and same_size and r[1] >= ROTATE_GAIN * max(best_score, 0.5) and r[1] >= ROTATE_MIN_SCORE:
            best, best_score = k, r[1]
    return best


def analyze(model: YOLO, img: np.ndarray, imgsz: int):
    """v2：人物の向きに合わせて写真を回してから判定する（マス目は回した後の縦を6等分）"""
    global _MEMO
    _MEMO = {}
    try:
        return _analyze(model, img, imgsz)
    finally:
        _MEMO = None


def _analyze(model: YOLO, img: np.ndarray, imgsz: int):
    k = upright_rotation(model, img, imgsz)
    v = _analyze_upright(model, np.ascontiguousarray(np.rot90(img, k)) if k else img, imgsz)
    if k:
        # 向きは「写真を回さずに、そのまま見た時」で決める（ユーザー方針）。距離だけ回した写真で測る
        v0 = _analyze_upright(model, img, imgsz)
        if v0.o not in ("人物なし", "顔なし"):
            v = v._replace(o=v0.o)
            if v.meas is not None:
                v.meas["rule_o"] = v0.o
                if KEEP_FLAGS_ROT:
                    for f in ("lying", "face_fix"):
                        v.meas.pop(f, None)
                        if (v0.meas or {}).get(f):
                            v.meas[f] = True
        elif v0.o == "人物なし" and rot_only_doubtful(model, np.ascontiguousarray(np.rot90(img, k)), imgsz):
            return v0   # そのままの向きでは誰も見つからず、回した時の人も物の読み違いらしい
    if k and v.meas is not None:
        v.meas["rot"] = k * 90
        if v.meas.get("ov"):
            v.meas["ov"] = unrotate_overlay(v.meas["ov"], k)
    return v


def rot_only_doubtful(model: YOLO, img: np.ndarray, imgsz: int) -> bool:
    """写真を回した時にだけ見つかった人が、物の読み違いらしいか（img：回した写真）"""
    r = _predict(model, img, imgsz=imgsz, conf=PERSON_CONF, device="cpu", verbose=False)[0]
    main = pick_main_person(r)
    if main is None or max(float(b.conf) for b in r.boxes) >= ROT_ONLY_MIN_CONF:
        return False
    return mp_pose(img, main[0]) is None


def unrotate_overlay(ov: dict, k: int) -> dict:
    """v2：回して判定した時の検出範囲（0〜1）を、元の写真の向きに戻す（np.rot90 で反時計回りに k 回回した分）"""
    def pt(x, y):
        for _ in range(k % 4):
            x, y = 1 - y, x     # 反時計回り90°の逆（回した画像の点 → 回す前の画像の点）
        return x, y
    def rect(r):
        (x1, y1), (x2, y2) = pt(r[0], r[1]), pt(r[2], r[3])
        return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
    out = {}
    for key, r in ov.items():
        out[key] = [list(pt(*p)) for p in r] if key in ("pts", "headpoly") else rect(r)
    return out


ROT_POSE = os.environ.get("PJ_ROT_POSE", "0") == "1"   # 顔が大きく傾いた人は、頭が上になるよう写真を回して骨格を取り直し、画面の点の表示に使う（判定に使うと距離の当たりが減り、表示もほとんど変わらなかったので使わない。2026-10-16）
ROT_POSE_MIN = 30   # 目を結ぶ線がこの角度以上傾いた時だけ


def rotated_pose(model: YOLO, img: np.ndarray, imgsz: int, box, kp):
    """顔が傾いた人：頭が上になる向きに写真を回して骨格を取り直し、点を元の写真の座標に戻す。良くならなければ None"""
    if min(kp[L_EYE, 2], kp[R_EYE, 2], kp[NOSE, 2]) < 0.3:
        return None
    roll = float(np.degrees(np.arctan2(kp[R_EYE, 1] - kp[L_EYE, 1], kp[R_EYE, 0] - kp[L_EYE, 0])))
    eyes = (kp[L_EYE, :2] + kp[R_EYE, :2]) / 2
    best = None
    for ang in ((roll + 180) % 360 - 180, (roll + 360) % 360 - 180):   # 目の線が水平になる 2 つの向き（頭が上・下）
        a = (ang + 180) % 360 - 180
        if abs((a + 90) % 180 - 90) < ROT_POSE_MIN and abs(a) < 90:
            continue
        H, W = img.shape[:2]
        M = cv2.getRotationMatrix2D((float(eyes[0]), float(eyes[1])), a, 1.0)
        cs, sn = abs(M[0, 0]), abs(M[0, 1])
        nW, nH = int(H * sn + W * cs), int(H * cs + W * sn)
        M[0, 2] += nW / 2 - eyes[0]
        M[1, 2] += nH / 2 - eyes[1]
        nose = M @ np.array([kp[NOSE, 0], kp[NOSE, 1], 1.0])
        if nose[1] < nH / 2:
            continue   # 鼻が目より上＝逆さま。もう一方の向きを使う
        rot = cv2.warpAffine(img, M, (nW, nH), borderValue=(0, 0, 0))
        r = _predict(model, rot, imgsz=imgsz, conf=PERSON_CONF, device="cpu", verbose=False)[0]
        if r.boxes is None or not len(r.boxes) or r.keypoints is None:
            continue
        bs, ks = r.boxes.xyxy.cpu().numpy(), r.keypoints.data.cpu().numpy()
        inside = [i for i, b in enumerate(bs) if b[0] <= nW / 2 <= b[2] and b[1] <= nH / 2 <= b[3]]
        if not inside:
            continue
        i = max(inside, key=lambda j: (bs[j, 2] - bs[j, 0]) * (bs[j, 3] - bs[j, 1]))
        Mi = cv2.invertAffineTransform(M)
        k = ks[i].copy()
        xy = np.c_[k[:, :2], np.ones(17)] @ Mi.T
        k[:, :2] = xy
        if best is None or k[:, 2].sum() > best[:, 2].sum():
            best = k
    if best is None or best[:, 2].sum() < kp[:, 2].sum() + 1.0:
        return None   # 回しても骨格がはっきりしなければ使わない
    return best


def _analyze_upright(model: YOLO, img: np.ndarray, imgsz: int):
    img_h = img.shape[0]

    result = _predict(model, img, imgsz=imgsz, conf=PERSON_CONF,
                           device="cpu", verbose=False)[0]
    main = pick_main_person(result)
    if main is None and imgsz < RETRY_IMGSZ:
        # v2：柵・看板に隠れた人物は小さい解像度では見落とすので、大きくして探し直す。
        # 大きくすると建物や葉を人と間違えやすいので、はっきり人と分かる時（確信度・骨格の点の数）だけ採用
        retry = _predict(model, img, imgsz=RETRY_IMGSZ, conf=RETRY_MIN_CONF, device="cpu", verbose=False)[0]
        cand = pick_main_person(retry)
        if cand is not None and int((cand[1][:, 2] > 0.5).sum()) >= RETRY_MIN_KP:
            result, main = retry, cand
    if main is None:
        # v2：確信度は低いが骨格の点がたくさん取れている人（木陰・人混みの中など）は人物とみなす
        low = _predict(model, img, imgsz=imgsz, conf=LOW_CONF, device="cpu", verbose=False)[0]
        cand = pick_main_person(low)
        if cand is not None and int((cand[1][:, 2] > 0.5).sum()) >= LOW_MIN_KP:
            result, main = low, cand
    if main is None and LOW_MP:
        # 大きい解像度・低い確信度で見つかる人は、MediaPipe でも骨格が取れれば人物とみなす（木陰・逆光の小さな人など）
        low2 = _predict(model, img, imgsz=RETRY_IMGSZ, conf=LOW_CONF, device="cpu", verbose=False)[0]
        cand = pick_main_person(low2)
        if cand is not None and int((cand[1][:, 2] > 0.5).sum()) >= 8 and mp_pose(img, cand[0]) is not None:
            result, main = low2, cand
    mp_found = False
    if main is None and MP_FALLBACK:
        cand = mp_find_person(img)
        if cand is not None:
            main, mp_found = cand, True
    main = confirm_main_person(result, main, img) if not mp_found else main
    if SHARP_MAIN and not mp_found:
        main = prefer_sharp_person(result, main, img)
    if main is not None and not mp_found and weak_detection(result, main, img):
        main = None   # v2：確信度が低く骨格の点もほとんど無い検出（地面の模様など）は人物とみなさない
        if WEAK_SWITCH:
            # 主役が誤検出らしくても、ほかに確かな人物が見つかっていれば、その中でいちばん大きい人を主役にする
            # （2026-12-12 ガラス越しの全身を確信度 0.33 の大きな枠で拾い、上半身の確かな枠 0.76 を使わずに「人物なし」になった 2026-11-23_0046）
            bx = result.boxes.xyxy.cpu().numpy()
            kk = result.keypoints.data.cpu().numpy()
            ar = (bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])
            for j in sorted(range(len(bx)), key=lambda j: -ar[j]):
                # 切り替え先は、はっきり見える骨格の点が WEAK_SWITCH_MIN_KP 以上ある人だけ
                # （寝転んだ顔の大写しの写真は、確信度 0.70 でも点が 4 つで、切り替えると誤った）
                if int((kk[j, :, 2] > 0.5).sum()) >= WEAK_SWITCH_MIN_KP and not weak_detection(result, (bx[j], kk[j]), img):
                    main = (bx[j], kk[j])
                    break
    disp_kp = None   # 表示用の骨格（回して取り直した時）
    if ROT_POSE and main is not None and not mp_found:
        k = main[1]
        if min(k[L_EYE, 2], k[R_EYE, 2]) >= 0.3:
            r0 = float(np.degrees(np.arctan2(k[R_EYE, 1] - k[L_EYE, 1], k[R_EYE, 0] - k[L_EYE, 0])))
            if abs((r0 + 90) % 180 - 90) >= ROT_POSE_MIN:
                k2 = rotated_pose(model, img, imgsz, main[0], k)
                if k2 is not None:
                    disp_kp = k2   # 頭を上にして取り直した骨格（画面の点の表示だけに使う）
    n_person = 0 if result.boxes is None else len(result.boxes)
    img_w = img.shape[1]

    # 人が何人写っていても、一番大きく写っている人（主役）で判定する。
    # （主役が見分けられない人混みかどうかは数値では判別できず、主役の向きを付けたい写真のほうが多かった）

    no_head = main is not None and (
        max(main[1][:R_SH + 1, 2]) < NO_HEAD_CONF
        # v2：顔の点が1つも無く人物が画面の上端に接している時も「頭が画面外」とみなす
        # （着物の袖などを肩と見間違えて、肩だけ見つかることがあるため）
        or (max(main[1][:R_EAR + 1, 2]) < NO_HEAD_CONF and main[0][1] < 0.02 * img_h))
    if no_head:
        c = main[1][:, 2]
        if min(c[L_HIP], c[R_HIP]) >= KP_CONF and min(c[L_KNEE], c[R_KNEE]) >= KP_CONF:
            # 頭が画面の上で切れた下半身のカット（歩き去る足元など）。
            # 頭が無いと骨格から前後を判別できないため、この種のカットで多い「後」を初期値にする
            m = measurements("headless", img_h, img_w, n_person, main)
            m["why"] = ["頭が画面の上で切れていて、頭の大きさを測れない"]
            return Verdict(HEADLESS_ORIENT, HEADLESS_DIST, meas=m)
        if face_skin_ratio(img) >= CLOSEUP_SKIN_RATIO:
            # v2：顔の点は取れないが画面の大部分が顔の肌（横顔・逆さまの顔のパーツの超アップ）→ 顎上
            m = measurements("faceskin", img_h, img_w, n_person, main)
            m.update(rule_o="前", rule_d="5顎上", cells=GRID,
                     why=[f"顔の点は取れないが、画面の {face_skin_ratio(img):.0%} が顔の肌（顔のアップ）"])
            return Verdict("前", "5顎上", GRID, m)
        # 手元・着物の柄のアップなど、体の向きも写っている範囲も判断できない
        m = measurements("noface", img_h, img_w, n_person, main)
        m["why"] = ["顔が見つからず、頭の大きさを測れない"]
        return Verdict("顔なし", "判定不可", meas=m)

    by_body = False   # 頭の大きさを背丈から見積もったか（理由の表示用）
    lying = False     # 寝ている人として向きを決めたか（学習した判定で上書きしない）
    face_fix = False  # 大きな顔が写っているので「後」から直したか（学習した判定で上書きしない）
    if main is not None:
        box, kp = main
        face_h = estimate_face_height(kp, box)
        angles = mp_pose(img, box)
        yolo_o = classify_orientation(kp, face_h)
        orientation = orientation_by_angles(yolo_o, angles)
        if {yolo_o, orientation} == {"左", "右"} and max(kp[L_SH, 2], kp[R_SH, 2]) < NO_SH_FLIP_CONF:
            orientation = yolo_o   # 肩が写っていない超アップでは、体の角度が当てにならない
        if orientation == "後":
            bf = back_face_orientation(img, kp, box)
            if bf:
                orientation = bf   # 体は後ろ向きでも、顔はこちらを向いている
        if orientation == "後" and angles is not None and big_face_size(img) >= BIG_FACE_NOT_BACK:
            # 大きな顔が写っているのに「後」：YOLO の目・鼻の読み違い（仰向け・手前の手など）。3 次元の角度で決め直す（そこでも後ろなら後のまま）
            orientation = orientation_by_angles("前", angles)
            if UPSIDE_FACE and orientation == "後":
                # それでも後ろで、顔が逆さまなら、体の角度が当てにならないので顔の点だけで決める
                orientation = upside_face_orientation(img) or orientation
            face_fix = orientation != "後"
        if (EYES_NOT_BACK and orientation == "後"
                and min(kp[NOSE, 2], kp[L_EYE, 2], kp[R_EYE, 2]) >= EYES_NOT_BACK_CONF):
            # v2：両目と鼻がはっきり見えていれば後ろ姿ではない（寝そべり・逆さまの顔で体の向きを読み違えるため）
            orientation = "前"
        if LYING_SIDE_DEG > 0:
            # 寝ている人（体が横倒し）は、画面で頭がある側を向きとする（頭が右端・体が左なら右）
            # 体（肩→腰、腰が無ければ鼻→肩）の傾きだけで見る。顔だけの傾き（見上げた横顔・顔のアップ）は寝ているとみなさない（2026-10-16）
            tl = subject_tilt(kp, use_face=False)
            if (tl is not None and min(kp[L_HIP, 2], kp[R_HIP, 2]) < KP_CONF and min(kp[L_SH, 2], kp[R_SH, 2]) >= KP_CONF
                    and abs(kp[L_SH, 1] - kp[R_SH, 1]) < abs(kp[L_SH, 0] - kp[R_SH, 0])):
                tl = None   # 腰が見えず肩の線が横向き（机に顎を乗せた写真など）：頭が肩の横にあっても寝ていない
            if tl is not None and (LYING_SIDE_DEG <= abs(tl) <= 180 - LYING_SIDE_DEG
                                   or (LYING_FACE_KEEP and LYING_HALF_DEG <= abs(tl) <= 180 - LYING_HALF_DEG
                                       and (box[3] - box[1]) < LYING_FLAT_BOX * (box[2] - box[0]) and face_sideways(kp, tl))):
                orientation = "右" if tl > 0 else "左"
                lying = True
            elif (LYING_FACE_CLOSE and tl is None
                  and (min(kp[L_SH, 2], kp[R_SH, 2]) if LYING_CLOSE_ONE_SH else max(kp[L_SH, 2], kp[R_SH, 2])) < KP_CONF
                  and min(kp[NOSE, 2], kp[L_EYE, 2], kp[R_EYE, 2]) >= KP_CONF):
                # 肩が写っていない顔の大写し：鼻 → 両目の中心（＝頭頂の向き）が大きく横倒しなら寝ている
                up = (kp[L_EYE, :2] + kp[R_EYE, :2]) / 2 - kp[NOSE, :2]
                ang = float(np.degrees(np.arctan2(up[0], -up[1])))   # 0＝頭頂が上、+90＝右、-90＝左
                if LYING_CLOSE_DEG <= abs(ang) <= 180 - LYING_CLOSE_DEG:
                    orientation = "右" if ang > 0 else "左"
                    lying = True
            elif LYING_FACE and min(kp[NOSE, 2], kp[L_EYE, 2], kp[R_EYE, 2]) >= KP_CONF:
                # 体の傾きで分からない顔のアップなど：鼻 → 両目の中心（＝頭頂の向き）が横向きなら、その側を頭がある側とする
                up = (kp[L_EYE, :2] + kp[R_EYE, :2]) / 2 - kp[NOSE, :2]
                ang = float(np.degrees(np.arctan2(up[0], -up[1])))   # 0＝頭頂が上、+90＝右、-90＝左
                if LYING_SIDE_DEG <= abs(ang) <= 180 - LYING_SIDE_DEG:
                    orientation = "右" if ang > 0 else "左"
            if LYING_MP and not lying:
                side = lying_side(angles)
                if side and lying_confirmed(img, box, side):
                    orientation, lying = side, True
        if max(kp[L_ANK, 2], kp[R_ANK, 2]) >= ANKLE_IN_CONF:
            # 足元まで写っている時は背丈からの目安を下限にする
            # （後ろ姿・振り返りは耳〜鼻の間隔が縮み、顔を小さく見積もりがちなため）
            by_body = K_BODY_HEIGHT * (box[3] - box[1]) > face_h
            face_h = max(face_h, K_BODY_HEIGHT * (box[3] - box[1]))
    else:
        # 人物が取れない超アップ対策：Haar で顔を直接検出
        faces = []
        if _face_cascade is not None:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            min_side = int(min(img.shape[:2]) * 0.2)
            faces = _face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side))
        if len(faces) > 0 and mp_pose(img, (0, 0, img.shape[1], img.shape[0])) is None:
            faces = []   # v2：踏切の標識などを顔と間違えるので、MediaPipe でも人の骨格が取れる時だけ顔とみなす
        if len(faces) == 0 and face_skin_ratio(img) >= CLOSEUP_SKIN_RATIO:
            # v2：人も顔も見つからないが、画面の大部分が顔の肌（目元などのパーツだけの超アップ）→ 顎上。
            # 向きは顔のパーツがこちらを向いている前提で「前」
            m = measurements("faceskin", img_h, img.shape[1], n_person)
            m.update(rule_o="前", rule_d="5顎上", cells=GRID,
                     why=[f"人物は見つからないが、画面の {face_skin_ratio(img):.0%} が顔の肌（顔のアップ）"])
            return Verdict("前", "5顎上", GRID, m)
        if len(faces) == 0:
            # v2：人物が見つからない写真は距離を決めない（足元のアップなども「風景」にしない）
            m = measurements("noperson", img_h, img_w, n_person)
            m["why"] = ["人物が見つからず、頭の大きさを測れない"]
            return Verdict("人物なし", "判定不可", meas=m)
        fx, fy, fw, h = max(faces, key=lambda f: f[2] * f[3])
        face_h = h * 1.25  # Haar 枠（眉〜口）→ 額〜顎に補正
        orientation = "前"

    cells = head_cells(face_h, img_h)
    how = ("顔の枠から見積もった" if main is None else
           "足元まで写っているので背丈から見積もった" if by_body else "顔の点（目・鼻・耳）から見積もった")
    face_ok = main is not None and kp[L_EYE, 2] >= KP_CONF and kp[R_EYE, 2] >= KP_CONF   # 両目が見える＝今の推定が効く
    head_out = main is not None and head_out_of_frame(kp, face_h, img_h)
    roll = None   # 目を結ぶ線の傾き（-90〜90°）
    if face_ok:
        roll = float(np.degrees(np.arctan2(kp[R_EYE, 1] - kp[L_EYE, 1], kp[R_EYE, 0] - kp[L_EYE, 0])))
        roll = (roll + 90) % 180 - 90
    face_rolled = ROLL_SEG_DEG > 0 and roll is not None and abs(roll) >= ROLL_SEG_DEG
    roll_rect = roll_poly = roll_pts = None
    mesh_pts = None   # 顔の点のモデルで取れた目と鼻の位置（表示用）
    roll_below = None
    if face_rolled or (MESH_ALL and face_ok):
        up = seg_head_upright(img, box, kp, roll, est_len=face_h * K_HEAD if (ROLL_NOMESH_EST and face_rolled) else None)
        if up is not None:
            # 頭の向き（目を結ぶ線に直角）に沿った長さを、縦は縦のマス・横は横のマスで数える
            r2 = (up[3] + 90) % 180 - 90   # 顔の点で測り直した傾き（-90〜90°）
            t = np.radians(r2)
            cv_, ch_ = up[0] * abs(np.cos(t)) / (img_h / GRID), up[0] * abs(np.sin(t)) / (img_w / GRID)
            cells = min(GRID, float(np.hypot(cv_, ch_)) * (1.0 if face_rolled else MESH_SCALE))
            roll_rect = up[1]
            roll_poly = up[2]
            if face_rolled:
                roll = r2
                roll_pts = up[4]
                how = f"顔が傾いている（目を結ぶ線が {abs(roll):.0f}°）ので、顔を起こして頭頂〜顎の長さを測った"
                if len(up) > 5 and up[5]:
                    how = (f"顔が傾いている（目を結ぶ線が {abs(roll):.0f}°）が、顔の点のモデルで顔が見つからないので、"
                           "顔の点（目・鼻・耳）から見積もった頭の長さを傾きに沿って数えた")
            else:
                how = "顔の点のモデルで頭頂〜顎の長さを測った"
        else:
            face_rolled = False
    if MESH_PROFILE and main is not None and not face_ok and roll_rect is None and orientation != "後":
        # 横顔：髪と顔の範囲で測ると、暗い服や長い髪、手や膝の肌まで頭に入ることがあるので、まず顔の点のモデルで測る
        fp = [kp[i, :2] for i in (NOSE, L_EYE, R_EYE, L_EAR, R_EAR) if kp[i, 2] >= KP_CONF]
        if len(fp) >= 2:
            fc = np.mean(np.array(fp), axis=0)
            # 横顔は顔の縦の線での回し直しが当てにならないので、1 回だけ測る
            up = seg_head_upright(img, box, kp, 0.0, _retry=False, _mesh_only=True,
                                  center=(float(fc[0]), float(fc[1])), size=max(face_h / 2.5, 8.0))
            if up is not None:
                t = np.radians((up[3] + 90) % 180 - 90)
                cells = min(GRID, float(np.hypot(up[0] * abs(np.cos(t)) / (img_h / GRID), up[0] * abs(np.sin(t)) / (img_w / GRID))) * MESH_PROFILE_SCALE)
                roll_rect, roll_poly = up[1], up[2]
                how = "横顔なので、顔の点のモデルで頭頂〜顎の長さを測った"
    use_seg = main is not None and HEAD_SEG_MODE and roll_rect is None and (HEAD_SEG_MODE != "fb" or not face_ok
                                                                             or SEG_DISAGREE > 0 or head_out)
    head_seg = seg_head(img, box) if use_seg else None
    if head_seg is not None:
        # v2：髪＋顔の範囲を直接測った頭の大きさ。縦は縦の1マス、横は横の1マスで数え、大きい方を採る（ユーザー選択A）
        cv, ch = head_seg[0] / (img_h / GRID), head_seg[1] / (img_w / GRID)
        seg_cells = min(GRID, max(cv, ch) if HEAD_SEG_MODE in ("max", "fb") else cv)
        if HEAD_SEG_MODE != "fb" or not face_ok:
            cells = seg_cells
            how = "両目が見えないので" +                 f"髪と顔の範囲を直接測り、縦 {cv:.2f}・横 {ch:.2f} マスの大きいほうを使った"
        elif SEG_DISAGREE > 0 and cv > 0 and cells / cv > SEG_DISAGREE:
            # 両目が見えていても、目・耳・鼻からの推定が直接測った頭の高さより大きく外れる時（見上げた顔など）は、直接測った高さを使う
            cells = min(GRID, cv)
            how = "顔の点からの見積もりが直接測った頭の高さと大きく違うので、直接測った高さを使った"
        elif cv > 0 and head_out and cv < cells:
            # 推定した頭の範囲が画面の上下からはみ出している時は、見えている部分（直接測った高さ）で数える
            # （「画面からはみ出した分は数えない」考え方。額の上や顎の下が切れた顔のアップなど。
            #  直接測った範囲は画面の中だけなので、左右にはみ出した分も数えていない）
            cells = min(GRID, cv)
            how = "頭が画面の上下からはみ出しているので、見えている部分だけ数えた"
        else:
            head_seg = None   # 使わなかった（表示も推定の範囲のまま）
    back_rect = None
    if BACK_EAR_HEAD and main is not None and orientation == "後" and not face_ok:
        be = back_ear_head(img, kp, box)
        if be is not None and min(GRID, be[0] / (img_h / GRID)) > cells:
            cells = min(GRID, be[0] / (img_h / GRID))
            back_rect = be[1]
            how = "後ろ姿なので、髪の上端（頭頂）〜耳の高さの 2 倍を頭の高さとした"
    label = classify_distance(cells)
    why = [f"頭 {cells:.2f} マス（{how}）", f"頭の大きさから {label}（{_bin_range(label)}）"]
    if main is not None:
        label = adjust_by_framing(label, kp, face_h, img_h, why, angles, face_rolled, float(box[1] / img_h))
        roll_below = None   # 傾いた顔：頭→肩の向き（体の向き）に沿って、肩から画面の端までの体の長さ（顔縦幅の何倍か）
        if roll_pts:
            shp = [kp[i, :2] for i in (L_SH, R_SH) if kp[i, 2] >= KP_CONF]
            if shp:
                hc = np.mean(np.array(roll_pts[:2]), axis=0)       # 両目の中心
                sc = np.mean(np.array(shp), axis=0)                 # 肩の中心
                d = sc - hc
                n = float(np.hypot(*d))
                if n > 1:
                    d = d / n
                    ts = [((img_w if d[0] > 0 else 0) - sc[0]) / d[0] if abs(d[0]) > 1e-6 else np.inf,
                          ((img_h if d[1] > 0 else 0) - sc[1]) / d[1] if abs(d[1]) > 1e-6 else np.inf]
                    roll_below = float(min(ts) / (cells * (img_h / GRID) / K_HEAD))
        if ROLL_BODY_RULE and roll_below is not None and label in ("5顎上", "4鎖骨上", "2胸上"):
            # 傾いた顔（寝そべり等）は頭のマス数が傾きで変わりやすいので、体の写り方で 1 段まで直す（2026-10-15 見直し 11 枚で決めた）
            by = "5顎上" if roll_below < ROLL_CLAV_BELOW else "4鎖骨上" if roll_below < ROLL_CHEST_BELOW else "2胸上"
            order = ["5顎上", "4鎖骨上", "2胸上"]
            if abs(order.index(by) - order.index(label)) == 1:
                label = _note(why, label, by, f"顔が傾いているので体の写り方で直した（肩より先が顔縦幅の {roll_below:.1f} 倍写っている）")
        if (label == "1.5膝上" and angles is not None and angles.cut is not None
                and angles.cut < CHEST_MAX_CUT):
            label = _note(why, label, "2胸上", "画面の下端が腰よりはっきり上")   # 花束などで下半身が隠れていても MediaPipe で測れる
        if KNEE_OUT_RULE and knee_out_of_frame(label, angles):
            label = _note(why, label, "2胸上", "膝が写っていない")   # v2：腰・太ももの上で切れた立ち姿
        if (SEATED_RULE and label == "1.5膝上" and angles is not None and angles.knee is not None
                and angles.knee < SEATED_KNEE and cells >= SEATED_MIN_CELLS
                and (SEATED_KNEE_VIS <= 0 or (max(kp[L_KNEE, 2], kp[R_KNEE, 2]) >= SEATED_KNEE_VIS
                                              and angles.cut is not None and angles.cut > angles.knee))):
            label = _note(why, label, "2胸上", "座っていて肩〜膝が短く、顔が大きめ")   # v2：膝が写っていても胸上と同じ大きさで写る
        if (label not in ("5顎上", "4鎖骨上") and (box[3] - box[1]) >= CLOSEUP_MIN_H * img_h
                and (box[2] - box[0]) >= CLOSEUP_MIN_W * img_w and max(kp[L_SH, 2], kp[R_SH, 2]) < CLOSEUP_MAX_SH):
            label = _note(why, label, "5顎上", "人物の枠が画面のほぼ全体で、肩が写っていない（超アップ）")   # v2
        if label == "1.5膝上" and waist_up_by_yolo(kp, face_h, img_h):
            label = _note(why, label, "2胸上", "腰も膝も見えず、肩から下が短い")   # v2：MediaPipe の骨格が崩れた時の予備
        if (KNEES_SHOWN_CONF > 0 and label == "2胸上" and max(kp[L_KNEE, 2], kp[R_KNEE, 2]) >= KNEES_SHOWN_CONF
                and angles is not None and angles.cut is not None and angles.knee is not None
                and angles.cut > angles.knee + KNEES_SHOWN_MARGIN):
            label = _note(why, label, "1.5膝上", "膝まで写っている")   # 試し中：座り姿でも膝が写れば膝上
        if orientation != "後":
            # v2：後ろ姿は髪で肩が隠れて肩の位置を低く読み違えやすいので、「肩のすぐ下で切れている→鎖骨上」は使わない
            label = refine_distance(label, angles.cut if angles is not None else None, why)
        if label not in ("5顎上", "判定不可"):
            # v2：画面に占める顔の肌の割合でアップを補う（正解付きの写真で、25%以上は全て顎上、18%以上に胸上は無い）
            skin = face_skin_ratio(img) if cells >= SKIN_CHECK_MIN_CELLS else 0.0
            if skin >= SKIN_CHIN:
                label = _note(why, label, "5顎上", f"顔の肌が画面の {skin:.0%} を占める（{SKIN_CHIN:.0%} 以上）")
            elif skin >= SKIN_CLAV and label in ("2胸上", "1.5膝上", "0.5全身", "0.2風景"):
                label = _note(why, label, "4鎖骨上", f"顔の肌が画面の {skin:.0%} を占める（{SKIN_CLAV:.0%} 以上）")
        if (label == "5顎上" and CHIN_MAX_CUT is not None and not face_rolled and angles is not None
                and angles.cut is not None and angles.cut >= CHIN_MAX_CUT):
            label = _note(why, label, "4鎖骨上", "肩より下まで写っている")   # 2026-10-16：顎上は肩が写らないアップ
        small_body = (box[3] - box[1]) < SCENE_MAX_BODY_H * img_h
        scene_why = f"人物の背丈が画面の高さの {(box[3] - box[1]) / img_h:.0%}（{SCENE_MAX_BODY_H:.0%} 未満）で、景色が主役"
        tilt = subject_tilt(kp) if SCENE_LONG_SIDE else None
        if tilt is not None and 60 < abs(tilt) < 120:
            # 体が横倒し（寝そべり）：縦の長さでは小ささを測れないので、体が写真の横幅をどれだけ占めるかで見る
            # （2026-10-04：横幅の約 87% を占める寝そべりは全身、約 55% のベンチの寝そべりは風景）。
            # 腕を広げて座っている人なども枠が横に広がるので、体の向きで横倒しと分かる時だけ
            small_body = (box[2] - box[0]) < SCENE_LYING_MIN_W * img_w
            scene_why = f"寝そべりの体が写真の横幅の {(box[2] - box[0]) / img_w:.0%}（{SCENE_LYING_MIN_W:.0%} 未満）で、景色が主役"
        if label == "0.5全身" and small_body and not mp_found:   # MediaPipe で見つけた人は枠が見えている骨格だけなので使わない
            label = _note(why, label, "0.2風景", scene_why)   # 全身が写っていても人物が小さく、景色が主役
        if label == "0.5全身" and LANDSCAPE_SCENE > 0 and img_w > img_h * 1.05 and cells * img_h / img_w < LANDSCAPE_SCENE:
            # 横長の写真では、縦（短辺）の 6 等分で数えると頭が大きめに出るので、風景との境目だけ長辺の 6 等分で数える
            label = _note(why, label, "0.2風景", f"横長の写真で、頭が長辺の 6 等分の {cells * img_h / img_w:.2f} マス（{LANDSCAPE_SCENE:.2f} 未満）")
    if main is not None:
        meas = measurements("person", img_h, img_w, n_person, main, face_h, angles, yolo_o)
    else:
        meas = measurements("haar", img_h, img_w, n_person)
        meas["cells"] = round(float(cells), 4)
    shown_cells = cells   # 画面・判定シートに出す頭のマス数
    if MESH_DISPLAY and main is not None and face_ok and roll_rect is None:
        # 両目が見える普通の顔：判定は「距離の目安」（顔の点の間隔からの見積もり）のまま、表示する頭の枠とマス数は実測にする
        # （見積もりは実際の頭より 2〜3 割大きく、枠が頭からはみ出して見えるため。実測で判定すると答えと合わなかった）
        up = seg_head_upright(img, box, kp, roll)
        if up is not None:
            t = np.radians((up[3] + 90) % 180 - 90)
            shown_cells = min(GRID, float(np.hypot(up[0] * abs(np.cos(t)) / (img_h / GRID), up[0] * abs(np.sin(t)) / (img_w / GRID))))
            roll_rect, roll_poly = up[1], up[2]
            mesh_pts = up[4]
            if why and why[0].startswith("頭 "):
                why[0] = "距離の目安 " + why[0][2:].replace(" マス（", "（", 1)
            if len(why) > 1 and why[1].startswith("頭の大きさから "):
                why[1] = "距離の目安から " + why[1][len("頭の大きさから "):].replace(" マス）", "）").replace(" マス以上）", " 以上）").replace(" マス未満）", " 未満）")
            why.insert(0, f"頭 {shown_cells:.2f} マス（顔の点のモデルで頭頂〜顎の長さを測った）")
    if (MEASURED_CHEST and label == "2胸上" and classify_distance(cells) == "2胸上" and shown_cells is not cells
            and shown_cells < MEASURED_CHEST_MIN):
        # 距離の目安で胸上でも、実測した頭が膝上の大きさなら膝上（胸上と膝上の境目は実測のほうが見た目に合う）
        label = _note(why, label, "1.5膝上", f"実測の頭が {shown_cells:.2f} マスで膝上の大きさ（{MEASURED_CHEST_MIN:g} 未満）")
    if HEAD_FIRST and main is not None and label != "判定不可":
        label, shown_cells, why = head_first(label, why, img_h, img_w, roll_poly, head_seg, back_rect, face_h, kp)
        cells = shown_cells
    if (main is not None and not lying and orientation in ("左", "右") and angles is not None and cells < FACE_TURN_MIN_CELLS
            and abs(angles.body) <= FACE_TURN_BODY and abs(angles.body / MP_BODY_DEG + angles.head / MP_HEAD_DEG) < 1):
        orientation = "前"   # 体は正面で、顔の向きだけで左右にしていた小さい人は前に戻す
    meas.update(rule_o=orientation, rule_d=label, why=why, cells_judge=round(float(cells), 4))
    if lying:
        meas["lying"] = True
    if face_fix and orientation != "後":
        meas["face_fix"] = True
    if main is not None and roll_below is not None:
        meas["roll_below"] = roll_below
    # v2：画面に重ねて表示する検出範囲（0〜1 の割合、この画像の向きで）。
    # person＝人物の枠、head＝ツールが見積もった頭（頭頂〜顎）の範囲、pts＝見つけた顔・体の点
    if main is not None:
        hh = face_h * K_HEAD
        fpts = [kp[i, :2] for i in (NOSE, L_EYE, R_EYE, L_EAR, R_EAR) if kp[i, 2] >= KP_CONF]
        cx, cy = (np.mean(fpts, axis=0) if fpts else ((box[0] + box[2]) / 2, box[1] + hh / 2))
        head = [cx - 0.4 * hh, cy - 0.6 * hh, cx + 0.4 * hh, cy + 0.4 * hh]
        if head_seg is not None and head_seg[2] is not None:
            head = head_seg[2]   # 頭を直接測った時は、その範囲を表示する
        if back_rect is not None:
            head = back_rect
        if roll_rect is not None:
            head = roll_rect     # 傾いた顔を起こして測った時は、その範囲（を元の写真に戻した外枠）を表示する     # 後ろ姿を頭頂〜耳から測った時は、その範囲を表示する
        face_mesh = roll_pts or mesh_pts
        # 体の点：顔のアップ（鎖骨上より近い）では骨格がずれやすいので、はっきりした点だけ、頭の枠の外にあるものだけ出す
        closeup = float(shown_cells) >= 3.0
        hp = np.array(roll_poly, dtype=np.float32) if roll_poly is not None else None
        kd = disp_kp if disp_kp is not None else kp   # 表示する骨格
        def show(i):
            if closeup and i > R_EAR:
                return False   # 顔のアップでは体の点（肩・肘など）は出さない（寝そべり・アップでは首や髪の上にずれて出るため）
            if kd[i, 2] < (DISPLAY_CLOSEUP_CONF if closeup else KP_CONF):
                return False
            if closeup and hp is not None and cv2.pointPolygonTest(hp, (float(kd[i, 0]), float(kd[i, 1])), False) >= 0:
                return False
            return True
        if face_mesh:   # 目と鼻は顔の点のモデルの位置で表示する（人物の骨格の顔の点はずれやすい）
            pts = [[float(kd[i, 0] / img_w), float(kd[i, 1] / img_h)] for i in range(R_EAR + 1, 17) if show(i)]
            pts += [[float(x / img_w), float(y / img_h)] for x, y in face_mesh]
        else:
            pts = [[float(kd[i, 0] / img_w), float(kd[i, 1] / img_h)] for i in range(17) if show(i)]
        meas["ov"] = {"person": [float(box[0] / img_w), float(box[1] / img_h), float(box[2] / img_w), float(box[3] / img_h)],
                      "head": [float(head[0] / img_w), float(head[1] / img_h), float(head[2] / img_w), float(head[3] / img_h)],
                      "pts": pts}
        # アクション（顎を乗せる）用：骨格の点（写真に対する割合と確かさ）
        meas["kpn"] = [[round(float(kp[i, 0] / img_w), 4), round(float(kp[i, 1] / img_h), 4), round(float(kp[i, 2]), 3)] for i in range(17)]
        if roll_poly is not None:   # 傾いた顔の頭の範囲（四隅。画面にはこちらを描く）
            meas["ov"]["headpoly"] = [[float(x / img_w), float(y / img_h)] for x, y in roll_poly]
    else:
        meas["ov"] = {"head": [float(fx / img_w), float(fy / img_h), float((fx + fw) / img_w), float((fy + h) / img_h)]}
    return Verdict(orientation, label, round(float(shown_cells), 2), meas)


# ---------------------------------------------------------------- 結果データ（result.json / labels.json）
TOOL_DIR = Path(__file__).resolve().parent
LABELS_PATH = TOOL_DIR / "labels.json"     # 学習用：確定した正解を全フォルダ分まとめたもの
O_CHOICES = ["前", "後", "左", "右", "複数人", "顔なし", "人物なし"]
D_CHOICES = [label for _, label in DISTANCE_BINS] + ["判定不可"]


def json_path_for(html_path: Path) -> Path:
    return html_path.with_suffix(".json")


def load_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def save_json(path: Path, data):
    """書き込み途中で落ちても壊れないよう一時ファイル経由で置き換える"""
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    for i in range(20):  # ウイルス対策ソフト等が一瞬ファイルを掴んでいる時は少し待って再試行
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.1 * (i + 1))
    tmp.unlink(missing_ok=True)
    raise PermissionError(f"{path.name} に書き込めません（他のアプリで開かれていませんか）")


ANALYZER_VERSION = "2026-12-30d"   # 判定ルールを変えたら更新（前回結果の使い回しを無効にする）
POSE_MODEL = os.environ.get("PJ_POSE_MODEL", "yolo11s-pose.pt")   # 人物・骨格の検出モデル（engine に置く。2026-10-17 に yolov8n → yolo11s：付け直した答えで距離 1324 → 1397 枚）
for _k in ("PJ_ANKLE_IN", "PJ_ANKLE_OUT", "PJ_CHEST_BELOW"):   # 試しに数字を変えて測った時は、使い回さないよう版に付ける
    if os.environ.get(_k):
        ANALYZER_VERSION += f"+{_k[3:]}{os.environ[_k]}"
if POSE_MODEL != "yolo11s-pose.pt":
    ANALYZER_VERSION += "+" + POSE_MODEL.split(".")[0]   # 別のモデルで測った数値は使い回さない


# ---------------------------------------------------------------- 1枚の判定（並列処理の子プロセスでも使う）
PARALLEL_MIN = 12     # 判定する写真がこの枚数以上なら、複数の写真を同時に判定する
_worker = {}


def load_pose(model_name: str) -> YOLO:
    """人物・骨格のモデルを読む。同じ名前の .onnx があれば ONNX Runtime で（GPU が速い PC は GPU、無ければ CPU）。
    ONNX Runtime や accel.py が無い時（Lightroom 側など）は今までどおり PyTorch で"""
    onnx = Path(model_name).with_suffix(".onnx")
    try:
        import accel
        if onnx.exists() and accel.available():
            accel.patch_ultralytics()
            return YOLO(str(onnx), task="pose")
    except Exception:
        pass
    return YOLO(model_name)


def _decide_device():
    """GPU と CPU のどちらを使うかを、作業の子プロセスを作る前に決めておく（初めての時だけ測る。子プロセスはその結果を使う）"""
    try:
        import accel
        if accel.available():
            accel.use_gpu()
    except Exception:
        pass


def _worker_count() -> int:
    """同時に判定する数（CPU の 4 割程度まで。1つあたり AI モデルを読み込むのでメモリも考えて最大 8）。
    20 スレッドの PC で 4 → 8 にすると 1.5 倍速くなった（それ以上はほぼ変わらない）"""
    return max(1, min(8, (os.cpu_count() or 2) * 2 // 5))


def _worker_init(model_name: str, imgsz: int, threads: int):
    sys.stdout = sys.stderr = open(os.devnull, "w")   # 画面のない子プロセスで出力先が無いとエラーになるため
    try:
        import torch
        torch.set_num_threads(threads)
    except Exception:
        pass
    _worker.update(model=load_pose(model_name), imgsz=imgsz)


def _analyze_file(path_str: str, report: bool, model_name: str = "", imgsz: int = 640) -> dict:
    """1枚を判定して、結果の項目（ルールの判定・学習用の数値など）を返す"""
    if "model" not in _worker:
        _worker.update(model=load_pose(model_name), imgsz=imgsz)
    out = {"thumb": "", "note": ""}
    try:
        img = load_image(Path(path_str))
        out["thumb"] = make_thumb(img) if report else ""
        out["ahash"] = image_hash(img)
        v = analyze(_worker["model"], img, _worker["imgsz"])
    except Exception as e:  # 壊れた画像などはスキップして続行
        v = Verdict("エラー", "判定不可")
        out["note"] = str(e)
    meas = dict(v.meas or {})
    meas.setdefault("rule_o", v.o)
    meas.setdefault("rule_d", v.d)
    out.update(rule_o=v.o, rule_d=v.d, cells=v.cells, meas=meas)
    return out


def analyze_folder(folder: Path, html_out: Path, model_name: str, imgsz: int, recursive: bool,
                   progress_file: Optional[Path] = None, cancel_file: Optional[Path] = None,
                   report: bool = True):
    """フォルダ内の全画像を判定し result.json / result.tsv（report=True なら result.html も）を書く。
    確定済みの正解は引き継ぎ、前回から変わっていない画像は前回の判定を使い回す。
    判定後に画像が削除された写真（Lightroom 用はプレビューを判定後に消す）の結果も引き継ぐ。
    判定する写真が多い時は、複数の写真を同時に判定する（判定の方法は同じなので結果も同じ）"""
    pattern = "**/*" if recursive else "*"
    files = sorted(p for p in folder.glob(pattern)
                   if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not files:
        sys.exit("対象画像がありません")

    json_out = json_path_for(html_out)
    old = {p["file"]: p for p in load_json(json_out, {}).get("photos", [])}

    # 前回から変わっていない画像は使い回し、それ以外を判定する
    items, todo = [], []
    for path in files:
        name = path.relative_to(folder).as_posix()
        st = path.stat()
        sig = f"{st.st_size}-{st.st_mtime_ns}-{ANALYZER_VERSION}"
        prev = old.get(name)
        items.append((path, name, sig, prev))
        if not (prev and prev.get("sig") == sig):
            todo.append(path)

    def progress(done):
        if progress_file:
            progress_file.write_text(f"{done} {len(files)}", encoding="ascii")

    results, cancelled = {}, False
    base = len(files) - len(todo)
    progress(base)
    workers = _worker_count()
    if len(todo) >= PARALLEL_MIN and workers > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        threads = max(1, (os.cpu_count() or 2) // workers - 1)
        _decide_device()
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init,
                                 initargs=(model_name, imgsz, threads)) as pool:
            futs = {pool.submit(_analyze_file, str(p), report): p for p in todo}
            for fut in as_completed(futs):
                results[futs[fut]] = fut.result()
                progress(base + len(results))
                if cancel_file and cancel_file.exists():
                    cancelled = True
                    pool.shutdown(wait=False, cancel_futures=True)
                    break
    else:
        for p in todo:
            if cancel_file and cancel_file.exists():
                cancelled = True
                break
            results[p] = _analyze_file(str(p), report, model_name, imgsz)
            progress(base + len(results))
    if cancelled:
        print("キャンセルされました")

    try:   # 共通の答え帳（無くても判定は続ける）
        import re
        book = answer_book()
        src_folder = (folder / "source.txt").read_text(encoding="utf-8").strip() if (folder / "source.txt").exists() else str(folder)
    except Exception:
        book, src_folder = None, str(folder)
    photos = []
    for n, (path, name, sig, prev) in enumerate(items, 1):
        if prev and prev.get("sig") == sig:
            entry = dict(prev)  # 前回と同じ画像・同じ判定ルール → 判定し直さない
        elif path in results:
            entry = {"file": name, "sig": sig, **results[path], "confirmed": False}
            entry["o"], entry["d"] = entry["rule_o"], entry["rule_d"]
            if prev and prev.get("confirmed"):  # 確定済みの正解は判定し直しても上書きしない
                entry.update(o=prev["o"], d=prev["d"], confirmed=True)
        else:
            continue   # キャンセルで判定しなかった写真
        # 学習した判定器があれば、ルールの判定を補正する（判定器を作り直しても画像の読み直しは不要）
        entry["pred_o"], entry["pred_d"] = apply_learned(entry.get("meas"),
                                                         entry.get("rule_o", entry.get("pred_o")),
                                                         entry.get("rule_d", entry.get("pred_d")))
        if not entry["confirmed"]:
            entry["o"], entry["d"] = entry["pred_o"], entry["pred_d"]
            ans = lookup_answer(book, re.sub(r"^\d+_", "", Path(name).stem), src_folder,
                                taken_of(path), image_hash(load_image(Path(path)))) if book is not None else None
            if ans:   # 前に答えた写真（ブラウザ版・Lightroom どちらで付けた答えでも）は答えを出す
                entry["o"], entry["d"] = ans.get("o", entry["o"]), ans.get("d", entry["d"])
                entry["answer"] = True
        photos.append(entry)
        size = f"顔 {entry['cells']}マス" if entry["cells"] != "" else "—"
        mark = "（確定済）" if entry["confirmed"] else "（前の答え）" if entry.get("answer") else ""
        print(f"[{n}/{len(files)}] {name}: {entry['pred_o']} / {entry['pred_d']} / {size}{mark}")

    # 画像が無くなった写真の結果（確定済みの正解を含む）も残す
    done = {e["file"] for e in photos}
    photos += [e for name, e in old.items() if name not in done]
    photos.sort(key=lambda e: e["file"])
    data = {"folder": str(folder.resolve()),
            "generated": datetime.now().isoformat(timespec="seconds"),
            "photos": photos}
    save_json(json_out, data)
    if report:
        write_html(html_out, data)
    write_tsv(html_out.with_suffix(".tsv"), data)
    if progress_file:
        progress_file.write_text(f"{len(photos)} {len(files)}", encoding="ascii")
    return data


def write_tsv(path: Path, data):
    """Lightroom プラグイン用：ファイル名 / 向き / 距離 / 確定済み(1/0) のタブ区切り"""
    lines = [f"{p['file']}\t{p['o']}\t{p['d']}\t{1 if p['confirmed'] else 0}" for p in data["photos"]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def import_labels(folder: Path, html_out: Path, tsv: Path, only: Optional[str] = None):
    """Lightroom プラグイン用：ファイル名 / 向き / 距離 のタブ区切りを正解として登録する"""
    data = load_json(json_path_for(html_out), {"photos": []})
    known = {p["file"] for p in data["photos"]}
    items, skipped = [], 0
    for line in tsv.read_text(encoding="utf-8").splitlines():
        cols = line.split("\t")
        if len(cols) >= 3 and cols[0] in known and cols[1] in O_CHOICES and cols[2] in D_CHOICES:
            items.append({"file": cols[0], "o": cols[1], "d": cols[2]})
        elif line.strip():
            skipped += 1
    confirmed = apply_labels(folder, html_out, items, only) if items else 0
    write_tsv(html_out.with_suffix(".tsv"), load_json(json_path_for(html_out), data))
    print(f"正解として登録: {len(items)}枚（対象外 {skipped}枚） / 確定済み合計 {confirmed}枚")


_fill_model = None


def fill_measurements(path: Path, entry: dict):
    """学習用の数値（meas）や見た目の指紋が無い写真について、画像を読み直して補う"""
    global _fill_model
    if not path.exists():
        return
    img = load_image(path)
    if _fill_model is None:
        _fill_model = load_pose(str(TOOL_DIR / POSE_MODEL))
    v = analyze(_fill_model, img, 640)
    meas = dict(v.meas or {})
    meas.setdefault("rule_o", v.o)
    meas.setdefault("rule_d", v.d)
    entry.update(meas=meas, rule_o=v.o, rule_d=v.d, ahash=image_hash(img))
    if entry.get("cells") in (None, ""):
        entry["cells"] = v.cells


def apply_labels(folder: Path, html_out: Path, items, only: Optional[str] = None):
    """正解の保存：result.json / labels.json / result.html を更新する。
    only="o" は「向きだけ見直した」、only="d" は「距離だけ見直した」登録。
    見直していない項目は学習に使わない（以前に確認済みの正解があればそれを残す）"""
    json_out = json_path_for(html_out)
    data = load_json(json_out, None)
    if data is None:
        raise ValueError("result.json がありません")
    by_file = {p["file"]: p for p in data["photos"]}
    labels = load_json(LABELS_PATH, {})
    now = datetime.now().isoformat(timespec="seconds")
    # 今回登録する写真で、判定時の結果（学習で補正）とルールのみの結果がどれだけ当たっていたか
    batch = {t: {"n": 0, "shown": 0, "rule": 0} for t in ("o", "d")}
    for it in items:
        p = by_file.get(it.get("file"))
        if p is None or it.get("o") not in O_CHOICES or it.get("d") not in D_CHOICES:
            raise ValueError(f"不正なデータ: {it}")
        for t in ("o", "d"):
            if not only or only == t:
                batch[t]["n"] += 1
                batch[t]["shown"] += p.get(f"pred_{t}") == it[t]
                batch[t]["rule"] += p.get(f"rule_{t}", p.get(f"pred_{t}")) == it[t]
        p.update(o=it["o"], d=it["d"], confirmed=True)
        if not p.get("meas") or not p.get("ahash"):
            fill_measurements(folder / p["file"], p)  # 古い判定の写真は学習用の数値をここで補う
        key = str((folder / p["file"]).resolve())
        prev = labels.get(key)
        val = {"o": p["o"], "d": p["d"]}
        ok = {"o": True, "d": True}
        for t in ("o", "d"):
            if only and only != t:   # 今回は見直していない項目
                if prev and prev.get(f"{t}_ok", True):
                    val[t], ok[t] = prev[t], True   # 以前に確認済みの正解を残す
                else:
                    ok[t] = False
        labels[key] = {"o": val["o"], "d": val["d"], "o_ok": ok["o"], "d_ok": ok["d"],
                       "pred_o": p["pred_o"], "pred_d": p["pred_d"],
                       "rule_o": p.get("rule_o"), "rule_d": p.get("rule_d"),
                       "cells": p["cells"], "meas": p.get("meas"), "ahash": p.get("ahash"), "updated": now}
    save_json(json_out, data)
    save_json(LABELS_PATH, labels)
    pending = load_json(BATCH_PATH, [])   # 次の学習の報告で「今回の撮影」として表示する
    pending.append(batch)
    save_json(BATCH_PATH, pending)
    if html_out.exists():   # Lightroom 用（レポートを作らない）では書かない
        write_html(html_out, data)
    return sum(1 for p in data["photos"] if p["confirmed"])


# ---------------------------------------------------------------- 正解からの学習
# ルールの判定をベースに、学習した判定器が「自信を持って違う」と言う時だけ上書きする。
# 採用するのは、撮影ごとに外した評価（別の撮影でも通用するか）でルールより当たる時だけ。
MODEL_PATH = TOOL_DIR / "learned_model.pkl"
REPORT_PATH = TOOL_DIR / "learn_report.txt"
STATUS_PATH = TOOL_DIR / "learn_status.txt"   # Lightroom の判定完了メッセージに出す1行
HISTORY_PATH = TOOL_DIR / "learn_history.json"   # 学習ごとの正解率（前回との比較用）
BATCH_PATH = TOOL_DIR / "learn_batch.json"   # 前回の学習から今回までに登録した写真の当たり具合
LEARN_MIN_GAIN = 3        # 撮影ごとに外した評価で、ルールよりこの枚数以上多く当たれば採用
LEARN_MIN_SHOOTS = 3      # 学習に必要な撮影（フォルダ）の数
LEARN_MIN_LABELS = 100    # 学習に必要な正解の数
NUM_KEYS = ["n_person", "box_h", "box_w", "box_top", "box_bottom", "c_sh", "c_hip", "c_knee", "c_ank",
            "yaw", "c_nose", "c_leye", "c_reye", "c_lear", "c_rear", "eye_diff", "ear_diff",
            "sh_dx", "hip_dx", "nose_sh", "torso_shift", "elb_dx", "wr_dx",
            "face_h", "cells", "below_sh", "ank_gap", "mp_ok", "mp_body", "mp_head", "mp_cut"]
KINDS = ["person", "headless", "noface", "noperson", "haar"]
O4 = ["前", "後", "左", "右"]
_learned = {"mtime": None, "model": None}


def refine_distance(label: str, cut, why: Optional[list] = None) -> str:
    """画面の切れ位置による距離の補正（判定時と、学習で過去の正解のルール判定を揃える時の両方で使う）"""
    if label == "2胸上" and isinstance(cut, (int, float)) and cut < CLAV_MAX_CUT:
        return _note(why, label, "4鎖骨上", "画面の下端が肩のすぐ下")
    return label


def current_rule(m: dict) -> dict:
    """記録済みの数値の「ルールの判定」を、今のルールの補正に揃える（ルールを直した後の学習用）"""
    m = dict(m)
    m["rule_d"] = refine_distance(m.get("rule_d"), m.get("mp_cut"))
    return m


def meas_vector(m: dict) -> list:
    """学習用の数値を1列に並べる（欠けている値は NaN。判定器側で欠損として扱う）"""
    v = []
    for k in NUM_KEYS:
        x = m.get(k)
        v.append(float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else
                 float(x) if isinstance(x, bool) else float("nan"))
    v += [float(m.get("kind") == k) for k in KINDS]
    v += [float(m.get("rule_o") == o) for o in O_CHOICES]
    v += [float(m.get("rule_d") == d) for d in D_CHOICES]
    v += [float(m.get("yolo_o") == o) for o in O4]
    return v


def _load_learned():
    try:
        mtime = MODEL_PATH.stat().st_mtime
    except OSError:
        _learned.update(mtime=None, model=None)
        return None
    if _learned["mtime"] != mtime:
        import pickle
        try:
            _learned.update(mtime=mtime, model=pickle.loads(MODEL_PATH.read_bytes()))
        except Exception:
            _learned.update(mtime=mtime, model=None)
    return _learned["model"]


def apply_learned(meas: Optional[dict], rule_o: str, rule_d: str) -> tuple:
    """採用された判定器があれば、自信がある時だけルールの判定を上書きする"""
    model = _load_learned()
    if not model or not meas:
        return rule_o, rule_d
    x = np.array([meas_vector({**meas, "rule_o": rule_o, "rule_d": rule_d})])
    out = {"o": rule_o, "d": rule_d}
    for task in ("o", "d"):
        t = model.get(task)
        if not t or not t["adopted"]:
            continue
        if task == "o" and (meas.get("lying") or meas.get("face_fix")):
            continue   # 寝ている人の向きは「画面で頭がある側」（ユーザーの決まり）なので、学習で書き換えない（2026-10-16）
        prob = t["clf"].predict_proba(x)[0]
        i = int(np.argmax(prob))
        if prob[i] >= t["tau"]:
            out[task] = t["clf"].classes_[i]
    return out["o"], out["d"]


def _shoot_of(path: str) -> str:
    """撮影の区別（評価で「別の撮影」とみなす単位）＝写真のあるフォルダ"""
    return str(Path(path).parent)


def _dedupe_rows(labels: dict, task: str) -> tuple:
    """学習に使う正解を選ぶ。
    ・その項目（向き o / 距離 d）を確認済みの正解だけ（「向きだけ確認した」登録の距離は使わない）
    ・同じ写真を別の場所（開発用フォルダと Lightroom の作業フォルダなど）で登録していることがあるので、
      「カメラのファイル名が同じ」かつ「見た目の指紋がほぼ同じ」正解は新しいほうだけを使う
      （二重に数えると評価が甘くなる。別の撮影でファイル名がたまたま同じ写真は指紋が違うので残る）"""
    import re
    by_stem = {}
    for k, v in labels.items():
        if v.get("meas") and v["meas"].get("rule_o") and v.get(f"{task}_ok", True):
            stem = re.sub(r"^\d+_", "", Path(k).stem).lower()   # Lightroom 側は「カタログ番号_」付き
            by_stem.setdefault(stem, []).append((k, v))
    rows, dup = [], 0
    for items in by_stem.values():
        items.sort(key=lambda kv: kv[1].get("updated", ""), reverse=True)   # 新しい順
        kept = []
        for k, v in items:
            h = v.get("ahash")
            if h and any(kv[1].get("ahash") and hash_distance(h, kv[1]["ahash"]) <= 20 for kv in kept):
                dup += 1
                continue
            kept.append((k, v))
        rows += kept
    return rows, dup


# ---------------------------------------------------------------- 学習に使う答えを集める（Lightroom と判定ツールで同じ）
EXTRA_ANS_DIR = Path(__file__).resolve().parent / "正解_追加分"   # 見直しページ・チャットで付けた答え
LR_LABELS = Path(__file__).resolve().parent / "正解_Lightroom" / "labels.json"   # 以前 Lightroom で登録した答え（プラグインは 2026-12-30 で終わり。答えだけこちらへ移した）
LR_FOLDERS = LR_LABELS.parent / "撮影フォルダ.json"   # その答えの作業フォルダの名前 → 撮影フォルダ
BROWSER_ENGINE = Path(".")   # Web 版では使わない（学習用）   # 判定ツール（ブラウザ版）の答え（answers.json・answers_sent）


SAME_HASH_MAX = 20   # 見た目の指紋の違いがこれ以下なら同じ写真（元の JPEG との違いは 5 以下、色だけ直した書き出しは 20 以下だった）


def taken_of(src) -> str:
    """写真に記録された撮影日時（「2026:10:04 13:05:22.45」の形。無ければ空）。src は場所か画像のバイト列"""
    try:
        from io import BytesIO
        from PIL import Image
        with Image.open(BytesIO(src) if isinstance(src, (bytes, bytearray)) else src) as im:
            ex = im.getexif().get_ifd(0x8769)
            dt, sub = ex.get(36867) or ex.get(36868) or "", str(ex.get(37521) or "").strip()
            return f"{dt}.{sub}" if dt and sub else str(dt)
    except Exception:
        return ""


def same_photo(rec: dict, taken: str = "", ahash: str = "") -> Optional[bool]:
    """答え rec が、この写真（撮影日時・見た目の指紋）に付けたものか。比べる記録が無ければ None。
    書き出し直すと同じ番号が別の写真になることがあるため、名前だけで結び付けない（2026-12-30）"""
    a, b = rec.get("taken") or "", taken or ""
    if a and b:
        if "." in a and "." in b:
            return a == b
        return a[:19] == b[:19]
    if rec.get("ahash") and ahash:
        return hash_distance(rec["ahash"], ahash) <= SAME_HASH_MAX
    return None


def answer_book() -> dict:
    """共通の答え帳（2026-10-19）：ブラウザ版の学習モードの答えと、Lightroom で登録した答えを、元の写真の名前（拡張子なし・小文字）でまとめる。
    {名前: [{"folder", "d", "o", "a", "updated"}…]}。同じ写真を判定し直した時に、ツールの判定ではなくこの答えを出すのに使う"""
    import re
    book = {}

    def add(path_like, rec):
        stem = Path(str(path_like).replace("\\", "/")).stem.lower()
        if stem and any(rec.get(k) for k in ("d", "o", "a")):
            book.setdefault(stem, []).append(rec)
    # ブラウザ版：見直しフォルダの写真は元の写真へ、それ以外は「答えを送る」の撮影フォルダへ
    alias, folder_of = {}, {}
    for f in (BROWSER_ENGINE / "answers_sent" / "_元の写真").glob("*.json"):
        for n, r in (load_json(f, {}) or {}).items():
            if r.get("path"):
                alias[n] = r["path"]
    for f in sorted((BROWSER_ENGINE / "answers_sent").glob("2*.json")):
        s = load_json(f, {}) or {}
        for v in s.get("answers", []):
            folder_of[f"{v.get('name')}|{v.get('size')}"] = s.get("folder") or ""
    for k, v in (load_json(BROWSER_ENGINE / "answers.json", {}) or {}).items():
        name = str(v.get("name") or k.split("|")[0]).replace("\\", "/")
        base = name.split("/")[-1]
        orig = alias.get(base)
        folder = str(Path(orig).parent) if orig else folder_of.get(f"{v.get('name')}|{v.get('size')}", "")
        rec = {"folder": folder, "updated": v.get("updated") or "", "taken": v.get("taken") or ""}
        rec.update({x: v[x] for x in ("d", "o", "a") if v.get(x)})
        add(orig or base, rec)
    # Lightroom：作業フォルダの判定用 JPEG（番号_元の名前.jpg）は元の名前へ、撮影フォルダは source.txt から
    srcs, moved = {}, load_json(LR_FOLDERS, {}) or {}
    for k, v in (load_json(LR_LABELS, {}) or {}).items():
        kp = Path(k)
        d = kp.parent
        if d not in srcs:
            try:
                srcs[d] = moved.get(d.name) or (d / "source.txt").read_text(encoding="utf-8").strip()
            except OSError:
                srcs[d] = str(d)
        rec = {"folder": srcs[d], "updated": v.get("updated") or "", "ahash": v.get("ahash") or ""}
        if v.get("d") and v.get("d_ok", True):
            rec["d"] = v["d"]
        if v.get("o") and v.get("o_ok", True):
            rec["o"] = v["o"]
        stem = re.sub(r"^\d+_", "", kp.stem) if "work" in str(d).lower() else kp.stem
        add(stem, rec)
    return book


def lookup_answer(book: dict, name: str, folder: str = "", taken: str = "", ahash: str = "") -> Optional[dict]:
    """答え帳から 1 枚の答えを引く。撮影フォルダが分かれば同じ撮影（フォルダ名が同じ）のものを使う。
    別々の撮影に同じ名前の写真があって答えが食い違う時は使わない。項目ごとに一番新しい答え"""
    recs = book.get(Path(str(name).replace("\\", "/")).stem.lower())
    if not recs:
        return None
    same = [(same_photo(r, taken, ahash), r) for r in recs]   # 別の写真に付けた答えは使わない。同じ写真と分かる答えがあれば、それだけを使う
    recs = [r for ok, r in same if ok] or [r for ok, r in same if ok is None]
    leaf = lambda f: Path(str(f).replace("\\", "/")).name.lower()
    if folder:
        same = [r for r in recs if r.get("folder") and leaf(r["folder"]) == leaf(folder)]
        if same:
            recs = same
    out = {}
    for k in ("d", "o", "a"):
        vals = [r for r in recs if r.get(k)]
        if not vals:
            continue
        if len({leaf(r.get("folder") or "") for r in vals}) > 1 and len({r[k] for r in vals}) > 1:
            continue   # 別々の撮影で答えが違う：どの写真か分からないので使わない
        out[k] = max(vals, key=lambda r: r.get("updated") or "")[k]
    return out or None
TOOL_ANS_SENT = Path("answers_sent")   # Web 版では使わない（学習用）       # 判定ツールの学習モードで送った答え
ORIGINAL_ROOTS = []   # Web 版では使わない（学習用）                                             # 元写真の置き場所（撮影フォルダの中）
NEVER_TOUCH = ()   # 読まない場所
MEAS_CACHE = EXTRA_ANS_DIR / "meas_cache.json"   # 測り直した数値の保存（写真・大きさ・判定の版ごと）
SAME_CHECKED = EXTRA_ANS_DIR / "同じ写真と確かめた.json"   # 書き出し直した後も同じ写真だと確かめたもの {場所: 撮影日時}
HASH_CACHE = EXTRA_ANS_DIR / "ahash_cache.json"       # 写真の見た目の指紋の控え
SKIP_ANS_FILES = ("relabel_d.json", "meas_cache.json", "ahash_cache.json", "同じ写真と確かめた.json")   # 答えのファイルとしては読まない（relabel_d は labels.json の付け直しに使う）


def _measure_path(path: str):
    """（子プロセス）元写真を今の判定の決まりで測り直す"""
    try:
        v = analyze(_worker["model"], load_image(Path(path)), _worker["imgsz"])
        return path, {k: val for k, val in (v.meas or {}).items() if k != "ov"}
    except Exception:
        return path, None


def build_training_labels(log=print) -> dict:
    """学習に使う答えを全部集め、元写真が見つかるものは今の判定の決まりで測り直す。
    答えの優先：判定ツールの学習モード ＞ 見直しページ・チャット ＞ Lightroom の labels.json"""
    import glob, re
    from concurrent.futures import ProcessPoolExecutor
    ok_path = lambda p: not str(p).lower().startswith(NEVER_TOUCH)
    lr = load_json(LR_LABELS if LR_LABELS.exists() else LABELS_PATH, {})   # Lightroom で登録した答え（判定ツールから動かしても読む）
    relabel = load_json(EXTRA_ANS_DIR / "relabel_d.json", {})
    idx = {}
    for root in ORIGINAL_ROOTS:
        if not root.is_dir():
            continue
        for d in root.iterdir():
            if d.is_dir() and re.match(r"\d{4}-\d{2}-\d{2}", d.name):
                for dp, _, fs in os.walk(d):
                    for f in fs:
                        if f.lower().endswith((".jpg", ".jpeg")):
                            idx.setdefault(f.lower(), []).append(os.path.join(dp, f))
    # 答えと写真の結び付きを確かめる：撮影日時 → 見た目の指紋 → どちらも無ければ、答えの後に書き出し直された写真には使わない（2026-12-30）
    from functools import lru_cache
    now_taken = lru_cache(None)(taken_of)
    hashes, checked, dropped = load_json(HASH_CACHE, {}), load_json(SAME_CHECKED, {}), set()
    def now_hash(p):
        st = Path(p).stat()
        k_ = f"{p}|{st.st_size}|{int(st.st_mtime)}"
        if k_ not in hashes:
            hashes[k_] = image_hash(load_image(Path(p)))
        return hashes[k_]
    def is_same(p, v, when=""):
        p = str(p)
        ok = same_photo(v, now_taken(p) if v.get("taken") else "", now_hash(p) if v.get("ahash") and not v.get("taken") else "")
        if ok is None:
            when = (v.get("updated") or when or "")[:19]
            made = datetime.fromtimestamp(Path(p).stat().st_mtime).strftime("%Y-%m-%dT%H:%M:%S")
            ok = not when or made <= when or (bool(checked.get(p)) and checked[p] == now_taken(p))
        if not ok:
            dropped.add(p)
        return ok
    lab, keep_lr = {}, {}
    for k, v in lr.items():
        pk = Path(k)
        name = re.sub(r"^\d+_", "", pk.name) if "work" in pk.parts else pk.name
        c = idx.get(name.lower(), [])
        if len(c) > 1:
            c = [x for x in c if Path(x).parts[2] == pk.parent.name] or [x for x in c if Path(x).parts[2].startswith(pk.parent.name[:10])]   # 撮影フォルダで絞る
        if len(c) == 1 and is_same(c[0], v):
            r = lab.setdefault(c[0], {"updated": v.get("updated", "")})
            if v.get("d") and v.get("d_ok", True):
                r["d"] = relabel.get(k, v["d"])
            if v.get("o") and v.get("o_ok", True):
                r["o"] = v["o"]
        elif v.get("meas") and ok_path(k):   # 写真が入れ替わっていた答えも、登録した時の数値と組なら正しいのでここで使う
            keep_lr[k] = v   # 元写真が見つからない答えは、登録した時の数値のまま使う
    D = [d for _, d in DISTANCE_BINS] + ["判定不可"]
    files = sorted(f for f in glob.glob(str(EXTRA_ANS_DIR / "*.json")) if Path(f).name not in SKIP_ANS_FILES and not Path(f).name.startswith("gaze_"))
    for f in files:
        when = datetime.fromtimestamp(Path(f).stat().st_mtime).strftime("%Y-%m-%dT%H:%M:%S")   # 日付の無い答えは、ファイルを作った時とみなす
        for pth, v in load_json(Path(f), {}).items():
            if not isinstance(v, dict) or not ok_path(pth) or not Path(pth).exists() or not is_same(Path(pth), v, when):
                continue
            r = lab.setdefault(str(Path(pth)), {})
            r["updated"] = max(r.get("updated", ""), v.get("updated", "") or "2026-10-15")
            if v.get("d") in D:
                r["d"] = v["d"]
            if v.get("o") in ("前", "後", "左", "右"):
                r["o"] = v["o"]
    for f in sorted(glob.glob(str(TOOL_ANS_SENT / "2*.json"))):
        sent = load_json(Path(f), {})
        orig = (load_json(Path(sent.get("folder", "")) / "_元の写真.json", {})   # 見直し用に写真を集めたフォルダ：元の写真に付け直す
                or load_json(TOOL_ANS_SENT / "_元の写真" / f"{Path(sent.get('folder', '')).name}.json", {}))   # フォルダを消したあとは控えから
        for v in sent.get("answers", []):
            pth = Path(sent.get("folder", "")) / str(v.get("name", "")).split("/")[-1]
            if pth.name in orig:
                pth = Path(orig[pth.name]["path"])
            if not ok_path(pth) or not pth.exists() or not is_same(pth, v):
                continue
            r = lab.setdefault(str(pth), {})
            r["updated"] = max(r.get("updated", ""), v.get("updated", ""))
            if v.get("d") in D:
                r["d"] = v["d"]
            if v.get("o") in ("前", "後", "左", "右"):
                r["o"] = v["o"]
    for f in sorted(glob.glob(str(EXTRA_ANS_DIR / "override_*.json"))):   # 会話で決めた答え（学習モードの答えより優先）
        for pth, v in load_json(Path(f), {}).items():
            if isinstance(v, dict) and ok_path(pth) and Path(pth).exists() and is_same(Path(pth), v):
                r = lab.setdefault(str(Path(pth)), {})
                r["updated"] = max(r.get("updated", ""), v.get("updated", ""))
                for k in ("d", "o"):
                    if v.get(k):
                        r[k] = v[k]
    lab = {p: r for p, r in lab.items() if (r.get("d") or r.get("o")) and Path(p).exists()}
    save_json(HASH_CACHE, hashes)
    if dropped:
        log_skip = len(dropped - set(lab))
        print(f"写真が入れ替わっているので使わない答えがある写真 {len(dropped)} 枚（うち答えが無くなった写真 {log_skip} 枚）")
    # 今の判定の決まりで測り直す（前に測った数値は、写真の大きさと判定の版が同じなら使い回す）
    cache = load_json(MEAS_CACHE, {})
    key = lambda p: f"{p}|{Path(p).stat().st_size}|{ANALYZER_VERSION}"
    todo = [p for p in lab if key(p) not in cache]
    log(f"答えのある写真 {len(lab) + len(keep_lr)} 枚（測り直し {len(todo)} 枚）")
    if todo:
        n = _worker_count()
        _decide_device()
        with ProcessPoolExecutor(max_workers=n, initializer=_worker_init,
                                 initargs=(str(TOOL_DIR / POSE_MODEL), 640, max(1, (os.cpu_count() or 2) // n))) as ex:
            for i, (pth, m) in enumerate(ex.map(_measure_path, todo, chunksize=4)):
                if m:
                    cache[key(pth)] = m
                if i % 100 == 99:
                    save_json(MEAS_CACHE, cache)
        save_json(MEAS_CACHE, cache)
    out = dict(keep_lr)
    for p, r in lab.items():
        m = cache.get(key(p))
        if not m or not m.get("rule_o"):
            continue
        out[p] = {"meas": m, "d": r.get("d") or m.get("rule_d"), "o": r.get("o") or m.get("rule_o"),
                  "d_ok": bool(r.get("d")), "o_ok": bool(r.get("o")), "updated": r.get("updated", "")}
    return out


def train_learned():
    """これまでの答え全部（Lightroom・判定ツール）から判定器を作り、別撮影での評価がルールより良ければ採用する"""
    from sklearn.ensemble import HistGradientBoostingClassifier
    import pickle
    labels = build_training_labels()
    # 報告文（Lightroom の狭いダイアログで読みやすいよう、1行を短くして項目ごとに改行・字下げ）
    lines, n_shoots = [], 0
    history = load_json(HISTORY_PATH, [])
    prev_hist = history[-1] if history else {}
    hist = {"date": datetime.now().isoformat(timespec="seconds"), "labels": len(labels)}
    # 前回の学習から今回までに登録した写真の当たり具合（「今回の撮影」として表示し、使ったら消す）
    batch = {t: {"n": 0, "shown": 0, "rule": 0} for t in ("o", "d")}
    for bt in load_json(BATCH_PATH, []):
        for t in ("o", "d"):
            for k in ("n", "shown", "rule"):
                batch[t][k] += (bt.get(t) or {}).get(k, 0)
    BATCH_PATH.unlink(missing_ok=True)
    make = lambda: HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=15,
                                                  min_samples_leaf=8, l2_regularization=1.0, random_state=0)
    model = {"version": ANALYZER_VERSION, "trained": datetime.now().isoformat(timespec="seconds")}
    for task, name in (("d", "距離"), ("o", "向き")):   # 表示は距離が先
        rows, dup = _dedupe_rows(labels, task)
        shoots = sorted({_shoot_of(k) for k, _ in rows})
        if len(rows) < LEARN_MIN_LABELS or len(shoots) < LEARN_MIN_SHOOTS:
            model[task] = None
            lines += ["", f"{name}（確認済み {len(rows)} 件・{len(shoots)} 撮影）",
                      "　正解が足りないため学習しませんでした",
                      f"　（{LEARN_MIN_LABELS} 件以上・{LEARN_MIN_SHOOTS} 撮影以上が必要）"]
            continue
        n_shoots = max(n_shoots, len(shoots))
        X = np.array([meas_vector(current_rule(v["meas"])) for _, v in rows])
        groups = np.array([_shoot_of(k) for k, _ in rows])
        y = np.array([v[task] for _, v in rows])
        rule = np.array([current_rule(v["meas"])[f"rule_{task}"] for _, v in rows])
        # 撮影ごとに外して学習 → 外した撮影を当てる
        pred_lab = np.empty(len(y), dtype=object); pred_p = np.zeros(len(y))
        for g in shoots:
            te = groups == g
            tr = ~te
            if len(set(y[tr])) < 2:
                pred_lab[te], pred_p[te] = rule[te], 0.0
                continue
            clf = make().fit(X[tr], y[tr])
            pr = clf.predict_proba(X[te])
            pred_lab[te] = clf.classes_[pr.argmax(1)]
            pred_p[te] = pr.max(1)
        rule_acc = int((rule == y).sum())
        best_tau, best_acc = 1.01, rule_acc
        for tau in np.arange(0.5, 0.99, 0.025):
            acc = int((np.where(pred_p >= tau, pred_lab, rule) == y).sum())
            if acc > best_acc:
                best_tau, best_acc = float(tau), acc
        adopted = best_acc - rule_acc >= LEARN_MIN_GAIN
        model[task] = {"clf": make().fit(X, y), "tau": best_tau, "adopted": adopted,
                       "rule_acc": rule_acc, "learned_acc": best_acc, "n": len(y)}
        # 学習が進んだかは「ルールのみに対する上乗せ」で見る（全体の正解率は難しい撮影が加わると下がるため）
        # （正解率は「その撮影を学習に使わずに当てた」結果＝これからの撮影での見込み）
        rule_pct, learned_pct = rule_acc / len(y) * 100, best_acc / len(y) * 100
        eff = learned_pct if adopted else rule_pct
        gain = learned_pct - rule_pct if adopted else 0.0
        block = ["", f"{name}（確認済み {len(y)} 件）"]
        prev = prev_hist.get(task) or {}
        prev_gain = (prev["learned"] - prev["rule"] if prev.get("adopted") else 0.0) if prev else None
        if adopted:
            block.append(f"　学習の上乗せ：＋{gain:.1f} ポイント" +
                         (f"（前回 ＋{prev_gain:.1f}）" if prev_gain is not None else ""))
        else:
            block.append("　学習の上乗せ：なし（ルールのまま）")
        if prev_gain is not None:
            diff = gain - prev_gain
            block.append("　→ " + ("学習が進みました" if diff >= 0.1 else
                                   "少し下がりました" if diff <= -0.1 else "変化なし"))
        b = batch.get(task)
        if b and b["n"]:
            shown, rule_b = b["shown"] / b["n"] * 100, b["rule"] / b["n"] * 100
            block.append(f"　今回の撮影：{shown:.0f}%" +
                         (f"（ルールのみなら {rule_b:.0f}%）" if round(shown) != round(rule_b) else ""))
        lines += block
        hist[task] = {"eff": round(eff, 2), "rule": round(rule_pct, 2),
                      "learned": round(learned_pct, 2), "adopted": adopted, "n": len(y)}
    head = [f"◆学習の結果（{datetime.now():%Y-%m-%d %H:%M}）",
            f"登録済みの正解：{len(labels)} 件" + (f"（{n_shoots} 撮影）" if n_shoots else "")]
    lines = head + lines
    history.append(hist)
    save_json(HISTORY_PATH, history[-50:])   # 直近50回分の成績（次回の「前回」との比較用）
    MODEL_PATH.write_bytes(pickle.dumps(model))
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    use = [n for t, n in (("d", "距離"), ("o", "向き")) if model[t] and model[t]["adopted"]]
    STATUS_PATH.write_text((f"学習による補正：{'・'.join(use)}で使用中" if use else "学習による補正：なし（ルールのみ）")
                           + f"（{datetime.now():%m/%d} 学習）", encoding="utf-8")
    print("\n".join(lines))


def reset_learned():
    MODEL_PATH.unlink(missing_ok=True)
    STATUS_PATH.write_text("学習による補正：なし（ルールのみ）", encoding="utf-8")
    REPORT_PATH.write_text(f"学習をリセットしました（{datetime.now():%Y-%m-%d %H:%M}）。判定はルールだけで行います。",
                           encoding="utf-8")
    print(REPORT_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 正解付けサーバー
def serve(folder: Path, html_out: Path):
    """このPCの中だけ（127.0.0.1）で動くサーバー。レポート画面で直した正解をその場で保存する"""
    import webbrowser
    from functools import partial
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    save_lock = threading.Lock()

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *args):  # アクセスログは出さない
            pass

        def do_POST(self):
            # 他のサイトからこのサーバーへ書き込まれないよう、同じ画面からの要求だけ受け付ける
            origin = self.headers.get("Origin", "")
            if self.path != "/api/labels" or origin != f"http://127.0.0.1:{self.server.server_port}":
                self.send_error(403)
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                with save_lock:  # 連続クリックで保存が同時に走ってファイルが壊れないよう1件ずつ
                    confirmed = apply_labels(folder, html_out, body["items"])
                res, code = {"ok": True, "confirmed": confirmed}, 200
                print(f"保存しました（{len(body['items'])}枚）  確定済み 合計 {confirmed}枚")
            except Exception as e:
                res, code = {"ok": False, "error": str(e)}, 400
            out = json.dumps(res, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(html_out.parent)))
    url = f"http://127.0.0.1:{httpd.server_port}/{quote(html_out.name)}"
    print(f"\n正解付けモードで開きます: {url}")
    print("画面で向き・距離をクリックすると自動保存されます。")
    print("終わったら、このウィンドウを閉じてください。\n")
    webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


# ---------------------------------------------------------------- メイン
def main():
    ap = argparse.ArgumentParser(description="ポートレート写真の向き・距離を一括判定")
    ap.add_argument("folder", type=Path, help="画像フォルダ")
    ap.add_argument("--out", type=Path, help="出力 HTML（既定: 画像フォルダ\\result.html）")
    ap.add_argument("--model", default=str(TOOL_DIR / POSE_MODEL),
                    help="YOLO pose モデル（既定: このスクリプトと同じフォルダ）")
    ap.add_argument("--imgsz", type=int, default=640, help="推論解像度")
    ap.add_argument("--recursive", action="store_true", help="サブフォルダも処理")
    ap.add_argument("--open", action="store_true", help="完了後にブラウザで開く")
    ap.add_argument("--serve", action="store_true",
                    help="正解付けモードで開く（未判定なら先に判定する）")
    ap.add_argument("--progress", type=Path, help="進み具合を書き出すファイル（Lightroom 用）")
    ap.add_argument("--cancel", type=Path, help="このファイルが現れたら中断する（Lightroom 用）")
    ap.add_argument("--import-labels", type=Path, help="正解を取り込むタブ区切りファイル（Lightroom 用）")
    ap.add_argument("--no-report", action="store_true",
                    help="HTML レポートとサムネイルを作らない（Lightroom 用）")
    ap.add_argument("--only", choices=["o", "d"],
                    help="--import-labels で向きだけ(o)／距離だけ(d)を見直した正解として登録する")
    ap.add_argument("--train", action="store_true", help="正解から学習する（folder には作業フォルダを指定）")
    ap.add_argument("--reset-learning", action="store_true", help="学習した判定器を消してルールだけに戻す")
    ap.add_argument("--report-root", type=Path,
                    help="レポートを写真フォルダではなく、このフォルダの下（写真フォルダごと）に作る")
    args = ap.parse_args()

    if not args.folder.is_dir():
        sys.exit(f"フォルダが見つかりません: {args.folder}")
    html_out = (args.out or args.folder / "result.html").resolve()
    if args.report_root:   # 写真フォルダには何も書かない（ブラウザで見るだけのツール用）
        import hashlib
        src = args.folder.resolve()
        sub = f"{src.name}_{hashlib.md5(str(src).encode('utf-8')).hexdigest()[:8]}"
        html_out = (args.report_root / sub / "result.html").resolve()
        html_out.parent.mkdir(parents=True, exist_ok=True)

    if args.serve:
        if not json_path_for(html_out).exists():
            print("まだ判定結果がないので、先に判定します。\n")
            analyze_folder(args.folder, html_out, args.model, args.imgsz, args.recursive)
        serve(args.folder.resolve(), html_out)
        return

    if args.train:
        train_learned()
        return
    if args.reset_learning:
        reset_learned()
        return

    if args.import_labels:
        import_labels(args.folder.resolve(), html_out, args.import_labels, args.only)
        return

    analyze_folder(args.folder, html_out, args.model, args.imgsz, args.recursive,
                   args.progress, args.cancel, report=not args.no_report)
    print(f"\n完了: {json_path_for(html_out) if args.no_report else html_out}")
    if args.open:
        os.startfile(html_out)  # 既定のブラウザで開く


def image_hash(img: np.ndarray) -> str:
    """見た目の指紋（16x16 の平均ハッシュ）。同じ写真なら、プレビューと元の JPEG のように
    サイズや書き出し方が違ってもほぼ同じ値になる（重複した正解の判定に使う）"""
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (16, 16), interpolation=cv2.INTER_AREA)
    bits = (g > g.mean()).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):064x}"


def hash_distance(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def make_thumb(img: np.ndarray) -> str:
    """レポート埋め込み用の JPEG サムネイル（data URI）"""
    s = THUMB_H / img.shape[0]
    t = cv2.resize(img, (max(1, round(img.shape[1] * s)), THUMB_H),
                   interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", t, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode() if ok else ""


# ---------------------------------------------------------------- HTML レポート
def write_html(path: Path, data):
    """result.json の内容からレポートを作る（集計表・絞り込み・正解付けは画面側の JS で行う）"""
    e = html.escape
    cards = []
    for p in data["photos"]:
        href = (Path(data["folder"]) / p["file"]).as_uri()  # レポートを別の場所に置いても元画像を開ける
        img = (f'<img src="{p["thumb"]}" alt="" loading="lazy">' if p["thumb"]
               else '<div class="noimg">画像なし</div>')
        note = f'<div class="note">{e(p["note"])}</div>' if p["note"] else ""
        cards.append(
            f'<figure class="card" data-file="{e(p["file"])}" data-o="{e(p["o"])}" data-d="{e(p["d"])}"'
            f' data-po="{e(p["pred_o"])}" data-pd="{e(p["pred_d"])}" data-conf="{1 if p["confirmed"] else 0}"'
            f' data-cells="{p["cells"]}">'
            f'<a href="{e(href)}" target="_blank" title="元画像を開く">{img}</a>'
            f'<figcaption><div class="fn">{e(p["file"])}</div>'
            f'<div class="tags"><button class="t d" data-k="d"></button>'
            f'<button class="t o" data-k="o"></button><span class="r"></span></div>'
            f'<div class="sub"><span class="ai"></span><button class="ok">✓ 正しい</button></div>'
            f"{note}</figcaption></figure>")

    doc = (HTML_TEMPLATE
           .replace("%FOLDER%", e(data["folder"]))
           .replace("%DATE%", data["generated"].replace("T", " ")[:16])
           .replace("%TOTAL%", str(len(data["photos"])))
           .replace("%O_CHOICES%", json.dumps(O_CHOICES, ensure_ascii=False))
           .replace("%D_CHOICES%", json.dumps(D_CHOICES, ensure_ascii=False))
           .replace("%CARDS%", "\n".join(cards)))
    path.write_text(doc, encoding="utf-8")


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ポートレート判定結果</title>
<style>
:root {
  --bg: #f6f6f4; --panel: #ffffff; --text: #1d1d1f; --sub: #6b6b70;
  --line: #e2e2e0; --accent: #2f6fed; --accent-bg: #e8effd; --zero: #c4c4c8;
  --ok: #1f8a4c; --ok-bg: #e3f4ea; --warn-bg: #fff4d6;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #161618; --panel: #202023; --text: #ececee; --sub: #9a9aa0;
    --line: #333338; --accent: #7aa2ff; --accent-bg: #26324d; --zero: #55555b;
    --ok: #5fd08e; --ok-bg: #1d3a2a; --warn-bg: #3a3320;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text);
  font: 14px/1.5 "Segoe UI", "Yu Gothic UI", "Meiryo", sans-serif; }
button { font: inherit; color: inherit; }
header { padding: 20px 24px 8px; }
h1 { font-size: 20px; margin: 0 0 4px; }
.meta { color: var(--sub); font-size: 12px; word-break: break-all; }
.mode { display: none; margin: 12px 24px 0; padding: 10px 14px; border-radius: 10px;
  background: var(--warn-bg); font-size: 13px; }
body.edit .mode { display: flex; flex-wrap: wrap; gap: 8px 16px; align-items: center; }
.mode b { font-weight: 700; }
#saved { color: var(--sub); }
#bulk { margin-left: auto; border: 1px solid var(--line); background: var(--panel);
  border-radius: 8px; padding: 4px 12px; cursor: pointer; }
section { background: var(--panel); border: 1px solid var(--line); border-radius: 10px;
  margin: 12px 24px; padding: 16px; }
h2 { font-size: 14px; margin: 0 0 10px; color: var(--sub); font-weight: 600; }
.scroll { overflow-x: auto; }
table.sum { border-collapse: collapse; font-variant-numeric: tabular-nums; }
.sum th, .sum td { border: 1px solid var(--line); padding: 0; text-align: center; white-space: nowrap; }
.sum th { padding: 6px 12px; font-weight: 600; background: var(--bg); }
.sum td button { all: unset; display: block; min-width: 64px; padding: 6px 12px; cursor: pointer; }
.sum td button:hover { background: var(--accent-bg); }
.sum td.zero button { color: var(--zero); }
.sum .tot, .sum tr.tot th { font-weight: 700; }
.sum td.sel button { background: var(--accent); color: #fff; }
.filters { display: flex; flex-direction: column; gap: 8px; }
.frow { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.frow > span { width: 3em; color: var(--sub); font-size: 12px; }
.chip { border: 1px solid var(--line); background: var(--panel);
  border-radius: 999px; padding: 3px 12px; cursor: pointer; }
.chip.on { background: var(--accent); border-color: var(--accent); color: #fff; }
.edit-only { display: none !important; }
body.edit .edit-only { display: flex !important; }
#shown { margin-left: auto; color: var(--sub); font-size: 12px; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: 12px;
  margin: 12px 24px 32px; }
.card { margin: 0; background: var(--panel); border: 1px solid var(--line); border-radius: 10px;
  overflow: hidden; position: relative; }
.card[hidden] { display: none; }
body.edit .card.conf { border-color: var(--ok); box-shadow: inset 0 0 0 1px var(--ok); }
.card a { display: block; background: var(--bg); }
.card img, .noimg { display: block; width: 100%; height: 200px; object-fit: contain; }
.noimg { display: grid; place-items: center; color: var(--sub); }
figcaption { padding: 8px 10px 10px; }
.fn { font-size: 12px; color: var(--sub); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.tags { display: flex; gap: 6px; align-items: center; margin-top: 4px; flex-wrap: wrap; }
.t { border-radius: 4px; padding: 1px 8px; font-weight: 600; font-size: 13px;
  border: 1px solid transparent; background: none; cursor: default; }
.t.o { background: var(--accent-bg); color: var(--accent); }
.t.d { border-color: var(--line); }
body.edit .t { cursor: pointer; }
body.edit .t:hover { outline: 2px solid var(--accent); }
.r { margin-left: auto; color: var(--sub); font-size: 12px; font-variant-numeric: tabular-nums; }
.sub { display: none; margin-top: 6px; align-items: center; gap: 6px; min-height: 26px; }
body.edit .sub { display: flex; }
.ai { color: var(--sub); font-size: 11px; }
.ok { margin-left: auto; border: 1px solid var(--line); background: var(--panel);
  border-radius: 6px; padding: 1px 8px; font-size: 12px; cursor: pointer; }
.card.conf .ok { border-color: var(--ok); background: var(--ok-bg); color: var(--ok); cursor: default; }
.note { color: #d33; font-size: 11px; margin-top: 4px; word-break: break-all; }
.menu { position: absolute; z-index: 10; background: var(--panel); border: 1px solid var(--line);
  border-radius: 8px; box-shadow: 0 6px 24px rgba(0,0,0,.18); padding: 6px; display: flex;
  flex-wrap: wrap; gap: 4px; max-width: 220px; }
.menu button { border: 1px solid var(--line); background: var(--bg); border-radius: 6px;
  padding: 3px 10px; cursor: pointer; }
.menu button.cur { background: var(--accent); border-color: var(--accent); color: #fff; }
#err { display: none; position: fixed; left: 16px; right: 16px; bottom: 16px; padding: 10px 14px;
  background: #c62828; color: #fff; border-radius: 8px; }
@media (max-width: 600px) {
  header { padding: 16px 16px 4px; }
  section, .mode { margin-left: 16px; margin-right: 16px; }
  .grid { margin: 10px 16px 24px; grid-template-columns: repeat(auto-fill, minmax(140px, 1fr)); }
}
</style>
</head>
<body>
<header>
  <h1>ポートレート判定結果</h1>
  <div class="meta">%FOLDER% ／ %DATE% ／ %TOTAL% 枚</div>
</header>
<div class="mode">
  <span><b>正解付けモード</b>：向き・距離をクリックで修正、合っていれば「✓ 正しい」。自動で保存されます。</span>
  <span id="saved"></span>
  <button id="bulk">表示中の未確定をすべて「正しい」にする</button>
</div>
<section>
  <h2>集計（数字をクリックでその写真だけ表示）</h2>
  <div class="scroll" id="sum"></div>
</section>
<section class="filters">
  <div class="frow" id="fd"><span>距離</span></div>
  <div class="frow" id="fo"><span>向き</span></div>
  <div class="frow edit-only" id="fc"><span>確定</span></div>
  <div class="frow"><span id="shown"></span></div>
</section>
<main class="grid">
%CARDS%
</main>
<div id="err"></div>
<script>
const O_CHOICES = %O_CHOICES%, D_CHOICES = %D_CHOICES%;
const EDIT = location.protocol.startsWith("http");
const st = { o: "", d: "", c: "" };
const cards = [...document.querySelectorAll(".card")];
if (EDIT) document.body.classList.add("edit");

function order(base, key) {  // 既定の並び + 実際に出てきたその他の値（選択肢の順、未知の値は最後）
  const seen = new Set(cards.map(c => c.dataset[key]));
  const known = O_CHOICES.concat(D_CHOICES).filter(v => !base.includes(v) && seen.has(v));
  const unknown = [...seen].filter(v => !base.includes(v) && !known.includes(v)).sort();
  return base.concat(known, unknown);
}

function paintCard(c) {
  const conf = c.dataset.conf === "1";
  c.classList.toggle("conf", conf);
  c.querySelector(".t.o").textContent = c.dataset.o;
  c.querySelector(".t.d").textContent = c.dataset.d;
  c.querySelector(".r").textContent = c.dataset.cells === "" ? "—" : "顔 " + c.dataset.cells + "マス";
  const diff = c.dataset.o !== c.dataset.po || c.dataset.d !== c.dataset.pd;
  c.querySelector(".ai").textContent = conf && diff ? "AI判定: " + c.dataset.po + " / " + c.dataset.pd : "";
  c.querySelector(".ok").textContent = conf ? "✓ 確定済" : "✓ 正しい";
}

function renderSummary() {
  const os = order(O_CHOICES.slice(0, 4), "o"), ds = order(D_CHOICES.slice(0, 6), "d");
  const n = (o, d) => cards.filter(c => (!o || c.dataset.o === o) && (!d || c.dataset.d === d)).length;
  const cell = (o, d, cls = "") => {
    const v = n(o, d), sel = (st.o || st.d) && st.o === o && st.d === d;
    return `<td class="${cls} ${v ? "" : "zero"} ${sel ? "sel" : ""}"><button data-o="${o}" data-d="${d}">${v}</button></td>`;
  };
  // 距離が先（行）、向きが後（列）
  let h = `<table class="sum"><thead><tr><th>距離＼向き</th>${os.map(o => `<th>${o}</th>`).join("")}<th class="tot">合計</th></tr></thead><tbody>`;
  for (const d of ds) h += `<tr><th>${d}</th>${os.map(o => cell(o, d)).join("")}${cell("", d, "tot")}</tr>`;
  h += `<tr class="tot"><th>合計</th>${os.map(o => cell(o, "", "tot")).join("")}${cell("", "", "tot")}</tr></tbody></table>`;
  const box = document.getElementById("sum"); box.innerHTML = h;
  box.querySelectorAll("button").forEach(b => b.onclick = () => {
    const same = st.o === b.dataset.o && st.d === b.dataset.d;
    st.o = same ? "" : b.dataset.o; st.d = same ? "" : b.dataset.d; apply();
  });
}

function renderChips(id, key, values) {
  const row = document.getElementById(id);
  row.querySelectorAll(".chip").forEach(b => b.remove());
  for (const [v, label] of [["", "すべて"], ...values.map(v => Array.isArray(v) ? v : [v, v])]) {
    const b = document.createElement("button");
    b.className = "chip" + (st[key] === v ? " on" : ""); b.textContent = label;
    b.onclick = () => { st[key] = v; apply(); };
    row.appendChild(b);
  }
}

function apply() {
  let shown = 0;
  for (const c of cards) {
    const hide = (st.o && c.dataset.o !== st.o) || (st.d && c.dataset.d !== st.d)
      || (st.c === "0" && c.dataset.conf === "1") || (st.c === "1" && c.dataset.conf !== "1");
    c.hidden = hide; if (!hide) shown++;
  }
  renderSummary();
  renderChips("fd", "d", order(D_CHOICES.slice(0, 6), "d"));
  renderChips("fo", "o", order(O_CHOICES.slice(0, 4), "o"));
  renderChips("fc", "c", [["0", "未確定"], ["1", "確定済"]]);
  const conf = cards.filter(c => c.dataset.conf === "1").length;
  document.getElementById("shown").textContent = shown + " / " + cards.length + " 枚を表示";
  document.getElementById("saved").textContent = "確定済み " + conf + " / " + cards.length + " 枚";
}

async function save(list) {  // list: [{card, o, d}]
  try {
    const r = await fetch("/api/labels", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ items: list.map(x => ({ file: x.card.dataset.file, o: x.o, d: x.d })) }) });
    const j = await r.json();
    if (!j.ok) throw new Error(j.error || r.status);
    for (const x of list) { x.card.dataset.o = x.o; x.card.dataset.d = x.d; x.card.dataset.conf = "1"; paintCard(x.card); }
    apply();
  } catch (e) {
    const box = document.getElementById("err");
    box.textContent = "保存できませんでした（" + e.message + "）。黒いウィンドウが開いたままか確認してください。";
    box.style.display = "block"; setTimeout(() => box.style.display = "none", 6000);
  }
}

let menu = null;
function closeMenu() { if (menu) { menu.remove(); menu = null; } }
document.addEventListener("click", ev => { if (menu && !menu.contains(ev.target)) closeMenu(); });

for (const c of cards) {
  paintCard(c);
  if (!EDIT) continue;
  c.querySelectorAll(".t").forEach(tag => tag.onclick = ev => {
    ev.stopPropagation(); closeMenu();
    const key = tag.dataset.k, choices = key === "o" ? O_CHOICES : D_CHOICES;
    menu = document.createElement("div"); menu.className = "menu";
    for (const v of choices) {
      const b = document.createElement("button"); b.textContent = v;
      if (c.dataset[key] === v) b.className = "cur";
      b.onclick = e2 => { e2.stopPropagation(); closeMenu();
        save([{ card: c, o: key === "o" ? v : c.dataset.o, d: key === "d" ? v : c.dataset.d }]); };
      menu.appendChild(b);
    }
    const rc = tag.getBoundingClientRect();  // カードの外にはみ出しても隠れないよう body に置く
    menu.style.left = Math.min(rc.left + scrollX, scrollX + innerWidth - 236) + "px";
    menu.style.top = (rc.bottom + scrollY + 4) + "px";
    document.body.appendChild(menu);
  });
  c.querySelector(".ok").onclick = () => {
    if (c.dataset.conf !== "1") save([{ card: c, o: c.dataset.o, d: c.dataset.d }]);
  };
}
document.getElementById("bulk").onclick = () => {
  const list = cards.filter(c => !c.hidden && c.dataset.conf !== "1");
  if (!list.length) return;
  if (confirm(list.length + " 枚を、今の判定のまま「正しい」として確定します。よろしいですか？"))
    save(list.map(c => ({ card: c, o: c.dataset.o, d: c.dataset.d })));
};
apply();
</script>
</body>
</html>
"""


def run_for_lightroom():
    """Lightroom プラグインから pythonw.exe（画面なし）で呼ばれた時の入口。
    --log に出力を書き、終わったら --done に ok / error を書く（プラグインはこれを見て完了を知る）"""
    argv = sys.argv[1:]
    def take(opt):
        if opt in argv:
            i = argv.index(opt)
            val = argv[i + 1]
            del argv[i:i + 2]
            return Path(val)
        return None
    log, done = take("--log"), take("--done")
    if log:
        sys.stdout = sys.stderr = open(log, "w", encoding="utf-8", buffering=1)
    sys.argv = [sys.argv[0]] + argv
    status = "ok"
    try:
        main()
    except SystemExit as e:
        if e.code not in (None, 0):
            status = f"error: {e.code}"
    except Exception as e:
        import traceback
        traceback.print_exc()
        status = f"error: {e}"
    finally:
        if done:
            done.write_text(status, encoding="utf-8")


if __name__ == "__main__":
    if "--log" in sys.argv or "--done" in sys.argv:
        run_for_lightroom()
    else:
        main()
