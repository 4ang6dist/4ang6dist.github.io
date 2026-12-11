// Web 版の判定エンジン（2026-11-18）。
// 判定の決まり（Python：portrait_classifier.py）は作業場所（worker.js・Pyodide）で動かし、
// AI モデル（YOLO：ONNX Runtime Web、MediaPipe）はその隣の作業場所（models.worker.js）で動かして、共有メモリで結果を渡す。
// この 2 つを 1 組として、端末の CPU の数に合わせて何組か並べ、複数の写真を同時に判定する（2026-11-28。結果は同じ）。
// 写真はこのブラウザの中だけで判定し、どこにも送らない。

const HERE = new URL(".", import.meta.url);
const at = p => new URL(p, HERE).href;
export const MODELS = {
  yolo: { url: at("models/yolo11s-pose.onnx"), label: "人物・骨格（YOLO11s-pose）" },
  pose: { url: at("models/pose_landmarker_heavy.task"), label: "体の向き（MediaPipe Pose）" },
  face: { url: at("models/face_landmarker.task"), label: "顔の点（MediaPipe Face）" },
  segment: { url: at("models/selfie_multiclass_256x256.tflite"), label: "髪・肌の塗り分け（MediaPipe）" },
};
const PY = ["portrait_classifier.py", "ultralytics/__init__.py", "mediapipe/__init__.py", "mediapipe/tasks/__init__.py",
  "mediapipe/tasks/python/__init__.py", "mediapipe/tasks/python/vision.py", "webbridge.py", "learned_np.py", "webjudge.py"]
  .map(n => [n, at("py/" + n)]).concat([["learned.json", at("models/learned.json")]]);

const Q = new URLSearchParams(location.search);
let EP = Q.get("ep") || "";   // YOLO を動かすもの：webgpu ／ wasm（無指定なら GPU が使えれば GPU）

// ---- モデルのファイル：一度読んだらブラウザに取っておく（次からはすぐ使える）
const CACHE = "pj-models-v1";
async function modelBytes(key, onBytes) {
  const url = MODELS[key].url;
  let cache = null;
  try { cache = await caches.open(CACHE); const hit = await cache.match(url); if (hit) return new Uint8Array(await hit.arrayBuffer()); } catch {}
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${MODELS[key].label} を読めません（${res.status}）`);
  const total = +res.headers.get("content-length") || 0, rd = res.body.getReader(), parts = [];
  let got = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); got += value.length; onBytes && onBytes(value.length, total); }
  const b = new Uint8Array(got); let o = 0; for (const p of parts) { b.set(p, o); o += p.length; }
  try { cache && await cache.put(url, new Response(b)); } catch {}
  return b;
}

// ---- 同時に判定する組の数：CPU の数とメモリに合わせる（1 組で 400MB ほど使う）
export const lanes = (() => {
  const n = +Q.get("lanes");
  if (n > 0) return Math.min(8, n);
  const cores = navigator.hardwareConcurrency || 4, mem = navigator.deviceMemory || 8;
  const mobile = /Mobi|Android|iPhone|iPad/.test(navigator.userAgent);
  // CPU 2.5 個に 1 組、8 組まで（2026-12-02：CPU 20 個の PC で 4 組 → 8 組にすると、判定が約 3 割速くなった）
  let k = Math.max(1, Math.min(8, Math.floor(cores / 2.5)));
  if (mobile || mem <= 4) k = Math.min(k, 2);
  if (mem <= 2) k = 1;
  return k;
})();

export const stats = {};   // 確かめ用：モデルごとの回数と時間
self.__pjStats = stats;
self.__pjPool = () => pool;   // 確かめ用
const addStat = (k, ms) => { const s = stats[k] ||= { n: 0, ms: 0 }; s.n++; s.ms += ms; };

// ---- 1 組（判定の作業場所＋AI モデルの作業場所）
const LANE_STEPS = 5;   // 1 組の準備の段階の数（判定の作業場所 4：Python・部品・決まり・できあがり、AI モデルの作業場所 1）
function startLane(bytes, threads, onStep = () => {}, ep = "wasm") {   // bytes：モデルのファイル（読み終わるのを待つ約束でもよい）
  const T0 = performance.now();
  const sab = new SharedArrayBuffer(16 + (48 << 20));
  const ch = new MessageChannel();
  const lane = { busy: false, waiting: new Map(), ep };
  const model = new Worker(at("models.worker.js"), { type: "module" });
  const py = new Worker(at("worker.js"));
  lane.py = py; lane.model = model;
  const mReady = new Promise((ok, ng) => {
    model.onerror = e => ng(new Error(e.message || "AI モデルの作業場所を始められません"));
    model.onmessage = e => { const m = e.data; if (m.ready) { stats.model_ready = performance.now() - T0; onStep(); ok(); } else if (m.fatal) ng(new Error(m.fatal)); else if (m.stat) addStat(m.stat.kind, m.stat.ms); };
  });
  const pReady = new Promise((ok, ng) => {
    py.onerror = e => ng(new Error(e.message || "判定の作業場所を始められません"));
    py.onmessage = e => {
      const m = e.data;
      if (m.step) { onStep(); return; }
      if (m.ready) { if (m.tm) stats.py_ready = m.tm; onStep(); ok(); return; }
      if (m.fatal) { ng(new Error(m.fatal)); return; }
      if (m.id && lane.waiting.has(m.id)) { lane.waiting.get(m.id)(m); lane.waiting.delete(m.id); }
    };
  });
  // 判定の作業場所（Python）は、モデルのファイルを読み終わるのを待たずに立ち上げ始める（2026-12-12 起動を速く）
  Promise.resolve(bytes).then(b => model.postMessage({ init: { sab, port: ch.port2, bytes: b, ep, threads } }, [ch.port2]),
    e => { try { model.terminate(); } catch {} model.onerror && model.onerror({ message: String(e && e.message || e) }); });
  py.postMessage({ init: PY, sab, port: ch.port1 }, [ch.port1]);
  // 準備に時間がかかりすぎたら、その組はあきらめる（作業場所が落ちると知らせが来ないため。2026-11-28 判定が始まらないことがあった）
  lane.ready = Promise.race([Promise.all([mReady, pReady]),
    new Promise((_, ng) => setTimeout(() => ng(new Error("判定の準備が終わりません")), READY_LIMIT))]);
  lane.ready.then(() => { py.onerror = model.onerror = () => restartLane(lane); }, () => {});   // 準備のあとで落ちたら、すぐ作り直す
  return lane;
}
function stopLane(lane) {
  try { lane.py.terminate(); } catch {}
  try { lane.model.terminate(); } catch {}
  for (const done of lane.waiting.values()) done({ error: "lost" });
  lane.waiting.clear();
}
const READY_LIMIT = 300000;   // 準備は 5 分まで（遅い回線で初めて開いた時の読み込みも入る）
const JUDGE_LIMIT = 60000;   // 1 枚の判定は 1 分まで（ふつうは 1 秒以内）。超えたら作業場所が落ちたとみて作り直す
let laneArgs = null;

// ---- 準備（モデルを読み、作業場所を始める）。onProgress(文字, 進み具合 0〜1)：モデルの読み込みで半分、作業場所の立ち上げで残り半分
export let device = "";
export function workers() { return lanes; }   // 判定を始めると lanes 組まで増やすので、その数だけ写真を渡してもらう
let pool = [];
const queue = [];
export async function prepare(onProgress = () => {}) {
  if (!crossOriginIsolated) throw new Error("このブラウザでは共有メモリが使えません（ページを読み直してください）");
  const keys = Object.keys(MODELS), bytes = {};
  let got = 0, total = 0;
  const seen = {};
  // 進み具合：モデルのファイルの読み込みで半分、作業場所の立ち上げで残り半分（2 つは同時に進む）
  let steps = 0, dl = 0;
  const show = () => onProgress("判定の準備中", 0.5 * dl + 0.5 * Math.min(1, steps / LANE_STEPS));
  const step = () => { steps++; show(); };
  const threads = +Q.get("threads") || Math.max(1, Math.min(4, Math.floor((navigator.hardwareConcurrency || 4) / lanes / 2)));
  const bytesP = Promise.all(keys.map(k => modelBytes(k, (n, t) => { if (!seen[k]) { seen[k] = 1; total += t; } got += n; dl = total ? Math.min(1, got / total) : 0; show(); })
    .then(b => bytes[k] = b))).then(() => { dl = 1; show(); stats.bytes_ready = performance.now() - T0; return bytes; });
  const T0 = performance.now();
  // ページを開いた時は、GPU を使わない組を 1 つだけ用意する（2026-12-02）。
  // GPU を使う組を立ち上げると、組が 1 つでも、同じ Chrome で見ている動画（TVer など）が固まる・エラーになった。
  // GPU は判定している間だけ使う（grow で GPU の組を立ち上げ、判定が終わってしばらくしたら片付ける＝idle）
  const first = startLane(bytesP, threads, step, "wasm");
  try { await Promise.all([first.ready, bytesP]); } catch (e) { stopLane(first); throw e; }
  laneArgs = [bytes, threads];
  pool = [first];
  device = "CPU（WebAssembly）";
}
// 判定を始めた時に、判定用の組を立ち上げる。GPU が使えれば GPU の組を lanes 組、使えなければ CPU の組を足して lanes 組にする。
// 準備ができた組から順に判定に加わる。GPU の組が加わったら、CPU の組は今の写真が終わり次第外す（落ちた組は使わないだけで、判定は止まらない）
// ※ GPU でも CPU でも距離・向きは同じ（2026-12-02 この PC の Chrome で 43 枚を比べて同じ）
let grown = false;
async function grow() {
  if (grown || !laneArgs) return;
  grown = true;
  clearTimeout(idleTimer);
  if (!EP) EP = navigator.gpu && await navigator.gpu.requestAdapter().catch(() => null) ? "webgpu" : "wasm";
  const n = EP === "webgpu" ? lanes : lanes - pool.length;
  for (let i = 0; i < n; i++) {
    const lane = startLane(...laneArgs, () => {}, EP);
    lane.ready.then(() => {
      if (!grown) { stopLane(lane); return; }   // 立ち上がる前に片付けることになった
      pool.push(lane);
      if (EP === "webgpu") { pool.filter(l => l.ep !== "webgpu" && !l.busy).forEach(l => { pool = pool.filter(x => x !== l); stopLane(l); }); }
      device = (EP === "webgpu" ? "GPU（WebGPU）" : "CPU（WebAssembly）") + (lanes > 1 ? `・${lanes} 枚ずつ同時に判定` : "");
      pump();
    }, () => stopLane(lane));
  }
}
// 判定が終わって IDLE_MS 何もしなければ、GPU の組を片付けて、GPU を使わない組 1 つに戻す（動画が固まらないように）
const IDLE_MS = 10000;
let idleTimer = null;
function idleCheck() {
  clearTimeout(idleTimer);
  if (queue.length || pool.some(l => l.busy) || !pool.some(l => l.ep === "webgpu")) return;
  idleTimer = setTimeout(() => {
    if (queue.length || pool.some(l => l.busy)) return;
    grown = false;
    const keep = pool.find(l => l.ep !== "webgpu");
    if (keep) { pool.filter(l => l !== keep).forEach(stopLane); pool = [keep]; device = "CPU（WebAssembly）"; return; }
    const cpu = startLane(...laneArgs, () => {}, "wasm");
    cpu.ready.then(() => {
      if (grown || queue.length || pool.some(l => l.busy)) { stopLane(cpu); return; }   // そのあいだに判定が始まった
      const old = pool; pool = [cpu]; old.forEach(stopLane); device = "CPU（WebAssembly）";
    }, () => stopLane(cpu));
  }, IDLE_MS);
}

// 空いている組に渡す
function pump() {
  for (const lane of pool) {
    if (lane.busy || !queue.length) continue;
    const job = queue.shift();
    lane.busy = true;
    const t0 = performance.now();
    const timer = setTimeout(() => restartLane(lane), JUDGE_LIMIT);
    lane.waiting.set(job.id, m => {
      clearTimeout(timer);
      if (m.error === "lost") {   // 作業場所が落ちた：同じ写真をもう一度（2 回目も落ちたらその写真だけあきらめる）
        if (++job.tries < 2) { queue.unshift(job); pump(); return; }
        m = { error: "判定の途中で止まりました" };
      }
      lane.busy = false; addStat("judge", performance.now() - t0); job.done(m);
      if (lane.ep !== "webgpu" && pool.some(l => l.ep === "webgpu")) { pool = pool.filter(l => l !== lane); stopLane(lane); }   // GPU の組がそろったら CPU の組は外す
      pump(); idleCheck();
    });
    lane.py.postMessage({ judge: { id: job.id, bytes: job.bytes.slice() } });   // 写しを渡す（もう一度判定する時のために元を残す）
  }
}

// 落ちた・止まった組を作り直す（判定の結果は変わらない。同じ決まり・同じモデルで最初から動かすだけ）
function restartLane(lane) {
  const i = pool.indexOf(lane);
  if (i < 0) return;
  const fresh = startLane(...laneArgs, () => {}, lane.ep);
  fresh.busy = true;   // 準備ができるまでは使わない
  pool[i] = fresh;
  stopLane(lane);   // 待っていた写真は並びに戻る
  fresh.ready.then(() => { fresh.busy = false; pump(); },
    () => { pool = pool.filter(l => l !== fresh); stopLane(fresh); if (!pool.length) failAll("判定の作業場所を始められません"); else pump(); });
}
function failAll(msg) { while (queue.length) queue.shift().done({ error: msg }); }

// 1 枚を判定する。返り値は viewer_server.py の簡易版と同じ形
let nextId = 1;
export function judge(data) {
  const b = new Uint8Array(data);
  return new Promise((ok, ng) => {
    queue.push({ id: nextId++, bytes: b, tries: 0, done: m => m.error ? ng(new Error(m.error)) : ok(JSON.parse(m.result.replace(/(?<=[:\[,]\s*)-?(?:NaN|Infinity)(?=\s*[,}\]])/g, "null"))) });
    grow(); pump();
  });
}
