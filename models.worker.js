// Web 版：AI モデル（YOLO：ONNX Runtime Web、MediaPipe）を動かす作業場所（2026-11-28）。
// 判定の作業場所（worker.js）1 つに 1 つずつ付き、頼まれた計算の結果を共有メモリに書いて知らせる。
// 作業場所を分けたので、複数の写真の計算を同時に進められる（結果は 1 枚ずつ順に判定した時と同じ）
import { FilesetResolver, PoseLandmarker, FaceLandmarker, ImageSegmenter } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.0.1/vision_bundle.mjs";
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.24.3/dist/ort.all.min.mjs";

const MP_WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.0.1/wasm";
let ctrl, buf, yolo, vision, bytes;
const tasks = {};
const camel = s => s.replace(/_([a-z])/g, (_, c) => c.toUpperCase());

async function task(kind, opts) {
  const key = kind + JSON.stringify(Object.entries(opts).sort());   // 設定の並び順が違っても同じモデルを使う
  if (tasks[key]) return tasks[key];
  vision ||= await FilesetResolver.forVisionTasks(MP_WASM, true);
  const o = { baseOptions: { modelAssetBuffer: bytes[kind], delegate: "CPU" }, runningMode: "IMAGE" };   // 今のツールと同じ CPU で（GPU だと塗り分けが少し変わる）
  // ※ 塗り分けを ONNX に変換して GPU で計算すると約 26% 速いが、100 枚中 5 枚で距離が変わるので使わない（2026-11-28。判定が違うものは許されない）
  for (const [k, v] of Object.entries(opts)) if (k !== "running_mode") o[camel(k)] = v;
  if (kind === "segment") { o.outputCategoryMask = true; o.outputConfidenceMasks = false; }
  const C = { pose: PoseLandmarker, face: FaceLandmarker, segment: ImageSegmenter }[kind];
  // 作業場所（module worker）では、2 つ目のモデルを作る時に読み込み口が消えている（ModuleFactory not set）ので毎回入れ直す
  self.ModuleFactory = (await import(MP_WASM + "/vision_wasm_module_internal.js")).default;
  return tasks[key] = await C.createFromOptions(vision, o);
}
const lmList = a => (a || []).map(one => one.map(p => [p.x, p.y, p.z, p.visibility ?? 0, p.presence ?? 0]));

async function serve(kind, meta, bin) {
  meta = JSON.parse(meta);
  if (kind === "yolo") {
    const x = new ort.Tensor("float32", new Float32Array(bin.buffer, bin.byteOffset, bin.byteLength / 4), meta.shape);
    const r = await yolo.run({ images: x });
    const y = r[yolo.outputNames[0]], d = await y.getData();
    return [{ dims: y.dims }, new Uint8Array(d.buffer, d.byteOffset, d.byteLength)];
  }
  const img = new ImageData(new Uint8ClampedArray(bin.buffer, bin.byteOffset, bin.byteLength), meta.w, meta.h);
  const t = await task(kind, meta.opts);
  if (kind === "pose") { const r = t.detect(img); return [{ landmarks: lmList(r.landmarks), world: lmList(r.worldLandmarks) }, new Uint8Array(0)]; }
  if (kind === "face") { const r = t.detect(img); return [{ landmarks: lmList(r.faceLandmarks) }, new Uint8Array(0)]; }
  const r = t.segment(img), m = r.categoryMask, out = [{ w: m.width, h: m.height }, m.getAsUint8Array().slice()];
  r.close();
  return out;
}

async function answer(e) {
  const m = e.data;
  let meta, bin, err = 0;
  const t0 = performance.now();
  try { [meta, bin] = await serve(m.kind, m.meta, m.bin); meta = JSON.stringify(meta); }
  catch (x) { meta = String(x && x.stack || x); bin = new Uint8Array(0); err = 1; }
  const jb = new TextEncoder().encode(meta);
  buf.set(jb, 16); buf.set(bin, 16 + jb.length);
  ctrl[1] = jb.length + bin.length; ctrl[2] = jb.length; ctrl[3] = err;
  Atomics.store(ctrl, 0, 1); Atomics.notify(ctrl, 0);
  postMessage({ stat: { kind: m.kind, ms: performance.now() - t0 } });
}

async function warm() {
  const img = new ImageData(64, 64);
  const opts = {
    pose: { running_mode: "IMAGE", num_poses: 1, min_pose_detection_confidence: 0.3 },
    face: { running_mode: "IMAGE", num_faces: 3, min_face_detection_confidence: 0.3 },
    segment: { running_mode: "IMAGE", output_category_mask: true },
  };
  for (const kind of ["pose", "face", "segment"]) {
    const t = await task(kind, opts[kind]);
    if (kind === "segment") t.segment(img).close(); else t.detect(img);
  }
  // ※ YOLO は前もって動かさない：GPU では写真の形ごとに最初の 1 回が遅く、前もって 2 つの形を動かすと、そのほうが遅くなった
}

onmessage = async e => {
  const m = e.data;
  if (!m.init) return;
  try {
    ({ sab: m.init.sab } = m.init);
    ctrl = new Int32Array(m.init.sab, 0, 4); buf = new Uint8Array(m.init.sab);
    bytes = m.init.bytes;
    ort.env.wasm.numThreads = m.init.threads || 1;
    const eps = m.init.ep === "wasm" ? ["wasm"] : ["webgpu", "wasm"];
    try { yolo = await ort.InferenceSession.create(bytes.yolo, { executionProviders: eps }); }
    catch { yolo = await ort.InferenceSession.create(bytes.yolo, { executionProviders: ["wasm"] }); }
    // 最初の写真を待たずに、顔・体・塗り分けのモデルを作って 1 回ずつ動かしておく（2026-12-02 速さ）。
    // 作るのに数秒かかり、判定の作業場所（Python）の立ち上げと同時に進めると、1 枚目が速くなる。
    // 設定は判定の決まり（portrait_classifier.py）と同じ。結果は使わないので判定は変わらない
    await warm().catch(() => {});
    m.init.port.onmessage = answer;
    postMessage({ ready: true });
  } catch (err) { postMessage({ fatal: String(err && err.stack || err) }); }
};
