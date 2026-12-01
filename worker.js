// Web 版：判定の Python（Pyodide）を動かす作業場所。AI モデルは画面側に頼み、結果が出るまで待つ（共有メモリ）
importScripts("https://cdn.jsdelivr.net/pyodide/v0.28.3/full/pyodide.js");
const SIZE = 48 << 20;
let ctrl, buf, py, port;

self.rpcCall = (kind, meta, bin) => {
  Atomics.store(ctrl, 0, 0);
  const copy = bin.slice();
  port.postMessage({ kind, meta, bin: copy }, [copy.buffer]);   // 隣の AI モデルの作業場所に頼む
  Atomics.wait(ctrl, 0, 0);
  const total = ctrl[1], jl = ctrl[2], err = ctrl[3];
  const bytes = new Uint8Array(buf.buffer, 16, total).slice();
  const text = new TextDecoder().decode(bytes.subarray(0, jl));
  if (err) return { error: text };
  return { error: null, meta: text, bin: bytes.subarray(jl) };
};

async function init(files, sab, p) {
  ctrl = new Int32Array(sab, 0, 4);
  buf = new Uint8Array(sab);
  port = p;
  py = await loadPyodide();
  postMessage({ step: 1 });   // 準備の進み具合（画面の棒グラフ用）
  await py.loadPackage(["numpy", "opencv-python", "pillow"]);
  postMessage({ step: 2 });
  const dir = "/home/pyodide/engine/";
  for (const [name, url] of files) {
    const b = new Uint8Array(await (await fetch(url, { cache: "no-cache" })).arrayBuffer());   // 判定の決まりは毎回新しいか確かめる（直した決まりがすぐ使われるように。変わっていなければ取っておいたものを使う）
    const p = dir + name;
    py.FS.mkdirTree(p.slice(0, p.lastIndexOf("/")));
    py.FS.writeFile(p, b);
  }
  postMessage({ step: 3 });
  // MediaPipe のモデルは画面側で読むので、ここは場所だけ（portrait_classifier が中身を読もうとするため空のファイル）
  py.FS.mkdirTree(dir + "models");
  for (const n of ["pose_landmarker_heavy.task", "selfie_multiclass_256x256.tflite", "face_landmarker.task"]) py.FS.writeFile(dir + "models/" + n, new Uint8Array(0));
  py.runPython(`import sys, os; sys.path.insert(0, "${dir}"); os.chdir("${dir}"); import webjudge`);
}

onmessage = async e => {
  const m = e.data;
  try {
    if (m.init) {
      try { await init(m.init, m.sab, m.port); } catch (err) { postMessage({ fatal: String(err) }); return; }
      postMessage({ ready: true });
    }
    if (m.judge) {
      const t = performance.now();
      const r = py.globals.get("webjudge").judge(m.judge.bytes);
      postMessage({ id: m.judge.id, result: r, sec: (performance.now() - t) / 1000 });
    }
  } catch (err) {
    postMessage({ id: m.judge && m.judge.id, error: String(err) });
  }
};
