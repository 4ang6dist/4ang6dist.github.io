// Web 版：画面（viewer.html と同じもの）がサーバーに頼んでいた /api/... を、このブラウザの中で引き受ける（2026-11-18）。
// 画面より先に読み込む。Web 版は簡易版（距離・向き）だけ。学習モード・GPU の切り替え・PDF は使わない。
(() => {
  // ---- 共有メモリを使えるようにする（GitHub Pages は見出しを付けられないので、サービスワーカーで付ける）
  // 使えない時は読み直す（Ctrl＋Shift＋R の時など）。2 回読み直しても使えなければ、待ち続けずに理由を出す（2026-11-28）
  let giveUp;
  const noCoi = new Promise((_, ng) => giveUp = ng);
  const NO_COI = "このブラウザでは判定の準備ができません。ページを読み直してください（何度か読み直しても同じ時は、Chrome・Edge・Safari の最新版でお試しください）";
  if (!window.crossOriginIsolated && "serviceWorker" in navigator) {
    navigator.serviceWorker.register("sw.js").then(() => navigator.serviceWorker.ready).then(() => {
      let n = 0;
      try { n = +(sessionStorage.getItem("pj-coi-reload") || 0); sessionStorage.setItem("pj-coi-reload", n + 1); } catch {}
      if (n < 2) location.reload(); else giveUp(new Error(NO_COI));
    }, () => giveUp(new Error(NO_COI)));
  } else if (!window.crossOriginIsolated) {
    setTimeout(() => giveUp(new Error(NO_COI)), 0);
  } else if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("sw.js").catch(() => {});
    sessionStorage.removeItem("pj-coi-reload");
  }
  try { localStorage.setItem("judgeMode", "lite"); } catch {}
  try { caches.delete("pj-held"); } catch {}   // 前に開いた時に一時的に置いた写真は消す（プライバシーポリシーの 2.）

  // ---- 準備の様子を画面の下に出す
  let bar;
  // 準備中は横の棒グラフと「〇〇%」で出す（2026-12-01）。準備ができた時・できなかった時は文字
  const say = (t, done, frac) => {
    if (frac != null) intro.set(frac);
    bar ||= Object.assign(document.createElement("div"), { id: "webstate" });
    place();
    if (frac != null) {
      const pct = Math.round(frac * 100);
      if (!bar.querySelector(".pfill")) bar.innerHTML = '<span class="plabel"></span><span class="pbar"><span class="pfill"></span></span><span class="pct"></span>';
      bar.querySelector(".plabel").textContent = t;
      bar.querySelector(".pfill").style.width = pct + "%";
      bar.querySelector(".pct").textContent = pct + "%";
      bar.title = `${t} ${pct}%`;
    } else bar.textContent = t; bar.classList.toggle("ok", !!done);
    if (done) setTimeout(() => bar.classList.add("hide"), 5000);
  };
  // 最初の画面ではタイトルとドロップの枠の間に出す。判定を始めた後（最初の画面が消えた後）は画面の左下に出す（2026-11-28）
  function place() {
    if (!bar || !document.body) return;
    const title = document.querySelector("#drop .title");
    const start = title && !document.body.classList.contains("has-result");
    if (start ? bar.previousElementSibling !== title : bar.parentNode !== document.body) start ? title.after(bar) : document.body.appendChild(bar);
    bar.classList.toggle("in-start", !!start);
  }
  document.addEventListener("DOMContentLoaded", () => {
    document.body.classList.add("web"); place();
    new MutationObserver(place).observe(document.body, { attributes: true, attributeFilter: ["class"] });   // 判定を始めたら左下へ移す
  });

  // ---- 準備のあいだの演出（2026-12-01）：画面全体を雲の中のようにして、これから何か始まる感じを出す。
  // 雲は流れ、光の粒がきらめき、真ん中に進み具合。100% になったら雲が晴れるように消える。
  // 演出は見た目だけ（下の画面への写真のドロップは通す）
  const intro = (() => {
    let el = null;
    const make = () => {
      if (el || !document.body || document.body.classList.contains("has-result")) return;
      el = document.createElement("div");
      el.id = "webintro";
      let sparks = "";
      for (let i = 0; i < 28; i++) {
        const x = Math.random() * 100, y = Math.random() * 100, d = (Math.random() * 4).toFixed(2), s = (2 + Math.random() * 3).toFixed(1);
        sparks += `<i style="left:${x}%;top:${y}%;animation-delay:${d}s;width:${s}px;height:${s}px"></i>`;
      }
      el.innerHTML = '<div class="sky"></div><div class="glow"></div>' +
        '<div class="cloud c1"></div><div class="cloud c2"></div><div class="cloud c3"></div><div class="cloud c4"></div><div class="cloud c5"></div><div class="cloud c6"></div>' +
        `<div class="sparks">${sparks}</div>` +
        '<div class="center"><div class="name">4角度6距離判定ツール</div><div class="sub">判定の準備中</div>' +
        '<div class="ibar"><span class="ifill"></span></div><div class="ipct">0%</div></div>';
      document.body.appendChild(el);
      document.documentElement.classList.add("web-intro");
    };
    return {
      show: make,
      set(frac) {
        make();
        if (!el) return;
        const pct = Math.round(frac * 100);
        el.querySelector(".ifill").style.width = pct + "%";
        el.querySelector(".ipct").textContent = pct + "%";
      },
      done(delay = 500) {
        if (!el) return;
        const e = el; el = null;
        setTimeout(() => {
          e.classList.add("open");   // 雲が晴れる
          document.documentElement.classList.remove("web-intro");
          setTimeout(() => e.remove(), 1400);
        }, delay);
      },
    };
  })();
  document.addEventListener("DOMContentLoaded", () => { if (window.crossOriginIsolated) intro.show(); });

  let eng;
  // 準備ができるまで、写真を入れるボタンは灰色にして押せないようにする（2026-12-01）
  if (window.crossOriginIsolated) document.documentElement.classList.add("web-preparing");
  const ready = window.crossOriginIsolated
    ? import("./engine.js").then(async m => { eng = m; say("判定の準備中", false, 0); await m.prepare((t, f) => say(t, false, f)); say("判定の準備中", false, 1); setTimeout(() => bar.classList.add("hide"), 600); intro.done(); document.documentElement.classList.remove("web-preparing"); return m; /* 準備ができたら 100% を見せて消し、ボタンを使えるようにする（「準備ができました」の文字は出さない。2026-12-01） */ })
    : noCoi;
  ready.catch(e => { intro.done(0); say("準備できませんでした：" + e.message); });

  const json = (o, status = 200) => new Response(JSON.stringify(o), { status, headers: { "Content-Type": "application/json" } });
  const realFetch = window.fetch.bind(window);
  const HELD = "pj-held";

  async function api(path, init = {}) {
    const p = path.split("?")[0];
    if (p === "/api/judge") {
      try {   // 準備できなかった時も、待ち続けずにその写真を「判定できませんでした」にする
        const m = await ready;
        const body = init.body;
        const data = body instanceof Blob ? await body.arrayBuffer() : body;
        return json(await m.judge(data));
      } catch (e) { return json({ ok: false, error: String(e.message || e) }); }
    }
    if (p === "/api/status") {
      const m = await import("./engine.js");
      return json({ learn: "", workers: m.workers() * 2, models: Object.values(m.MODELS).map(x => x.label.split("（")).map(([a, b]) => [a, (b || "").replace("）", "")]) });
    }
    if (p === "/api/hold") {   // 右クリックで保存・外へドラッグする時の、元のファイル名の住所（サービスワーカーが返す）
      const id = new URLSearchParams(path.split("?")[1]).get("id");
      const c = await caches.open(HELD);
      await c.put(new URL("held/" + id, location.href).href, new Response(init.body, { headers: { "Content-Type": (init.headers || {})["Content-Type"] || "image/jpeg" } }));
      const keys = await c.keys();
      for (const k of keys.slice(0, Math.max(0, keys.length - 30))) await c.delete(k);
      return json({ ok: true });
    }
    if (p === "/api/answers" || p === "/api/known") return json({});
    if (p === "/api/pending") return json({ files: [] });
    if (p === "/api/locate") return json({ ok: false });
    return json({ ok: true });   // ping・release・device など（Web 版では何もしない）
  }

  window.fetch = (input, init) => {
    const u = typeof input === "string" ? input : input && input.url || "";
    if (u.startsWith("/api/")) return api(u, init);
    return realFetch(input, init);
  };
  const beacon = navigator.sendBeacon && navigator.sendBeacon.bind(navigator);
  navigator.sendBeacon = (u, d) => String(u).startsWith("/api/") ? true : beacon(u, d);
})();
