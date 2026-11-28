// Web 版のサービスワーカー（2026-11-18）
// ① 共有メモリを使うための見出し（COOP/COEP）を、このサイトのページに付ける（GitHub Pages では見出しを設定できないため）
// ② 右クリックで保存・外へドラッグする写真を、元のファイル名の住所（held/<番号>/<元の名前>）で返す
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", e => e.waitUntil(self.clients.claim()));

self.addEventListener("fetch", e => {
  const r = e.request;
  if (r.cache === "only-if-cached" && r.mode !== "same-origin") return;
  const u = new URL(r.url);
  if (u.origin !== location.origin) return;
  const scope = new URL(self.registration.scope);
  const rel = u.pathname.slice(scope.pathname.length);
  if (rel.startsWith("held/")) {
    const id = rel.split("/")[1];
    e.respondWith(caches.open("pj-held").then(c => c.match(new URL("held/" + id, scope).href))
      .then(x => x || new Response("", { status: 404 })));
    return;
  }
  // 画面・プログラムのファイルは毎回新しいか確かめる（直して送った後に、新しい画面と古いプログラムが混ざって判定が始まらないことがあった。2026-11-28）。
  // 変わっていなければ取っておいたものを使う。AI モデルは engine.js が別に取っておくので、ここは関係しない
  const fresh = r.method !== "GET" ? fetch(r) : r.mode === "navigate" ? fetch(r.url, { cache: "no-cache", credentials: "same-origin" }) : fetch(new Request(r, { cache: "no-cache" }));
  e.respondWith(fresh.then(res => {
    if (res.status === 0) return res;
    const h = new Headers(res.headers);
    h.set("Cross-Origin-Embedder-Policy", "require-corp");
    h.set("Cross-Origin-Opener-Policy", "same-origin");
    h.set("Cross-Origin-Resource-Policy", "same-origin");
    return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
  }).catch(() => fetch(r)));
});
