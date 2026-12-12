const CACHE_NAME = "plusliga-oled-v5.1";
const APP_SHELL = [
  "/",
  "/manifest.webmanifest?v=5.1",
  "/static/styles.css?v=5.1",
  "/static/app.js?v=5.1",
  "/static/static_engine.js?v=5.1",
  "/static/icon.svg?v=5.1",
  "/static/icon-192.png?v=5.1",
  "/static/icon-512.png?v=5.1"
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(APP_SHELL)).catch(() => {})
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    )
  );
  self.clients.claim();
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);

  if (url.pathname.startsWith("/static/icon")) {
    event.respondWith(
      caches.match(req).then((cached) => cached || fetch(req).then((res) => {
        if (res.ok) {
          const copy = res.clone();
          caches.open(CACHE_NAME).then((c) => c.put(req, copy)).catch(() => {});
        }
        return res;
      }))
    );
    return;
  }

  event.respondWith(
    fetch(req)
      .then((res) => {
        if (res.ok) {
          const cacheable = !url.pathname.startsWith("/api/") ||
            url.pathname === "/api/bootstrap" ||
            url.pathname === "/api/accuracy" ||
            url.pathname.startsWith("/api/match/");
          if (cacheable) {
            const copy = res.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(req, copy)).catch(() => {});
          }
        }
        return res;
      })
      .catch(() => caches.match(req))
  );
});
