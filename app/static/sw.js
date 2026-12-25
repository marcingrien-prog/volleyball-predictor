const CACHE_NAME = "plusliga-oled-v10.0";
const APP_SHELL = [
  "/",
  "/manifest.webmanifest?v=10.0",
  "/static/styles.css?v=10.0",
  "/static/app.js?v=10.0",
  "/static/ui_components.js?v=10.0",
  "/static/static_engine.js?v=10.0",
  "/static/mc_worker.js?v=10.0",
  "/static/icon.svg?v=10.0",
  "/static/icon-192.png?v=10.0",
  "/static/logos/pl_m_luk_lublin.png?v=10.0",
  "/static/logos/pl_m_warta_zawiercie.png?v=10.0",
  "/static/logos/pl_m_projekt_warszawa.png?v=10.0",
  "/static/logos/pl_m_asseco_resovia_rzeszow.png?v=10.0",
  "/static/logos/pl_m_zaksa_kedzierzyn_kozle.png?v=10.0",
  "/static/logos/pl_m_skra_belchatow.png?v=10.0",
  "/static/logos/pl_m_trefl_gdansk.png?v=10.0",
  "/static/logos/pl_m_slepsk_suwalki.png?v=10.0",
  "/static/logos/pl_m_azs_olsztyn.png?v=10.0",
  "/static/logos/pl_m_barkom_kazany_lwow.png?v=10.0",
  "/static/logos/pl_m_norwid_czestochowa.png?v=10.0",
  "/static/logos/pl_m_chks_chelm.png?v=10.0",
  "/static/logos/pl_m_cuprum_stilon_gorzow.png?v=10.0",
  "/static/logos/pl_m_gks_katowice.png?v=10.0",
  "/static/logos/it_m_sir_safety_perugia.png?v=10.0",
  "/static/logos/it_m_itas_trentino.png?v=10.0",
  "/static/logos/it_m_cucine_lube_civitanova.png?v=10.0",
  "/static/logos/it_m_gas_sales_bluenergy_piacenza.png?v=10.0",
  "/static/logos/it_m_verona_volley.png?v=10.0",
  "/static/logos/it_m_powervolley_milano.png?v=10.0",
  "/static/logos/it_m_modena_volley.png?v=10.0",
  "/static/logos/it_m_vero_volley_monza.png?v=10.0",
  "/static/logos/it_m_pallavolo_padova.png?v=10.0",
  "/static/logos/it_m_top_volley_latina_cisterna_volley.png?v=10.0",
  "/static/logos/it_m_cuneo_volley.png?v=10.0",
  "/static/logos/it_m_tinet_prata_di_pordenone.png?v=10.0"
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) =>
      Promise.allSettled(APP_SHELL.map((asset) => cache.add(asset)))
    )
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

  if (url.pathname.startsWith("/static/icon") || url.pathname.startsWith("/static/logos/")) {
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
      .catch(() =>
        caches.match(req).then((cached) => {
          if (cached) return cached;
          if (url.pathname === "/static/bundle.json") {
            return caches.match("/static/bundle.json", { ignoreSearch: true });
          }
          if (url.pathname === "/static/bundle_it_m.json") {
            return caches.match("/static/bundle_it_m.json", { ignoreSearch: true });
          }
          if (req.mode === "navigate") {
            return caches.match("/");
          }
          return Response.error();
        })
      )
  );
});
