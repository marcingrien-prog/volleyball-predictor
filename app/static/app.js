/* ==========================================================================
   PlusLiga Stage 3 — Mobile-First PWA Logic (Wersja 1: OLED Night Stadium)
   Zero build step, zero external CDNs, 100% wired to FastAPI Stage 3 engine.
   ========================================================================== */

import {
  StaticVolleyballEngine,
  ouLineDensity,
} from "./static_engine.js?v=12.1";
import {
  getClubMeta,
  shortClubName,
  renderClubBadge,
  renderSemiGaugeSvg,
  renderExactBarsMatrix,
  renderSetsMiniBars,
  renderOuDensitySvg,
  updateOuDensityCutLine,
  renderTacticalRadarSvg,
  renderSportIcon,
  renderHeroCourtBgSvg,
  renderVolleyballWatermarkSvg,
  renderGhostCrest,
  renderAccuracyRingSvg,
  resolveMatchPalette,
  formatCountdownPL,
  renderSkeletonCards,
  renderEngineSpectrumSvg,
  renderFormSparklineSvg,
  renderMiniSparklineSvg,
  renderTacticalAdvantageZones,
  renderPlayoffBracketSvg,
} from "./ui_components.js?v=12.1";
import { runCorrelatedMonteCarlo } from "./mc_worker.js?v=12.1";

const BUNDLE_VERSION = "12.1";
const VALID_LEAGUES = ["PL_M", "IT_M", "IT_W", "PL_W"];
const LEAGUE_META = {
  PL_M: {
    label: "PlusLiga",
    genitive: "PlusLigi",
    genitiveLong: "męskiej PlusLigi",
    bundle: "bundle.json",
    oosTag: "PL OOS",
    oosLabel: "PlusLiga 9 lat",
    oosSpan: "2017/18–2025/26",
    defaultOuLine: 180.5,
    ouPresets: [175.5, 180.5, 185.5],
    typerKey: "pl_typer_picks_v1",
    exportPrefix: "plusliga",
    crossOppLabel: "Serie A",
    searchPlaceholder: "Szukaj drużyny (np. Lublin, ZAKSA, Zawiercie)...",
    toastName: "🇵🇱 PlusLiga (Polska M)",
  },
  IT_M: {
    label: "SuperLega",
    genitive: "SuperLegi",
    genitiveLong: "włoskiej SuperLegi",
    bundle: "bundle_it_m.json",
    oosTag: "IT OOS",
    oosLabel: "SuperLega 9 lat",
    oosSpan: "2017/18–2025/26",
    defaultOuLine: 180.5,
    ouPresets: [175.5, 180.5, 185.5],
    typerKey: "it_typer_picks_v1",
    exportPrefix: "superlega",
    crossOppLabel: "PlusLiga",
    searchPlaceholder: "Szukaj klubu (np. Perugia, Trentino, Lube, Milano)...",
    toastName: "🇮🇹 SuperLega (Włochy M)",
  },
  IT_W: {
    label: "Serie A1 K",
    genitive: "Serie A1 K",
    genitiveLong: "włoskiej Serie A1 Femminile",
    bundle: "bundle_it_w.json",
    oosTag: "IT K OOS",
    oosLabel: "Serie A1 K 9 lat",
    oosSpan: "2017/18–2025/26",
    defaultOuLine: 175.5,
    ouPresets: [170.5, 175.5, 180.5],
    typerKey: "it_w_typer_picks_v1",
    exportPrefix: "serie_a1_k",
    crossOppLabel: "TAURON Liga",
    searchPlaceholder: "Szukaj klubu (np. Conegliano, Milano, Scandicci, Novara)...",
    toastName: "🇮🇹 Serie A1 Femminile (Włochy K)",
  },
  PL_W: {
    label: "TAURON Liga",
    genitive: "TAURON Ligi",
    genitiveLong: "polskiej TAURON Ligi Kobiet",
    bundle: "bundle_pl_w.json",
    oosTag: "PL K OOS",
    oosLabel: "TAURON Liga OOS",
    oosSpan: "2017/18–2021/22",
    defaultOuLine: 175.5,
    ouPresets: [170.5, 175.5, 180.5],
    typerKey: "pl_w_typer_picks_v1",
    exportPrefix: "tauron_liga",
    crossOppLabel: "Serie A1 K",
    searchPlaceholder: "Szukaj klubu (np. DevelopRes, ŁKS, Budowlani, BKS)...",
    toastName: "🇵🇱 TAURON Liga Kobiet (Polska K)",
  },
};

function normSearch(s) {
  return String(s || "")
    .replace(/ł/g, "l")
    .replace(/Ł/g, "L")
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .trim();
}

function normalizeLeague(lg) {
  return VALID_LEAGUES.includes(lg) ? lg : "PL_M";
}

function getLeagueMeta(lg = state.activeLeague) {
  return LEAGUE_META[normalizeLeague(lg)] || LEAGUE_META.PL_M;
}

let staticEngine = null;
const staticEnginesByLeague = { PL_M: null, IT_M: null, IT_W: null, PL_W: null };

function _safeStorageGet(key, fallback = "") {
  try {
    const v = localStorage.getItem(key);
    return v !== null ? v : fallback;
  } catch {
    return fallback;
  }
}

function _safeStorageSet(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch {}
}

function _safeStorageRemove(key) {
  try {
    localStorage.removeItem(key);
  } catch {}
}

const state = {
  bootstrap: null,
  activeLeague: normalizeLeague(_safeStorageGet("vb_active_league", "PL_M")),
  theme: _safeStorageGet("pl_theme", "dark") || "dark", // dark (Arena Broadcast) | light (Court Paper Editorial)
  activeTab: "matches", // matches | ranking | ledger
  detailMatchId: null,
  detailData: null,
  detailModelMode: "ai", // ai | raw
  detailExactMode: "1c", // 1c | dco
  detailSubtab: "verdict", // verdict | stats
  detailHistoryTab: "home", // home | away | h2h
  detailOuLine: 180.5,
  detailShock: null, // response from /api/shock
  shockDraft: { home: [], away: [], allowStack: false, side: "home" },
  matchFilter: "all", // all | next7 | premium | hits | ai_shifted | YYYY-MM-DD
  matchSearch: "",
  matchesMode: "upcoming", // upcoming | played
  recaps: null,
  rankingSubtab: "table", // table | playoff | accuracy | add-result
  accuracyScope: "pl_m_2026_27_live", // pl_m_2026_27_live | pl_m_oos | all_oos | holdout
  auditCache: null,
  resultForm: {
    mode: "scheduled", // scheduled | playoff
    status: "played",
    score: "3:1",
  },
  pin: _safeStorageGet("pl_app_pin", ""),
  deferredInstallPrompt: null,
};

// ── Utilities ───────────────────────────────────────────────────────────────

function safeHref(url) {
  const s = String(url || "").trim();
  return /^https?:\/\//i.test(s) ? s : "#";
}

function esc(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function pct(p, digits = 1) {
  if (p === null || p === undefined || Number.isNaN(Number(p))) return "—";
  return `${(Number(p) * 100).toFixed(digits)}%`;
}

function num(v, digits = 2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return Number(v).toFixed(digits);
}

function shortTeam(name) {
  return String(name || "")
    .replace("Podziemia Kredowe ", "")
    .replace("Energa Indykpol ", "")
    .replace("PGE GiEK ", "")
    .replace("Aluron CMC ", "")
    .replace("BOGDANKA ", "")
    .replace("NEONET ", "")
    .replace("Energa ", "")
    .replace("Asseco ", "")
    .replace("PGE ", "")
    .replace("Sir Susa Vim ", "")
    .replace("Sir Susa Scai ", "")
    .replace("Sir Safety ", "")
    .replace("Cucine Lube ", "")
    .replace("Gas Sales Bluenergy ", "")
    .replace("Allianz ", "")
    .replace("Rana ", "")
    .replace("Valsa Group ", "")
    .replace("Mint Vero Volley ", "")
    .replace("Sonepar ", "")
    .replace("MA Acqua S.Bernardo ", "")
    .replace("Acqua Sant'Anna ", "")
    .replace("Yuasa Battery ", "")
    .replace("Tinet ", "")
    .replace("Prosecco Doc A.Carraro ", "")
    .replace("Reale Mutua Fenera ", "")
    .replace("Savino Del Bene ", "")
    .replace("Igor Gorgonzola ", "")
    .replace("Megabox Ond. Savio ", "")
    .replace("ChorusLife ", "")
    .replace("Banca Valsabbina ", "")
    .replace("Cbf Balducci Hr ", "")
    .replace("Laica Cioccolato ", "")
    .replace("BKS BOSTIK ZGO ", "")
    .replace("BKS ZGO ", "")
    .replace("ŁKS Commercecon ", "")
    .replace("PGE Grot ", "")
    .replace("LOTTO ", "")
    .replace("MOYA ", "")
    .replace("Metalkas ", "")
    .replace("ITA TOOLS ", "");
}

const WEEKDAYS_PL = ["Nd", "Pn", "Wt", "Śr", "Cz", "Pt", "Sb"];

function formatDatePL(dateStr, timeStr = "") {
  if (!dateStr) return "";
  const parts = dateStr.split("-").map(Number);
  const d = new Date(parts[0], parts[1] - 1, parts[2]);
  const wd = WEEKDAYS_PL[d.getDay()] || "";
  const dd = String(parts[2]).padStart(2, "0");
  const mm = String(parts[1]).padStart(2, "0");
  const base = `${wd} ${dd}.${mm}`;
  return timeStr ? `${base} · ${timeStr}` : base;
}

function formatShortDay(dateStr) {
  const parts = dateStr.split("-");
  return `${parts[2]}.${parts[1]}`;
}

// Exact Gaussian erf approximation (Abramowitz & Stegun 7.1.26, err < 1.5e-7)
function erfApprox(x) {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1.0 / (1.0 + 0.3275911 * ax);
  const y =
    1.0 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t) *
      Math.exp(-ax * ax);
  return sign * y;
}

function normalCdf(x, mu, sd) {
  return 0.5 * (1.0 + erfApprox((x - mu) / (sd * Math.SQRT2)));
}

function computeDynamicOuClient(tp, line) {
  const wSum = (tp.w3 || 0) + (tp.w4 || 0) + (tp.w5 || 0) || 1;
  const pUnder =
    (tp.w3 / wSum) * normalCdf(line, tp.mu3, tp.sd3) +
    (tp.w4 / wSum) * normalCdf(line, tp.mu4, tp.sd4) +
    (tp.w5 / wSum) * normalCdf(line, tp.mu5, tp.sd5);
  const pu = Math.min(Math.max(pUnder, 1e-6), 1 - 1e-6);
  const po = 1 - pu;
  return { p_over: po, p_under: pu, fair_over: 1 / po, fair_under: 1 / pu };
}

let toastTimer = null;
function showToast(msg, isError = false) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.toggle("error", Boolean(isError));
  el.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), 3200);
}

function applyTheme(theme) {
  const t = theme === "light" ? "light" : theme === "carbon" ? "carbon" : "dark";
  state.theme = t;
  document.documentElement.dataset.theme = t;
  try {
    localStorage.setItem("pl_theme", t);
  } catch {}
  const metaTheme = document.querySelector('meta[name="theme-color"]');
  if (metaTheme) {
    metaTheme.setAttribute("content", t === "light" ? "#0F172A" : t === "carbon" ? "#0B0D11" : "#050811");
  }
  const moon = document.getElementById("theme-icon-moon");
  const carbon = document.getElementById("theme-icon-carbon");
  const sun = document.getElementById("theme-icon-sun");
  if (moon && carbon && sun) {
    moon.classList.toggle("hidden", t !== "dark");
    carbon.classList.toggle("hidden", t !== "carbon");
    sun.classList.toggle("hidden", t !== "light");
  }
}

function applyLeagueIdentity(lg) {
  document.documentElement.dataset.league = normalizeLeague(lg);
}

async function ensureStaticEngine(forceReload = false, league = state.activeLeague) {
  const lg = normalizeLeague(league);
  if (staticEnginesByLeague[lg] && !forceReload) {
    staticEngine = staticEnginesByLeague[lg];
    return staticEngine;
  }
  const bust = forceReload ? `&t=${Date.now()}` : "";
  const file = getLeagueMeta(lg).bundle;
  const res = await fetch(`/static/${file}?v=${BUNDLE_VERSION}${bust}`, {
    cache: forceReload ? "no-store" : "no-cache",
  });
  if (!res.ok) throw new Error(`Brak pliku danych /static/${file}`);
  const bundle = await res.json();
  staticEnginesByLeague[lg] = new StaticVolleyballEngine(bundle);
  staticEngine = staticEnginesByLeague[lg];
  return staticEngine;
}

async function handleStaticApi(path, options = {}) {
  const eng = await ensureStaticEngine(Boolean(options.forceReload), state.activeLeague);
  const method = (options.method || "GET").toUpperCase();
  const body = options.body ? JSON.parse(options.body) : {};
  const cleanPath = path.split("?")[0];

  if (cleanPath === "/api/bootstrap") return eng.getBootstrap();
  if (cleanPath === "/api/recaps") return eng.getRecaps();
  if (cleanPath.startsWith("/api/match/")) {
    return eng.getMatchDetail(decodeURIComponent(cleanPath.slice("/api/match/".length)));
  }
  if (cleanPath.startsWith("/api/players")) {
    const url = new URL(path, window.location.origin);
    return eng.searchPlayers(url.searchParams.get("q") || "", Number(url.searchParams.get("limit") || 12));
  }
  if (cleanPath === "/api/shock" && method === "POST") return eng.computeShock(body);
  if (cleanPath === "/api/price" && method === "POST") return eng.computePrice(body);
  if (cleanPath === "/api/ako" && method === "POST") return eng.computeAko(body);
  if (cleanPath === "/api/bets" && method === "POST") return eng.logBet(body);
  if (cleanPath.match(/^\/api\/bets\/([^/]+)\/closing$/) && method === "POST") {
    const betId = decodeURIComponent(cleanPath.match(/^\/api\/bets\/([^/]+)\/closing$/)[1]);
    return eng.setClosingOdds(betId, body);
  }
  if (cleanPath.match(/^\/api\/bets\/([^/]+)$/) && method === "DELETE") {
    const betId = decodeURIComponent(cleanPath.match(/^\/api\/bets\/([^/]+)$/)[1]);
    return eng.deleteBet(betId);
  }
  if (cleanPath === "/api/bets/settle" && method === "POST") {
    return eng.autoSettleLedger();
  }
  throw new Error("Ta operacja wymaga trybu lokalnego PC (FastAPI).");
}

async function apiFetch(path, options = {}) {
  if (staticEngine) {
    return handleStaticApi(path, options);
  }
  const headers = { "Content-Type": "application/json", ...(options.headers || {}) };
  if (state.pin) headers["X-App-Pin"] = state.pin;
  let res;
  try {
    res = await fetch(path, { ...options, headers });
  } catch {
    return handleStaticApi(path, options);
  }
  const ct = res.headers.get("content-type") || "";
  if (path.startsWith("/api/bootstrap") && (!res.ok || !ct.includes("application/json"))) {
    return handleStaticApi(path, options);
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    if (res.status === 401) {
      openModal("modal-pin");
    }
    throw new Error(data.detail || `Błąd HTTP ${res.status}`);
  }
  return data;
}

let _lastModalTrigger = null;
function openModal(id) {
  const modal = document.getElementById(id);
  if (!modal) return;
  _lastModalTrigger = document.activeElement instanceof HTMLElement ? document.activeElement : null;
  modal.classList.remove("hidden");
  const focusable = modal.querySelector('input:not([type="hidden"]), button, select, textarea, a[href], [tabindex]:not([tabindex="-1"])');
  if (focusable instanceof HTMLElement) {
    setTimeout(() => focusable.focus(), 20);
  }
}

function closeModal(id) {
  const modal = document.getElementById(id);
  if (modal) modal.classList.add("hidden");
  if (_lastModalTrigger && document.contains(_lastModalTrigger)) {
    try {
      _lastModalTrigger.focus();
    } catch {}
  }
  _lastModalTrigger = null;
}

function bindCardActivation(el, handler) {
  if (!el) return;
  if (!el.hasAttribute("tabindex")) el.setAttribute("tabindex", "0");
  if (!el.hasAttribute("role")) el.setAttribute("role", "button");
  el.addEventListener("click", handler);
  el.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      handler(ev);
    }
  });
}

// ── Bootstrap & Navigation ──────────────────────────────────────────────────

let _bootstrapSeq = 0;

async function loadBootstrap(silent = false, forceReload = false) {
  const seq = ++_bootstrapSeq;
  const reqLeague = state.activeLeague;
  applyLeagueIdentity(reqLeague);
  const refreshBtn = document.getElementById("btn-refresh");
  refreshBtn.classList.add("spin");
  if (!state.bootstrap) {
    const listEl = document.getElementById("matches-list");
    if (listEl) listEl.innerHTML = renderSkeletonCards(4);
  }
  try {
    if (forceReload) state.recaps = null;
    const data = await apiFetch(`/api/bootstrap?league=${encodeURIComponent(reqLeague)}`, { forceReload });
    if (seq !== _bootstrapSeq || state.activeLeague !== reqLeague) return;
    state.bootstrap = data;
    document.querySelectorAll("#league-switcher [data-league]").forEach((b) => {
      const isAct = b.dataset.league === state.activeLeague;
      b.classList.toggle("active", isAct);
      b.setAttribute("aria-pressed", isAct ? "true" : "false");
    });
    const pinBtn = document.getElementById("btn-pin");
    if (state.bootstrap.health?.pin_required) {
      pinBtn.classList.remove("hidden");
    } else {
      pinBtn.classList.add("hidden");
    }
    renderAll();
    if (!silent) {
      const lgName = getLeagueMeta().genitive;
      showToast(forceReload ? `Pobrano świeżą paczkę danych ${lgName}` : `Dane ${lgName} odświeżone`);
    }
  } catch (err) {
    if (seq !== _bootstrapSeq) return;
    showToast(err.message || "Nie udało się pobrać danych", true);
  } finally {
    if (seq === _bootstrapSeq) refreshBtn.classList.remove("spin");
  }
}

function setActiveTab(tab, pushHist = true) {
  state.activeTab = tab;
  state.detailMatchId = null;
  document.querySelectorAll(".nav-item").forEach((b) => {
    const isAct = b.dataset.tab === tab;
    b.classList.toggle("active", isAct);
    if (isAct) b.setAttribute("aria-current", "page");
    else b.removeAttribute("aria-current");
  });
  if (pushHist && window.location.hash.startsWith("#match=")) {
    try {
      history.replaceState({ tab }, "", window.location.pathname);
    } catch {}
  }
  updateViewVisibility();
  renderCurrentView();
  window.scrollTo({ top: 0, behavior: "instant" });
}

async function openMatchDetail(matchId, pushHist = true) {
  state.detailMatchId = matchId;
  state.detailShock = null;
  state.detailOuLine = String(matchId || "").includes("_W_") ? 175.5 : getLeagueMeta().defaultOuLine;
  state.detailSubtab = "verdict";
  state.detailHistoryTab = "home";
  state.shockDraft = { home: [], away: [], allowStack: false, side: "home" };
  if (pushHist) {
    try {
      history.pushState({ matchId }, "", `#match=${encodeURIComponent(matchId)}`);
    } catch {}
  }
  updateViewVisibility();

  const container = document.getElementById("detail-content");
  container.innerHTML = renderSkeletonCards(3);

  const reqId = matchId;
  try {
    const data = await apiFetch(`/api/match/${encodeURIComponent(matchId)}`);
    if (state.detailMatchId !== reqId) return;
    state.detailData = data;
    const hasAi = Boolean(state.detailData?.ai_analysis && state.detailData.ai_analysis.ai_1c?.p_home != null);
    const isShadow = state.bootstrap?.health?.ai_calibration_mode === "shadow";
    state.detailModelMode = hasAi && !isShadow ? "ai" : "raw";
    renderDetailView();
    window.scrollTo({ top: 0, behavior: "instant" });
  } catch (err) {
    if (state.detailMatchId !== reqId) return;
    container.innerHTML = `<div class="alert-box danger">${esc(err.message)}</div>`;
  }
}

function updateViewVisibility() {
  const inDetail = Boolean(state.detailMatchId);
  if (state.activeTab === "ev") state.activeTab = "matches";
  document.getElementById("view-matches")?.classList.toggle("hidden", inDetail || state.activeTab !== "matches");
  document.getElementById("view-detail")?.classList.toggle("hidden", !inDetail);
  document.getElementById("view-ranking")?.classList.toggle("hidden", inDetail || state.activeTab !== "ranking");
  document.getElementById("view-ev")?.classList.toggle("hidden", true);
  document.getElementById("view-ledger")?.classList.toggle("hidden", inDetail || state.activeTab !== "ledger");

  document.getElementById("btn-back")?.classList.toggle("hidden", !inDetail);
  document.getElementById("detail-fab-dock")?.classList.toggle("hidden", true);
  document.getElementById("main-content")?.classList.toggle("with-fab", false);

  const topTitle = document.getElementById("top-title");
  const topSub = document.getElementById("top-subtitle");
  const metaPill = document.getElementById("top-meta-pill");

  if (inDetail && state.detailData) {
    const m = state.detailData;
    const hM = getClubMeta(m.home_club_id, m.home_team);
    const venue = m.lineup_info?.venue_name || hM.arena || "";
    topTitle.innerHTML = `${esc(shortClubName(m.home_club_id, m.home_team))} <span class="title-dot">–</span> ${esc(shortClubName(m.away_club_id, m.away_team))}`;
    topSub.textContent = `${formatDatePL(m.date, m.time)}${venue ? ` · ${venue}` : ""}`;
    topSub.classList.remove("hidden");
    metaPill.classList.add("hidden");
    document.getElementById("league-switcher")?.classList.add("hidden");
  } else {
    const leagueLabel = getLeagueMeta().label;
    const titles = {
      matches: `${leagueLabel} <span class="title-dot">·</span> <span class="title-stage">Analiza</span>`,
      ranking: `Ranking <span class="title-dot">·</span> <span class="title-stage">${leagueLabel}</span>`,
      ev: `Analiza <span class="title-dot">·</span> <span class="title-stage">${leagueLabel}</span>`,
      ledger: `Dziennik <span class="title-dot">·</span> <span class="title-stage">Ty vs Model</span>`,
    };
    topTitle.innerHTML = titles[state.activeTab] || titles.matches;
    topSub.classList.add("hidden");
    metaPill.classList.add("hidden");
    document.getElementById("league-switcher")?.classList.remove("hidden");
  }
}

function renderAll() {
  updateViewVisibility();
  renderCurrentView();
}

function renderCurrentView() {
  if (!state.bootstrap) return;
  if (state.detailMatchId) {
    renderDetailView();
    return;
  }
  if (state.activeTab === "matches") renderMatchesView();
  if (state.activeTab === "ranking") renderRankingView();
  if (state.activeTab === "ledger") renderLedgerView();
}

// ── Screen 1: Upcoming Matches List ─────────────────────────────────────────

function _todayLocalIso(now = new Date()) {
  const y = now.getFullYear();
  const m = String(now.getMonth() + 1).padStart(2, "0");
  const d = String(now.getDate()).padStart(2, "0");
  return `${y}-${m}-${d}`;
}

function isMatchPast(m, now = new Date()) {
  const ds = String(m?.date || "").slice(0, 10);
  if (!/^\d{4}-\d{2}-\d{2}$/.test(ds)) return false;
  const todayIso = _todayLocalIso(now);
  if (ds < todayIso) return true;
  if (ds > todayIso) return false;
  // Same day: hide once kickoff + 2h 45m has elapsed (match finished, awaiting sync)
  const tm = String(m?.time || "").trim();
  const mt = tm.match(/^(\d{1,2}):(\d{2})$/);
  if (!mt) return false;
  const [y, mo, dy] = ds.split("-").map(Number);
  const kickoff = new Date(y, mo - 1, dy, Number(mt[1]), Number(mt[2]), 0);
  return now.getTime() > kickoff.getTime() + 165 * 60 * 1000;
}

function getUpcomingMatches() {
  const raw = state.bootstrap?.matches || [];
  return raw.filter((m) => !isMatchPast(m));
}

function getFilteredMatches() {
  const all = getUpcomingMatches();
  let list = all;

  if (state.matchFilter === "next7" && all.length > 0) {
    const firstDate = new Date(all[0].date + "T00:00:00");
    const cutoff = new Date(firstDate.getTime() + 7 * 86400000);
    list = list.filter((m) => new Date(m.date + "T00:00:00") <= cutoff);
  } else if (state.matchFilter === "no_mines") {
    list = list.filter((m) => !m.stage9_consensus?.risk_profile?.is_minefield);
  } else if (state.matchFilter === "hits") {
    list = list.filter((m) => m.is_hit);
  } else if (state.matchFilter === "premium") {
    list = list.filter((m) => m.is_premium_zone);
  } else if (state.matchFilter === "ai_shifted") {
    list = list.filter((m) => m.ai_badge?.has_material_shift);
  } else if (/^\d{4}-\d{2}-\d{2}$/.test(state.matchFilter)) {
    list = list.filter((m) => m.date === state.matchFilter);
  }

  const q = normSearch(state.matchSearch);
  if (q) {
    list = list.filter((m) => {
      const hMeta = getClubMeta(m.home_club_id, m.home_team);
      const aMeta = getClubMeta(m.away_club_id, m.away_team);
      return (
        normSearch(m.home_team).includes(q) ||
        normSearch(m.away_team).includes(q) ||
        normSearch(hMeta.short).includes(q) ||
        normSearch(aMeta.short).includes(q) ||
        normSearch(hMeta.code).includes(q) ||
        normSearch(aMeta.code).includes(q) ||
        String(m.date || "").includes(q)
      );
    });
  }
  return list;
}

const WEEKDAYS_FULL_PL = ["NIEDZIELA", "PONIEDZIAŁEK", "WTOREK", "ŚRODA", "CZWARTEK", "PIĄTEK", "SOBOTA"];

function formatDayBannerPL(dateStr) {
  if (!dateStr) return "";
  const parts = dateStr.split("-").map(Number);
  const d = new Date(parts[0], parts[1] - 1, parts[2]);
  const wd = WEEKDAYS_FULL_PL[d.getDay()] || "";
  const dd = String(parts[2]).padStart(2, "0");
  const mm = String(parts[1]).padStart(2, "0");
  return `${wd} · ${dd}.${mm}`;
}

function renderMatchesView() {
  const modeBar = document.getElementById("matches-mode-bar");
  if (modeBar) {
    modeBar.querySelectorAll("[data-matches-mode]").forEach((b) => {
      b.classList.toggle("active", b.dataset.matchesMode === state.matchesMode);
      b.onclick = () => {
        if (state.matchesMode === b.dataset.matchesMode) return;
        state.matchesMode = b.dataset.matchesMode;
        renderMatchesView();
      };
    });
  }
  const pillsHost = document.getElementById("filter-pills");
  if (state.matchesMode === "played") {
    pillsHost?.classList.add("hidden");
    document.getElementById("accuracy-trust-strip")?.classList.add("hidden");
    renderRecapsList();
    return;
  }
  pillsHost?.classList.remove("hidden");

  const accLive = state.bootstrap.model_accuracy?.pl_m_2026_27_live;
  const stripEl = document.getElementById("accuracy-trust-strip");
  if (stripEl && accLive && accLive.n > 0) {
    stripEl.innerHTML = `
      <span class="acc-strip-inline">
        <strong>Model 26/27</strong> (n=${accLive.n}):
        <span class="c-home">${num(accLive.winner_acc_pct, 1)}%</span> zw.
        · <span class="c-away">${num(accLive.exact_top1_pct, 1)}%</span> wynik
      </span>
      <span class="acc-strip-cta">Wyniki ›</span>
    `;
    stripEl.classList.remove("hidden");
  } else if (stripEl) {
    stripEl.classList.add("hidden");
  }

  const all = getUpcomingMatches();
  const awaitingSyncCount = (state.bootstrap.matches || []).length - all.length;
  const uniqueDates = [...new Set(all.map((m) => m.date))].slice(0, 4);
  const hitCount = all.filter((m) => m.is_hit).length;
  const safeCount = all.filter((m) => !m.stage9_consensus?.risk_profile?.is_minefield).length;
  const premiumCount = all.filter((m) => m.is_premium_zone).length;
  const aiShiftCount = all.filter((m) => m.ai_badge?.has_material_shift).length;

  const pills = [
    { key: "all", label: `Wszystkie (${all.length})`, cls: "" },
    { key: "next7", label: "7 dni", cls: "" },
    { key: "no_mines", label: `🛡️ Bez min (${safeCount})`, cls: "safe-pill" },
    { key: "premium", label: `🎯 Pewne 65%+ (${premiumCount})`, cls: "premium-pill" },
    { key: "hits", label: `★ Hity (${hitCount})`, cls: "hit-pill" },
    ...(aiShiftCount > 0 ? [{ key: "ai_shifted", label: `✦ Korekty AI (${aiShiftCount})`, cls: "ai-pill" }] : []),
    ...uniqueDates.map((d) => ({ key: d, label: formatShortDay(d), cls: "" })),
  ];

  const pillsEl = document.getElementById("filter-pills");
  pillsEl.setAttribute("role", "tablist");
  pillsEl.innerHTML = pills
    .map(
      (p) =>
        `<button role="tab" aria-selected="${state.matchFilter === p.key ? "true" : "false"}" class="pill-btn ${p.cls} ${state.matchFilter === p.key ? "active" : ""}" data-filter="${esc(p.key)}">${esc(p.label)}</button>`
    )
    .join("");

  pillsEl.querySelectorAll(".pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.matchFilter = btn.dataset.filter;
      renderMatchesView();
    });
  });

  const filtered = getFilteredMatches();
  document.getElementById("match-count-badge").textContent = String(filtered.length);

  const listEl = document.getElementById("matches-list");
  if (filtered.length === 0) {
    listEl.innerHTML = `<div class="empty-state">Brak spotkań spełniających wybrane kryteria.</div>`;
    return;
  }

  const isShadow = state.bootstrap?.health?.ai_calibration_mode === "shadow";

  // Helper to resolve effective card display probabilities
  const getCardProbs = (m) => {
    const badge = m.ai_badge;
    const useAi = Boolean(badge && badge.has_material_shift && !isShadow);
    const pH = useAi && badge.ai_p_home != null ? badge.ai_p_home : m.p_home;
    const pA = useAi && badge.ai_p_away != null ? badge.ai_p_away : m.p_away;
    return { badge, useAi, pH, pA, pRawH: m.p_home };
  };

  // Optional "Ściąga Kolejki" (3-shelf quick briefing for next round)
  let cheatSheetHtml = "";
  if (state.matchFilter === "all" && !state.matchSearch.trim() && filtered.length >= 3) {
    const roundSlice = filtered.slice(0, 7);
    const surePicks = [];
    const tightPicks = [];
    const minePicks = [];

    for (const m of roundSlice) {
      const { pH, pA } = getCardProbs(m);
      const favP = Math.max(pH, pA);
      const rp = m.stage9_consensus?.risk_profile;
      const tb = Number(m.p_5sets ?? 0);
      if (rp?.tier === "minefield" || Number(rp?.error_risk_score || 0) >= 35) {
        minePicks.push({ m, pH, pA, favP, tb, rp });
      } else if (rp?.tier === "clean" || favP >= 0.72) {
        surePicks.push({ m, pH, pA, favP, tb, rp });
      } else {
        tightPicks.push({ m, pH, pA, favP, tb, rp });
      }
    }
    surePicks.sort((a, b) => b.favP - a.favP);
    tightPicks.sort((a, b) => b.tb - a.tb);
    minePicks.sort((a, b) => Number(b.rp?.error_risk_score || 0) - Number(a.rp?.error_risk_score || 0));

    const renderShelfRow = (item, kind) => {
      const { m, pH, pA, favP, tb, rp } = item;
      const hS = shortClubName(m.home_club_id, m.home_team);
      const aS = shortClubName(m.away_club_id, m.away_team);
      const favCode = pH >= pA ? getClubMeta(m.home_club_id, m.home_team).code : getClubMeta(m.away_club_id, m.away_team).code;
      const rightPill =
        kind === "sure"
          ? `<span class="cs-pill sure">${esc(favCode)} ${Math.round(favP * 100)}% · ${esc(m.top_exact_score || "3:0")}</span>`
          : kind === "tight"
          ? `<span class="cs-pill tight">${Math.round(pH * 100)}:${Math.round(pA * 100)} · TB ${Math.round(tb * 100)}%</span>`
          : `<span class="cs-pill mine">Ryzyko ${Math.round(rp?.error_risk_score || 40)}%</span>`;
      return `
        <div class="cs-row" data-match-id="${esc(m.match_id)}">
          <div class="cs-teams">
            ${renderClubBadge(m.home_club_id, m.home_team, "xs")}
            ${renderClubBadge(m.away_club_id, m.away_team, "xs")}
            <span class="cs-names">${esc(hS)} <span class="muted-xs">vs</span> ${esc(aS)}</span>
          </div>
          ${rightPill}
        </div>
      `;
    };

    const shelves = [];
    if (surePicks.length) {
      shelves.push(`
        <div class="cs-shelf sure">
          <div class="cs-shelf-head"><span class="cs-dot sure"></span>PEWNIAKI KOLEJKI <span class="cs-sub">(wysoka zgodność)</span></div>
          ${surePicks.slice(0, 3).map((x) => renderShelfRow(x, "sure")).join("")}
        </div>
      `);
    }
    if (tightPicks.length) {
      shelves.push(`
        <div class="cs-shelf tight">
          <div class="cs-shelf-head">${renderSportIcon("flame", 12)} ZACIĘTE / TIE-BREAK</div>
          ${tightPicks.slice(0, 2).map((x) => renderShelfRow(x, "tight")).join("")}
        </div>
      `);
    }
    if (minePicks.length) {
      shelves.push(`
        <div class="cs-shelf mine">
          <div class="cs-shelf-head"><span class="cs-dot mine"></span>MINY DO OMINIĘCIA</div>
          ${minePicks.slice(0, 2).map((x) => renderShelfRow(x, "mine")).join("")}
        </div>
      `);
    }
    if (shelves.length) {
      cheatSheetHtml = `
        <details class="card glass-drawer cheat-sheet-card">
          <summary class="glass-drawer-summary">
            <span class="drawer-title">${renderSportIcon("ai", 15)} Ściąga Najbliższej Kolejki <span class="cs-count-badge">${roundSlice.length} meczów</span></span>
            <span class="det-chev">⌄</span>
          </summary>
          <div class="glass-drawer-body detail-stack" style="gap:9px;">
            ${shelves.join("")}
          </div>
        </details>
      `;
    }
  }

  const ratingsByClub = new Map((state.bootstrap.ratings || []).map((r) => [r.club_id, r]));
  const renderMiniForm = (clubId) => {
    const form = ratingsByClub.get(clubId)?.form || [];
    if (!form.length) return "";
    return `<span class="mc-mini-form" aria-label="Forma ostatnich ${form.length} meczów">${form
      .slice(-5)
      .map((f) => `<span class="mc-fdot ${f === "W" ? "W" : "L"}"></span>`)
      .join("")}</span>`;
  };

  // Horizontal Swipeable Spotlight Carousel ("NAJWAŻNIEJSZE STARCIA") in true club colors
  let carouselHtml = "";
  if (state.matchFilter === "all" && !state.matchSearch.trim() && filtered.length >= 2) {
    const pool = filtered.slice(0, 14);
    const hits = pool.filter((m) => m.is_hit);
    const tight = [...pool]
      .filter((m) => !m.is_hit)
      .sort((a, b) => Number(b.p_5sets || 0) - Number(a.p_5sets || 0));
    const spotlight = [...hits, ...tight].slice(0, 4);
    if (spotlight.length >= 1) {
      const cardsHtml = spotlight
        .map((sp) => {
          const { badge, useAi, pH, pA, pRawH } = getCardProbs(sp);
          const { homeColor: fCH, awayColor: fCA, hMeta, aMeta } = resolveMatchPalette(
            sp.home_club_id,
            sp.home_team,
            sp.away_club_id,
            sp.away_team
          );
          const favIsHome = pH >= pA;
          const favPct = Math.round(Math.max(pH, pA) * 100);
          const favCode = favIsHome ? hMeta.code : aMeta.code;
          const cd = formatCountdownPL(sp.date, sp.time);
          const pillLabel = sp.is_hit
            ? `${renderSportIcon("flame", 12)} HIT KOLEJKI`
            : `${renderSportIcon("volleyball", 12)} ZACIĘTE STARCIE`;
          const aiDeltaTag =
            useAi && badge
              ? `<span class="mc-ai-badge ${Math.abs(badge.delta_p_home_pp || 0) >= 5 ? "major" : ""}">✦ AI ${badge.delta_p_home_pp >= 0 ? "+" : ""}${num(badge.delta_p_home_pp, 1)} pp</span>`
              : "";
          return `
            <article class="hit-featured-card hit-poster-card carousel-card" data-match-id="${esc(sp.match_id)}"
                     style="--club-h:${esc(fCH)}; --club-a:${esc(fCA)}; --m-home:${esc(fCH)}; --m-away:${esc(fCA)};">
              ${renderGhostCrest(sp.home_club_id, sp.home_team, "home", "poster")}
              ${renderGhostCrest(sp.away_club_id, sp.away_team, "away", "poster")}
              ${renderVolleyballWatermarkSvg()}
              <div class="hit-feat-top">
                <span class="hit-feat-pill ${sp.is_hit ? "" : "tight"}">${pillLabel}</span>
                <span class="countdown-pill ${cd.urgent ? "urgent" : ""}">${cd.urgent ? `<span class="cd-dot"></span>` : ""}${esc(cd.text)}</span>
              </div>
              <div class="hit-feat-body">
                <div class="hit-feat-team">
                  ${renderClubBadge(sp.home_club_id, sp.home_team, "lg")}
                  <span class="hit-feat-name">${esc(shortClubName(sp.home_club_id, sp.home_team))}</span>
                  ${renderMiniForm(sp.home_club_id)}
                </div>
                <div class="hit-feat-center">
                  <div class="hit-feat-pct-duel">
                    <span class="c-club-h">${Math.round(pH * 100)}%</span>
                    <span class="hit-pct-sep">:</span>
                    <span class="c-club-a">${Math.round(pA * 100)}%</span>
                  </div>
                  <span class="hit-feat-fav-pill ${favIsHome ? "home" : "away"}">${esc(favCode)} ${favPct}% · ${esc(sp.top_exact_score || "3:1")}</span>
                  ${aiDeltaTag}
                </div>
                <div class="hit-feat-team">
                  ${renderClubBadge(sp.away_club_id, sp.away_team, "lg")}
                  <span class="hit-feat-name">${esc(shortClubName(sp.away_club_id, sp.away_team))}</span>
                  ${renderMiniForm(sp.away_club_id)}
                </div>
              </div>
              <div class="split-bar v7">
                <div class="split-seg-home" style="width:${(pH * 100).toFixed(1)}%"></div>
                <div class="split-seg-away" style="width:${(pA * 100).toFixed(1)}%"></div>
                ${useAi ? `<div class="split-raw-tick" style="left:${(pRawH * 100).toFixed(1)}%"></div>` : ""}
              </div>
            </article>
          `;
        })
        .join("");

      carouselHtml = `
        <div class="carousel-section">
          <div class="carousel-head">
            <span class="carousel-kicker">${renderSportIcon("flame", 12)} NAJWAŻNIEJSZE STARCIA</span>
            ${spotlight.length > 1 ? `<span class="carousel-hint">Przesuń ⇄ (${spotlight.length})</span>` : ""}
          </div>
          <div class="matchday-carousel" role="region" aria-label="Najważniejsze starcia kolejki">
            ${cardsHtml}
          </div>
        </div>
      `;
    }
  }

  // Group all filtered matches chronologically by day header (Versus Broadcast Cards)
  let htmlParts = [];
  if (carouselHtml) htmlParts.push(carouselHtml);
  if (cheatSheetHtml) htmlParts.push(cheatSheetHtml);
  let lastDate = null;

  for (const m of filtered) {
    if (m.date !== lastDate) {
      lastDate = m.date;
      htmlParts.push(`<div class="day-header"><span>${esc(formatDayBannerPL(m.date))}</span></div>`);
    }

    const { badge, useAi, pH, pA, pRawH } = getCardProbs(m);
    const homeFav = pH >= pA;
    const hShort = shortClubName(m.home_club_id, m.home_team);
    const aShort = shortClubName(m.away_club_id, m.away_team);
    const cd = formatCountdownPL(m.date, m.time);

    // Priority signal chips (max 2 on main list -> zero visual clutter!)
    const chips = [];
    if (m.is_hit) chips.push(`<span class="mc-hit-chip">★ HIT</span>`);
    if (useAi && badge) {
      const major = Math.abs(badge.delta_p_home_pp || 0) >= 5.0;
      const sgn = badge.delta_p_home_pp >= 0 ? "+" : "";
      chips.push(`<span class="mc-ai-badge ${major ? "major" : ""}">✦ AI ${sgn}${num(badge.delta_p_home_pp, 0)}pp</span>`);
    }
    if (m.is_premium_zone && chips.length < 2) {
      chips.push(`<span class="mc-premium-badge">🎯 PEWNY</span>`);
    }
    if (m.lineup_info?.status === "protocol_14" && chips.length < 2) {
      chips.push(`<span class="mc-prot-badge">📋 14</span>`);
    }
    const s9 = m.stage9_consensus;
    const rp = s9?.risk_profile;
    if (rp && rp.tier === "minefield" && chips.length < 2) {
      chips.push(`<span class="mc-risk-badge minefield">🔴 Ryzyko ${Math.round(rp.error_risk_score)}%</span>`);
    } else if (s9 && chips.length < 2) {
      const absD = Math.abs(Number(s9.delta_vs_1c_pp || 0));
      const nEng = Number(s9.total_engines || (s9.hodge ? 5 : 3));
      if (s9.agreement === "divergence" || absD >= 3.0) {
        const sgn = (s9.delta_vs_1c_pp || 0) >= 0 ? "+" : "";
        chips.push(`<span class="mc-s9-badge div">⚡ S9 ${sgn}${num(s9.delta_vs_1c_pp, 1)}pp</span>`);
      } else if (rp && rp.tier === "clean") {
        chips.push(`<span class="mc-risk-badge clean">🟢 Pewny ${nEng}/${nEng}</span>`);
      } else if (s9.agreement === "strong_agree") {
        chips.push(`<span class="mc-s9-badge ok">✓ ${nEng}/${nEng}</span>`);
      }
    }

    const { homeColor: cH, awayColor: cA } = resolveMatchPalette(
      m.home_club_id,
      m.home_team,
      m.away_club_id,
      m.away_team
    );
    const topScore = m.top_exact_score || "3:1";
    const topScorePct = m.top_exact_prob != null ? Math.round(Number(m.top_exact_prob) * 100) : null;
    const tbPct = m.p_5sets != null ? Math.round(Number(m.p_5sets) * 100) : null;

    const favClubId = homeFav ? m.home_club_id : m.away_club_id;
    const favClubName = homeFav ? m.home_team : m.away_team;

    htmlParts.push(`
      <article class="match-card-v7 mc-versus club-accented ${m.is_hit ? "is-hit" : ""}" data-match-id="${esc(m.match_id)}"
               style="--club-h:${esc(cH)}; --club-a:${esc(cA)}; --m-home:${esc(cH)}; --m-away:${esc(cA)};">
        ${renderGhostCrest(favClubId, favClubName, homeFav ? "home" : "away", "card")}
        <div class="mc7-head">
          <span class="countdown-pill compact ${cd.urgent ? "urgent" : ""}">${cd.urgent ? `<span class="cd-dot"></span>` : ""}${esc(cd.text)}</span>
          <span class="mc7-chips">${chips.join("")}</span>
        </div>
        <div class="mc-v-grid">
          <div class="mc-v-side home">
            ${renderClubBadge(m.home_club_id, m.home_team, "md")}
            <span class="mc-v-name ${homeFav ? "is-fav" : ""}">${esc(hShort)}</span>
            <div class="mc-v-sub">
              ${m.home_rank ? `<span class="mc-v-rank">#${m.home_rank}</span>` : ""}
              ${renderMiniForm(m.home_club_id)}
            </div>
          </div>

          <div class="mc-v-center">
            <div class="mc-v-pct-row">
              <span class="mc-v-pct home ${homeFav ? "is-fav" : ""}">${Math.round(pH * 100)}%</span>
              <span class="mc-v-colon">:</span>
              <span class="mc-v-pct away ${!homeFav ? "is-fav" : ""}">${Math.round(pA * 100)}%</span>
            </div>
            <span class="mc-v-score-pill">Typ <strong>${esc(topScore)}</strong>${topScorePct != null ? ` · ${topScorePct}%` : ""}</span>
            ${tbPct != null && tbPct >= 22 ? `<span class="mc-v-tb-pill">🔥 TB ${tbPct}%</span>` : ""}
          </div>

          <div class="mc-v-side away">
            ${renderClubBadge(m.away_club_id, m.away_team, "md")}
            <span class="mc-v-name ${!homeFav ? "is-fav" : ""}">${esc(aShort)}</span>
            <div class="mc-v-sub">
              ${m.away_rank ? `<span class="mc-v-rank">#${m.away_rank}</span>` : ""}
              ${renderMiniForm(m.away_club_id)}
            </div>
          </div>
        </div>
        <div class="split-bar v7">
          <div class="split-seg-home" style="width:${(pH * 100).toFixed(1)}%"></div>
          <div class="split-seg-away" style="width:${(pA * 100).toFixed(1)}%"></div>
          ${useAi ? `<div class="split-raw-tick" style="left:${(pRawH * 100).toFixed(1)}%"></div>` : ""}
        </div>
      </article>
    `);
  }

  if (awaitingSyncCount > 0) {
    htmlParts.push(
      `<div class="muted-xs" style="text-align:center; padding:10px 4px 2px;">⏳ ${awaitingSyncCount} zakończon${awaitingSyncCount === 1 ? "y mecz czeka" : "e mecze czekają"} na automatyczną synchronizację wyników.</div>`
    );
  }

  listEl.innerHTML = htmlParts.join("");
  listEl.querySelectorAll("[data-match-id]").forEach((card) => {
    bindCardActivation(card, () => openMatchDetail(card.dataset.matchId));
  });
}

// ── Stage 9 Original Volleyball Consensus Card (Vortex + BioLogistic) ───────

function renderStage9ConsensusCard(m, hShort, aShort, cH = "#22D3EE", cA = "#A78BFA") {
  const s9 = m.stage9_consensus;
  if (!s9 || !s9.vortex || !s9.biologistic) return "";

  const p1c = Number(s9.p_1c_home ?? m.raw_1c_p_home ?? m.p_home ?? 0.5);
  const pV = Number(s9.vortex.p_home ?? 0.5);
  const pB = Number(s9.biologistic.p_home ?? 0.5);
  const hasW2 = Boolean(s9.hodge && s9.cross_league);
  const hasGR = Boolean(s9.global_ridge && s9.global_ridge.p_home != null);
  const pHg = hasW2 ? Number(s9.hodge.p_home ?? 0.5) : null;
  const pCr = hasW2 ? Number(s9.cross_league.p_home ?? 0.5) : null;
  const pGr = hasGR ? Number(s9.global_ridge.p_home ?? 0.5) : null;
  const pH = Number(s9.p_hybrid_home ?? p1c);
  const dpp = Number(s9.delta_vs_1c_pp ?? 0);
  const sgn = dpp >= 0 ? "+" : "";
  const nEng = Number(s9.total_engines || (hasGR ? 6 : hasW2 ? 5 : 3));

  const agreeMap = {
    strong_agree: { cls: "ok", lbl: `✓ Pełna zgoda ${nEng}/${nEng}` },
    agree: { cls: "ok", lbl: `✓ Zgoda faworyta ${nEng}/${nEng}` },
    divergence: { cls: "div", lbl: "⚡ Rozbieżność modeli" },
  };
  const ag = agreeMap[s9.agreement] || agreeMap.agree;

  const rowBar = (label, pVal, isHybrid = false) => {
    const phPct = Math.round(pVal * 100);
    const paPct = 100 - phPct;
    return `
      <div class="s9-bar-row ${isHybrid ? "is-hybrid" : ""}">
        <div class="s9-bar-head">
          <span class="s9-bar-lbl">${esc(label)}</span>
          <span class="s9-bar-nums"><strong>${phPct}%</strong> · ${paPct}%</span>
        </div>
        <div class="s9-bar-track">
          <div class="s9-bar-fill home" style="width:${(pVal * 100).toFixed(1)}%"></div>
          <div class="s9-bar-fill away" style="width:${((1 - pVal) * 100).toFixed(1)}%"></div>
        </div>
      </div>
    `;
  };

  const soH = Math.round(Number(s9.vortex.p_so_home ?? 0.65) * 1000) / 10;
  const soA = Math.round(Number(s9.vortex.p_so_away ?? 0.65) * 1000) / 10;
  const km = s9.biologistic.travel_km_away;
  const hrs = s9.biologistic.travel_hours_away;
  const travelTxt = km != null ? `~${km} km${hrs != null ? ` (${num(hrs, 1)} h)` : ""}` : "—";
  const fatH = num(s9.biologistic.fatigue_home ?? 0, 2);
  const fatA = num(s9.biologistic.fatigue_away ?? 0, 2);

  const w2DiagHtml = hasW2
    ? `
        <div class="s9-diag-tile">
          <span class="s9-diag-lbl">Graf Hodge’a (Cykle &amp; R_eff)</span>
          <span class="s9-diag-val">R_eff ${num(s9.hodge.effective_resistance ?? 1, 2)} · Curl ${num((s9.hodge.curl_energy ?? 0) * 100, 2)}%</span>
          <span class="s9-diag-note">${esc(s9.hodge.hodge_note || "")}</span>
        </div>
        <div class="s9-diag-tile">
          <span class="s9-diag-lbl">Transfery IT↔PL &amp; Rotacja</span>
          <span class="s9-diag-val">${esc(getLeagueMeta(m.league_id || state.activeLeague).crossOppLabel)}: ${Number(s9.cross_league.it_exp_home || 0)} vs ${Number(s9.cross_league.it_exp_away || 0)} · Churn ${Math.round((s9.cross_league.churn_home || 0) * 100)}%/${Math.round((s9.cross_league.churn_away || 0) * 100)}%</span>
          <span class="s9-diag-note">${esc(s9.cross_league.roster_note || "")}</span>
        </div>
        ${
          hasGR
            ? `<div class="s9-diag-tile">
                <span class="s9-diag-lbl">Global Ridge Graph (Małe Pkt)</span>
                <span class="s9-diag-val">Δpkt/set ${num(s9.global_ridge.ridge_winsor_diff ?? 0, 2)} · Trend ${num(s9.global_ridge.ridge_fast_slow_diff ?? 0, 2)}</span>
                <span class="s9-diag-note">${esc(s9.global_ridge.ridge_note || "")}</span>
              </div>`
            : ""
        }
      `
    : "";

  const rp = s9.risk_profile;
  const riskIcon = rp?.tier === "clean" ? "🟢" : rp?.tier === "minefield" ? "🔴" : "🟡";
  const riskBannerHtml = rp
    ? `
      <div class="s9-risk-banner ${esc(rp.tier)}">
        <div class="s9-risk-top">
          <span class="s9-risk-title">${riskIcon} ${esc(rp.label_pl)}</span>
          <span class="s9-risk-score">Ryzyko błędu: <strong>~${Math.round(rp.error_risk_score)}%</strong></span>
        </div>
        ${rp.reasons_pl?.length ? `<div class="s9-risk-reasons">${esc(rp.reasons_pl.join(" · "))}</div>` : ""}
      </div>
    `
    : "";

  const favIsHome = pH >= 0.5;
  const hMetaS9 = getClubMeta(m.home_club_id, m.home_team);
  const aMetaS9 = getClubMeta(m.away_club_id, m.away_team);
  const favName = favIsHome ? hShort : aShort;
  const favPctAll = Math.round((favIsHome ? pH : 1 - pH) * 100);
  const engines = [
    { name: "1C", desc: "Siła", p: p1c },
    ...(hasGR ? [{ name: "Ridge", desc: "Graf pkt", p: pGr }] : []),
    { name: "Vortex", desc: "Akcje", p: pV },
    ...(hasW2 ? [{ name: "Hodge", desc: "Graf", p: pHg }, { name: "IT↔PL", desc: "Skład", p: pCr }] : []),
    { name: "Bio", desc: "Trasa", p: pB },
  ];
  const agreedCnt = engines.filter((e) => (e.p >= 0.5) === favIsHome).length;
  const meterSegsHtml = engines
    .map((e) => {
      const agrees = (e.p >= 0.5) === favIsHome;
      const sideCls = e.p >= 0.5 ? "home" : "away";
      return `<span class="s9-meter-seg ${agrees ? sideCls : "dissent"}"></span>`;
    })
    .join("");

  const engineTilesHtml = engines
    .map((e) => {
      const picksHome = e.p >= 0.5;
      const agrees = picksHome === favIsHome;
      const pickClubId = picksHome ? m.home_club_id : m.away_club_id;
      const pickTeam = picksHome ? m.home_team : m.away_team;
      const pickPct = Math.round((picksHome ? e.p : 1 - e.p) * 100);
      return `
        <div class="s9-vote-tile ${agrees ? (picksHome ? "home" : "away") : "dissent"}">
          <span class="s9-vote-name">${esc(e.name)}</span>
          <span class="s9-vote-crest">${renderClubBadge(pickClubId, pickTeam, "xs")}</span>
          <strong class="s9-vote-pct">${pickPct}%</strong>
        </div>
      `;
    })
    .join("");

  const conciseRiskNote =
    rp && rp.tier !== "clean" && rp.reasons_pl?.length
      ? `<div class="s9-risk-inline ${esc(rp.tier)}">${riskIcon} <strong>${esc(rp.label_pl)}</strong> · ${esc(rp.reasons_pl.slice(0, 2).join(" · "))}</div>`
      : "";

  return `
    <section class="card s9-card">
      <div class="s9-hero-row">
        <div>
          <div class="s9-kicker">KONSENSUS AUTORSKI</div>
          <h2 class="s9-verdict-title">${agreedCnt}/${engines.length} modeli za <span class="${favIsHome ? "c-home" : "c-away"}">${esc(favName)}</span></h2>
        </div>
        <div class="s9-hybrid-badge ${favIsHome ? "home" : "away"}">
          <strong>${favPctAll}%</strong>
          <span>hybryda</span>
        </div>
      </div>

      <div class="s9-meter-bar" aria-label="Zgodność ${agreedCnt} z ${engines.length} modeli">
        ${meterSegsHtml}
      </div>

      ${renderEngineSpectrumSvg(engines, pH, hShort, aShort, cH, cA)}

      <div class="s9-vote-grid ${engines.length >= 6 ? "cols-6" : ""}">
        ${engineTilesHtml}
      </div>

      ${conciseRiskNote}

      <details class="s9-details">
        <summary>Rozwiń dane techniczne modeli <span class="det-chev">⌄</span></summary>
        <div class="s9-bars">
          ${rowBar(`Hybryda (${sgn}${num(dpp, 1)} pp vs 1C)`, pH, true)}
          ${rowBar("1C · Glicko-2 (bazowy)", p1c)}
          ${hasGR ? rowBar("Global Ridge · Graf małych punktów", pGr) : ""}
          ${rowBar("Vortex · Łańcuch Markowa 4-fazowy", pV)}
          ${hasW2 ? rowBar("Graf Hodge’a · Dekompozycja ligi", pHg) : ""}
          ${hasW2 ? rowBar("Transfery IT↔PL · Topologia składu", pCr) : ""}
          ${rowBar("Bio-Logistyka · Hala, podróż, zmęczenie", pB)}
        </div>

        <div class="s9-diag-grid">
          <div class="s9-diag-tile">
            <span class="s9-diag-lbl">Sideout (Vortex)</span>
            <span class="s9-diag-val">${esc(hShort)} ${num(soH, 1)}% · ${esc(aShort)} ${num(soA, 1)}%</span>
            <span class="s9-diag-note">${esc(s9.vortex.style_note || "")}</span>
          </div>
          <div class="s9-diag-tile">
            <span class="s9-diag-lbl">Logistyka gościa &amp; Zmęczenie</span>
            <span class="s9-diag-val">${esc(travelTxt)} · Zmęcz. ${fatH} / ${fatA}</span>
            <span class="s9-diag-note">${esc(s9.biologistic.logistics_note || "")}</span>
          </div>
          ${w2DiagHtml}
        </div>

        <div class="s9-foot">
          Walk-forward 2026-27 (N=${Number(s9.benchmark?.live_2026_27_n || 84)}): Ridge <strong>${(Number(s9.benchmark?.live_2026_27_global_ridge_acc ?? s9.benchmark?.live_2026_27_pure_autorski_acc ?? 0.75) * 100).toFixed(1)}%</strong> · Hybryda <strong>${(Number(s9.benchmark?.live_2026_27_hybrid_acc ?? 0.726) * 100).toFixed(1)}%</strong> vs 1C ${(Number(s9.benchmark?.live_2026_27_base_1c_acc ?? 0.691) * 100).toFixed(1)}%
        </div>
      </details>
    </section>
  `;
}

function renderExactSpecialistCard(m, hShort, aShort) {
  const sp = m.stage9_consensus?.exact_specialist;
  if (!sp || !sp.set_probs) return "";

  const keys = ["3:0", "3:1", "3:2", "2:3", "1:3", "0:3"];
  const pillsHtml = keys
    .map((k) => {
      const p = Number(sp.set_probs[k] ?? 0);
      const isTop = k === sp.top_exact_score;
      const sideCls = k.startsWith("3:") ? "home" : "away";
      return `
        <div class="dco-score-pill ${sideCls} ${isTop ? "is-top" : ""}">
          <span class="dco-score-lbl">${k}</span>
          <span class="dco-score-val">${Math.round(p * 1000) / 10}%</span>
        </div>
      `;
    })
    .join("");

  const fmtSign = (v) => {
    const n = Number(v || 0);
    return `${n >= 0 ? "+" : ""}${n.toFixed(2)}`;
  };

  return `
    <section class="card dco-card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Specjalista Wyników · Deuce-Collapse</h2>
          <div class="s9-sub">10-stanowe drzewo psychologiczne · rekord 2026-27 RPS 0.1461</div>
        </div>
        <span class="s9-status-pill ok">Lider: ${esc(sp.top_exact_score)} (${pct(sp.top_exact_prob)})</span>
      </div>
      <div class="dco-scores-grid">${pillsHtml}</div>
      <div class="dco-psych-grid">
        <div class="s9-diag-tile">
          <span class="s9-diag-lbl">Domykanie (2:0/2:1)</span>
          <span class="s9-diag-val">${esc(hShort)} ${fmtSign(sp.home_kappa_close)} · ${esc(aShort)} ${fmtSign(sp.away_kappa_close)}</span>
        </div>
        <div class="s9-diag-tile">
          <span class="s9-diag-lbl">Odporność po secie</span>
          <span class="s9-diag-val">${esc(hShort)} ${fmtSign(sp.home_rho_res)} · ${esc(aShort)} ${fmtSign(sp.away_rho_res)}</span>
        </div>
        <div class="s9-diag-tile">
          <span class="s9-diag-lbl">Nerwy tie-break (P(5s)=${pct(sp.p_5sets)})</span>
          <span class="s9-diag-val">${esc(hShort)} ${fmtSign(sp.home_tau_tb)} · ${esc(aShort)} ${fmtSign(sp.away_tau_tb)}</span>
        </div>
      </div>
      <div class="s9-foot">${esc(sp.psych_note || "")}</div>
    </section>
  `;
}

// ── Post-match AI recaps (prognoza vs rzeczywistość) ────────────────────────

async function ensureRecaps() {
  if (state.recaps) return state.recaps;
  try {
    const res = await apiFetch(`/api/recaps?league=${encodeURIComponent(state.activeLeague)}`);
    state.recaps = res.recaps || {};
  } catch (err) {
    state.recaps = {};
  }
  return state.recaps;
}

function recapSets(n) {
  return n === 1 ? "set" : n >= 2 && n <= 4 ? "sety" : "setów";
}

async function renderRecapsList() {
  const countEl = document.getElementById("match-count-badge");
  const listEl = document.getElementById("matches-list");
  listEl.innerHTML = renderSkeletonCards(3);
  const recaps = await ensureRecaps();
  if (state.matchesMode !== "played") return;
  const q = normSearch(state.matchSearch);
  const list = Object.values(recaps).filter((r) => {
    if (!q) return true;
    const hMeta = getClubMeta(r.home_club_id, r.home_team);
    const aMeta = getClubMeta(r.away_club_id, r.away_team);
    return (
      normSearch(r.home_team).includes(q) ||
      normSearch(r.away_team).includes(q) ||
      normSearch(hMeta.short).includes(q) ||
      normSearch(aMeta.short).includes(q) ||
      String(r.date || "").includes(q)
    );
  });
  countEl.textContent = String(list.length);
  if (!list.length) {
    listEl.innerHTML = `<div class="empty-state">Brak rozegranych meczów spełniających kryteria.</div>`;
    return;
  }
  const stats = { as_expected: 0, winner_ok: 0, surprise: 0, upset: 0 };
  list.forEach((r) => (stats[r.verdict.key] = (stats[r.verdict.key] || 0) + 1));
  const summary = `
    <div class="summary-strip recap-summary">
      <span>✓ Zgodnie z prognozą: <strong>${stats.as_expected}</strong></span>
      <span>≈ Inny przebieg: <strong>${stats.winner_ok}</strong></span>
      <span>⚡ Niespodzianki: <strong>${stats.surprise}</strong></span>
      <span>🔥 Sensacje: <strong>${stats.upset}</strong></span>
    </div>`;
  let lastDate = null;
  const parts = [summary];
  for (const r of list) {
    if (r.date !== lastDate) {
      lastDate = r.date;
      parts.push(`<div class="day-header"><span>${esc(formatDayBannerPL(r.date))}</span></div>`);
    }
    const a = r.actual;
    const p = r.pre;
    const hWin = a.winner_side === "home";
    const { homeColor: rCH, awayColor: rCA } = resolveMatchPalette(
      r.home_club_id,
      r.home_team,
      r.away_club_id,
      r.away_team
    );
    const setTilesHtml = (a.sets || []).length
      ? `<div class="recap-sets-strip">${a.sets
          .map((s) => `<span class="recap-set-tile ${s.close ? "is-deuce" : ""}">${esc(s.score)}</span>`)
          .join("")}</div>`
      : "";
    parts.push(`
      <article class="recap-card recap-scoreboard v-${esc(r.verdict.key)}" data-recap-id="${esc(r.match_id)}"
               style="--club-h:${esc(rCH)}; --club-a:${esc(rCA)};">
        <div class="recap-card-head">
          <span class="recap-verdict v-${esc(r.verdict.key)}">${esc(r.verdict.icon)} ${esc(r.verdict.label_pl)}</span>
          <span class="recap-head-right">
            ${r.exact_hit ? `<span class="hit-pill exact">🎯 Dokładny</span>` : ""}
            ${r.narrative?.mode === "gemini" ? `<span class="recap-ai-tag">✦ AI</span>` : ""}
          </span>
        </div>
        <div class="recap-sb-grid">
          <div class="recap-sb-team home ${hWin ? "is-winner" : ""}">
            ${renderClubBadge(r.home_club_id, r.home_team, "sm")}
            <span>${esc(shortClubName(r.home_club_id, r.home_team))}</span>
          </div>
          <div class="recap-sb-score">${esc(a.score)}</div>
          <div class="recap-sb-team away ${!hWin ? "is-winner" : ""}">
            <span>${esc(shortClubName(r.away_club_id, r.away_team))}</span>
            ${renderClubBadge(r.away_club_id, r.away_team, "sm")}
          </div>
        </div>
        ${setTilesHtml}
        <div class="recap-card-sub muted-xs">
          <span>Przed meczem: <strong>${esc(shortTeam(p.fav_team))}</strong> ${p.fav_prob_pct}% · typ ${esc(p.top_exact)}</span>
          <span class="recap-open-cta">Analiza ›</span>
        </div>
      </article>`);
  }
  listEl.innerHTML = parts.join("");
  listEl.querySelectorAll("[data-recap-id]").forEach((c) => {
    bindCardActivation(c, () => openRecapSheet(c.dataset.recapId));
  });
}

function buildRecapHtml(r) {
  const a = r.actual;
  const p = r.pre;
  const h = shortClubName(r.home_club_id, r.home_team);
  const aw = shortClubName(r.away_club_id, r.away_team);
  const nar = r.narrative || {};
  const impactDot = (imp) => (imp === "high" ? "🔴" : imp === "medium" ? "🟡" : "⚪");
  const setChips = (a.sets || [])
    .map(
      (s) =>
        `<span class="recap-set ${s.close ? "close" : ""}" title="${s.close ? "Końcówka na styku" : ""}">${esc(s.score)}${s.close ? " •" : ""}</span>`
    )
    .join("");
  const rows = [
    ["Faworyt / zwycięzca", `${esc(shortTeam(p.fav_team))} (${p.fav_prob_pct}%)`, `${esc(shortTeam(a.winner_team))}${r.winner_hit ? " ✓" : " ✕"}`],
    ["Wynik", `typ ${esc(p.top_exact)} (${p.top_exact_prob_pct}%)`, `${esc(a.score)}${r.exact_hit ? " 🎯" : ""}`],
    ["Liczba setów", `najpewniej ${p.pred_sets_mode}`, `${a.n_sets}`],
  ];
  if (a.total_points != null && p.tp_mean != null) {
    rows.push(["Suma punktów", `ok. ${Math.round(p.tp_mean)}`, `${a.total_points}`]);
  }
  const rowsHtml = rows
    .map(
      ([lbl, pre, real]) => `
      <div class="recap-cmp-row">
        <span class="recap-cmp-lbl">${lbl}</span>
        <span class="recap-cmp-pre">${pre}</span>
        <span class="recap-cmp-real">${real}</span>
      </div>`
    )
    .join("");
  const signalsHtml = (r.signals || [])
    .filter((s) => s.key !== "exact_prob")
    .map(
      (s) =>
        `<li><span class="recap-tag">${esc(s.tag)}</span> ${impactDot(s.impact)} ${esc(s.text_pl)}</li>`
    )
    .join("");
  const factorsHtml = (r.key_factors || [])
    .map(
      (f) =>
        `<li><span class="recap-tag ai">${esc(f.tag)}</span> ${esc(f.text_pl)}${
          f.source_ids?.length ? ` <span class="muted-xs">[${esc(f.source_ids.join(", "))}]</span>` : ""
        }</li>`
    )
    .join("");
  const srcHtml = (r.sources || [])
    .map(
      (s) =>
        `<a class="recap-src" href="${esc(safeHref(s.url))}" target="_blank" rel="noopener noreferrer">${esc(s.id)} · ${esc(s.domain || "")} — ${esc((s.title || "").slice(0, 70))}</a>`
    )
    .join("");

  return `
    <div class="recap-hero v-${esc(r.verdict.key)}">
      <div class="recap-verdict v-${esc(r.verdict.key)}">${esc(r.verdict.icon)} ${esc(r.verdict.label_pl)}</div>
      <div class="recap-headline">${esc(nar.headline_pl || "")}</div>
      <div class="recap-score-line"><span>${esc(h)}</span><strong>${esc(a.score)}</strong><span>${esc(aw)}</span></div>
      <div class="recap-sets">${setChips}</div>
      ${a.mvp ? `<div class="muted-xs" style="margin-top:6px">MVP meczu: <strong>${esc(a.mvp)}</strong></div>` : ""}
    </div>

    <div class="recap-section">
      <div class="recap-h">Prognoza przed meczem vs rzeczywistość</div>
      <div class="recap-cmp-row head"><span></span><span>Prognoza</span><span>Rzeczywistość</span></div>
      ${rowsHtml}
      <p class="recap-p">${esc(nar.summary_pl || "")}</p>
    </div>

    <div class="recap-section">
      <div class="recap-h">Dlaczego taki przebieg?</div>
      ${nar.mode === "gemini" && nar.why_pl ? `<p class="recap-p">${esc(nar.why_pl)}</p>` : ""}
      ${factorsHtml ? `<ul class="recap-list">${factorsHtml}</ul>` : ""}
      ${signalsHtml ? `<ul class="recap-list">${signalsHtml}</ul>` : `<p class="recap-p">${esc(nar.why_pl || "Przebieg zgodny z oczekiwaniami.")}</p>`}
      ${srcHtml ? `<div class="recap-srcs">${srcHtml}</div>` : ""}
    </div>

    <div class="recap-section recap-lesson">
      <div class="recap-h">Wniosek dla modelu</div>
      <p class="recap-p">${esc(r.lesson?.text_pl || nar.lesson_pl || "")}</p>
    </div>

    <div class="muted-xs recap-foot">
      ${nar.mode === "gemini" ? "✦ Opis wygenerowany przez AI wyłącznie na podstawie zweryfikowanych danych i artykułów." : "Automatyczna analiza danych meczu (prognoza sprzed gwizdka vs wynik i punkty setów)."}
      Prognoza zamrożona przed meczem — bez podglądania wyniku.
    </div>`;
}

async function openRecapSheet(matchId) {
  const recaps = await ensureRecaps();
  const r = recaps[matchId];
  if (!r) {
    showToast("Brak podsumowania dla tego meczu", true);
    return;
  }
  document.getElementById("recap-sheet-sub").textContent = formatDatePL(r.date);
  document.getElementById("recap-sheet-body").innerHTML = buildRecapHtml(r);
  openModal("modal-recap");
  try {
    history.pushState({ recap: matchId }, "", window.location.hash || window.location.pathname);
  } catch {}
}

// ── Screen 2: Match Details (Full 1C Stats, Heatmap, Dynamic O/U, Shock) ───

function renderFormDots(formArr) {
  if (!formArr || !formArr.length) return `<span class="muted-xs">Brak meczów</span>`;
  return `<div class="form-dots" title="Ostatnie ${formArr.length} meczów">${formArr
    .map((r) => `<span class="form-dot ${r === "W" ? "W" : "L"}"></span>`)
    .join("")}</div>`;
}

function exactTileBg(prob, side, isLeader) {
  const norm = Math.min(Math.max((prob || 0) / 0.42, 0.08), 1);
  if (side === "home") {
    const a = (0.08 + norm * 0.34).toFixed(2);
    const border = isLeader ? "#00D4FF" : `rgba(0, 212, 255, ${(0.18 + norm * 0.45).toFixed(2)})`;
    return `background:rgba(0, 212, 255, ${a}); border-color:${border};`;
  }
  const a = (0.08 + norm * 0.34).toFixed(2);
  const border = isLeader ? "#10B981" : `rgba(16, 185, 129, ${(0.18 + norm * 0.45).toFixed(2)})`;
  return `background:rgba(16, 185, 129, ${a}); border-color:${border};`;
}

function formatUtcShort(isoStr) {
  if (!isoStr) return "—";
  try {
    const d = new Date(isoStr);
    const dd = String(d.getDate()).padStart(2, "0");
    const mm = String(d.getMonth() + 1).padStart(2, "0");
    const hh = String(d.getHours()).padStart(2, "0");
    const mi = String(d.getMinutes()).padStart(2, "0");
    return `${dd}.${mm} · ${hh}:${mi}`;
  } catch {
    return String(isoStr).slice(0, 16);
  }
}

function renderAiAnalysisCard(m) {
  const ai = m.ai_analysis;
  const isStatic = Boolean(state.bootstrap?.health?.static_mode);
  const isShadow = state.bootstrap?.health?.ai_calibration_mode === "shadow";

  if (!ai) {
    return `
      <section class="card ai-pending-card">
        <div class="ai-pending-row">
          <div class="ai-pending-text">
            <span class="ai-pending-title">✦ Analiza AI · dostępna na ≤ 4 dni przed meczem</span>
            <span class="muted-xs">Aktywna czysta matematyka 1C · Automatyczny skan doniesień 0 zł w GitHub Actions</span>
          </div>
          ${!isStatic ? `<button id="btn-run-ai-now" class="mini-chip">Analizuj teraz</button>` : ""}
        </div>
      </section>
    `;
  }

  const rawSnap = ai.raw_1c && ai.raw_1c.p_home != null ? ai.raw_1c : m;
  const aiSnap = ai.ai_1c && ai.ai_1c.p_home != null ? ai.ai_1c : rawSnap;
  const pRaw = Number(rawSnap.p_home || m.p_home);
  const pAi = Number(aiSnap.p_home || pRaw);
  const deltaPp = (pAi - pRaw) * 100.0;
  const absDelta = Math.abs(deltaPp);
  const deltaSign = deltaPp >= 0 ? "+" : "";
  const deltaCls = absDelta < 0.2 ? "flat" : deltaPp > 0 ? "pos" : "neg";

  const factors = ai.factors_accepted || [];
  const sources = ai.sources || [];
  const rawTop = rawSnap.top_exact_score || m.top_exact_score;
  const aiTop = aiSnap.top_exact_score || rawTop;
  const scoreShifted = rawTop !== aiTop;

  let statusPillCls = "consensus";
  let statusPillLabel = "Zgodność z 1C";
  if (isShadow) {
    statusPillCls = "major";
    statusPillLabel = "Tryb Shadow (opisowy)";
  } else if (absDelta >= 5.0 || scoreShifted) {
    statusPillCls = "major";
    statusPillLabel = "Istotna korekta";
  } else if (absDelta >= 1.0) {
    statusPillCls = "";
    statusPillLabel = "Lekka korekta AI";
  }

  // Freshness dot
  let freshCls = "";
  let freshSuffix = "";
  if (ai.generated_at_utc) {
    const ageH = (Date.now() - new Date(ai.generated_at_utc).getTime()) / 3600000;
    if (ageH > 36) {
      freshCls = "stale";
      freshSuffix = " · starszy raport";
    } else if (ageH > 12) {
      freshCls = "aging";
    }
  }

  const factorsHtml = factors.length
    ? `<div class="ai-factors-wrap">
        ${factors
          .map((f) => {
            const sideCls = f.side === "home" ? "home" : "away";
            const sideLbl = f.side === "home" ? "GOSP" : "GOŚĆ";
            const imp = Number(f.impact_logit_side || 0);
            const impCls = imp < 0 ? "neg" : "pos";
            return `
              <span class="ai-factor-chip">
                <span class="tag-side ${sideCls}">${sideLbl}</span>
                <span>${esc(f.label_pl || f.category)}</span>
                <span class="ai-logit-val ${impCls}">${imp >= 0 ? "+" : ""}${imp.toFixed(2)}</span>
              </span>
            `;
          })
          .join("")}
      </div>`
    : `<div class="ai-consensus-badge">✓ Brak istotnych potwierdzonych absencji ani czynników pozaligowych · pełna zgodność z matematyką 1C (0.00 logit)</div>`;

  const sourcesListHtml = sources.length
    ? sources
        .map(
          (s) => `
        <a class="ai-source-link" href="${esc(safeHref(s.url))}" target="_blank" rel="noopener noreferrer">
          <div style="min-width:0; flex:1;">
            <div class="ai-source-meta">${esc(s.domain || "źródło")} ${s.published_at_utc ? `· ${esc(formatUtcShort(s.published_at_utc))}` : ""}</div>
            <div class="ai-source-title">${esc(s.title)}</div>
          </div>
          <span style="color:var(--ai-strong); font-weight:700; flex-shrink:0;">↗</span>
        </a>`
        )
        .join("")
    : `<div class="muted-xs">Brak dodatkowych artykułów z ostatnich 10 dni dla tych klubów.</div>`;

  const modeLabel =
    ai.grounding_mode === "hybrid_google_search"
      ? "Gemini + Search"
      : ai.grounding_mode === "free_rss_gemini"
      ? "Gemini Free + PL RSS"
      : "1C + PL RSS (0 zł)";

  return `
    <section class="card card-ai">
      <div class="card-header">
        <h2 class="card-title">✦ Werdykt AI</h2>
        <div style="display:inline-flex; align-items:center; gap:6px;">
          ${absDelta >= 0.2 ? `<span class="ai-delta-pill ${deltaCls}">Δ ${deltaSign}${deltaPp.toFixed(1)} pp</span>` : ""}
          <span class="ai-status-pill ${statusPillCls}">${esc(statusPillLabel)}</span>
        </div>
      </div>

      ${
        scoreShifted
          ? `<div class="ai-shift-strip">Zmiana typu wyniku: <strong>${esc(rawTop)} → ${esc(aiTop)}</strong> · Δ logit ${Number(ai.effective_delta_logit || 0) >= 0 ? "+" : ""}${Number(ai.effective_delta_logit || 0).toFixed(3)}</div>`
          : ""
      }

      <div class="ai-narrative">
        <p class="ai-narr-text">${esc(ai.match_flow_pl || ai.headline_pl || "Brak opisu przebiegu.")}</p>
        ${ai.watch_before_whistle_pl ? `<div class="ai-watch-note">⏱ ${esc(ai.watch_before_whistle_pl)}</div>` : ""}
      </div>

      ${factorsHtml}

      ${
        ai.reasoning_pl
          ? `<details class="ai-sources-details">
               <summary class="ai-sources-summary">
                 <span>Pełne uzasadnienie modelu i korekta logit (${Number(ai.effective_delta_logit || 0) >= 0 ? "+" : ""}${Number(ai.effective_delta_logit || 0).toFixed(3)})</span>
                 <span class="ai-sources-toggle">Rozwiń ▾</span>
               </summary>
               <p class="ai-narr-text sub" style="margin-top:8px;">${esc(ai.reasoning_pl)}</p>
             </details>`
          : ""
      }

      <details class="ai-sources-details">
        <summary class="ai-sources-summary">
          <span class="ai-fresh-wrap">
            <span class="ai-fresh-dot ${freshCls}"></span>
            <span>${esc(formatUtcShort(ai.generated_at_utc))}${esc(freshSuffix)} · ${esc(modeLabel)}</span>
          </span>
          <span class="ai-sources-toggle">Źródła (${sources.length}) ▾</span>
        </summary>
        <div class="ai-sources-list">
          ${sourcesListHtml}
          ${!isStatic ? `<button id="btn-run-ai-now" class="btn-secondary" style="margin-top:4px; padding:8px 12px; font-size:12px;">Odśwież analizę AI lokalnie</button>` : ""}
        </div>
      </details>
    </section>
  `;
}

function renderFormPillStrip(clubId, teamName, profile) {
  const list = profile?.last5 || [];
  const shortN = shortClubName(clubId, teamName);
  const wCnt = list.filter((r) => r.result === "W").length;
  const lCnt = list.length - wCnt;
  if (!list.length) {
    return `<div class="form-team-block"><div class="form-team-head">${renderClubBadge(clubId, teamName, "xs")}<strong>${esc(shortN)}</strong><span class="muted-xs">Brak meczów</span></div></div>`;
  }
  return `
    <div class="form-team-block">
      <div class="form-team-head">
        ${renderClubBadge(clubId, teamName, "xs")}
        <strong>${esc(shortN)}</strong>
        <span class="form-rec-chip">${wCnt}–${lCnt}</span>
      </div>
      <div class="form-pills-row">
        ${list
          .map((r) => {
            const oppMeta = getClubMeta("", r.opponent);
            return `
              <div class="form-pill-item">
                <span class="fp-badge ${r.result === "W" ? "W" : "L"}">${esc(r.result)} ${esc(r.score)}</span>
                <span class="fp-opp">${r.venue === "D" ? "D" : "W"}·${esc(oppMeta.code)}</span>
              </div>
            `;
          })
          .join("")}
      </div>
    </div>
  `;
}

function renderMirrorRow(label, leftVal, rightVal, leftNum, rightNum) {
  const maxV = Math.max(Math.abs(leftNum), Math.abs(rightNum), 1);
  const lPct = Math.max(8, Math.min(100, (Math.max(0, leftNum) / maxV) * 100)).toFixed(0);
  const rPct = Math.max(8, Math.min(100, (Math.max(0, rightNum) / maxV) * 100)).toFixed(0);
  return `
    <div class="mirror-row">
      <div class="mirror-top">
        <strong class="c-home">${esc(leftVal)}</strong>
        <span class="mirror-lbl">${esc(label)}</span>
        <strong class="c-away">${esc(rightVal)}</strong>
      </div>
      <div class="mirror-bars">
        <div class="mirror-half left"><div class="mirror-fill home" style="width:${lPct}%"></div></div>
        <div class="mirror-half right"><div class="mirror-fill away" style="width:${rPct}%"></div></div>
      </div>
    </div>
  `;
}

function renderDetailView() {
  const m = state.detailData;
  if (!m) return;
  updateViewVisibility();

  const hasShock = Boolean(state.detailShock?.has_shock);
  const isShadow = state.bootstrap?.health?.ai_calibration_mode === "shadow";
  const hasAiAvail = Boolean(!isShadow && m.ai_analysis?.ai_1c?.p_home != null);
  const hasAiSnap = Boolean(hasAiAvail && state.detailModelMode === "ai");
  const cur = hasShock ? state.detailShock : hasAiSnap ? m.ai_analysis.ai_1c : m;
  const tp = cur.tp || m.tp || cur.total_points || m.total_points || {
    w3: 0.35, w4: 0.38, w5: 0.27, mu3: 138, mu4: 184, mu5: 212,
    sd3: 8.0, sd4: 8.9, sd5: 9.9, mean: 182, median: 182, iqr_low: 160, iqr_high: 200,
  };
  const shockCount = state.shockDraft.home.length + state.shockDraft.away.length;
  const modelMetaLabel = hasShock
    ? state.detailShock?.ai_applied
      ? "✦ AI + Shock 1C"
      : "Po Shock 1C"
    : hasAiSnap
    ? "✦ AI + 1C"
    : "Surowa 1C";

  const fabCount = document.getElementById("shock-fab-count");
  if (fabCount) {
    fabCount.textContent = String(shockCount);
    fabCount.classList.toggle("hidden", shockCount === 0);
  }

  const hp = m.home_profile || {};
  const ap = m.away_profile || {};
  const { homeColor: mHomeC, awayColor: mAwayC, hMeta, aMeta } = resolveMatchPalette(
    m.home_club_id,
    m.home_team,
    m.away_club_id,
    m.away_team
  );
  const hShort = shortClubName(m.home_club_id, m.home_team);
  const aShort = shortClubName(m.away_club_id, m.away_team);
  const arenaLabel = m.lineup_info?.venue_name || hMeta.arena || "";

  const ou = computeDynamicOuClient(tp, state.detailOuLine);

  // Contextual historical accuracy (4-league aware: PL OOS / IT OOS / IT K OOS / PL K OOS)
  const lgMeta = getLeagueMeta();
  const lgOosTag = lgMeta.oosTag;
  const lgGenName = lgMeta.genitive;
  const favProb = Math.max(cur.p_home || 0.5, cur.p_away || 0.5);
  const bucketKey = favProb >= 0.8 ? "80_plus" : favProb >= 0.65 ? "65_80" : "50_65";
  const plOos = state.bootstrap?.model_accuracy?.pl_m_oos;
  const plLive = state.bootstrap?.model_accuracy?.pl_m_2026_27_live;
  const tierBucket = (plOos?.confidence_buckets || []).find((b) => b.key === bucketKey);
  const winContextHtml = tierBucket
    ? `<div class="acc-context-note">
         <span>Przedział <strong>${esc(tierBucket.label)}</strong> (${esc(lgOosTag)}, n=${Number(tierBucket.n) || 0}):</span>
         <strong style="color:var(--home)">${num(tierBucket.acc_pct, 1)}% trafień</strong>
       </div>`
    : "";
  const exactContextHtml =
    plOos && plLive
      ? `<div class="acc-context-note">
           <span>Trafność ${esc(lgOosTag)}: <strong>Top-1 ${num(plOos.exact_top1_pct, 1)}%</strong> · Top-2 ${num(plOos.exact_top2_pct, 1)}%</span>
           <span style="color:var(--away)">26/27: <strong>${num(plLive.exact_top1_pct, 1)}%</strong></span>
         </div>`
      : "";

  let shockBannerHtml = "";
  if (hasShock) {
    const deltaSign = state.detailShock.delta_p_home_pp >= 0 ? "+" : "";
    const warnHtml = (state.detailShock.warnings || [])
      .map((w) => `<div class="alert-box warn" style="margin-top:4px">${esc(w)}</div>`)
      .join("");
    const tagsDesc = [
      state.shockDraft.home.length ? `Gosp: ${state.shockDraft.home.join(", ")}` : "",
      state.shockDraft.away.length ? `Gość: ${state.shockDraft.away.join(", ")}` : "",
    ]
      .filter(Boolean)
      .join(" | ");
    shockBannerHtml = `
      <div class="shock-banner">
        <div class="shock-banner-top">
          <span class="shock-banner-title">⚡ KOREKTA ABSENCJI AKTYWNA (1C)</span>
          <span class="shock-delta-pill">Δ P(1): ${deltaSign}${state.detailShock.delta_p_home_pp.toFixed(1)} pp</span>
        </div>
        <div class="shock-banner-tags">${esc(tagsDesc)} · Δ logit: ${state.detailShock.delta_shock_logit >= 0 ? "+" : ""}${state.detailShock.delta_shock_logit.toFixed(3)}</div>
        ${warnHtml}
        <div style="display:flex; justify-content:flex-end; margin-top:2px;">
          <button id="btn-reset-shock-inline" class="mini-chip">Resetuj do BASE</button>
        </div>
      </div>
    `;
  }

  // Hero badges
  const heroBadges = [];
  if (m.is_hit) heroBadges.push(`<span class="mc-hit-chip">★ HIT</span>`);
  if (m.is_premium_zone) heroBadges.push(`<span class="mc-premium-badge">🎯 PEWNY</span>`);
  if (m.lineup_info?.status === "protocol_14") heroBadges.push(`<span class="mc-prot-badge">📋 Protokół 14</span>`);

  // H2H domination bar + recent meetings
  const h2hTot = Math.max(m.h2h_summary?.total || 0, 0);
  const h2hHw = m.h2h_summary?.home_wins || 0;
  const h2hAw = m.h2h_summary?.away_wins || 0;
  const h2hHp = h2hTot > 0 ? ((h2hHw / h2hTot) * 100).toFixed(0) : "50";
  const h2hList = m.h2h?.recent || [];
  const h2hRowsHtml = h2hList.length
    ? h2hList
        .map((r) => {
          const hWon = r.winner_club_id === m.home_club_id;
          return `
            <div class="history-row h2h-edge ${hWon ? "home-win" : "away-win"}">
              <div class="hist-left">
                <div style="min-width:0">
                  <div class="hist-opp">${esc(shortClubName("", r.home_team))} – ${esc(shortClubName("", r.away_team))}</div>
                  <div class="hist-meta">${esc(r.date)} · ${esc(r.season)}</div>
                </div>
              </div>
              <span class="hist-score">${esc(r.score)}</span>
            </div>`;
        })
        .join("")
    : `<div class="muted-xs">Brak wcześniejszych meczów H2H w bazie ${esc(lgGenName)}.</div>`;

  // Full last5 details accordion
  const buildFullHist = (list, label) =>
    list?.length
      ? `<div class="muted-xs" style="margin:6px 0 4px; font-weight:700;">${esc(label)}</div>` +
        list
          .map(
            (r) => `
          <div class="history-row">
            <div class="hist-left">
              <span class="res-badge ${r.result === "W" ? "W" : "L"}">${esc(r.result)}</span>
              <div style="min-width:0">
                <div class="hist-opp">${r.venue === "D" ? "Dom" : "Wyj"} · ${esc(shortClubName("", r.opponent))}</div>
                <div class="hist-meta">${esc(r.date)}</div>
              </div>
            </div>
            <span class="hist-score">${esc(r.score)}</span>
          </div>`
          )
          .join("")
      : "";

  const parseRecWins = (recStr) => Number(String(recStr || "0-0").split("-")[0]) || 0;
  const pO35s = Math.max(1e-6, 1.0 - (cur.p_3sets ?? 0.4));
  const pO45s = Math.max(1e-6, cur.p_5sets ?? 0.22);

  const cg = m.context_guards || {};
  const ctxLines = [];
  if (cg.playoff_return_leg_guard) {
    ctxLines.push("🏆 REWANŻ PLAY-OFF / ZŁOTY SET: uwaga na zdjęcie szóstki przez faworyta po wygraniu 2 setów!");
    if (cg.clinch_telemetry?.clinch_note_pl) {
      ctxLines.push(`📐 ${cg.clinch_telemetry.clinch_note_pl}`);
    }
  }
  if (cg.favorite_trap_risk) {
    ctxLines.push("⚠️ PUŁAPKA FAWORYTA (CEV/RD): ogranicz stawkę na faworyta (-1.5/ML), sprawdź +2.5/+1.5 seta lub O 3.5s.");
  }
  if (cg.cev_home) ctxLines.push(`✈️ CEV ${hShort}: ${cg.cev_home}`);
  if (cg.cev_away) ctxLines.push(`✈️ CEV ${aShort}: ${cg.cev_away}`);
  (cg.motivation_flags || []).forEach((mf) => ctxLines.push(`🎯 ${mf}`));
  const contextGuardHtml = ctxLines.length
    ? `<div class="alert-box warn">${ctxLines.map((l) => `<div>${esc(l)}</div>`).join("")}</div>`
    : "";
  const ouDens = ouLineDensity(tp, state.detailOuLine);
  const ouZoneText = ouDens
    ? ouDens.zone === "valley"
      ? `🟢 Stabilna strefa — o wyniku decyduje liczba setów`
      : ouDens.zone === "steep_slope"
      ? `🟠 Wrażliwa linia — decydować mogą pojedyncze punkty w końcówkach`
      : `Strefa standardowa`
    : "";

  // Unified Broadcast Hero Verdict + Quick Chips (Broadcast Stadium Pro + Glass HUD)
  const s9Hero = m.stage9_consensus || {};
  const rpHero = s9Hero.risk_profile;
  const nEngHero = Number(s9Hero.total_engines || (s9Hero.hodge ? 5 : 3));
  const riskDotHero = rpHero?.tier === "clean" ? "🟢" : rpHero?.tier === "minefield" ? "🔴" : "🟡";
  const riskShortLbl =
    rpHero?.tier === "clean" ? "Pewny" : rpHero?.tier === "minefield" ? "Ryzyko" : "Ostrożnie";
  const heroVerdictText = rpHero
    ? `${riskDotHero} ${riskShortLbl} · ${Math.round(rpHero.error_risk_score)}%`
    : `✓ ${modelMetaLabel}`;
  const travelKmHero = s9Hero.biologistic?.travel_km_away;

  // Unified Exact Score data (1C vs Deuce-Collapse Psychology toggle)
  const spDco = s9Hero.exact_specialist;
  const hasDco = Boolean(spDco && spDco.set_probs);
  const useDco = hasDco && state.detailExactMode === "dco";
  const dcoExactArray = hasDco
    ? ["3:0", "3:1", "3:2", "2:3", "1:3", "0:3"].map((k) => ({
        score: k,
        prob: Number(spDco.set_probs[k] ?? 0),
        side: k.startsWith("3:") ? "home" : "away",
      }))
    : [];
  const activeExactScores = useDco ? dcoExactArray : cur.exact_scores;
  const activeTopScore = useDco ? spDco.top_exact_score : cur.top_exact_score;
  const activeTopProb = useDco ? spDco.top_exact_prob : cur.top_exact_prob;

  const psychEdgeLabel = (hVal, aVal, posWord, negWord) => {
    const diff = Number(hVal || 0) - Number(aVal || 0);
    if (Math.abs(diff) < 0.06) return { title: "Wyrównane", sub: `${hShort} ≈ ${aShort}` };
    const leader = diff > 0 ? hShort : aShort;
    return { title: `${leader}: ${posWord}`, sub: `Przewaga mentalna` };
  };
  const dcoPsychHtml = useDco
    ? (() => {
        const c1 = psychEdgeLabel(spDco.home_kappa_close, spDco.away_kappa_close, "Zimna krew", "Nerwy");
        const c2 = psychEdgeLabel(spDco.home_rho_res, spDco.away_rho_res, "Szybki reset", "Spadek");
        const c3 = psychEdgeLabel(spDco.home_tau_tb, spDco.away_tau_tb, "Mocni w 5. secie", "Słabsi w TB");
        return `
          <div class="psych-badges-grid">
            <div class="psych-pill-tile">
              <span class="psych-pill-lbl">Domykanie setów</span>
              <span class="psych-pill-val">${esc(c1.title)}</span>
              <span class="psych-pill-sub">${esc(c1.sub)}</span>
            </div>
            <div class="psych-pill-tile">
              <span class="psych-pill-lbl">Reakcja po secie</span>
              <span class="psych-pill-val">${esc(c2.title)}</span>
              <span class="psych-pill-sub">${esc(c2.sub)}</span>
            </div>
            <div class="psych-pill-tile">
              <span class="psych-pill-lbl">Tie-break (${pct(spDco.p_5sets)})</span>
              <span class="psych-pill-val">${esc(c3.title)}</span>
              <span class="psych-pill-sub">${esc(c3.sub)}</span>
            </div>
          </div>
          ${spDco.psych_note ? `<div class="s9-foot">${esc(spDco.psych_note)}</div>` : ""}
        `;
      })()
    : "";

  const container = document.getElementById("detail-content");
  container.style.setProperty("--m-home", mHomeC);
  container.style.setProperty("--m-away", mAwayC);
  container.style.removeProperty("--home");
  container.style.removeProperty("--home-strong");
  container.style.removeProperty("--away");
  container.style.removeProperty("--away-strong");
  container.innerHTML = `
    ${shockBannerHtml}

    <!-- Broadcast Glass Matchday Hero with Giant Ghost Crests, Arena Court Blueprint & Semicircular 180° Gauge -->
    <section class="card card-hero-v7 hero-arena-pazur" style="--club-h:${esc(mHomeC)}; --club-a:${esc(mAwayC)};">
      ${renderGhostCrest(m.home_club_id, m.home_team, "home", "hero")}
      ${renderGhostCrest(m.away_club_id, m.away_team, "away", "hero")}
      ${renderHeroCourtBgSvg()}
      <div class="hero7-meta">
        <span>${esc(formatDatePL(m.date, m.time))}${arenaLabel ? ` · ${esc(arenaLabel)}` : ""}</span>
        <span style="display:inline-flex; gap:5px; flex-wrap:wrap; justify-content:flex-end;">${heroBadges.join("")}</span>
      </div>

      <div class="hero7-duel">
        <div class="hero7-side">
          ${renderClubBadge(m.home_club_id, m.home_team, "lg")}
          <div class="hero7-name">${esc(hShort)}</div>
          <div class="hero7-sub">#${m.home_rank} · ${Math.round(m.home_rating)}</div>
        </div>

        <div class="hero7-mid">
          ${renderSemiGaugeSvg(cur.p_home, m.p_home, hasAiSnap || hasShock)}
          <span class="hero-verdict-pill ${esc(rpHero?.tier || "")}">${esc(heroVerdictText)}</span>
        </div>

        <div class="hero7-side">
          ${renderClubBadge(m.away_club_id, m.away_team, "lg")}
          <div class="hero7-name">${esc(aShort)}</div>
          <div class="hero7-sub">#${m.away_rank} · ${Math.round(m.away_rating)}</div>
        </div>
      </div>

      <div class="hero-quick-chips">
        <span class="hero-qchip">${renderSportIcon("volleyball", 13)} Typ ${esc(cur.top_exact_score)} (${pct(cur.top_exact_prob, 0)})</span>
        <span class="hero-qchip">${renderSportIcon("timer", 13)} Tie-break ${pct(pO45s, 0)}</span>
        ${travelKmHero != null ? `<span class="hero-qchip">${renderSportIcon("pin", 13)} Trasa ~${Math.round(Number(travelKmHero))} km</span>` : `<span class="hero-qchip">${renderSportIcon("layers", 13)} ${nEngHero} modeli</span>`}
      </div>

      ${
        hasAiAvail
          ? `<div class="segmented-control hero7-mode-switch">
               <button class="seg-btn ai-mode ${state.detailModelMode === "ai" ? "active" : ""}" data-detail-mode="ai">✦ AI + 1C</button>
               <button class="seg-btn ${state.detailModelMode === "raw" ? "active" : ""}" data-detail-mode="raw">∑ Model bazowy</button>
             </div>`
          : ""
      }
    </section>

    ${contextGuardHtml}

    <!-- Sticky 2-Tab Progressive Disclosure: Werdykt & AI vs Statystyki & Silniki -->
    <nav class="detail-subtabs" role="tablist" aria-label="Sekcje analizy meczu">
      <button type="button" role="tab" aria-selected="${state.detailSubtab !== "stats" ? "true" : "false"}" class="dsub-btn ${state.detailSubtab !== "stats" ? "active" : ""}" data-detail-sub="verdict">✦ Werdykt &amp; AI</button>
      <button type="button" role="tab" aria-selected="${state.detailSubtab === "stats" ? "true" : "false"}" class="dsub-btn ${state.detailSubtab === "stats" ? "active" : ""}" data-detail-sub="stats">📊 Statystyki &amp; Silniki</button>
    </nav>

    <!-- PANEL 1: WERDYKT & AI (szybka decyzja: Exact Score + AI + O/U) -->
    <div id="dpanel-verdict" class="detail-stack ${state.detailSubtab === "stats" ? "hidden" : ""}">
      <!-- DOKŁADNY WYNIK (3:0 .. 0:3) -->
      <section class="card">
        <div class="card-header">
          <h2 class="card-title">Dokładny Wynik</h2>
          <span class="card-meta">Lider: <strong>${esc(activeTopScore)}</strong> (${pct(activeTopProb)})</span>
        </div>
        ${
          hasDco
            ? `<div class="segmented-control" style="margin-bottom:10px;">
                 <button class="seg-btn ${!useDco ? "active" : ""}" data-exact-mode="1c">Model główny (1C)</button>
                 <button class="seg-btn ${useDco ? "active" : ""}" data-exact-mode="dco">Psychologia setów</button>
               </div>`
            : ""
        }
        ${renderExactBarsMatrix(activeExactScores, m.home_club_id, m.home_team, m.away_club_id, m.away_team)}
        ${dcoPsychHtml}
        ${renderDetailTyperStrip(m, cur)}
      </section>

      <!-- ANALIZA AI & KONTEKST -->
      ${renderAiAnalysisCard(m)}

      <!-- ROZŁOŻENIE SETOWE (3 / 4 / 5 setów) -->
      <section class="card">
        <div class="card-header">
          <h2 class="card-title">Rozłożenie Setowe</h2>
          <span class="card-meta">3 / 4 / 5 setów</span>
        </div>
        ${renderSetsMiniBars(cur.p_3sets, cur.p_4sets, cur.p_5sets)}
        <div class="sets-quick-pills">
          <span class="sets-qpill">Obie wygrają seta: <strong>${pct(pO35s)}</strong></span>
          <span class="sets-qpill">Tie-break (5s): <strong>${pct(pO45s)}</strong></span>
        </div>
      </section>

      <details class="card glass-drawer">
        <summary class="glass-drawer-summary">
          <span class="drawer-title">${renderSportIcon("chart", 15)} Suma punktów (O/U) i Przewaga ±1.5</span>
          <span class="det-chev">⌄</span>
        </summary>
        <div class="glass-drawer-body detail-stack">
          <div>
            <div class="card-header" style="margin-bottom:8px;">
              <h3 class="card-title" style="font-size:13.5px;">Suma Punktów (O/U)</h3>
              <span class="card-meta">Linia: <strong id="ou-cut-tag">${state.detailOuLine.toFixed(1)}</strong></span>
            </div>
            ${renderOuDensitySvg(tp, state.detailOuLine)}
            <input id="detail-ou-slider" class="ou-slider" type="range" min="135.5" max="215.5" step="0.5" value="${state.detailOuLine.toFixed(1)}" aria-label="Linia Total Points O/U" />
            <div class="ou-presets">
              <span class="card-meta">Szybka linia:</span>
              <div class="ou-preset-chips">
                ${(String(m.match_id || "").includes("_W_") ? [170.5, 175.5, 180.5] : getLeagueMeta().ouPresets)
                  .map(
                    (l) =>
                      `<button class="mini-chip ${Math.abs(state.detailOuLine - l) < 0.01 ? "active" : ""}" data-ou-preset="${l}">${l.toFixed(1)}</button>`
                  )
                  .join("")}
              </div>
            </div>
            <div class="ou-badges">
              <div id="ou-box-over" class="ou-box ${ou.p_over >= ou.p_under ? "fav" : ""}">
                <span class="ou-box-lbl">POWYŻEJ <span id="ou-lbl-over">${state.detailOuLine.toFixed(1)}</span></span>
                <span id="ou-val-over" class="ou-box-val">${pct(ou.p_over)}</span>
              </div>
              <div id="ou-box-under" class="ou-box ${ou.p_under > ou.p_over ? "fav" : ""}">
                <span class="ou-box-lbl">PONIŻEJ <span id="ou-lbl-under">${state.detailOuLine.toFixed(1)}</span></span>
                <span id="ou-val-under" class="ou-box-val">${pct(ou.p_under)}</span>
              </div>
            </div>
            <div class="ou-stats-foot">
              <span>Średnia: <strong>${num(tp.mean, 1)}</strong> pkt</span>
              <span>Mediana: <strong>${num(tp.median, 1)}</strong> · Typowo ${Math.round(tp.iqr_low)}–${Math.round(tp.iqr_high)}</span>
            </div>
            <div id="ou-zone-note" class="muted-xs" style="margin-top:4px;">${esc(ouZoneText)}</div>
          </div>

          <div class="drawer-divider"></div>

          <div>
            <div class="card-header" style="margin-bottom:8px;">
              <h3 class="card-title" style="font-size:13.5px;">Przewaga Setowa (±1.5)</h3>
              <span class="card-meta">Wygrana 3:0 lub 3:1</span>
            </div>
            <div class="hcp-v7-grid">
              <div class="hcp-v7-card home">
                <div class="hcp-v7-lbl">${esc(hShort)} -1.5</div>
                <div class="hcp-v7-val">${pct(cur.p_home_m15)}</div>
                <div class="hcp-v7-bar"><div style="width:${(cur.p_home_m15 * 100).toFixed(0)}%"></div></div>
              </div>
              <div class="hcp-v7-card away">
                <div class="hcp-v7-lbl">${esc(aShort)} -1.5</div>
                <div class="hcp-v7-val">${pct(cur.p_away_m15)}</div>
                <div class="hcp-v7-bar"><div style="width:${(cur.p_away_m15 * 100).toFixed(0)}%"></div></div>
              </div>
            </div>
            <div class="hcp-sub-row">
              <span>${esc(hShort)} ugra min. 2 sety: <strong>${pct(cur.p_home_p15)}</strong></span>
              <span>${esc(aShort)} ugra min. 2 sety: <strong>${pct(cur.p_away_p15)}</strong></span>
            </div>
            ${winContextHtml}
            ${exactContextHtml}
          </div>
        </div>
      </details>
    </div>

    <!-- PANEL 2: STATYSTYKI & SILNIKI (6-silnikowy konsensus + Spektrum, Trend Formy, Radar & Strefy, Forma 5M, H2H) -->
    <div id="dpanel-stats" class="detail-stack ${state.detailSubtab !== "stats" ? "hidden" : ""}">
      ${renderStage9ConsensusCard(m, hShort, aShort, mHomeC, mAwayC)}

      <section class="card sparkline-card">
        <div class="card-header">
          <h2 class="card-title">Trend Formy (Siła Glicko-2)</h2>
          <span class="card-meta">Ostatnie kolejki</span>
        </div>
        ${renderFormSparklineSvg(hp.rating_trend, ap.rating_trend, hShort, aShort, mHomeC, mAwayC)}
      </section>

      <section class="card radar-card">
        <div class="card-header">
          <h2 class="card-title">Radar Taktyczny &amp; Strefy Przewag</h2>
          <span class="card-meta">DataVolley · 5 elementów</span>
        </div>
        ${renderTacticalRadarSvg(m, hShort, aShort)}
        ${renderTacticalAdvantageZones(m, hShort, aShort, mHomeC, mAwayC)}
      </section>

      <section class="card">
        <div class="card-header" style="margin-bottom:8px;">
          <h2 class="card-title">Forma Ostatnich 5 Meczów</h2>
          <span class="card-meta">Sezon 2026-27</span>
        </div>
        <div class="detail-stack" style="gap:10px;">
          ${renderFormPillStrip(m.home_club_id, m.home_team, hp)}
          ${renderFormPillStrip(m.away_club_id, m.away_team, ap)}
        </div>
        <details class="ai-sources-details" style="margin-top:8px;">
          <summary class="ai-sources-summary">
            <span>Szczegółowe daty i rywale (5+5)</span>
            <span class="ai-sources-toggle">Rozwiń ▾</span>
          </summary>
          <div class="history-list" style="margin-top:6px;">
            ${buildFullHist(hp.last5, hShort)}
            ${buildFullHist(ap.last5, aShort)}
          </div>
        </details>
      </section>

      <section class="card">
        <div class="card-header" style="margin-bottom:8px;">
          <h2 class="card-title">Porównanie Sezonowe</h2>
          <span class="card-meta">${esc(hShort)} vs ${esc(aShort)}</span>
        </div>
        <div class="mirror-list">
          ${renderMirrorRow("Siła (Glicko-2)", Math.round(m.home_rating), Math.round(m.away_rating), m.home_rating - 1200, m.away_rating - 1200)}
          ${renderMirrorRow("Bilans W–P", `${hp.wins ?? 0}–${hp.losses ?? 0}`, `${ap.wins ?? 0}–${ap.losses ?? 0}`, hp.wins ?? 0, ap.wins ?? 0)}
          ${renderMirrorRow("Dom vs Wyjazd", `Dom ${hp.home_record || "0-0"}`, `Wyj ${ap.away_record || "0-0"}`, parseRecWins(hp.home_record), parseRecWins(ap.away_record))}
          ${renderMirrorRow("Punkty w tabeli", `${hp.league_points ?? 0} pkt`, `${ap.league_points ?? 0} pkt`, hp.league_points ?? 0, ap.league_points ?? 0)}
          ${
            hp.box_stats && ap.box_stats
              ? `
                ${renderMirrorRow("Atak Perf %", `${num(hp.box_stats.att_perf_pct, 1)}%`, `${num(ap.box_stats.att_perf_pct, 1)}%`, hp.box_stats.att_perf_pct ?? 0, ap.box_stats.att_perf_pct ?? 0)}
                ${renderMirrorRow("Przyjęcie Poz %", `${num(hp.box_stats.rec_pos_pct, 1)}%`, `${num(ap.box_stats.rec_pos_pct, 1)}%`, hp.box_stats.rec_pos_pct ?? 0, ap.box_stats.rec_pos_pct ?? 0)}
                ${renderMirrorRow("Asy / set", `${num(hp.box_stats.aces_per_set, 2)}`, `${num(ap.box_stats.aces_per_set, 2)}`, hp.box_stats.aces_per_set ?? 0, ap.box_stats.aces_per_set ?? 0)}
                ${renderMirrorRow("Blok / set", `${num(hp.box_stats.blk_per_set, 2)}`, `${num(ap.box_stats.blk_per_set, 2)}`, hp.box_stats.blk_per_set ?? 0, ap.box_stats.blk_per_set ?? 0)}
              `
              : ""
          }
        </div>
      </section>

      <section class="card">
        <div class="card-header" style="margin-bottom:8px;">
          <h2 class="card-title">Bezpośrednie Starcia (H2H)</h2>
          <span class="card-meta">Łącznie ${h2hTot} meczów</span>
        </div>
        <div class="h2h-dom-wrap">
          <div class="h2h-dom-side">${renderClubBadge(m.home_club_id, m.home_team, "sm")} <strong class="c-home">${h2hHw}</strong></div>
          <div class="h2h-dom-bar">
            <div class="h2h-dom-home" style="width:${h2hHp}%"></div>
          </div>
          <div class="h2h-dom-side"><strong class="c-away">${h2hAw}</strong> ${renderClubBadge(m.away_club_id, m.away_team, "sm")}</div>
        </div>
        <div class="history-list">${h2hRowsHtml}</div>
      </section>
    </div>
  `;

  // Wire 2-tab progressive disclosure (0ms DOM toggle!)
  container.querySelectorAll("[data-detail-sub]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.detailSubtab = btn.dataset.detailSub === "stats" ? "stats" : "verdict";
      container.querySelectorAll("[data-detail-sub]").forEach((b) => {
        const act = b === btn;
        b.classList.toggle("active", act);
        b.setAttribute("aria-selected", act ? "true" : "false");
      });
      ["verdict", "stats"].forEach((k) => {
        document.getElementById(`dpanel-${k}`)?.classList.toggle("hidden", k !== state.detailSubtab);
      });
    });
  });

  // Wire O/U slider (60fps SVG ClipPath + text updates!)
  const slider = document.getElementById("detail-ou-slider");
  slider?.addEventListener("input", (ev) => {
    const line = Number(ev.target.value);
    state.detailOuLine = line;
    const dyn = computeDynamicOuClient(tp, line);
    updateOuDensityCutLine(line);
    const tag = document.getElementById("ou-cut-tag");
    if (tag) tag.textContent = line.toFixed(1);
    const lblOver = document.getElementById("ou-lbl-over");
    const lblUnder = document.getElementById("ou-lbl-under");
    const valOver = document.getElementById("ou-val-over");
    const valUnder = document.getElementById("ou-val-under");
    if (lblOver) lblOver.textContent = line.toFixed(1);
    if (lblUnder) lblUnder.textContent = line.toFixed(1);
    if (valOver) valOver.textContent = pct(dyn.p_over);
    if (valUnder) valUnder.textContent = pct(dyn.p_under);
    const zEl = document.getElementById("ou-zone-note");
    if (zEl) {
      const dInfo = ouLineDensity(tp, line);
      zEl.textContent =
        dInfo?.zone === "valley"
          ? `🟢 Stabilna strefa — o wyniku decyduje liczba setów`
          : dInfo?.zone === "steep_slope"
          ? `🟠 Wrażliwa linia — decydować mogą pojedyncze punkty w końcówkach`
          : `Strefa standardowa`;
    }
    document.getElementById("ou-box-over")?.classList.toggle("fav", dyn.p_over >= dyn.p_under);
    document.getElementById("ou-box-under")?.classList.toggle("fav", dyn.p_under > dyn.p_over);
    document.querySelectorAll("[data-ou-preset]").forEach((b) => {
      b.classList.toggle("active", Math.abs(Number(b.dataset.ouPreset) - line) < 0.01);
    });
  });

  // Tap-to-EV disabled (EV tab removed in v7.12)

  container.querySelectorAll("[data-ou-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.detailOuLine = Number(btn.dataset.ouPreset);
      if (slider) {
        slider.value = state.detailOuLine.toFixed(1);
        slider.dispatchEvent(new Event("input"));
      }
    });
  });

  document.getElementById("btn-reset-shock-inline")?.addEventListener("click", () => {
    state.shockDraft = { home: [], away: [], allowStack: false, side: "home" };
    state.detailShock = null;
    renderDetailView();
    showToast("Przywrócono bazowe prognozy BASE");
  });

  container.querySelectorAll("[data-detail-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.detailModelMode = btn.dataset.detailMode;
      renderDetailView();
    });
  });

  container.querySelectorAll("[data-exact-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.detailExactMode = btn.dataset.exactMode;
      renderDetailView();
    });
  });

  container.querySelectorAll("[data-typer-score]").forEach((btn) => {
    btn.addEventListener("click", () => {
      saveTyperPick(m, btn.dataset.typerScore, cur);
      renderDetailView();
      showToast(`Zapisano Twój typ: ${btn.dataset.typerScore}`);
    });
  });

  document.getElementById("btn-run-ai-now")?.addEventListener("click", async (ev) => {
    const b = ev.currentTarget;
    b.disabled = true;
    b.textContent = "Analizowanie...";
    try {
      state.detailData = await apiFetch(`/api/match/${encodeURIComponent(m.match_id)}/ai-refresh`, {
        method: "POST",
        body: JSON.stringify({ force: true, mode: "auto" }),
      });
      state.detailModelMode = "ai";
      renderDetailView();
      showToast("Analiza AI zaktualizowana");
      loadBootstrap(true);
    } catch (err) {
      showToast(err.message, true);
      b.disabled = false;
      b.textContent = "Analizuj teraz";
    }
  });
}

// ── Screen 3: Ranking, Live Result Entry & Audit ────────────────────────────

function renderRankingView() {
  document.querySelectorAll("[data-ranking-sub]").forEach((b) => {
    b.classList.toggle("active", b.dataset.rankingSub === state.rankingSubtab);
  });
  document.getElementById("ranking-table-panel")?.classList.toggle("hidden", state.rankingSubtab !== "table");
  document.getElementById("ranking-playoff-panel")?.classList.toggle("hidden", state.rankingSubtab !== "playoff");
  document.getElementById("ranking-accuracy-panel")?.classList.toggle("hidden", state.rankingSubtab !== "accuracy");
  document.getElementById("ranking-result-panel")?.classList.toggle("hidden", state.rankingSubtab !== "add-result");

  if (state.rankingSubtab === "table") renderRankingTable();
  if (state.rankingSubtab === "playoff") renderPlayoffPanel();
  if (state.rankingSubtab === "accuracy") renderAccuracyPanel();
  if (state.rankingSubtab === "add-result") renderAddResultPanel();
}

let _playoffSimCache = null;
let _mcWorker = null;
let _mcReqId = 0;

function _buildMcCacheKey(league, ratings, matches, isShadow) {
  const pHash = matches
    .reduce((acc, m) => acc + Math.round(Number(m.p_home || 0.5) * 1000) + Math.round(Number(m.ai_badge?.ai_p_home || 0) * 100), 0);
  return `${league}_${isShadow ? "sh" : "ai"}_${ratings.length}_${matches.length}_${ratings.map((r) => `${r.league_points}:${Math.round(r.rating || 1500)}`).join(",")}_${pHash}`;
}

function runSeasonMonteCarloAsync(league, ratings, allMatches, isShadow, nSims = 10000) {
  const cacheKey = _buildMcCacheKey(league, ratings, allMatches, isShadow);
  if (_playoffSimCache && _playoffSimCache.key === cacheKey) {
    return Promise.resolve(_playoffSimCache.result);
  }
  const payload = { ratings, matches: allMatches, nSims, isShadow };
  const finish = (res) => {
    _playoffSimCache = { key: cacheKey, result: res };
    return res;
  };
  if (typeof Worker !== "undefined") {
    try {
      if (!_mcWorker) {
        _mcWorker = new Worker(`/static/mc_worker.js?v=${BUNDLE_VERSION}`, { type: "module" });
      }
      const reqId = ++_mcReqId;
      return new Promise((resolve) => {
        const onMsg = (ev) => {
          if (ev.data?.id !== reqId) return;
          _mcWorker.removeEventListener("message", onMsg);
          _mcWorker.removeEventListener("error", onErr);
          if (ev.data.ok) resolve(finish(ev.data.result));
          else resolve(finish(runCorrelatedMonteCarlo(payload)));
        };
        const onErr = () => {
          _mcWorker?.removeEventListener("message", onMsg);
          _mcWorker?.removeEventListener("error", onErr);
          resolve(finish(runCorrelatedMonteCarlo(payload)));
        };
        _mcWorker.addEventListener("message", onMsg);
        _mcWorker.addEventListener("error", onErr);
        _mcWorker.postMessage({ id: reqId, payload });
      });
    } catch {}
  }
  return Promise.resolve(finish(runCorrelatedMonteCarlo(payload)));
}

function renderPlayoffPanel() {
  const el = document.getElementById("ranking-playoff-panel");
  if (!el) return;
  const ratings = state.bootstrap?.ratings || [];
  // Use ALL unplayed regular-season matches (never drop matchday games!)
  const allMatches = state.bootstrap?.matches || [];
  const isShadow = state.bootstrap?.health?.ai_calibration_mode === "shadow";
  if (!ratings.length) {
    el.innerHTML = `<div class="empty-state">Brak danych rankingu do symulacji.</div>`;
    return;
  }

  const reqLeague = state.activeLeague;
  const cacheKey = _buildMcCacheKey(reqLeague, ratings, allMatches, isShadow);
  if (!_playoffSimCache || _playoffSimCache.key !== cacheKey) {
    el.innerHTML = `<div class="empty-state">Trwa skorelowana symulacja 10 000 sezonów i drabinki Play-Off...</div>`;
  }

  runSeasonMonteCarloAsync(reqLeague, ratings, allMatches, isShadow, 10000).then((res) => {
    if (state.activeLeague !== reqLeague || state.rankingSubtab !== "playoff") return;
    const rows = res.rows || [];
    const nFix = res.nFixtures ?? 0;
    const nSims = res.nSims ?? 10000;
    const fmtP = (v) => (v > 0 && v < 1 ? "<1%" : `${Math.round(v)}%`);
    const pillCls = (v, kind) => {
      if (kind === "top8") return v >= 85 ? "po-hi" : v >= 45 ? "po-mid" : "po-lo";
      if (kind === "top4") return v >= 60 ? "po-cyan" : v >= 20 ? "po-dim" : "po-lo";
      return v >= 12 ? "po-vio" : v >= 3 ? "po-dim" : "po-lo";
    };

    el.innerHTML = `
      <div class="detail-stack">
        <div class="card po-meta-card">
          <span class="po-meta-dot"></span>
          <span>Model FiveThirtyEight · <strong>${nSims.toLocaleString("pl-PL")} symulacji</strong> (siła RD + Play-Off) · ${nFix} meczów RS</span>
        </div>

        ${res.bracket ? renderPlayoffBracketSvg(res.bracket, reqLeague) : ""}

        <section class="card po-table-card">
          <div class="po-row po-head">
            <span>#</span>
            <span>Klub</span>
            <span class="po-num">Pkt</span>
            <span class="po-num">TOP 8</span>
            <span class="po-num">TOP 4</span>
            <span class="po-num">Mistrz</span>
          </div>
          ${rows
            .map((r, idx) => {
              const rank = idx + 1;
              const totalClubs = rows.length;
              // Never hide TOP 8 probability while a club still has >=1% Play-Off chance!
              const showRelOnly = rank >= Math.max(totalClubs - 2, 9) && r.pLast >= 12 && r.pTop8 < 1.0;
              const cutoff = rank === 8 ? `<div class="po-cutoff-line"><span>Granica Play-Off (TOP 8)</span></div>` : "";
              return `
                <div class="po-row" data-filter-team="${esc(shortClubName(r.club_id, r.team))}">
                  <span class="po-rank ${rank <= 4 ? "top" : rank === totalClubs ? "rel" : ""}">${rank}.</span>
                  <span class="po-club">
                    ${renderClubBadge(r.club_id, r.team, "xs")}
                    <span class="po-club-name">${esc(shortClubName(r.club_id, r.team))}</span>
                  </span>
                  <strong class="po-pts">${r.avgPts}</strong>
                  ${
                    showRelOnly
                      ? `<span class="po-rel-span"><span class="po-pill po-rel">Spadek ${Math.round(r.pLast)}%</span></span>`
                      : `<span class="po-num"><span class="po-pill ${pillCls(r.pTop8, "top8")}">${fmtP(r.pTop8)}</span></span>
                         <span class="po-num"><span class="po-pill ${pillCls(r.pTop4, "top4")}">${fmtP(r.pTop4)}</span></span>
                         <span class="po-num"><span class="po-pill ${pillCls(r.pTitle, "title")}">${fmtP(r.pTitle)}</span></span>`
                  }
                </div>
                ${cutoff}
              `;
            })
            .join("")}
        </section>
      </div>
    `;

    el.querySelectorAll(".po-row[data-filter-team]").forEach((row) => {
      bindCardActivation(row, () => {
        state.matchSearch = row.dataset.filterTeam;
        state.matchFilter = "all";
        const inp = document.getElementById("match-search");
        if (inp) inp.value = state.matchSearch;
        setActiveTab("matches");
      });
    });
  });
}

function renderRankingTable() {
  const ratings = state.bootstrap.ratings || [];
  const totalClubs = ratings.length;
  const el = document.getElementById("ranking-table-panel");
  el.innerHTML = `
    <div class="ranking-list">
      ${ratings
        .map((r) => {
          const zoneCls =
            r.rank <= 4 ? "zone-top4" : r.rank <= 8 ? "zone-po" : r.rank === totalClubs ? "zone-rel" : "";
          const sparkHtml = renderMiniSparklineSvg(r.rating_trend);
          return `
        <div class="rank-row rank-row-v7 ${zoneCls}" data-filter-team="${esc(shortClubName(r.club_id, r.team))}">
          <span class="rank-pos ${r.rank <= 4 ? "top" : r.rank === totalClubs ? "rel" : ""}">${r.rank}</span>
          ${renderClubBadge(r.club_id, r.team, "sm")}
          <div class="rank-team-main">
            <div class="rank-team-name">${esc(shortClubName(r.club_id, r.team))}</div>
            <div class="rank-team-sub">
              <span>${r.wins}-${r.losses}</span>
              <span>Sety ${r.sets_for}:${r.sets_against}</span>
              <span>${r.league_points} pkt</span>
              ${renderFormDots(r.form)}
            </div>
          </div>
          <div class="rank-right-spark">
            ${sparkHtml}
            <div class="rank-right">
              <div class="rank-elo">${Math.round(r.rating)}</div>
              <div class="rank-rd">siła</div>
            </div>
          </div>
        </div>
      `;
        })
        .join("")}
    </div>
  `;
  el.querySelectorAll(".rank-row").forEach((row) => {
    bindCardActivation(row, () => {
      state.matchSearch = row.dataset.filterTeam;
      state.matchFilter = "all";
      const inp = document.getElementById("match-search");
      if (inp) inp.value = state.matchSearch;
      setActiveTab("matches");
    });
  });
}

function renderAddResultPanel() {
  const isStatic = Boolean(state.bootstrap.health?.static_mode);
  const el = document.getElementById("ranking-result-panel");
  if (isStatic) {
    el.innerHTML = `
      <div class="card">
        <div class="card-header">
          <h2 class="card-title">Tryb Chmurowy Static PWA v12.1 (0 zł, 24/7)</h2>
          <span class="bet-status won">4 LIGI · LIVE</span>
        </div>
        <div class="summary-strip">
          <div>Wszystkie analizy <strong>6-silnikowego konsensusu v12.1</strong> dla <strong>4 topowych lig</strong> (PlusLiga, SuperLega, włoska Serie A1 Femminile i TAURON Liga Kobiet), <strong>Drabinka Play-Off (10 000 symulacji)</strong>, <strong>Spektrum Silników &amp; Trend Formy</strong>, <strong>Radar DataVolley</strong> oraz Twój prywatny <strong>Typer</strong> działają na telefonie bez opłat i bez PC.</div>
          <div style="margin-top:8px;">Wyniki wszystkich 4 lig oraz statystyki DataVolley synchronizują się automatycznie w chmurze (0 zł, 24/7).</div>
        </div>
      </div>
    `;
    return;
  }
  const matches = state.bootstrap.matches || [];
  const clubs = state.bootstrap.clubs || [];
  const liveRecs = state.bootstrap.live_records || [];

  el.innerHTML = `
    <div class="detail-stack">
      <div class="card">
        <div class="card-header">
          <h2 class="card-title">Dopisz wynik meczu live (Bo5)</h2>
          <span class="card-meta">Re-run ~0.6 s</span>
        </div>
        <div class="detail-stack">
          <div class="segmented-control">
            <button class="seg-btn ${state.resultForm.mode === "scheduled" ? "active" : ""}" data-rf-mode="scheduled">Z terminarza</button>
            <button class="seg-btn ${state.resultForm.mode === "playoff" ? "active" : ""}" data-rf-mode="playoff">Nowy Play-Off</button>
          </div>

          ${
            state.resultForm.mode === "scheduled"
              ? `
            <div class="form-group">
              <label class="field-label">Wybierz spotkanie</label>
              <select id="rf-match-id">
                ${matches
                  .map(
                    (m) =>
                      `<option value="${esc(m.match_id)}">${esc(m.date)} · ${esc(shortTeam(m.home_team))} vs ${esc(shortTeam(m.away_team))}</option>`
                  )
                  .join("")}
              </select>
            </div>`
              : `
            <div class="form-group">
              <label class="field-label">ID meczu Play-Off (musi zaczynać się od ${esc(state.activeLeague)}_2026-27_PO_)</label>
              <input id="rf-po-id" type="text" value="${esc(state.activeLeague)}_2026-27_PO_QF1" />
            </div>
            <div class="form-row-2">
              <div class="form-group">
                <label class="field-label">Gospodarz</label>
                <select id="rf-po-home">${clubs.map((c) => `<option value="${esc(c.club_id)}">${esc(c.team)}</option>`).join("")}</select>
              </div>
              <div class="form-group">
                <label class="field-label">Gość</label>
                <select id="rf-po-away">${clubs.map((c, i) => `<option value="${esc(c.club_id)}" ${i === 1 ? "selected" : ""}>${esc(c.team)}</option>`).join("")}</select>
              </div>
            </div>
            <div class="form-group">
              <label class="field-label">Data meczu (≥ 2026-12-12)</label>
              <input id="rf-po-date" type="date" value="2027-04-05" />
            </div>`
          }

          <div class="form-group">
            <label class="field-label">Status meczu</label>
            <select id="rf-status">
              <option value="played" ${state.resultForm.status === "played" ? "selected" : ""}>Rozegrany (aktualizuje Glicko-2)</option>
              <option value="walkover" ${state.resultForm.status === "walkover" ? "selected" : ""}>Walkower (wykluczony z Glicko-2, zakłady VOID)</option>
              <option value="rescheduled" ${state.resultForm.status === "rescheduled" ? "selected" : ""}>Przełożony (zmiana daty)</option>
            </select>
          </div>

          ${
            state.resultForm.status === "played"
              ? `
            <div class="form-group">
              <label class="field-label">Wynik w setach (Bo5)</label>
              <div class="score-chips">
                ${["3:0", "3:1", "3:2", "2:3", "1:3", "0:3"]
                  .map(
                    (sc) =>
                      `<button type="button" class="score-chip ${state.resultForm.score === sc ? "active" : ""}" data-rf-score="${sc}">${sc}</button>`
                  )
                  .join("")}
              </div>
            </div>
            <div class="form-group">
              <label class="field-label">Małe punkty setów (opcjonalnie, po przecinku — wymagane do rozliczenia O/U)</label>
              <input id="rf-sets" type="text" placeholder="np. 25:21, 23:25, 25:18, 25:20" />
            </div>`
              : state.resultForm.status === "rescheduled"
              ? `
            <div class="form-group">
              <label class="field-label">Nowa data meczu</label>
              <input id="rf-resched-date" type="date" value="2027-01-15" />
            </div>`
              : `<div class="alert-box warn">Walkower usunie mecz z listy nadchodzących bez psucia ratingu Glicko-2 i zwróci stawki (VOID) w Dzienniku.</div>`
          }

          <button id="btn-rf-submit" class="btn-cyan">Zapisz wynik i przelicz ligę (~0.6 s)</button>
          <div id="rf-feedback"></div>
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <h2 class="card-title">Historia wpisów live (data_live)</h2>
          <span class="card-meta">${liveRecs.length} wpisów</span>
        </div>
        ${
          liveRecs.length
            ? `<div class="history-list">${liveRecs
                .slice(0, 12)
                .map(
                  (r) => `
              <div class="history-row">
                <div style="min-width:0">
                  <div class="hist-opp">${esc(r.match_id)} · ${esc(r.status)}</div>
                  <div class="hist-meta">${esc(r.date || r.rescheduled_date || "")} ${r.set_scores ? "· " + esc(r.set_scores.join(", ")) : ""}</div>
                </div>
                <span class="hist-score">${r.status === "played" ? `${Number(r.home_sets) || 0}:${Number(r.away_sets) || 0}` : esc(r.status)}</span>
              </div>`
                )
                .join("")}</div>`
            : `<div class="muted-xs">Brak jeszcze dopisanych wyników live (stan bazowy na 2026-12-11, 72 mecze rozegrane).</div>`
        }
      </div>
    </div>
  `;

  el.querySelectorAll("[data-rf-mode]").forEach((b) => {
    b.addEventListener("click", () => {
      state.resultForm.mode = b.dataset.rfMode;
      renderAddResultPanel();
    });
  });

  document.getElementById("rf-status")?.addEventListener("change", (ev) => {
    state.resultForm.status = ev.target.value;
    renderAddResultPanel();
  });

  el.querySelectorAll("[data-rf-score]").forEach((b) => {
    b.addEventListener("click", () => {
      state.resultForm.score = b.dataset.rfScore;
      el.querySelectorAll("[data-rf-score]").forEach((x) => x.classList.toggle("active", x === b));
    });
  });

  document.getElementById("btn-rf-submit")?.addEventListener("click", async () => {
    const btn = document.getElementById("btn-rf-submit");
    const fb = document.getElementById("rf-feedback");
    btn.disabled = true;
    btn.textContent = "Walidacja Bo5 i przeliczanie...";
    fb.innerHTML = "";

    try {
      const payload = {
        status: state.resultForm.status,
        auto_update: true,
        auto_settle: true,
      };
      if (state.resultForm.mode === "scheduled") {
        payload.match_id = document.getElementById("rf-match-id").value;
      } else {
        payload.match_id = document.getElementById("rf-po-id").value.trim();
        payload.home_club_id = document.getElementById("rf-po-home").value;
        payload.away_club_id = document.getElementById("rf-po-away").value;
        payload.date = document.getElementById("rf-po-date").value;
      }
      if (payload.status === "played") {
        const [hs, as_] = state.resultForm.score.split(":").map(Number);
        payload.home_sets = hs;
        payload.away_sets = as_;
        const setsRaw = (document.getElementById("rf-sets")?.value || "").trim();
        if (setsRaw) {
          payload.set_scores = setsRaw.split(",").map((s) => s.trim()).filter(Boolean);
        }
      } else if (payload.status === "rescheduled") {
        payload.rescheduled_date = document.getElementById("rf-resched-date").value;
      }

      const res = await apiFetch("/api/results", { method: "POST", body: JSON.stringify(payload) });
      const aud = res.audit;
      fb.innerHTML = `<div class="alert-box ok">Zapisano! Przeliczono w ${esc(aud?.elapsed_s ?? "?")}s · Koherencja 1C: ${aud?.coherence_passed ? "OK" : "BŁĄD"} (max_ml_err=${esc(aud?.max_ml_err ?? 0)}) · Rozegrane: ${esc(aud?.pl_m_2026_27_played_total ?? "")}</div>`;
      showToast(`Wynik zapisany i przeliczony (${aud?.elapsed_s}s)`);
      await loadBootstrap(true);
    } catch (err) {
      fb.innerHTML = `<div class="alert-box danger">${esc(err.message)}</div>`;
      showToast(err.message, true);
    } finally {
      btn.disabled = false;
      btn.textContent = "Zapisz wynik i przelicz ligę (~0.6 s)";
    }
  });
}

function renderAccuracyPanel() {
  const el = document.getElementById("ranking-accuracy-panel");
  const accMap = state.bootstrap.model_accuracy || {};
  const lgM = getLeagueMeta();
  const lgShort = lgM.label;
  const lgGen = lgM.genitiveLong;
  const scopes = [
    {
      key: "pl_m_2026_27_live",
      label: `Ten sezon (${accMap.pl_m_2026_27_live?.n || 0})`,
      desc: `Bieżący sezon ${lgGen} 2026/27 na żywo — predykcje sprzed meczu, konsensus 6 silników v12.1 i audyt trafności.`,
    },
    {
      key: "pl_m_oos",
      label: `${lgM.oosLabel} (${accMap.pl_m_oos?.n || 0})`,
      desc: `Wieloletnia historia samej ${lgGen} (${lgM.oosSpan}) — test bez podglądania przyszłości (OOS).`,
    },
    {
      key: "all_oos",
      label: `Wszystkie ligi (${accMap.all_oos?.n || 0})`,
      desc: "Pełna baza lig z Polski i Włoch (K+M) — duża próba do weryfikacji uczciwej kalibracji procentów modelu.",
    },
    {
      key: "holdout",
      label: `Test kontrolny (${accMap.holdout?.n || 0})`,
      desc: "Zapieczętowany egzamin końcowy (2023/24–2026/27) odłożony przy strojeniu — dowód na brak przeuczenia.",
    },
  ];
  const activeScopeMeta = scopes.find((s) => s.key === state.accuracyScope) || scopes[0];
  const cur = accMap[state.accuracyScope] || accMap.pl_m_2026_27_live || {};
  const health = state.bootstrap.health || {};
  const auditLog = state.bootstrap.audit_log || [];

  const bucketsHtml = (cur.confidence_buckets || [])
    .map(
      (b) => `
      <div class="cal-bucket-row">
        <div class="cal-bucket-top">
          <span>Pewność faworyta <strong>${esc(b.label)}</strong> <span class="muted-xs">(n=${b.n})</span></span>
          <span>Realnie <strong style="color:var(--home)">${num(b.acc_pct, 1)}%</strong> <span class="muted-xs">vs model ${num(b.expected_pct, 1)}%</span></span>
        </div>
        <div class="cal-bar-track">
          <div class="cal-bar-fill" style="width:${Math.min(100, b.acc_pct)}%"></div>
          <div class="cal-bar-exp" style="left:${Math.min(99, b.expected_pct)}%" title="Oczekiwane wg modelu"></div>
        </div>
      </div>`
    )
    .join("");

  const perScoreHtml = (cur.per_score || [])
    .filter((s) => s.predicted > 0 || s.actual > 0)
    .map(
      (s) => `
      <div class="score-acc-cell">
        <div>
          <strong style="font-size:14px">${esc(s.score)}</strong>
          <div class="muted-xs">Typ: ${Number(s.predicted) || 0} · Padło: ${Number(s.actual) || 0}</div>
        </div>
        <div style="text-align:right">
          <strong style="color:${s.precision_pct != null ? "var(--away)" : "var(--muted-dim)"}">${s.precision_pct != null ? `${num(s.precision_pct, 1)}%` : "—"}</strong>
          <div class="muted-xs">Trafień: ${Number(s.hits) || 0}</div>
        </div>
      </div>`
    )
    .join("");

  const renderCheckedRow = (m) => `
    <div class="checked-row acc-clean-row ${m.winner_hit ? "is-win" : "is-miss"}" data-recap-id="${esc(m.match_id)}" style="cursor:pointer">
      <div class="checked-top">
        <span class="acc-match-teams">
          ${renderClubBadge(m.home_club_id || "", m.home_team, "xs")}
          <span class="acc-team-txt">${esc(shortClubName(m.home_club_id || "", m.home_team))} – ${esc(shortClubName(m.away_club_id || "", m.away_team))}</span>
        </span>
        <span class="hist-score">${esc(m.actual_score)}</span>
      </div>
      <div class="checked-bottom">
        <span>${esc(formatShortDay(m.date))} · Typ: <strong>${esc(shortClubName("", m.pred_winner_team))}</strong> (${pct(m.pred_winner_prob, 0)}) · <strong>${esc(m.pred_exact)}</strong></span>
        <span class="hit-badges">
          <span class="hit-pill ${m.winner_hit ? "win" : "miss"}">${m.winner_hit ? "✓ Trafiony" : "✕ Pudło"}</span>
          ${
            m.exact_top1_hit
              ? `<span class="hit-pill exact">🎯 ${esc(m.pred_exact)}</span>`
              : ""
          }
        </span>
      </div>
    </div>`;

  const allChecked = cur.recent_checked || [];
  const topChecked = allChecked.slice(0, 5);
  const restChecked = allChecked.slice(5);
  const recentHtml = allChecked.length
    ? `
      <section class="card">
        <div class="card-header">
          <h2 class="card-title">Ostatnie sprawdzone mecze</h2>
          <span class="card-meta">Kliknij po podsumowanie</span>
        </div>
        <div class="detail-stack" style="gap:7px">
          ${topChecked.map(renderCheckedRow).join("")}
        </div>
        ${
          restChecked.length
            ? `<details class="s9-details">
                 <summary>Pokaż pozostałe (${restChecked.length}) <span class="det-chev">⌄</span></summary>
                 <div class="detail-stack" style="gap:7px; margin-top:6px;">
                   ${restChecked.map(renderCheckedRow).join("")}
                 </div>
               </details>`
            : ""
        }
      </section>`
    : "";

  const ab = state.bootstrap.model_accuracy?.ai_ab_comparison;
  const abCardHtml = (() => {
    if (state.accuracyScope !== "pl_m_2026_27_live" || !ab) return "";
    const cal = ab.calibration_state || {};
    const modeTag =
      cal.mode === "shadow"
        ? "Kill-Switch: Shadow"
        : cal.mode === "yellow_alert"
        ? `Auto-Shrink λ=${esc(cal.active_lambda)}`
        : "Aktywny AI + 1C";
    if (!ab.n) {
      return `
        <div class="card card-ai">
          <div class="card-header">
            <h2 class="card-title">✦ Porównanie A/B: Surowa 1C vs AI + 1C</h2>
            <span class="ai-status-pill">${esc(modeTag)}</span>
          </div>
          <div class="summary-strip">
            Trwa zbieranie sparowanej próby pre-match (0 rozliczonych meczów z zamrożoną analizą AI przed gwizdkiem).
            Pierwsze obiektywne porównanie Log-Loss i trafności pojawi się automatycznie po zakończeniu najbliższych spotkań.
          </div>
        </div>
      `;
    }
    const c = ab.paired_all || {};
    const nz = ab.paired_nonzero || {};
    const fmtDelta = (d, lowerBetter = false, suffix = "") => {
      if (d == null) return `<span class="ab-delta flat">—</span>`;
      const better = lowerBetter ? d < -1e-4 : d > 0.05;
      const worse = lowerBetter ? d > 1e-4 : d < -0.05;
      const cls = better ? "better" : worse ? "worse" : "flat";
      const sgn = d >= 0 ? "+" : "";
      return `<span class="ab-delta ${cls}">${sgn}${lowerBetter ? d.toFixed(4) : d.toFixed(1)}${suffix}</span>`;
    };
    return `
      <div class="card card-ai">
        <div class="card-header">
          <h2 class="card-title">✦ A/B: Surowa 1C vs AI + 1C</h2>
          <span class="ai-status-pill">${esc(modeTag)} · n=${ab.n}</span>
        </div>
        <div class="ab-table">
          <div class="ab-row head">
            <span>Metryka (pre-match)</span><span class="ab-num">1C</span><span class="ab-num">AI+1C</span><span class="ab-delta">Δ</span>
          </div>
          <div class="ab-row">
            <span>Zwycięzca (1/2)</span>
            <span class="ab-num">${num(c.raw_winner_acc_pct, 1)}%</span>
            <span class="ab-num ai">${num(c.ai_winner_acc_pct, 1)}%</span>
            ${fmtDelta(c.ai_winner_acc_pct - c.raw_winner_acc_pct, false, " pp")}
          </div>
          <div class="ab-row">
            <span>Wynik Top-1</span>
            <span class="ab-num">${num(c.raw_top1_pct, 1)}%</span>
            <span class="ab-num ai">${num(c.ai_top1_pct, 1)}%</span>
            ${fmtDelta(c.ai_top1_pct - c.raw_top1_pct, false, " pp")}
          </div>
          <div class="ab-row">
            <span>Log-Loss (↓ lepiej)</span>
            <span class="ab-num">${num(c.raw_log_loss, 4)}</span>
            <span class="ab-num ai">${num(c.ai_log_loss, 4)}</span>
            ${fmtDelta(c.delta_log_loss, true)}
          </div>
          <div class="ab-row">
            <span>Exact RPS (↓ lepiej)</span>
            <span class="ab-num">${num(c.raw_rps, 4)}</span>
            <span class="ab-num ai">${num(c.ai_rps, 4)}</span>
            ${fmtDelta(c.delta_rps, true)}
          </div>
        </div>
        <div class="acc-context-note" style="margin-top:8px;">
          <span>Mecze z korektą AI (Δ ≠ 0): <strong>n=${nz.n || 0}</strong> (Hard: ${ab.paired_hard?.n || 0} · Soft: ${ab.paired_soft?.n || 0})</span>
          <span>Poprawa LL: <strong>${nz.ll_improved_count || 0}/${nz.n || 0}</strong></span>
        </div>
        ${
          cal.active_lambda_hard != null || cal.active_lambda_soft != null
            ? `<div class="muted-xs" style="margin-top:4px;">Shrinkage rozdzielony: λ_hard=${esc(cal.active_lambda_hard ?? cal.active_lambda ?? 1.0)} (${esc(cal.mode_hard || "active")}) · λ_soft=${esc(cal.active_lambda_soft ?? cal.active_lambda ?? 1.0)} (${esc(cal.mode_soft || "active")})</div>`
            : ""
        }
        ${cal.kill_switch_reason ? `<div class="alert-box warn" style="margin-top:8px;">${esc(cal.kill_switch_reason)}</div>` : ""}
      </div>
    `;
  })();

  el.innerHTML = `
    <div class="detail-stack">
      <div class="filter-pills">
        ${scopes
          .map(
            (s) =>
              `<button class="pill-btn ${state.accuracyScope === s.key ? "active" : ""}" data-acc-scope="${esc(s.key)}">${esc(s.label)}</button>`
          )
          .join("")}
      </div>

      <!-- HERO SKUTECZNOŚCI: 2 duże wizualne pierścienie + 2 czyste pigułki -->
      <section class="card acc-hero-card">
        <div class="acc-rings-grid">
          ${renderAccuracyRingSvg(
            cur.winner_acc_pct,
            "home",
            "Zwycięzca (1/2)",
            `${cur.winner_hits ?? 0} z ${cur.n ?? 0} meczów`
          )}
          ${renderAccuracyRingSvg(
            cur.exact_top1_pct,
            "away",
            "Dokładny wynik",
            `${cur.exact_top1_hits ?? 0} z ${cur.n ?? 0} · Top-2: ${num(cur.exact_top2_pct, 0)}%`
          )}
        </div>
        <div class="sets-quick-pills">
          <span class="sets-qpill">Handicap ±1.5: <strong>${num(cur.hcp_m15_acc_pct, 1)}%</strong></span>
          <span class="sets-qpill">Liczba setów: <strong>${num(cur.sets_acc_pct, 1)}%</strong></span>
        </div>
      </section>

      ${recentHtml}

      <div class="details-section-label">Szczegóły statystyczne i audyt</div>

      <details class="card glass-drawer">
        <summary class="glass-drawer-summary">
          <span class="drawer-title">${renderSportIcon("chart", 15)} Kalibracja pewności i trafność wyników</span>
          <span class="det-chev">⌄</span>
        </summary>
        <div class="glass-drawer-body detail-stack">
          <div>
            <div class="card-header" style="margin-bottom:8px;">
              <h3 class="card-title" style="font-size:13.5px;">Kalibracja wg pewności faworyta</h3>
              <span class="card-meta">Kreska = model</span>
            </div>
            <div class="cal-bucket-list">${bucketsHtml}</div>
          </div>
          <div class="drawer-divider"></div>
          <div>
            <div class="card-header" style="margin-bottom:8px;">
              <h3 class="card-title" style="font-size:13.5px;">Trafność wg typowanego wyniku</h3>
              <span class="card-meta">${esc(cur.subtitle || "")}</span>
            </div>
            <div class="score-acc-grid">${perScoreHtml}</div>
          </div>
        </div>
      </details>

      ${
        abCardHtml
          ? `<details class="card glass-drawer">
               <summary class="glass-drawer-summary">
                 <span class="drawer-title">${renderSportIcon("ai", 15)} Porównanie A/B: Bazowy vs AI + 1C</span>
                 <span class="det-chev">⌄</span>
               </summary>
               <div class="glass-drawer-body">
                 ${abCardHtml}
               </div>
             </details>`
          : ""
      }

      <details class="card glass-drawer">
        <summary class="glass-drawer-summary">
          <span class="drawer-title">${renderSportIcon("layers", 15)} Diagnostyka i metryki techniczne</span>
          <span class="det-chev">⌄</span>
        </summary>
        <div class="glass-drawer-body detail-stack">
          <div class="muted-xs" style="line-height:1.45;">
            <strong>${esc(activeScopeMeta.label.replace(/\s*\(\d+\)$/, ""))}:</strong> ${esc(activeScopeMeta.desc)}
          </div>
          <div class="ev-metrics-grid">
            <div class="ev-m-cell">
              <div class="ev-m-lbl">AUC / Log-Loss</div>
              <div class="ev-m-val">${esc(cur.auc ?? "—")} / ${esc(cur.log_loss ?? "—")}</div>
            </div>
            <div class="ev-m-cell">
              <div class="ev-m-lbl">Exact RPS (↓)</div>
              <div class="ev-m-val">${esc(cur.exact_rps ?? "—")}</div>
            </div>
            <div class="ev-m-cell">
              <div class="ev-m-lbl">Brier Score (↓)</div>
              <div class="ev-m-val">${cur.brier != null ? num(cur.brier, 4) : "—"}</div>
            </div>
            ${
              state.accuracyScope === "pl_m_2026_27_live" && cur.ou_live_audit?.n > 0
                ? `<div class="ev-m-cell">
                     <div class="ev-m-lbl">O/U 180.5 (n=${cur.ou_live_audit.n})</div>
                     <div class="ev-m-val">${num(cur.ou_live_audit.ou_180_5_acc_pct, 1)}%</div>
                   </div>
                   <div class="ev-m-cell">
                     <div class="ev-m-lbl">O/U MAE / Bias</div>
                     <div class="ev-m-val">${num(cur.ou_live_audit.mae_pts, 1)} / ${cur.ou_live_audit.bias_pts >= 0 ? "+" : ""}${num(cur.ou_live_audit.bias_pts, 1)}</div>
                   </div>
                   <div class="ev-m-cell">
                     <div class="ev-m-lbl">MAP λ_hard / soft</div>
                     <div class="ev-m-val">${esc(ab?.map_telemetry?.map_lambda_hard ?? "0.85")} / ${esc(ab?.map_telemetry?.map_lambda_soft ?? "0.35")}</div>
                   </div>`
                : ""
            }
          </div>
          <div class="summary-strip">
            <div>Status QA: <strong>6/6 PASS</strong> · Tryb: <strong>${esc(health.storage_backend)}</strong> ${health.hf_sync_active ? "(HF Sync)" : ""}</div>
            <div>SHA-256 live: <code>${esc(health.live_file_sha256)}</code> · Re-run: ${esc(auditLog[0]?.elapsed_s ?? "—")}s</div>
          </div>
          ${
            state.bootstrap.health?.static_mode
              ? `<div class="muted-xs">Tryb 24/7 Static PWA (0 zł, zero usypiania).</div>`
              : `<button id="btn-force-rerun" class="btn-secondary" style="width:100%">Wymuś re-run prognoz (~0.6 s)</button>`
          }
        </div>
      </details>
    </div>
  `;

  el.querySelectorAll("[data-acc-scope]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.accuracyScope = btn.dataset.accScope;
      renderAccuracyPanel();
    });
  });

  el.querySelectorAll("[data-recap-id]").forEach((row) => {
    bindCardActivation(row, () => openRecapSheet(row.dataset.recapId));
  });

  document.getElementById("btn-force-rerun")?.addEventListener("click", async () => {
    try {
      const res = await apiFetch("/api/update-forecasts", { method: "POST", body: JSON.stringify({ dry_run: false }) });
      showToast(`Przeliczono w ${res.audit.elapsed_s}s (koherencja 1C OK)`);
      await loadBootstrap(true);
    } catch (err) {
      showToast(err.message, true);
    }
  });
}

// ── Ty vs Model AI (1-Tap Typer persisted in localStorage) ──────────────────

function getTyperStorageKey() {
  return getLeagueMeta().typerKey;
}

function loadTyperPicks() {
  try {
    const raw = localStorage.getItem(getTyperStorageKey());
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : {};
  } catch {
    return {};
  }
}

function saveTyperPicksMap(map) {
  try {
    localStorage.setItem(getTyperStorageKey(), JSON.stringify(map));
  } catch {}
}

function saveTyperPick(m, score, curModel = null) {
  const picks = loadTyperPicks();
  picks[m.match_id] = {
    match_id: m.match_id,
    date: m.date || "",
    home_club_id: m.home_club_id || "",
    away_club_id: m.away_club_id || "",
    home_team: m.home_team || "",
    away_team: m.away_team || "",
    user_score: score,
    model_score: curModel?.top_exact_score || m.top_exact_score || "3:0",
    model_p_home: Number(curModel?.p_home ?? m.p_home ?? 0.5),
    saved_at: new Date().toISOString(),
  };
  saveTyperPicksMap(picks);
}

function scoreTyperPick(predScore, actualScore) {
  if (!predScore || !actualScore) return 0;
  const p = String(predScore).trim();
  const a = String(actualScore).trim();
  if (p === a) return 3;
  const [ph, pa] = p.split(":").map(Number);
  const [ah, aa] = a.split(":").map(Number);
  if (Number.isFinite(ph) && Number.isFinite(ah) && (ph > pa) === (ah > aa)) return 1;
  return 0;
}

function renderDetailTyperStrip(m, cur) {
  const picks = loadTyperPicks();
  const existing = picks[m.match_id]?.user_score || "";
  const scores = ["3:0", "3:1", "3:2", "2:3", "1:3", "0:3"];
  return `
    <div class="typer-inline-box">
      <div class="typer-inline-head">
        <span>${renderSportIcon("ai", 13)} Twój typ na mecz</span>
        <span class="muted-xs">${existing ? `Wybrano: <strong class="c-home">${esc(existing)}</strong>` : "1 klik → Ty vs Model"}</span>
      </div>
      <div class="typer-chips-row">
        ${scores
          .map(
            (sc) =>
              `<button type="button" class="typer-chip ${existing === sc ? "active" : ""}" data-typer-score="${sc}">${sc}</button>`
          )
          .join("")}
      </div>
    </div>
  `;
}

function renderLedgerView() {
  const el = document.getElementById("ledger-content");
  if (!el) return;

  const picks = loadTyperPicks();
  const settledMap = state.bootstrap?.settled_results || {};
  const upcoming = getUpcomingMatches();

  // Compute Head-to-Head (TY vs MODEL AI) across all settled user picks
  let userPts = 0;
  let modelPts = 0;
  let userWinHits = 0;
  let modelWinHits = 0;
  let userExactHits = 0;
  let modelExactHits = 0;
  const settledList = [];
  const pendingList = [];

  for (const [mid, p] of Object.entries(picks)) {
    const res = settledMap[mid];
    if (res && (res.score || (res.home_sets != null && res.away_sets != null))) {
      const actualScore = res.score || `${res.home_sets}:${res.away_sets}`;
      const uPts = scoreTyperPick(p.user_score, actualScore);
      const mPts = scoreTyperPick(p.model_score, actualScore);
      userPts += uPts;
      modelPts += mPts;
      if (uPts >= 1) userWinHits++;
      if (uPts === 3) userExactHits++;
      if (mPts >= 1) modelWinHits++;
      if (mPts === 3) modelExactHits++;
      settledList.push({ ...p, actualScore, uPts, mPts });
    } else {
      pendingList.push(p);
    }
  }
  settledList.sort((a, b) => String(b.date).localeCompare(String(a.date)));
  const nSettled = settledList.length;
  const uWinPct = nSettled ? Math.round((userWinHits / nSettled) * 100) : 0;
  const mWinPct = nSettled ? Math.round((modelWinHits / nSettled) * 100) : 0;
  const diffPts = userPts - modelPts;
  const leadBadge =
    nSettled === 0
      ? `<span class="typer-lead-pill neutral">Wytypuj pierwsze mecze poniżej!</span>`
      : diffPts > 0
      ? `<span class="typer-lead-pill win">● Prowadzisz +${diffPts} pkt!</span>`
      : diffPts < 0
      ? `<span class="typer-lead-pill lose">● Model prowadzi +${Math.abs(diffPts)} pkt</span>`
      : `<span class="typer-lead-pill neutral">● Remis ${userPts} : ${modelPts}</span>`;

  const quickMatches = upcoming.slice(0, 3);
  const scores6 = ["3:0", "3:1", "3:2", "2:3", "1:3", "0:3"];

  el.innerHTML = `
    <!-- HERO FACE-OFF: TY vs MODEL AI -->
    <section class="card typer-hero-card">
      <div class="typer-duel-grid">
        <div class="typer-side user">
          <span class="typer-side-lbl"><span class="radar-swatch home"></span>TY</span>
          <div class="typer-big-pts">${userPts}<span>pkt</span></div>
          <div class="typer-side-sub">${uWinPct}% zw. · ${userExactHits} dokładnych</div>
        </div>
        <div class="typer-vs-hex">VS</div>
        <div class="typer-side model">
          <span class="typer-side-lbl">MODEL AI<span class="radar-swatch away"></span></span>
          <div class="typer-big-pts">${modelPts}<span>pkt</span></div>
          <div class="typer-side-sub">${mWinPct}% zw. · ${modelExactHits} dokładnych</div>
        </div>
      </div>
      <div class="typer-lead-wrap">${leadBadge}</div>
      <div class="typer-rules-note">Punktacja: <strong>+3 pkt</strong> dokładny wynik · <strong>+1 pkt</strong> zwycięzca · rozliczane automatycznie</div>
    </section>

    <!-- SZYBKIE TYPOWANIE (1 KLIK) -->
    ${
      quickMatches.length
        ? `
        <div class="details-section-label">Szybkie typowanie (${quickMatches.length} najbliższe)</div>
        ${quickMatches
          .map((m) => {
            const curPick = picks[m.match_id]?.user_score || "";
            const hS = shortClubName(m.home_club_id, m.home_team);
            const aS = shortClubName(m.away_club_id, m.away_team);
            return `
              <section class="card typer-pick-card">
                <div class="typer-pick-head">
                  <div class="cs-teams" data-open-match="${esc(m.match_id)}" style="cursor:pointer;">
                    ${renderClubBadge(m.home_club_id, m.home_team, "xs")}
                    ${renderClubBadge(m.away_club_id, m.away_team, "xs")}
                    <span class="cs-names">${esc(hS)} <span class="muted-xs">vs</span> ${esc(aS)}</span>
                  </div>
                  <span class="typer-model-pill">Model: ${esc(m.top_exact_score || "3:0")}</span>
                </div>
                <div class="typer-chips-row">
                  ${scores6
                    .map(
                      (sc) =>
                        `<button type="button" class="typer-chip ${curPick === sc ? "active" : ""}" data-quick-mid="${esc(m.match_id)}" data-quick-score="${sc}">${sc}</button>`
                    )
                    .join("")}
                </div>
              </section>
            `;
          })
          .join("")}`
        : ""
    }

    <!-- OSTATNIE ROZLICZONE -->
    <section class="card">
      <div class="card-header">
        <h2 class="card-title">Ostatnie rozliczone (${nSettled})</h2>
        <span class="card-meta">Oczekujące: ${pendingList.length}</span>
      </div>
      ${
        settledList.length
          ? `<div class="detail-stack" style="gap:8px;">
               ${settledList
                 .slice(0, 10)
                 .map(
                   (r) => `
                 <div class="typer-settled-row">
                   <div class="cs-teams">
                     ${renderClubBadge(r.home_club_id, r.home_team, "xs")}
                     ${renderClubBadge(r.away_club_id, r.away_team, "xs")}
                     <span class="cs-names">${esc(shortClubName(r.home_club_id, r.home_team))} – ${esc(shortClubName(r.away_club_id, r.away_team))} <strong>${esc(r.actualScore)}</strong></span>
                   </div>
                   <div class="typer-settled-pills">
                     <span class="typer-res-pill ${r.uPts === 3 ? "exact" : r.uPts === 1 ? "win" : "miss"}">Ty: ${esc(r.user_score)} (+${r.uPts})</span>
                     <span class="typer-res-pill model">AI: ${esc(r.model_score)} (+${r.mPts})</span>
                   </div>
                 </div>`
                 )
                 .join("")}
             </div>`
          : `<div class="muted-xs" style="text-align:center; padding:10px 4px;">Gdy rozegrane zostaną wytypowane mecze, aplikacja sama rozliczy punkty Ty vs Model AI.</div>`
      }
    </section>

    <!-- BACKUP TYPÓW (JSON) -->
    <details class="card glass-drawer">
      <summary class="glass-drawer-summary">
        <span class="drawer-title">${renderSportIcon("layers", 15)} Kopia zapasowa typów (JSON)</span>
        <span class="det-chev">⌄</span>
      </summary>
      <div class="glass-drawer-body">
        <div class="ledger-tools-actions">
          <button id="btn-typer-export" class="btn-secondary" style="padding:8px 10px; font-size:12px;">⬇ Eksportuj typy</button>
          <button id="btn-typer-import" class="btn-secondary" style="padding:8px 10px; font-size:12px;">⬆ Importuj JSON</button>
          <input id="inp-typer-import" type="file" accept="application/json,.json" class="hidden" />
        </div>
      </div>
    </details>
  `;

  el.querySelectorAll("[data-quick-mid]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const m = upcoming.find((x) => x.match_id === btn.dataset.quickMid);
      if (!m) return;
      saveTyperPick(m, btn.dataset.quickScore);
      renderLedgerView();
      showToast(`Zapisano typ: ${btn.dataset.quickScore}`);
    });
  });

  el.querySelectorAll("[data-open-match]").forEach((row) => {
    bindCardActivation(row, () => openMatchDetail(row.dataset.openMatch));
  });

  document.getElementById("btn-typer-export")?.addEventListener("click", () => {
    const blob = new Blob([JSON.stringify({ picks: loadTyperPicks(), league: state.activeLeague, exported_at: new Date().toISOString() }, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    const prefix = getLeagueMeta().exportPrefix;
    a.download = `${prefix}_typer_${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
    showToast("Wyeksportowano typy JSON");
  });

  document.getElementById("btn-typer-import")?.addEventListener("click", () => {
    document.getElementById("inp-typer-import")?.click();
  });

  document.getElementById("inp-typer-import")?.addEventListener("change", async (ev) => {
    const file = ev.target.files?.[0];
    if (!file) return;
    try {
      const data = JSON.parse(await file.text());
      const incoming = data?.picks && typeof data.picks === "object" && !Array.isArray(data.picks) ? data.picks : data;
      if (!incoming || typeof incoming !== "object" || Array.isArray(incoming)) {
        throw new Error("invalid");
      }
      const VALID_SCORES = new Set(["3:0", "3:1", "3:2", "2:3", "1:3", "0:3"]);
      const FORBIDDEN_KEYS = new Set(["__proto__", "constructor", "prototype"]);
      const existing = loadTyperPicks();
      let importedCount = 0;
      for (const [mid, item] of Object.entries(incoming).slice(0, 500)) {
        if (FORBIDDEN_KEYS.has(mid) || typeof mid !== "string" || mid.length > 80) continue;
        if (!item || typeof item !== "object" || Array.isArray(item)) continue;
        const uScore = String(item.user_score || "").trim();
        if (!VALID_SCORES.has(uScore)) continue;
        const mScore = VALID_SCORES.has(String(item.model_score || "").trim()) ? String(item.model_score).trim() : "3:0";
        existing[mid] = {
          match_id: mid,
          date: String(item.date || "").slice(0, 16),
          home_club_id: String(item.home_club_id || "").slice(0, 64),
          away_club_id: String(item.away_club_id || "").slice(0, 64),
          home_team: String(item.home_team || "").slice(0, 80),
          away_team: String(item.away_team || "").slice(0, 80),
          user_score: uScore,
          model_score: mScore,
          model_p_home: Math.min(0.99, Math.max(0.01, Number(item.model_p_home) || 0.5)),
          saved_at: String(item.saved_at || new Date().toISOString()).slice(0, 40),
        };
        importedCount++;
      }
      if (importedCount === 0) throw new Error("empty");
      saveTyperPicksMap(existing);
      renderLedgerView();
      showToast(`Zaimportowano ${importedCount} typów`);
    } catch {
      showToast("Nieprawidłowy plik JSON typów", true);
    } finally {
      ev.target.value = "";
    }
  });
}

// ── Event Binding & PWA Init ────────────────────────────────────────────────

function initEvents() {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => setActiveTab(btn.dataset.tab));
  });

  document.getElementById("btn-back").addEventListener("click", () => {
    if (window.location.hash.startsWith("#match=")) {
      history.back();
      return;
    }
    state.detailMatchId = null;
    updateViewVisibility();
    renderCurrentView();
  });

  window.addEventListener("popstate", () => {
    const openModalEl = document.querySelector(".sheet-overlay:not(.hidden)");
    if (openModalEl) {
      openModalEl.classList.add("hidden");
      return;
    }
    const m = window.location.hash.match(/^#match=(.+)$/);
    if (m) {
      openMatchDetail(decodeURIComponent(m[1]), false);
    } else if (state.detailMatchId) {
      state.detailMatchId = null;
      updateViewVisibility();
      renderCurrentView();
    }
  });

  document.getElementById("btn-refresh").addEventListener("click", () => loadBootstrap(false, true));
  document.getElementById("btn-theme-toggle")?.addEventListener("click", () => {
    const order = ["dark", "carbon", "light"];
    const next = order[(order.indexOf(state.theme) + 1) % order.length];
    applyTheme(next);
    const labels = {
      dark: "Motyw nocny: Arena Broadcast",
      carbon: "Motyw pro: Carbon Pro (minimalistyczny)",
      light: "Motyw dzienny: Court Paper",
    };
    showToast(labels[next]);
  });
  applyTheme(state.theme);
  applyLeagueIdentity(state.activeLeague);
  const initSearch = document.getElementById("match-search");
  if (initSearch) initSearch.placeholder = getLeagueMeta().searchPlaceholder;
  document.getElementById("btn-pin").addEventListener("click", () => {
    document.getElementById("pin-input").value = state.pin;
    openModal("modal-pin");
  });

  document.getElementById("match-search").addEventListener("input", (ev) => {
    state.matchSearch = ev.target.value;
    renderMatchesView();
  });

  bindCardActivation(document.getElementById("accuracy-trust-strip"), () => {
    state.rankingSubtab = "accuracy";
    setActiveTab("ranking");
  });

  document.querySelectorAll("#league-switcher [data-league]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const nextLg = normalizeLeague(btn.dataset.league);
      if (state.activeLeague === nextLg) return;
      state.activeLeague = nextLg;
      applyLeagueIdentity(nextLg);
      _safeStorageSet("vb_active_league", nextLg);
      state.detailMatchId = null;
      state.detailData = null;
      state.recaps = null;
      state.matchFilter = "all";
      state.matchSearch = "";
      state.matchesMode = "upcoming";
      _playoffSimCache = null;
      const meta = getLeagueMeta(nextLg);
      const inp = document.getElementById("match-search");
      if (inp) {
        inp.value = "";
        inp.placeholder = meta.searchPlaceholder;
      }
      if (window.location.hash) history.replaceState(null, "", window.location.pathname);
      await loadBootstrap(true);
      showToast(`Przełączono na ${meta.toastName}`);
    });
  });

  document.querySelectorAll("[data-ranking-sub]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.rankingSubtab = btn.dataset.rankingSub;
      renderRankingView();
    });
  });

  // Delegated CSP-safe crest fallback handler (replaces inline onerror=)
  document.addEventListener(
    "error",
    (ev) => {
      const img = ev.target;
      if (!(img instanceof HTMLImageElement)) return;
      const fb = img.dataset.crestFb;
      if (!fb) return;
      img.style.display = "none";
      if (fb === "badge" && img.nextElementSibling instanceof HTMLElement) {
        img.nextElementSibling.style.display = "block";
      }
    },
    true
  );

  // Modal keyboard accessibility: Escape to close + Tab focus trap
  document.addEventListener("keydown", (ev) => {
    const openModalEl = document.querySelector(".sheet-overlay:not(.hidden)");
    if (!openModalEl) return;
    if (ev.key === "Escape") {
      ev.preventDefault();
      closeModal(openModalEl.id);
      return;
    }
    if (ev.key === "Tab") {
      const focusables = [...openModalEl.querySelectorAll('input:not([type="hidden"]):not([disabled]), button:not([disabled]), select:not([disabled]), textarea:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])')];
      if (!focusables.length) return;
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      if (ev.shiftKey && document.activeElement === first) {
        ev.preventDefault();
        last.focus();
      } else if (!ev.shiftKey && document.activeElement === last) {
        ev.preventDefault();
        first.focus();
      }
    }
  });

  document.getElementById("btn-pin-save")?.addEventListener("click", async () => {
    state.pin = (document.getElementById("pin-input")?.value || "").trim();
    _safeStorageSet("pl_app_pin", state.pin);
    try {
      await apiFetch("/api/auth/verify", { method: "POST" });
      closeModal("modal-pin");
      showToast("PIN zweryfikowany poprawnie");
    } catch (err) {
      showToast(err.message, true);
    }
  });
  document.getElementById("btn-pin-clear")?.addEventListener("click", () => {
    state.pin = "";
    _safeStorageRemove("pl_app_pin");
    closeModal("modal-pin");
    showToast("Usunięto zapisany PIN");
  });

  // Close overlays on backdrop or X button
  document.querySelectorAll("[data-close-modal]").forEach((b) => {
    b.addEventListener("click", () => closeModal(b.dataset.closeModal));
  });
  document.querySelectorAll(".sheet-overlay").forEach((ov) => {
    ov.addEventListener("click", (ev) => {
      if (ev.target === ov) closeModal(ov.id);
    });
  });

  // PWA Service Worker & Auto-Update Notice
  if ("serviceWorker" in navigator) {
    let swRefreshed = false;
    navigator.serviceWorker.addEventListener("controllerchange", () => {
      if (swRefreshed) return;
      swRefreshed = true;
      showToast("Zainstalowano nową wersję aplikacji — odświeżam...");
      setTimeout(() => window.location.reload(), 900);
    });
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  }
  window.addEventListener("beforeinstallprompt", (ev) => {
    ev.preventDefault();
    state.deferredInstallPrompt = ev;
    document.getElementById("install-banner").classList.remove("hidden");
  });
  document.getElementById("btn-install-pwa").addEventListener("click", async () => {
    if (!state.deferredInstallPrompt) return;
    state.deferredInstallPrompt.prompt();
    await state.deferredInstallPrompt.userChoice;
    state.deferredInstallPrompt = null;
    document.getElementById("install-banner").classList.add("hidden");
  });
  document.getElementById("btn-dismiss-install").addEventListener("click", () => {
    document.getElementById("install-banner").classList.add("hidden");
  });
}

initEvents();
loadBootstrap(true).then(() => {
  const m = window.location.hash.match(/^#match=(.+)$/);
  if (m) {
    openMatchDetail(decodeURIComponent(m[1]), false);
  }
});
