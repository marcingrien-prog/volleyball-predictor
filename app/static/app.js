/* ==========================================================================
   PlusLiga Stage 3 — Mobile-First PWA Logic (Wersja 1: OLED Night Stadium)
   Zero build step, zero external CDNs, 100% wired to FastAPI Stage 3 engine.
   ========================================================================== */

import {
  StaticVolleyballEngine,
  AKO_PROMO_PRESETS,
  minPlayableOdds,
  holdAnomalyOdds,
  ouLineDensity,
} from "./static_engine.js?v=9.0";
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
} from "./ui_components.js?v=9.0";

const BUNDLE_VERSION = "9.0";
let staticEngine = null;
const staticEnginesByLeague = { PL_M: null, IT_M: null };

function _loadSavedTaxRate() {
  try {
    const raw = localStorage.getItem("pl_tax_rate");
    if (raw !== null) {
      const v = Number(raw);
      if (Number.isFinite(v) && v >= 0 && v < 0.5) return v;
    }
  } catch {}
  return 0.12;
}

function _loadAutoBankrollFlag() {
  try {
    const raw = localStorage.getItem("pl_auto_bankroll");
    return raw === null ? true : raw === "1";
  } catch {
    return true;
  }
}

function _safeStorageGet(key, fallback = "") {
  try {
    const v = localStorage.getItem(key);
    return v !== null ? v : fallback;
  } catch {
    return fallback;
  }
}

function _loadSavedBankroll() {
  const v = Number(_safeStorageGet("pl_bankroll", "100"));
  return Number.isFinite(v) && v > 0 ? v : 100;
}

const state = {
  bootstrap: null,
  activeLeague: _safeStorageGet("vb_active_league", "PL_M") === "IT_M" ? "IT_M" : "PL_M",
  theme: _safeStorageGet("pl_theme", "dark") || "dark", // dark (Arena Broadcast) | light (Court Paper Editorial)
  activeTab: "matches", // matches | ranking | ev | ledger
  detailMatchId: null,
  detailData: null,
  detailModelMode: "ai", // ai | raw
  detailExactMode: "1c", // 1c | dco
  detailSubtab: "overview", // overview | scores | form
  detailHistoryTab: "home", // home | away | h2h
  detailOuLine: 180.5,
  detailShock: null, // response from /api/shock
  shockDraft: { home: [], away: [], allowStack: false, side: "home" },
  matchFilter: "all", // all | next7 | premium | hits | ai_shifted | YYYY-MM-DD
  matchSearch: "",
  matchesMode: "upcoming", // upcoming | played
  recaps: null,
  rankingSubtab: "table", // table | accuracy | add-result
  accuracyScope: "pl_m_2026_27_live", // pl_m_2026_27_live | pl_m_oos | all_oos | holdout
  auditCache: null,
  ev: {
    subtab: "single", // single | ako
    matchId: "",
    market: "ml",
    side: "home",
    line: 180.5,
    taxRate: _loadSavedTaxRate(), // Persisted PL 12% | Betclic 2.0 6% | 0%
    devig: "",
    shrinkMode: "raw", // raw | bayesian | market_implied
    anchorMlOdds: ["", ""],
    superPrzewaga: false,
    baseBankroll: _loadSavedBankroll(),
    autoBankroll: _loadAutoBankrollFlag(),
    bankroll: _loadSavedBankroll(),
    oddsInputs: ["", ""],
    homeAbsent: [],
    awayAbsent: [],
    allowStack: false,
    useAi: true,
    result: null,
  },
  ako: {
    promoPreset: "totalbet_ako_0",
    legs: [], // [{match_id, short_match, date, market, selection, line, odds_raw, p_model, rd_sum, label}]
    result: null,
  },
  ledgerFilter: "all", // all | open | settled
  pendingLogBet: null,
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
    .replace("Tinet ", "");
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
  const t = theme === "light" ? "light" : "dark";
  state.theme = t;
  document.documentElement.dataset.theme = t;
  try {
    localStorage.setItem("pl_theme", t);
  } catch {}
  const metaTheme = document.querySelector('meta[name="theme-color"]');
  if (metaTheme) metaTheme.setAttribute("content", t === "light" ? "#0E131B" : "#0A0F1C");
  const sun = document.getElementById("theme-icon-sun");
  const moon = document.getElementById("theme-icon-moon");
  if (sun && moon) {
    sun.classList.toggle("hidden", t === "light");
    moon.classList.toggle("hidden", t !== "light");
  }
}

async function ensureStaticEngine(forceReload = false, league = state.activeLeague) {
  const lg = league === "IT_M" ? "IT_M" : "PL_M";
  if (staticEnginesByLeague[lg] && !forceReload) {
    staticEngine = staticEnginesByLeague[lg];
    return staticEngine;
  }
  const bust = forceReload ? `&t=${Date.now()}` : "";
  const file = lg === "IT_M" ? "bundle_it_m.json" : "bundle.json";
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

function openModal(id) {
  document.getElementById(id)?.classList.remove("hidden");
}

function closeModal(id) {
  document.getElementById(id)?.classList.add("hidden");
}

// ── Bootstrap & Navigation ──────────────────────────────────────────────────

function syncEffectiveBankroll() {
  const realizedPnl = Number(state.bootstrap?.ledger_report?.overall?.pnl_units || 0);
  if (state.ev.autoBankroll) {
    state.ev.bankroll = Math.max(1, Number((state.ev.baseBankroll + realizedPnl).toFixed(2)));
  } else {
    state.ev.bankroll = Math.max(1, Number(state.ev.baseBankroll.toFixed(2)));
  }
}

async function loadBootstrap(silent = false, forceReload = false) {
  const refreshBtn = document.getElementById("btn-refresh");
  refreshBtn.classList.add("spin");
  try {
    if (forceReload) state.recaps = null;
    state.bootstrap = await apiFetch(`/api/bootstrap?league=${encodeURIComponent(state.activeLeague)}`, { forceReload });
    document.querySelectorAll("#league-switcher [data-league]").forEach((b) => {
      b.classList.toggle("active", b.dataset.league === state.activeLeague);
    });
    // Auto-settle localStorage bets against settled_results in static PWA mode
    let autoSettledMsg = "";
    if (staticEngine) {
      const sRes = staticEngine.autoSettleLedger();
      if (sRes.settlement.settled_now > 0) {
        state.bootstrap = staticEngine.getBootstrap();
        const d = sRes.settlement.pnl_delta;
        autoSettledMsg = `Auto-rozliczono ${sRes.settlement.settled_now} zakł. (${d >= 0 ? "+" : ""}${num(d)} j.)`;
      }
    }
    syncEffectiveBankroll();
    const pinBtn = document.getElementById("btn-pin");
    if (state.bootstrap.health?.pin_required) {
      pinBtn.classList.remove("hidden");
    } else {
      pinBtn.classList.add("hidden");
    }
    if (!state.ev.matchId && state.bootstrap.matches.length > 0) {
      state.ev.matchId = state.bootstrap.matches[0].match_id;
    }
    renderAll();
    if (autoSettledMsg) {
      showToast(autoSettledMsg);
    } else if (!silent) {
      const lgName = state.activeLeague === "IT_M" ? "SuperLegi" : "PlusLigi";
      showToast(forceReload ? `Pobrano świeżą paczkę danych ${lgName}` : `Dane ${lgName} odświeżone`);
    }
  } catch (err) {
    showToast(err.message || "Nie udało się pobrać danych", true);
  } finally {
    refreshBtn.classList.remove("spin");
  }
}

function setActiveTab(tab, pushHist = true) {
  state.activeTab = tab;
  state.detailMatchId = null;
  document.querySelectorAll(".nav-item").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tab);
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
  state.detailOuLine = 180.5;
  state.detailSubtab = "overview";
  state.detailHistoryTab = "home";
  state.shockDraft = { home: [], away: [], allowStack: false, side: "home" };
  if (pushHist) {
    try {
      history.pushState({ matchId }, "", `#match=${encodeURIComponent(matchId)}`);
    } catch {}
  }
  updateViewVisibility();

  const container = document.getElementById("detail-content");
  container.innerHTML = `<div class="empty-state">Ładowanie pełnych statystyk i prognoz 1C...</div>`;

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

function jumpToEvFromDetail(market = "ml", side = "home", line = null, shrinkMode = null) {
  if (state.detailData) {
    state.ev.matchId = state.detailData.match_id;
    state.ev.market = market;
    state.ev.side = side || "home";
    if (shrinkMode) state.ev.shrinkMode = shrinkMode;
    if (line != null) state.ev.line = Number(line);
    else state.ev.line = state.detailOuLine;
    state.ev.homeAbsent = [...state.shockDraft.home];
    state.ev.awayAbsent = [...state.shockDraft.away];
    state.ev.allowStack = state.shockDraft.allowStack;
    state.ev.useAi = state.detailModelMode === "ai" && Boolean(state.detailData.ai_analysis);
    state.ev.oddsInputs = [];
    state.ev.result = null;
  }
  setActiveTab("ev");
  setTimeout(() => {
    document.querySelector(".ev-odd-inp")?.focus();
  }, 60);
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
  } else {
    const leagueLabel = state.activeLeague === "IT_M" ? "SuperLega" : "PlusLiga";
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
  if (state.activeTab === "ev") renderEvView();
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

  const q = state.matchSearch.trim().toLowerCase();
  if (q) {
    list = list.filter(
      (m) =>
        m.home_team.toLowerCase().includes(q) ||
        m.away_team.toLowerCase().includes(q) ||
        m.date.includes(q)
    );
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
  pillsEl.innerHTML = pills
    .map(
      (p) =>
        `<button class="pill-btn ${p.cls} ${state.matchFilter === p.key ? "active" : ""}" data-filter="${esc(p.key)}">${esc(p.label)}</button>`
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

  // Optional Broadcast Featured "HIT KOLEJKI" card at top of unfiltered list
  let featuredHtml = "";
  let featuredId = null;
  if (state.matchFilter === "all" && !state.matchSearch.trim() && filtered.length >= 2) {
    const featured = filtered.slice(0, 14).find((m) => m.is_hit) || null;
    if (featured) {
      featuredId = featured.match_id;
      const { badge, useAi, pH, pA, pRawH } = getCardProbs(featured);
      const { homeColor: fCH, awayColor: fCA, hMeta, aMeta } = resolveMatchPalette(
        featured.home_club_id,
        featured.home_team,
        featured.away_club_id,
        featured.away_team
      );
      const favIsHome = pH >= pA;
      const favPct = Math.round(Math.max(pH, pA) * 100);
      const favCode = favIsHome ? hMeta.code : aMeta.code;
      const aiDeltaTag =
        useAi && badge
          ? `<span class="mc-ai-badge ${Math.abs(badge.delta_p_home_pp || 0) >= 5 ? "major" : ""}">✦ AI ${badge.delta_p_home_pp >= 0 ? "+" : ""}${num(badge.delta_p_home_pp, 1)} pp</span>`
          : "";
      featuredHtml = `
        <article class="hit-featured-card hit-poster-card" data-match-id="${esc(featured.match_id)}"
                 style="--club-h:${esc(fCH)}; --club-a:${esc(fCA)}; --m-home:${esc(fCH)}; --m-away:${esc(fCA)};">
          ${renderGhostCrest(featured.home_club_id, featured.home_team, "home", "poster")}
          ${renderGhostCrest(featured.away_club_id, featured.away_team, "away", "poster")}
          ${renderVolleyballWatermarkSvg()}
          <div class="hit-feat-top">
            <span class="hit-feat-pill">${renderSportIcon("flame", 12)} HIT KOLEJKI</span>
            <span class="hit-feat-date">${esc(formatDatePL(featured.date, featured.time))}</span>
          </div>
          <div class="hit-feat-body">
            <div class="hit-feat-team">
              ${renderClubBadge(featured.home_club_id, featured.home_team, "lg")}
              <span class="hit-feat-name">${esc(shortClubName(featured.home_club_id, featured.home_team))}</span>
            </div>
            <div class="hit-feat-center">
              <div class="hit-feat-time">${esc(featured.time || formatShortDay(featured.date))}</div>
              <span class="hit-feat-fav-pill ${favIsHome ? "home" : "away"}">${esc(favCode)} ${favPct}%</span>
              ${aiDeltaTag}
            </div>
            <div class="hit-feat-team">
              ${renderClubBadge(featured.away_club_id, featured.away_team, "lg")}
              <span class="hit-feat-name">${esc(shortClubName(featured.away_club_id, featured.away_team))}</span>
            </div>
          </div>
          <div class="split-bar v7">
            <div class="split-seg-home" style="width:${(pH * 100).toFixed(1)}%"></div>
            <div class="split-seg-away" style="width:${(pA * 100).toFixed(1)}%"></div>
            ${useAi ? `<div class="split-raw-tick" style="left:${(pRawH * 100).toFixed(1)}%"></div>` : ""}
          </div>
        </article>
      `;
    }
  }

  // Group remaining matches cleanly by day header
  let htmlParts = [];
  if (cheatSheetHtml) htmlParts.push(cheatSheetHtml);
  if (featuredHtml) htmlParts.push(featuredHtml);
  let lastDate = null;

  for (const m of filtered) {
    if (m.match_id === featuredId) continue;
    if (m.date !== lastDate) {
      lastDate = m.date;
      htmlParts.push(`<div class="day-header"><span>${esc(formatDayBannerPL(m.date))}</span></div>`);
    }

    const { badge, useAi, pH, pA, pRawH } = getCardProbs(m);
    const homeFav = pH >= pA;
    const hShort = shortClubName(m.home_club_id, m.home_team);
    const aShort = shortClubName(m.away_club_id, m.away_team);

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
      <article class="match-card-v7 club-accented ${m.is_hit ? "is-hit" : ""}" data-match-id="${esc(m.match_id)}"
               style="--club-h:${esc(cH)}; --club-a:${esc(cA)}; --m-home:${esc(cH)}; --m-away:${esc(cA)};">
        ${renderGhostCrest(favClubId, favClubName, homeFav ? "home" : "away", "card")}
        <div class="mc7-head">
          <span class="mc7-time">${esc(m.time || formatShortDay(m.date))}</span>
          <span class="mc7-chips">${chips.join("")}</span>
        </div>
        <div class="mc7-rows">
          <div class="mc7-row">
            <div class="mc7-team">
              ${renderClubBadge(m.home_club_id, m.home_team, "sm")}
              <span class="mc7-name ${homeFav ? "is-fav" : ""}">${esc(hShort)}</span>
            </div>
            <span class="mc7-pct home ${homeFav ? "is-fav" : ""}">${Math.round(pH * 100)}%</span>
          </div>
          <div class="mc7-row">
            <div class="mc7-team">
              ${renderClubBadge(m.away_club_id, m.away_team, "sm")}
              <span class="mc7-name ${!homeFav ? "is-fav" : ""}">${esc(aShort)}</span>
            </div>
            <span class="mc7-pct away ${!homeFav ? "is-fav" : ""}">${Math.round(pA * 100)}%</span>
          </div>
        </div>
        <div class="split-bar v7">
          <div class="split-seg-home" style="width:${(pH * 100).toFixed(1)}%"></div>
          <div class="split-seg-away" style="width:${(pA * 100).toFixed(1)}%"></div>
          ${useAi ? `<div class="split-raw-tick" style="left:${(pRawH * 100).toFixed(1)}%"></div>` : ""}
        </div>
        <div class="mc7-clean-foot">
          <span>Typ: <strong>${esc(topScore)}</strong>${topScorePct != null ? ` (${topScorePct}%)` : ""}</span>
          ${tbPct != null ? `<span>Tie-break: <strong>${tbPct}%</strong></span>` : ""}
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
    card.addEventListener("click", () => openMatchDetail(card.dataset.matchId));
  });
}

// ── Stage 9 Original Volleyball Consensus Card (Vortex + BioLogistic) ───────

function renderStage9ConsensusCard(m, hShort, aShort) {
  const s9 = m.stage9_consensus;
  if (!s9 || !s9.vortex || !s9.biologistic) return "";

  const p1c = Number(m.p_home ?? 0.5);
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
          <span class="s9-diag-val">${m.league_id === "IT_M" ? "PlusLiga" : "Serie A"}: ${Number(s9.cross_league.it_exp_home || 0)} vs ${Number(s9.cross_league.it_exp_away || 0)} · Churn ${Math.round((s9.cross_league.churn_home || 0) * 100)}%/${Math.round((s9.cross_league.churn_away || 0) * 100)}%</span>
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
  listEl.innerHTML = `<div class="empty-state">Ładowanie podsumowań meczów...</div>`;
  const recaps = await ensureRecaps();
  if (state.matchesMode !== "played") return;
  const q = state.matchSearch.trim().toLowerCase();
  const list = Object.values(recaps).filter(
    (r) => !q || r.home_team.toLowerCase().includes(q) || r.away_team.toLowerCase().includes(q) || r.date.includes(q)
  );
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
    parts.push(`
      <article class="recap-card v-${esc(r.verdict.key)}" data-recap-id="${esc(r.match_id)}">
        <div class="recap-card-head">
          <span class="recap-verdict v-${esc(r.verdict.key)}">${esc(r.verdict.icon)} ${esc(r.verdict.label_pl)}</span>
          ${r.narrative?.mode === "gemini" ? `<span class="recap-ai-tag">✦ AI</span>` : ""}
        </div>
        <div class="recap-card-teams">
          <span class="${hWin ? "is-winner" : ""}">${esc(shortClubName(r.home_club_id, r.home_team))}</span>
          <span class="hist-score">${esc(a.score)}</span>
          <span class="${!hWin ? "is-winner" : ""}">${esc(shortClubName(r.away_club_id, r.away_team))}</span>
        </div>
        <div class="recap-card-sub muted-xs">
          Przed meczem: ${esc(shortTeam(p.fav_team))} ${p.fav_prob_pct}% · typ ${esc(p.top_exact)}
        </div>
      </article>`);
  }
  listEl.innerHTML = parts.join("");
  listEl.querySelectorAll("[data-recap-id]").forEach((c) => {
    c.addEventListener("click", () => openRecapSheet(c.dataset.recapId));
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
                <span class="fp-badge ${r.result}">${r.result} ${esc(r.score)}</span>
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

  // Contextual historical accuracy
  const favProb = Math.max(cur.p_home || 0.5, cur.p_away || 0.5);
  const bucketKey = favProb >= 0.8 ? "80_plus" : favProb >= 0.65 ? "65_80" : "50_65";
  const plOos = state.bootstrap?.model_accuracy?.pl_m_oos;
  const plLive = state.bootstrap?.model_accuracy?.pl_m_2026_27_live;
  const tierBucket = (plOos?.confidence_buckets || []).find((b) => b.key === bucketKey);
  const winContextHtml = tierBucket
    ? `<div class="acc-context-note">
         <span>Przedział <strong>${esc(tierBucket.label)}</strong> (PL OOS, n=${tierBucket.n}):</span>
         <strong style="color:var(--home)">${num(tierBucket.acc_pct, 1)}% trafień</strong>
       </div>`
    : "";
  const exactContextHtml =
    plOos && plLive
      ? `<div class="acc-context-note">
           <span>Trafność PL OOS: <strong>Top-1 ${num(plOos.exact_top1_pct, 1)}%</strong> · Top-2 ${num(plOos.exact_top2_pct, 1)}%</span>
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
    : `<div class="muted-xs">Brak wcześniejszych meczów H2H w bazie PlusLigi.</div>`;

  // Full last5 details accordion
  const buildFullHist = (list, label) =>
    list?.length
      ? `<div class="muted-xs" style="margin:6px 0 4px; font-weight:700;">${esc(label)}</div>` +
        list
          .map(
            (r) => `
          <div class="history-row">
            <div class="hist-left">
              <span class="res-badge ${r.result}">${r.result}</span>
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
  const tx = state.ev.taxRate;
  const txLbl = `${Math.round(tx * 100)}%`;
  const p30 = cur.exact_scores?.[0]?.prob ?? 0.25;
  const p03 = cur.exact_scores?.[5]?.prob ?? 0.15;
  const pO35s = Math.max(1e-6, 1.0 - (cur.p_3sets ?? 0.4));
  const pU35s = Math.max(1e-6, cur.p_3sets ?? 0.4);
  const pO45s = Math.max(1e-6, cur.p_5sets ?? 0.22);
  const pU45s = Math.max(1e-6, 1.0 - pO45s);

  const cg = m.context_guards || {};
  const ctxLines = [];
  if (cg.playoff_return_leg_guard) {
    ctxLines.push("🏆 REWANŻ PLAY-OFF / ZŁOTY SET: uwaga na zdjęcie szóstki przez faworyta po wygraniu 2 setów!");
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
  container.style.setProperty("--home", mHomeC);
  container.style.setProperty("--home-strong", mHomeC);
  container.style.setProperty("--away", mAwayC);
  container.style.setProperty("--away-strong", mAwayC);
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
        ${travelKmHero != null ? `<span class="hero-qchip">${renderSportIcon("pin", 13)} Trasa ~${travelKmHero} km</span>` : `<span class="hero-qchip">${renderSportIcon("layers", 13)} ${nEngHero} modeli</span>`}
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

    <!-- 2. KONSENSUS AUTORSKI (5-modelowy, przejrzysty układ wizualny) -->
    ${renderStage9ConsensusCard(m, hShort, aShort)}

    <!-- 3. DOKŁADNY WYNIK (3:0 .. 0:3) -->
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

    <!-- 4. PRZEWIDYWANE ROZŁOŻENIE SETOWE (3 / 4 / 5 setów) -->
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

    <!-- 5. RADAR TAKTYCZNY (5-osiowy SVG) -->
    <section class="card radar-card">
      <div class="card-header">
        <h2 class="card-title">Radar Taktyczny</h2>
        <span class="card-meta">5 elementów gry</span>
      </div>
      ${renderTacticalRadarSvg(m, hShort, aShort)}
    </section>

    <!-- SZCZEGÓŁY I GŁĘBSZA ANALIZA (zwijane szklane sekcje) -->
    <div class="details-section-label">Szczegóły i głębsza analiza</div>

    <details class="card glass-drawer">
      <summary class="glass-drawer-summary">
        <span class="drawer-title">${renderSportIcon("ai", 15)} Analiza AI i kontekst meczu</span>
        <span class="det-chev">⌄</span>
      </summary>
      <div class="glass-drawer-body">
        ${renderAiAnalysisCard(m)}
      </div>
    </details>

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
              ${[175.5, 180.5, 185.5]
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

    <details class="card glass-drawer">
      <summary class="glass-drawer-summary">
        <span class="drawer-title">${renderSportIcon("radar", 15)} Forma (5M), statystyki i H2H</span>
        <span class="det-chev">⌄</span>
      </summary>
      <div class="glass-drawer-body detail-stack">
        <div>
          <div class="card-header" style="margin-bottom:8px;">
            <h3 class="card-title" style="font-size:13.5px;">Forma Ostatnich 5 Meczów</h3>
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
        </div>

        <div class="drawer-divider"></div>

        <div>
          <div class="card-header" style="margin-bottom:8px;">
            <h3 class="card-title" style="font-size:13.5px;">Porównanie Sezonowe</h3>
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
        </div>

        <div class="drawer-divider"></div>

        <div>
          <div class="card-header" style="margin-bottom:8px;">
            <h3 class="card-title" style="font-size:13.5px;">Bezpośrednie Starcia (H2H)</h3>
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
        </div>
      </div>
    </details>
  `;

  // Wire subtabs (0ms DOM toggle — zero re-render lag!)
  container.querySelectorAll("[data-detail-sub]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.detailSubtab = btn.dataset.detailSub;
      container.querySelectorAll("[data-detail-sub]").forEach((b) => b.classList.toggle("active", b === btn));
      ["overview", "scores", "form"].forEach((k) => {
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

// ── Shock Bottom Sheet ──────────────────────────────────────────────────────

function openShockSheet() {
  if (!state.detailData || !document.getElementById("modal-shock")) return;
  document.getElementById("shock-tab-home").textContent = `Gosp: ${shortTeam(state.detailData.home_team)}`;
  document.getElementById("shock-tab-away").textContent = `Gość: ${shortTeam(state.detailData.away_team)}`;
  document.getElementById("shock-allow-stack").checked = state.shockDraft.allowStack;
  document.getElementById("shock-player-search").value = "";
  document.getElementById("shock-player-results").classList.add("hidden");
  renderShockSheetContent();
  openModal("modal-shock");
}

function renderShockSheetContent() {
  document.querySelectorAll("[data-shock-side]").forEach((b) => {
    b.classList.toggle("active", b.dataset.shockSide === state.shockDraft.side);
  });

  const presets = state.bootstrap?.shock_presets || [];
  const grid = document.getElementById("shock-preset-chips");
  grid.innerHTML = presets
    .map(
      (p) =>
        `<button class="preset-chip" data-preset="${esc(p.key)}">${esc(p.label)} <span class="muted-xs">${p.shock_logit.toFixed(2)}</span></button>`
    )
    .join("");

  grid.querySelectorAll(".preset-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const side = state.shockDraft.side;
      const key = btn.dataset.preset;
      if (!state.shockDraft[side].includes(key)) {
        state.shockDraft[side].push(key);
        renderShockSheetContent();
      }
    });
  });

  for (const side of ["home", "away"]) {
    const wrap = document.getElementById(`shock-chips-${side}`);
    const list = state.shockDraft[side];
    if (!list.length) {
      wrap.innerHTML = `<span class="muted-xs">Brak absencji</span>`;
    } else {
      wrap.innerHTML = list
        .map(
          (tag, idx) =>
            `<span class="active-chip">${esc(tag.replace(/^player:/, ""))} <button data-rm-side="${side}" data-rm-idx="${idx}" aria-label="Usuń">×</button></span>`
        )
        .join("");
      wrap.querySelectorAll("button").forEach((b) => {
        b.addEventListener("click", () => {
          state.shockDraft[b.dataset.rmSide].splice(Number(b.dataset.rmIdx), 1);
          renderShockSheetContent();
        });
      });
    }
  }
}

let playerSearchTimer = null;
async function handlePlayerSearchInput(ev) {
  const q = ev.target.value.trim();
  const box = document.getElementById("shock-player-results");
  if (q.length < 2) {
    box.classList.add("hidden");
    return;
  }
  clearTimeout(playerSearchTimer);
  playerSearchTimer = setTimeout(async () => {
    try {
      const data = await apiFetch(`/api/players?q=${encodeURIComponent(q)}&limit=10&league=${encodeURIComponent(state.activeLeague)}`);
      const players = data.players || [];
      if (!players.length) {
        box.innerHTML = `<div class="player-opt"><span class="muted-xs">Brak zawodnika w PMS ≤ 2025-26 — użyj presetu roli.</span></div>`;
      } else {
        box.innerHTML = players
          .map(
            (p) => `
            <div class="player-opt" data-player-name="${esc(p.display_name)}">
              <div>
                <strong>${esc(p.display_name)}</strong>
                <div class="muted-xs">${esc(p.role)} · ${esc(p.season)} · udział ${(p.pts_share * 100).toFixed(1)}%</div>
              </div>
              <span class="shock-delta-pill">${p.shock_logit.toFixed(2)}</span>
            </div>`
          )
          .join("");
        box.querySelectorAll("[data-player-name]").forEach((opt) => {
          opt.addEventListener("click", () => {
            const side = state.shockDraft.side;
            const tag = `player:${opt.dataset.playerName}`;
            if (!state.shockDraft[side].includes(tag)) {
              state.shockDraft[side].push(tag);
            }
            document.getElementById("shock-player-search").value = "";
            box.classList.add("hidden");
            renderShockSheetContent();
          });
        });
      }
      box.classList.remove("hidden");
    } catch {
      box.classList.add("hidden");
    }
  }, 180);
}

async function applyShockFromSheet() {
  if (!state.detailData) return;
  state.shockDraft.allowStack = document.getElementById("shock-allow-stack").checked;
  if (!state.shockDraft.home.length && !state.shockDraft.away.length) {
    state.detailShock = null;
    closeModal("modal-shock");
    renderDetailView();
    return;
  }
  const btn = document.getElementById("btn-shock-apply");
  btn.disabled = true;
  btn.textContent = "Przeliczanie 1C...";
  try {
    state.detailShock = await apiFetch("/api/shock", {
      method: "POST",
      body: JSON.stringify({
        match_id: state.detailData.match_id,
        home_absent: state.shockDraft.home,
        away_absent: state.shockDraft.away,
        allow_top1_opposite_stack: state.shockDraft.allowStack,
        ou_line: state.detailOuLine,
        ai_mode: state.detailModelMode === "ai" ? "full" : "off",
      }),
    });
    closeModal("modal-shock");
    renderDetailView();
    showToast(`Korekta 1C zastosowana (Δ P(1): ${state.detailShock.delta_p_home_pp >= 0 ? "+" : ""}${state.detailShock.delta_p_home_pp.toFixed(1)} pp)`);
  } catch (err) {
    showToast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Zastosuj korektę 1C";
  }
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

function runSeasonMonteCarlo(ratings, upcomingMatches, nSims = 2000) {
  const cacheKey = `${ratings.length}_${upcomingMatches.length}_${ratings.map((r) => r.league_points).join(",")}`;
  if (_playoffSimCache && _playoffSimCache.key === cacheKey) return _playoffSimCache.rows;

  const clubs = ratings.map((r) => ({
    club_id: r.club_id,
    team: r.team,
    pts0: Number(r.league_points || 0),
    wins0: Number(r.wins || 0),
    sf0: Number(r.sets_for || 0),
    sa0: Number(r.sets_against || 0),
  }));
  const idxById = new Map(clubs.map((c, i) => [c.club_id, i]));
  const nC = clubs.length;

  // Precompute CDF for each upcoming match's 6 exact scores [3:0, 3:1, 3:2, 2:3, 1:3, 0:3]
  const SCORE_OUTCOMES = [
    [3, 0, 3, 0], // 3:0 -> home +3 pts, away +0
    [3, 1, 3, 0], // 3:1 -> home +3 pts, away +0
    [3, 2, 2, 1], // 3:2 -> home +2 pts, away +1
    [2, 3, 1, 2], // 2:3 -> home +1 pt,  away +2
    [1, 3, 0, 3], // 1:3 -> home +0 pts, away +3
    [0, 3, 0, 3], // 0:3 -> home +0 pts, away +3
  ];
  const fixtures = [];
  for (const m of upcomingMatches) {
    const hi = idxById.get(m.home_club_id);
    const ai = idxById.get(m.away_club_id);
    if (hi == null || ai == null) continue;
    const ex = m.exact_scores || [];
    let probs = [0.22, 0.18, 0.12, 0.11, 0.17, 0.20];
    if (ex.length === 6) {
      probs = ex.map((e) => Math.max(0, Number(e.prob || 0)));
      const s = probs.reduce((a, b) => a + b, 0) || 1;
      probs = probs.map((p) => p / s);
    } else if (m.p_home != null) {
      const ph = Number(m.p_home);
      const pa = 1 - ph;
      probs = [ph * 0.45, ph * 0.35, ph * 0.20, pa * 0.20, pa * 0.35, pa * 0.45];
    }
    const cdf = [];
    let acc = 0;
    for (let k = 0; k < 6; k++) {
      acc += probs[k];
      cdf.push(acc);
    }
    cdf[5] = 1.0;
    fixtures.push({ hi, ai, cdf });
  }

  // Deterministic fast Mulberry32 PRNG
  let seed = (202627 + upcomingMatches.length * 997) >>> 0;
  const rand = () => {
    seed = (seed + 0x6d2b79f5) >>> 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  const sumPts = new Float64Array(nC);
  const cntTop8 = new Int32Array(nC);
  const cntTop4 = new Int32Array(nC);
  const cntFirst = new Int32Array(nC);
  const cntLast = new Int32Array(nC);
  const order = Array.from({ length: nC }, (_, i) => i);

  for (let sim = 0; sim < nSims; sim++) {
    const pts = clubs.map((c) => c.pts0);
    const wins = clubs.map((c) => c.wins0);
    const sf = clubs.map((c) => c.sf0);
    const sa = clubs.map((c) => c.sa0);

    for (let f = 0; f < fixtures.length; f++) {
      const fx = fixtures[f];
      const u = rand();
      let k = 0;
      while (k < 5 && u > fx.cdf[k]) k++;
      const [hs, as_, hp, ap] = SCORE_OUTCOMES[k];
      pts[fx.hi] += hp;
      pts[fx.ai] += ap;
      sf[fx.hi] += hs;
      sa[fx.hi] += as_;
      sf[fx.ai] += as_;
      sa[fx.ai] += hs;
      if (hs > as_) wins[fx.hi] += 1;
      else wins[fx.ai] += 1;
    }

    order.sort((a, b) => {
      if (pts[b] !== pts[a]) return pts[b] - pts[a];
      if (wins[b] !== wins[a]) return wins[b] - wins[a];
      const ra = sf[a] / Math.max(sa[a], 1);
      const rb = sf[b] / Math.max(sa[b], 1);
      return rb - ra;
    });

    for (let rank = 0; rank < nC; rank++) {
      const ci = order[rank];
      sumPts[ci] += pts[ci];
      if (rank === 0) cntFirst[ci]++;
      if (rank < 4) cntTop4[ci]++;
      if (rank < 8) cntTop8[ci]++;
      if (rank === nC - 1) cntLast[ci]++;
    }
  }

  const rows = clubs
    .map((c, i) => ({
      club_id: c.club_id,
      team: c.team,
      curPts: c.pts0,
      avgPts: Math.round(sumPts[i] / nSims),
      pTop8: (cntTop8[i] / nSims) * 100,
      pTop4: (cntTop4[i] / nSims) * 100,
      pFirst: (cntFirst[i] / nSims) * 100,
      pLast: (cntLast[i] / nSims) * 100,
    }))
    .sort((a, b) => b.avgPts - a.avgPts || b.pTop8 - a.pTop8);

  _playoffSimCache = { key: cacheKey, rows, nFixtures: fixtures.length };
  return rows;
}

function renderPlayoffPanel() {
  const el = document.getElementById("ranking-playoff-panel");
  if (!el) return;
  const ratings = state.bootstrap?.ratings || [];
  const upcoming = getUpcomingMatches();
  if (!ratings.length) {
    el.innerHTML = `<div class="empty-state">Brak danych rankingu do symulacji.</div>`;
    return;
  }
  const rows = runSeasonMonteCarlo(ratings, upcoming, 2000);
  const fmtP = (v) => (v > 0 && v < 1 ? "<1%" : `${Math.round(v)}%`);
  const pillCls = (v, kind) => {
    if (kind === "top8") return v >= 85 ? "po-hi" : v >= 45 ? "po-mid" : "po-lo";
    if (kind === "top4") return v >= 60 ? "po-cyan" : v >= 20 ? "po-dim" : "po-lo";
    return v >= 15 ? "po-vio" : "po-lo";
  };

  el.innerHTML = `
    <div class="detail-stack">
      <div class="card po-meta-card">
        <span class="po-meta-dot"></span>
        <span>Symulacja sezonu · <strong>2 000 przebiegów Monte Carlo</strong> · ${upcoming.length} meczów do końca</span>
      </div>

      <section class="card po-table-card">
        <div class="po-row po-head">
          <span>#</span>
          <span>Klub</span>
          <span class="po-num">Pkt</span>
          <span class="po-num">TOP 8</span>
          <span class="po-num">TOP 4</span>
          <span class="po-num">1. msc</span>
        </div>
        ${rows
          .map((r, idx) => {
            const rank = idx + 1;
            const totalClubs = rows.length;
            const showRel = rank >= Math.max(totalClubs - 2, 9) && r.pLast >= 8;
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
                  showRel
                    ? `<span class="po-rel-span"><span class="po-pill po-rel">Spadek ${Math.round(r.pLast)}%</span></span>`
                    : `<span class="po-num"><span class="po-pill ${pillCls(r.pTop8, "top8")}">${fmtP(r.pTop8)}</span></span>
                       <span class="po-num"><span class="po-pill ${pillCls(r.pTop4, "top4")}">${fmtP(r.pTop4)}</span></span>
                       <span class="po-num"><span class="po-pill ${pillCls(r.pFirst, "first")}">${fmtP(r.pFirst)}</span></span>`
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
    row.addEventListener("click", () => {
      state.matchSearch = row.dataset.filterTeam;
      state.matchFilter = "all";
      const inp = document.getElementById("match-search");
      if (inp) inp.value = state.matchSearch;
      setActiveTab("matches");
    });
  });
}

function renderRankingTable() {
  const ratings = state.bootstrap.ratings || [];
  const el = document.getElementById("ranking-table-panel");
  el.innerHTML = `
    <div class="ranking-list">
      ${ratings
        .map(
          (r) => `
        <div class="rank-row rank-row-v7" data-filter-team="${esc(shortClubName(r.club_id, r.team))}">
          <span class="rank-pos ${r.rank <= 4 ? "top" : ""}">${r.rank}</span>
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
          <div class="rank-right">
            <div class="rank-elo">${Math.round(r.rating)}</div>
            <div class="rank-rd">siła</div>
          </div>
        </div>
      `
        )
        .join("")}
    </div>
  `;
  el.querySelectorAll(".rank-row").forEach((row) => {
    row.addEventListener("click", () => {
      state.matchSearch = row.dataset.filterTeam;
      state.matchFilter = "all";
      document.getElementById("match-search").value = state.matchSearch;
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
          <h2 class="card-title">Tryb Chmurowy Static PWA (0 zł, 24/7)</h2>
          <span class="bet-status won">ONLINE / OFFLINE</span>
        </div>
        <div class="summary-strip">
          <div>Wszystkie analizy <strong>5-modelowego konsensusu</strong>, <strong>Radar Taktyczny</strong>, <strong>Skuteczność Modelu</strong>, <strong>Suwak O/U</strong> oraz Twój prywatny <strong>Dziennik</strong> działają bezpośrednio na telefonie — bez opłat i bez włączonego PC.</div>
          <div style="margin-top:8px;">Wyniki PlusLigi i prognozy synchronizują się automatycznie w chmurze (0 zł, 24/7).</div>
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
              <label class="field-label">ID meczu Play-Off (musi zaczynać się od PL_M_2026-27_PO_)</label>
              <input id="rf-po-id" type="text" value="PL_M_2026-27_PO_QF1" />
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
                <span class="hist-score">${r.status === "played" ? `${r.home_sets}:${r.away_sets}` : esc(r.status)}</span>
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
      fb.innerHTML = `<div class="alert-box ok">Zapisano! Przeliczono w ${aud?.elapsed_s ?? "?"}s · Koherencja 1C: ${aud?.coherence_passed ? "OK" : "BŁĄD"} (max_ml_err=${aud?.max_ml_err ?? 0}) · Rozegrane: ${aud?.pl_m_2026_27_played_total}</div>`;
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
  const isIt = state.activeLeague === "IT_M";
  const lgShort = isIt ? "SuperLega" : "PlusLiga";
  const lgGen = isIt ? "włoskiej SuperLegi" : "męskiej PlusLigi";
  const scopes = [
    {
      key: "pl_m_2026_27_live",
      label: `Ten sezon (${accMap.pl_m_2026_27_live?.n || 0})`,
      desc: `Bieżący sezon ${lgGen} 2026/27 na żywo — predykcje sprzed meczu, konsensus v9.0 i audyt trafności.`,
    },
    {
      key: "pl_m_oos",
      label: `${lgShort} 9 lat (${accMap.pl_m_oos?.n || 0})`,
      desc: `Wieloletnia historia samej ${lgGen} (2017/18–2025/26) — test bez podglądania przyszłości (OOS).`,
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
          <div class="muted-xs">Typ: ${s.predicted} · Padło: ${s.actual}</div>
        </div>
        <div style="text-align:right">
          <strong style="color:${s.precision_pct != null ? "var(--away)" : "var(--muted-dim)"}">${s.precision_pct != null ? `${num(s.precision_pct, 1)}%` : "—"}</strong>
          <div class="muted-xs">Trafień: ${s.hits}</div>
        </div>
      </div>`
    )
    .join("");

  const renderCheckedRow = (m) => `
    <div class="checked-row acc-clean-row ${m.winner_hit ? "is-win" : "is-miss"}" data-recap-id="${esc(m.match_id)}" style="cursor:pointer">
      <div class="checked-top">
        <span class="acc-match-teams">
          ${renderClubBadge("", m.home_team, "xs")}
          <span class="acc-team-txt">${esc(shortClubName("", m.home_team))} – ${esc(shortClubName("", m.away_team))}</span>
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
        ? `Auto-Shrink λ=${cal.active_lambda}`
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
            ? `<div class="muted-xs" style="margin-top:4px;">Shrinkage rozdzielony: λ_hard=${cal.active_lambda_hard ?? cal.active_lambda ?? 1.0} (${esc(cal.mode_hard || "active")}) · λ_soft=${cal.active_lambda_soft ?? cal.active_lambda ?? 1.0} (${esc(cal.mode_soft || "active")})</div>`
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
              <div class="ev-m-val">${cur.auc ?? "—"} / ${cur.log_loss ?? "—"}</div>
            </div>
            <div class="ev-m-cell">
              <div class="ev-m-lbl">Exact RPS (↓)</div>
              <div class="ev-m-val">${cur.exact_rps ?? "—"}</div>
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
                     <div class="ev-m-val">${ab?.map_telemetry?.map_lambda_hard ?? "0.85"} / ${ab?.map_telemetry?.map_lambda_soft ?? "0.35"}</div>
                   </div>`
                : ""
            }
          </div>
          <div class="summary-strip">
            <div>Status QA: <strong>6/6 PASS</strong> · Tryb: <strong>${esc(health.storage_backend)}</strong> ${health.hf_sync_active ? "(HF Sync)" : ""}</div>
            <div>SHA-256 live: <code>${esc(health.live_file_sha256)}</code> · Re-run: ${auditLog[0]?.elapsed_s ?? "—"}s</div>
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
    row.addEventListener("click", () => openRecapSheet(row.dataset.recapId));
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

// ── Screen 4: EV / RD-Kelly Calculator (Default 12% PL Tax / 0% Toggle) ────

function getEvMarketLabels(match) {
  const h = shortTeam(match.home_team);
  const a = shortTeam(match.away_team);
  const isShadow = state.bootstrap?.health?.ai_calibration_mode === "shadow";
  const aiSnap = !isShadow && state.ev.useAi && staticEngine?.aiInsights?.[match.match_id]?.ai_1c?.p_home != null
    ? staticEngine.aiInsights[match.match_id].ai_1c
    : null;
  const src = aiSnap || match;
  const tx = state.ev.taxRate;
  const p30 = src.exact_scores?.[0]?.prob ?? match.exact_scores?.[0]?.prob ?? 0.25;
  const p03 = src.exact_scores?.[5]?.prob ?? match.exact_scores?.[5]?.prob ?? 0.15;
  const p3s = Number(src.p_3sets ?? match.p_3sets ?? 0.4);
  const p4s = Number(src.p_4sets ?? match.p_4sets ?? 0.36);
  const p5s = Number(src.p_5sets ?? match.p_5sets ?? 0.24);

  if (state.ev.market === "ml") {
    return [
      { label: `1 · ${h}`, placeholder: num(1 / src.p_home), minOdds: num(minPlayableOdds(src.p_home, "ml", tx)) },
      { label: `2 · ${a}`, placeholder: num(1 / src.p_away), minOdds: num(minPlayableOdds(src.p_away, "ml", tx)) },
    ];
  }
  if (state.ev.market === "hcp_m15") {
    if (state.ev.side === "away") {
      const pAm = src.p_away_m15;
      const pHp = 1 - pAm;
      return [
        { label: `${a} -1.5`, placeholder: num(1 / Math.max(pAm, 1e-4)), minOdds: num(minPlayableOdds(pAm, "hcp_m15", tx)) },
        { label: `${h} +1.5`, placeholder: num(1 / Math.max(pHp, 1e-4)), minOdds: num(minPlayableOdds(pHp, "hcp_m15", tx)) },
      ];
    }
    const pHm = src.p_home_m15;
    const pAp = 1 - pHm;
    return [
      { label: `${h} -1.5`, placeholder: num(1 / Math.max(pHm, 1e-4)), minOdds: num(minPlayableOdds(pHm, "hcp_m15", tx)) },
      { label: `${a} +1.5`, placeholder: num(1 / Math.max(pAp, 1e-4)), minOdds: num(minPlayableOdds(pAp, "hcp_m15", tx)) },
    ];
  }
  if (state.ev.market === "hcp_m25") {
    if (state.ev.side === "away") {
      return [
        { label: `${a} -2.5 (0:3)`, placeholder: num(1 / Math.max(p03, 1e-4)), minOdds: num(minPlayableOdds(p03, "hcp_m25", tx)) },
        { label: `${h} +2.5 (min 1s)`, placeholder: num(1 / Math.max(1 - p03, 1e-4)), minOdds: num(minPlayableOdds(1 - p03, "hcp_m25", tx)) },
      ];
    }
    return [
      { label: `${h} -2.5 (3:0)`, placeholder: num(1 / Math.max(p30, 1e-4)), minOdds: num(minPlayableOdds(p30, "hcp_m25", tx)) },
      { label: `${a} +2.5 (min 1s)`, placeholder: num(1 / Math.max(1 - p30, 1e-4)), minOdds: num(minPlayableOdds(1 - p30, "hcp_m25", tx)) },
    ];
  }
  if (state.ev.market === "sets_ou_35") {
    const pOver = Math.max(1e-4, 1 - p3s);
    const pUnder = Math.max(1e-4, p3s);
    return [
      { label: "Over 3.5s (Obie wygrają seta)", placeholder: num(1 / pOver), minOdds: num(minPlayableOdds(pOver, "sets_ou_35", tx)) },
      { label: "Under 3.5s (3:0 lub 0:3)", placeholder: num(1 / pUnder), minOdds: num(minPlayableOdds(pUnder, "sets_ou_35", tx)) },
    ];
  }
  if (state.ev.market === "sets_ou_45") {
    const pOver = Math.max(1e-4, p5s);
    const pUnder = Math.max(1e-4, 1 - p5s);
    return [
      { label: "Over 4.5s (Tie-break)", placeholder: num(1 / pOver), minOdds: num(minPlayableOdds(pOver, "sets_ou_45", tx)) },
      { label: "Under 4.5s (3 lub 4 sety)", placeholder: num(1 / pUnder), minOdds: num(minPlayableOdds(pUnder, "sets_ou_45", tx)) },
    ];
  }
  if (state.ev.market === "sets_3way") {
    return [
      { label: "Dokł. 3 sety", placeholder: num(1 / Math.max(p3s, 1e-4)), minOdds: num(minPlayableOdds(p3s, "sets_3way", tx)) },
      { label: "Dokł. 4 sety", placeholder: num(1 / Math.max(p4s, 1e-4)), minOdds: num(minPlayableOdds(p4s, "sets_3way", tx)) },
      { label: "Dokł. 5 setów", placeholder: num(1 / Math.max(p5s, 1e-4)), minOdds: num(minPlayableOdds(p5s, "sets_3way", tx)) },
    ];
  }
  if (state.ev.market === "ou") {
    const dyn = computeDynamicOuClient(src.tp || match.tp, state.ev.line);
    return [
      { label: `Over ${state.ev.line.toFixed(1)}`, placeholder: num(dyn.fair_over), minOdds: num(minPlayableOdds(dyn.p_over, "ou", tx)) },
      { label: `Under ${state.ev.line.toFixed(1)}`, placeholder: num(dyn.fair_under), minOdds: num(minPlayableOdds(dyn.p_under, "ou", tx)) },
    ];
  }
  return (src.exact_scores || match.exact_scores).map((e) => ({
    label: `Dokładny ${e.score}`,
    placeholder: num(1 / Math.max(e.prob, 0.005)),
    minOdds: num(minPlayableOdds(e.prob, "exact", tx)),
  }));
}

function parseOddsFromClipboardText(text, maxCount = 6) {
  const cleaned = String(text || "").replace(/(\d),(\d)/g, "$1.$2");
  const matches = cleaned.match(/\b\d{1,2}\.\d{2}\b/g) || cleaned.match(/\b\d{1,2}\.\d{1,3}\b/g) || [];
  return matches
    .map(Number)
    .filter((v) => Number.isFinite(v) && v > 1.01 && v <= 50.0)
    .slice(0, maxCount);
}

function renderEvView() {
  const matches = state.bootstrap.matches || [];
  const selected = matches.find((m) => m.match_id === state.ev.matchId) || matches[0];
  if (!selected) {
    document.getElementById("ev-content").innerHTML = `<div class="empty-state">Brak nadchodzących meczów do wyceny.</div>`;
    return;
  }
  state.ev.matchId = selected.match_id;
  const fieldDefs = getEvMarketLabels(selected);
  if (state.ev.oddsInputs.length !== fieldDefs.length) {
    state.ev.oddsInputs = fieldDefs.map(() => "");
  }

  const hasShock = state.ev.homeAbsent.length > 0 || state.ev.awayAbsent.length > 0;
  const isShadow = state.bootstrap?.health?.ai_calibration_mode === "shadow";
  const aiBadge = selected.ai_badge;
  const canUseAi = Boolean(aiBadge && !isShadow);
  const el = document.getElementById("ev-content");

  const subtabSwitchHtml = `
    <div class="segmented-control">
      <button class="seg-btn ${state.ev.subtab === "single" ? "active" : ""}" data-ev-sub="single">📊 Wycena EV 2.0</button>
      <button class="seg-btn ${state.ev.subtab === "ako" ? "active" : ""}" data-ev-sub="ako">🧾 Kupon AKO 0% (${state.ako.legs.length})</button>
    </div>
  `;

  if (state.ev.subtab === "ako") {
    el.innerHTML = `${subtabSwitchHtml}${renderAkoBuilderHtml()}`;
    el.querySelectorAll("[data-ev-sub]").forEach((b) => {
      b.addEventListener("click", () => {
        state.ev.subtab = b.dataset.evSub;
        renderEvView();
      });
    });
    wireAkoBuilderEvents();
    return;
  }

  const aiEvControlHtml = canUseAi
    ? `
      <div class="form-group">
        <label class="field-label">Źródło prawdopodobieństw 1C</label>
        <div class="segmented-control">
          <button class="seg-btn ai-mode ${state.ev.useAi ? "active" : ""}" data-ev-ai="1">
            ✦ AI + 1C (${aiBadge.delta_p_home_pp >= 0 ? "+" : ""}${num(aiBadge.delta_p_home_pp, 1)} pp)
          </button>
          <button class="seg-btn ${!state.ev.useAi ? "active" : ""}" data-ev-ai="0">∑ Surowa 1C</button>
        </div>
      </div>
      ${
        state.ev.useAi && aiBadge.headline_pl
          ? `<div class="ai-ev-strip">✦ ${esc(aiBadge.headline_pl)}</div>`
          : ""
      }
      ${
        state.ev.useAi && hasShock
          ? `<div class="alert-box warn">Aktywne jednocześnie AI + 1C oraz ręczny Shock — silnik automatycznie deduplikuje nakładające się absencje.</div>`
          : ""
      }
    `
    : `<div class="muted-xs">Źródło: Surowa matematyka 1C (${isShadow ? "tryb Shadow" : "brak raportu AI dla tego meczu"})</div>`;

  el.innerHTML = `
    ${subtabSwitchHtml}

    <!-- Tax Switcher (12% PL | 6% Betclic 2.0 | 0% Bez Podatku — persisted!) -->
    <div class="card">
      <div class="card-header">
        <h2 class="card-title">Profil podatkowy PL 2026</h2>
        <span class="card-meta">O_eff = O × ${(1 - state.ev.taxRate).toFixed(2)}</span>
      </div>
      <div class="segmented-control">
        <button class="seg-btn tax-pl ${Math.abs(state.ev.taxRate - 0.12) < 1e-4 ? "active" : ""}" data-tax="0.12">🇵🇱 12% PL</button>
        <button class="seg-btn ${Math.abs(state.ev.taxRate - 0.06) < 1e-4 ? "active" : ""}" data-tax="0.06">⚡ 6% (0.94)</button>
        <button class="seg-btn tax-zero ${state.ev.taxRate === 0 ? "active" : ""}" data-tax="0">🌍 0% Bez pod.</button>
      </div>
    </div>

    <!-- Match & Market Config -->
    <div class="card">
      <div class="detail-stack">
        <div class="form-group">
          <label class="field-label">Mecz PlusLigi</label>
          <select id="ev-match-select">
            ${matches
              .map(
                (m) =>
                  `<option value="${esc(m.match_id)}" ${m.match_id === selected.match_id ? "selected" : ""}>${esc(formatShortDay(m.date))} · ${esc(shortTeam(m.home_team))} vs ${esc(shortTeam(m.away_team))}</option>`
              )
              .join("")}
          </select>
        </div>

        ${aiEvControlHtml}

        ${
          hasShock
            ? `<div class="alert-box warn" style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
                <span>⚡ Aktywny Shock: ${esc([...state.ev.homeAbsent.map((x) => "H:" + x), ...state.ev.awayAbsent.map((x) => "A:" + x)].join(", "))}</span>
                <button id="btn-ev-clear-shock" class="mini-chip">Usuń</button>
              </div>`
            : ""
        }

        <div class="form-group">
          <label class="field-label">Rynek 1C (bezarbitrażowy)</label>
          <div class="ev-mkt-pills">
            <button class="seg-btn ${state.ev.market === "ml" ? "active" : ""}" data-ev-mkt="ml">ML 1/2</button>
            <button class="seg-btn ${state.ev.market === "hcp_m15" ? "active" : ""}" data-ev-mkt="hcp_m15">Hcp ±1.5</button>
            <button class="seg-btn ${state.ev.market === "hcp_m25" ? "active" : ""}" data-ev-mkt="hcp_m25">Hcp ±2.5</button>
            <button class="seg-btn ${state.ev.market === "sets_ou_35" ? "active" : ""}" data-ev-mkt="sets_ou_35">O/U 3.5s</button>
            <button class="seg-btn ${state.ev.market === "sets_ou_45" ? "active" : ""}" data-ev-mkt="sets_ou_45">O/U 4.5s</button>
            <button class="seg-btn ${state.ev.market === "sets_3way" ? "active" : ""}" data-ev-mkt="sets_3way">Sety 3/4/5</button>
            <button class="seg-btn ${state.ev.market === "ou" ? "active" : ""}" data-ev-mkt="ou">O/U Pkt</button>
            <button class="seg-btn ${state.ev.market === "exact" ? "active" : ""}" data-ev-mkt="exact">3:0..0:3</button>
          </div>
        </div>

        ${
          state.ev.market === "hcp_m15" || state.ev.market === "hcp_m25"
            ? `<div class="segmented-control">
                <button class="seg-btn ${state.ev.side === "home" ? "active" : ""}" data-ev-side="home">${esc(shortTeam(selected.home_team))} ${state.ev.market === "hcp_m25" ? "-2.5 / Gość +2.5" : "-1.5 / Gość +1.5"}</button>
                <button class="seg-btn ${state.ev.side === "away" ? "active" : ""}" data-ev-side="away">${esc(shortTeam(selected.away_team))} ${state.ev.market === "hcp_m25" ? "-2.5 / Gosp +2.5" : "-1.5 / Gosp +1.5"}</button>
              </div>`
            : ""
        }

        ${
          state.ev.market === "ou"
            ? `<div class="form-group">
                <label class="field-label">Linia Total Points (np. 178.5, 180.5)</label>
                <input id="ev-ou-line" type="number" step="0.5" min="110.5" max="240.5" value="${state.ev.line.toFixed(1)}" />
              </div>`
            : ""
        }

        <!-- Model Calibration Mode: Raw 1C | Bayesian Shrink | Market-Implied 1C -->
        <div class="form-group">
          <label class="field-label">Tryb kalibracji rynkowej (EV 2.0)</label>
          <div class="segmented-control">
            <button class="seg-btn ${state.ev.shrinkMode === "raw" ? "active" : ""}" data-ev-shrink="raw">1C Model</button>
            <button class="seg-btn ${state.ev.shrinkMode === "bayesian" ? "active" : ""}" data-ev-shrink="bayesian">⚖️ Bayesian Shrink</button>
            <button class="seg-btn ${state.ev.shrinkMode === "market_implied" ? "active" : ""}" data-ev-shrink="market_implied">⚓ Market-Implied</button>
          </div>
        </div>

        ${
          state.ev.shrinkMode === "market_implied"
            ? `<div class="alert-box warn" style="margin:0;">
                ⚓ Kotwica ML 1/2 — podaj płynne kursy 1/2 z rynku, aby przeliczyć całą macierz 1C dla rynków pobocznych:
                <div class="form-row-2" style="margin-top:8px;">
                  <input id="ev-anchor-h" type="number" step="0.01" min="1.01" inputmode="decimal" placeholder="Kurs 1 (ML)" value="${esc(state.ev.anchorMlOdds[0] || "")}" />
                  <input id="ev-anchor-a" type="number" step="0.01" min="1.01" inputmode="decimal" placeholder="Kurs 2 (ML)" value="${esc(state.ev.anchorMlOdds[1] || "")}" />
                </div>
              </div>`
            : ""
        }

        ${
          state.ev.market === "ml"
            ? `<label class="checkbox-row">
                <input type="checkbox" id="ev-super-przewaga" ${state.ev.superPrzewaga ? "checked" : ""} />
                <span>🛡️ Superbet <strong>Super Przewaga 2:0</strong> (+⅙ P(2:3), z jawnym porównaniem netto)</span>
              </label>`
            : ""
        }

        <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
          <span class="muted-xs">Wpisz 1 kurs (szybkie EV) lub komplet (pełny devig)</span>
          <button id="btn-ev-paste" class="mini-chip">📋 Wklej kursy</button>
        </div>

        <div class="form-row-2">
          ${fieldDefs
            .map(
              (f, idx) => `
            <div class="form-group">
              <label class="field-label">${esc(f.label)} <span class="muted-xs">(Fair ${f.placeholder} · <strong>od @${f.minOdds}</strong>)</span></label>
              <input class="ev-odd-inp" data-odd-idx="${idx}" type="number" step="0.01" min="1.01" inputmode="decimal" placeholder="${f.minOdds}" value="${esc(state.ev.oddsInputs[idx] || "")}" />
            </div>`
            )
            .join("")}
        </div>

        <div class="form-row-2">
          <div class="form-group">
            <label class="field-label">Bankroll (j.)</label>
            <input id="ev-bankroll" type="number" step="10" min="1" value="${state.ev.bankroll}" />
          </div>
          <div class="form-group">
            <label class="field-label">Metoda devig</label>
            <select id="ev-devig">
              <option value="" ${state.ev.devig === "" ? "selected" : ""}>Auto (Shin/Power)</option>
              <option value="power" ${state.ev.devig === "power" ? "selected" : ""}>Power</option>
              <option value="shin" ${state.ev.devig === "shin" ? "selected" : ""}>Shin</option>
              <option value="multiplicative" ${state.ev.devig === "multiplicative" ? "selected" : ""}>Multiplicative</option>
            </select>
          </div>
        </div>

        <button id="btn-ev-calc" class="btn-cyan">Wyceniaj EV i stawkę RD-Kelly</button>
      </div>
    </div>

    <div id="ev-results-wrap">${renderEvResultsHtml()}</div>
  `;

  el.querySelectorAll("[data-ev-sub]").forEach((b) => {
    b.addEventListener("click", () => {
      state.ev.subtab = b.dataset.evSub;
      renderEvView();
    });
  });

  el.querySelectorAll("[data-tax]").forEach((b) => {
    b.addEventListener("click", () => {
      state.ev.taxRate = Number(b.dataset.tax);
      try {
        localStorage.setItem("pl_tax_rate", String(state.ev.taxRate));
      } catch {}
      state.ev.result = null;
      updateViewVisibility();
      renderEvView();
    });
  });

  document.getElementById("ev-match-select")?.addEventListener("change", (ev) => {
    state.ev.matchId = ev.target.value;
    state.ev.homeAbsent = [];
    state.ev.awayAbsent = [];
    state.ev.oddsInputs = [];
    state.ev.anchorMlOdds = ["", ""];
    state.ev.result = null;
    const nextM = (state.bootstrap.matches || []).find((x) => x.match_id === state.ev.matchId);
    state.ev.useAi = Boolean(nextM?.ai_badge);
    renderEvView();
  });

  el.querySelectorAll("[data-ev-ai]").forEach((b) => {
    b.addEventListener("click", () => {
      state.ev.useAi = b.dataset.evAi === "1";
      state.ev.result = null;
      renderEvView();
    });
  });

  el.querySelectorAll("[data-ev-shrink]").forEach((b) => {
    b.addEventListener("click", () => {
      state.ev.shrinkMode = b.dataset.evShrink;
      state.ev.result = null;
      renderEvView();
    });
  });

  document.getElementById("ev-anchor-h")?.addEventListener("input", (ev) => {
    state.ev.anchorMlOdds[0] = ev.target.value;
  });
  document.getElementById("ev-anchor-a")?.addEventListener("input", (ev) => {
    state.ev.anchorMlOdds[1] = ev.target.value;
  });

  document.getElementById("ev-super-przewaga")?.addEventListener("change", (ev) => {
    state.ev.superPrzewaga = Boolean(ev.target.checked);
    state.ev.result = null;
  });

  document.getElementById("btn-ev-paste")?.addEventListener("click", async () => {
    let txt = "";
    try {
      if (navigator.clipboard?.readText) {
        txt = await navigator.clipboard.readText();
      }
    } catch {}
    if (!txt) {
      txt = window.prompt("Wklej skopiowany tekst z kursami (np. 1.55 2.45):", "") || "";
    }
    const parsed = parseOddsFromClipboardText(txt, fieldDefs.length);
    if (!parsed.length) {
      showToast("Nie wykryto kursów dziesiętnych w schowku", true);
      return;
    }
    parsed.forEach((v, i) => {
      if (i < state.ev.oddsInputs.length) state.ev.oddsInputs[i] = v.toFixed(2);
    });
    renderEvView();
    showToast(`Wklejono ${parsed.length} kurs(ów): ${parsed.map((v) => v.toFixed(2)).join(" · ")}`);
  });

  document.getElementById("btn-ev-clear-shock")?.addEventListener("click", () => {
    state.ev.homeAbsent = [];
    state.ev.awayAbsent = [];
    state.ev.result = null;
    renderEvView();
  });

  el.querySelectorAll("[data-ev-mkt]").forEach((b) => {
    b.addEventListener("click", () => {
      state.ev.market = b.dataset.evMkt;
      state.ev.oddsInputs = [];
      state.ev.result = null;
      renderEvView();
    });
  });

  el.querySelectorAll("[data-ev-side]").forEach((b) => {
    b.addEventListener("click", () => {
      state.ev.side = b.dataset.evSide;
      state.ev.oddsInputs = [];
      state.ev.result = null;
      renderEvView();
    });
  });

  document.getElementById("ev-ou-line")?.addEventListener("change", (ev) => {
    state.ev.line = Number(ev.target.value) || 180.5;
    state.ev.result = null;
    renderEvView();
  });

  el.querySelectorAll(".ev-odd-inp").forEach((inp) => {
    inp.addEventListener("input", () => {
      state.ev.oddsInputs[Number(inp.dataset.oddIdx)] = inp.value;
    });
  });

  document.getElementById("ev-bankroll")?.addEventListener("change", (ev) => {
    const val = Math.max(1, Number(ev.target.value) || 100);
    state.ev.baseBankroll = val;
    state.ev.bankroll = val;
    localStorage.setItem("pl_bankroll", String(val));
    if (state.ev.autoBankroll) {
      state.ev.autoBankroll = false;
      localStorage.setItem("pl_auto_bankroll", "0");
    }
  });

  document.getElementById("ev-devig")?.addEventListener("change", (ev) => {
    state.ev.devig = ev.target.value;
  });

  document.getElementById("btn-ev-calc")?.addEventListener("click", runEvCalculation);
  wireEvLogButtons();
}

async function runEvCalculation() {
  const odds = state.ev.oddsInputs.map((x) => {
    const s = String(x ?? "").trim().replace(",", ".");
    if (!s) return null;
    const v = Number(s);
    return Number.isFinite(v) ? v : null;
  });
  const validOdds = odds.filter((o) => o !== null);
  if (!validOdds.length || validOdds.some((o) => o <= 1.0)) {
    showToast("Wpisz co najmniej 1 poprawny kurs dziesiętny (> 1.00)", true);
    return;
  }
  let anchorMl = null;
  if (state.ev.shrinkMode === "market_implied") {
    const a0 = Number(String(state.ev.anchorMlOdds[0] || "").replace(",", "."));
    const a1 = Number(String(state.ev.anchorMlOdds[1] || "").replace(",", "."));
    if (!Number.isFinite(a0) || !Number.isFinite(a1) || a0 <= 1.0 || a1 <= 1.0) {
      showToast("Tryb Market-Implied wymaga wpisania obu kursów ML 1/2 (> 1.00)", true);
      return;
    }
    anchorMl = [a0, a1];
  }
  const btn = document.getElementById("btn-ev-calc");
  btn.disabled = true;
  btn.textContent = "Liczenie EV / Kelly...";
  try {
    state.ev.result = await apiFetch("/api/price", {
      method: "POST",
      body: JSON.stringify({
        match_id: state.ev.matchId,
        market: state.ev.market,
        side: state.ev.side,
        line: state.ev.market === "ou" ? state.ev.line : null,
        odds,
        devig: state.ev.devig || null,
        tax_rate: state.ev.taxRate,
        bankroll: state.ev.bankroll,
        shrink_mode: state.ev.shrinkMode,
        market_anchor_ml_odds: anchorMl,
        super_przewaga: state.ev.market === "ml" && state.ev.superPrzewaga,
        home_absent: state.ev.homeAbsent,
        away_absent: state.ev.awayAbsent,
        allow_top1_opposite_stack: state.ev.allowStack,
        ai_mode: state.ev.useAi ? "full" : "off",
      }),
    });
    document.getElementById("ev-results-wrap").innerHTML = renderEvResultsHtml();
    wireEvLogButtons();
  } catch (err) {
    showToast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Wyceniaj EV i stawkę RD-Kelly";
  }
}

function renderEvResultsHtml() {
  const r = state.ev.result;
  if (!r) return "";

  const allFlags = new Set();
  (r.selections || []).forEach((s) => (s.flags || []).forEach((f) => allFlags.add(f)));
  const headerTag =
    r.devig_method === "single_quote"
      ? "1-KURS (BEZ DEVIG)"
      : `${esc(String(r.devig_method || "").toUpperCase())} · Vig ${r.vig_pct}%`;
  const srcPill = r.market_anchored
    ? `⚓ Market-1C`
    : r.model_weight != null
    ? `⚖️ Shrink w=${r.model_weight}`
    : r.ai_applied
    ? "✦ AI + 1C"
    : "Surowa 1C";

  return `
    <div class="card">
      <div class="card-header">
        <h2 class="card-title">Wynik Wyceny (${headerTag})</h2>
        <span class="ai-src-pill ${r.ai_applied || r.market_anchored ? "is-ai" : ""}">${srcPill}</span>
      </div>
      <div class="muted-xs" style="margin-bottom:8px;">Podatek ${Math.round(r.tax_rate * 100)}% · RD ${num(r.rd_sum, 0)} · Ekspozycja ${r.existing_match_exposure_pct}% / ${r.per_match_cap_pct}%</div>

      ${[...allFlags]
        .filter((f) => !f.startsWith("BAYESIAN_SHRINK") && !f.startsWith("MARKET_IMPLIED") && f !== "SUPER_PRZEWAGA_2_0" && f !== "AI_ADJUSTED")
        .map(
          (f) =>
            `<div class="alert-box ${f.includes("EV>25%") || f.includes("HOLD_CHECK_LINEUPS") || f.includes("HIGH_WIN_TAX") ? "danger" : "warn"}" style="margin-bottom:8px;">⚠️ ${
              f === "HOLD_CHECK_LINEUPS"
                ? "HOLD: EV > 15% — sprawdź wyjściowe szóstki/absencje zanim zagrasz (stawka wstrzymana dla bezpieczeństwa)"
                : esc(f)
            }</div>`
        )
        .join("")}

      <div class="detail-stack">
        ${r.selections
          .map(
            (s, idx) => `
          <div class="ev-sel-card action-${esc(s.action)}">
            <div class="ev-sel-top">
              <span class="ev-sel-name">${esc(s.selection)} · kurs ${num(s.odds_raw)} <span class="muted-xs">(eff ${num(s.odds_eff)})</span></span>
              <span class="action-badge ${esc(s.action)}">${esc(s.action)}</span>
            </div>
            <div class="ev-metrics-grid">
              <div class="ev-m-cell">
                <div class="ev-m-lbl">Model / Min Kurs</div>
                <div class="ev-m-val">${pct(s.p_model)} / ${s.min_odds != null ? `@${num(s.min_odds)}` : num(s.fair_odds)}</div>
              </div>
              <div class="ev-m-cell">
                <div class="ev-m-lbl">EV (po podatku)</div>
                <div class="ev-m-val ${s.ev_pct > 0 ? "pos" : "neg"}">${s.ev_pct >= 0 ? "+" : ""}${num(s.ev_pct)}%</div>
              </div>
              <div class="ev-m-cell">
                <div class="ev-m-lbl">Edge vs Mkt</div>
                <div class="ev-m-val ${(s.edge_vs_mkt_pp ?? 0) > 0 ? "pos" : (s.edge_vs_mkt_pp ?? 0) < 0 ? "neg" : ""}">${s.edge_vs_mkt_pp != null ? `${s.edge_vs_mkt_pp >= 0 ? "+" : ""}${num(s.edge_vs_mkt_pp)} pp` : "—"}</div>
              </div>
              <div class="ev-m-cell">
                <div class="ev-m-lbl">RD-Kelly %</div>
                <div class="ev-m-val">${num(s.stake_pct)}%</div>
              </div>
              <div class="ev-m-cell">
                <div class="ev-m-lbl">Stawka (j.)</div>
                <div class="ev-m-val">${num(s.stake_units)} j.${s.split_coupons > 1 ? ` (÷${s.split_coupons})` : ""}</div>
              </div>
              <div class="ev-m-cell">
                <div class="ev-m-lbl">Mkt Devig</div>
                <div class="ev-m-val">${s.p_market_devig != null ? pct(s.p_market_devig) : "1-kurs"}</div>
              </div>
            </div>
            ${
              s.sp_comparison
                ? `<div class="sp-cmp-strip">
                     Porównanie netto PL: <strong>Betclic 0%: ${s.sp_comparison.ev_betclic_0_pct >= 0 ? "+" : ""}${num(s.sp_comparison.ev_betclic_0_pct)}%</strong> ·
                     6%: ${s.sp_comparison.ev_betclic_6_pct >= 0 ? "+" : ""}${num(s.sp_comparison.ev_betclic_6_pct)}% ·
                     Superbet 12%+SP: ${s.sp_comparison.ev_superbet_12_sp_pct >= 0 ? "+" : ""}${num(s.sp_comparison.ev_superbet_12_sp_pct)}%
                   </div>`
                : ""
            }
            <div style="display:grid; grid-template-columns:1.35fr 1fr; gap:6px;">
              <button class="btn-secondary btn-log-selection" data-sel-idx="${idx}" style="padding:9px 10px; font-size:12px;">
                + Zaksięguj (${s.stake_units > 0 ? `${num(s.stake_units)} j.` : "własna"})
              </button>
              <button class="btn-secondary btn-add-ako" data-sel-idx="${idx}" style="padding:9px 10px; font-size:12px;">
                + Do AKO 0%
              </button>
            </div>
          </div>
        `
          )
          .join("")}
      </div>
    </div>
  `;
}

function renderAkoBuilderHtml() {
  const legs = state.ako.legs || [];
  const entries = state.bootstrap?.ledger_entries || [];
  const akoStaked = entries.filter((e) => e.market === "ako").reduce((a, b) => a + Number(b.stake_units || 0), 0);
  const totStaked = entries.reduce((a, b) => a + Number(b.stake_units || 0), 0);
  const akoSharePct = totStaked > 0 ? (100.0 * akoStaked) / totStaked : 0;

  let resHtml = "";
  const r = state.ako.result;
  if (r) {
    resHtml = `
      <div class="card">
        <div class="card-header">
          <h2 class="card-title">Wynik AKO (${esc(r.promo_label)})</h2>
          <span class="action-badge ${esc(r.action)}">${esc(r.action)}</span>
        </div>
        ${(r.flags || [])
          .map(
            (f) =>
              `<div class="alert-box ${f.includes("BLOCKED") || f.includes("NEGATIVE_EV") || f.includes("HIGH_WIN") ? "danger" : "warn"}" style="margin-bottom:8px;">⚠️ ${esc(f)}</div>`
          )
          .join("")}
        <div class="ev-metrics-grid">
          <div class="ev-m-cell">
            <div class="ev-m-lbl">Szansa / Fair</div>
            <div class="ev-m-val">${pct(r.p_ako)} / ${num(r.fair_odds_ako)}</div>
          </div>
          <div class="ev-m-cell">
            <div class="ev-m-lbl">Kurs / Eff</div>
            <div class="ev-m-val">${num(r.odds_raw_ako)} / ${num(r.odds_eff_ako)}</div>
          </div>
          <div class="ev-m-cell">
            <div class="ev-m-lbl">EV AKO</div>
            <div class="ev-m-val ${r.ev_ako_pct > 0 ? "pos" : "neg"}">${r.ev_ako_pct >= 0 ? "+" : ""}${num(r.ev_ako_pct)}%</div>
          </div>
          <div class="ev-m-cell">
            <div class="ev-m-lbl">vs Single 12%</div>
            <div class="ev-m-val">${r.avg_single_ev12_pct >= 0 ? "+" : ""}${num(r.avg_single_ev12_pct)}%</div>
          </div>
          <div class="ev-m-cell">
            <div class="ev-m-lbl">Bezpieczny Kelly</div>
            <div class="ev-m-val">${num(r.stake_pct)}% (${num(r.stake_units)} j.)</div>
          </div>
          <div class="ev-m-cell">
            <div class="ev-m-lbl">Log-Growth</div>
            <div class="ev-m-val">${num(r.expected_log_growth_bps, 1)} bps</div>
          </div>
        </div>
        ${
          state.bootstrap.health?.static_mode
            ? `<button id="btn-ako-log" class="btn-cyan" style="margin-top:10px; width:100%;">+ Zaksięguj kupon AKO w Dzienniku (${r.stake_units > 0 ? `${num(r.stake_units)} j.` : "1.00 j."})</button>`
            : ""
        }
      </div>
    `;
  }

  return `
    <div class="card">
      <div class="card-header">
        <h2 class="card-title">Bezpieczny Kreator AKO 0%</h2>
        <span class="card-meta">Udział AKO (Betclic 2.0): ${num(akoSharePct, 0)}% / 50%</span>
      </div>
      <div class="detail-stack">
        <div class="form-group">
          <label class="field-label">Reguła promocji PL</label>
          <select id="ako-promo-select">
            ${Object.entries(AKO_PROMO_PRESETS)
              .map(
                ([k, v]) =>
                  `<option value="${esc(k)}" ${state.ako.promoPreset === k ? "selected" : ""}>${esc(v.label)}</option>`
              )
              .join("")}
          </select>
        </div>

        ${
          legs.length === 0
            ? `<div class="empty-state" style="padding:18px 12px;">Koszyk AKO jest pusty.<br/>Wyceń mecze w zakładce <strong>Wycena EV 2.0</strong> (najlepiej z <strong>Bayesian Shrink</strong>!) i kliknij <strong>„+ Do AKO 0%”</strong> na 2–3 niezależnych meczach.</div>`
            : `<div class="detail-stack" style="gap:8px;">
                ${legs
                  .map(
                    (l, idx) => `
                  <div class="ako-leg-row">
                    <div>
                      <div style="font-size:12.5px; font-weight:700;">${esc(l.short_match)} · ${esc(l.market.toUpperCase())}: ${esc(l.selection)}</div>
                      <div class="muted-xs">p=${pct(l.p_model)} · kurs <strong>@${num(l.odds_raw)}</strong> · EV₀% ${(l.p_model * l.odds_raw - 1) >= 0 ? "+" : ""}${((l.p_model * l.odds_raw - 1) * 100).toFixed(1)}%</div>
                    </div>
                    <button class="mini-chip btn-ako-rem" data-ako-idx="${idx}">✕</button>
                  </div>`
                  )
                  .join("")}
              </div>
              <div style="display:grid; grid-template-columns:1fr 1.6fr; gap:8px;">
                <button id="btn-ako-clear" class="btn-secondary">Wyczyść</button>
                <button id="btn-ako-calc" class="btn-cyan">Policz EV AKO & Kelly</button>
              </div>`
        }
      </div>
    </div>
    ${resHtml}
  `;
}

function wireAkoBuilderEvents() {
  document.getElementById("ako-promo-select")?.addEventListener("change", (ev) => {
    state.ako.promoPreset = ev.target.value;
    state.ako.result = null;
    renderEvView();
  });
  document.querySelectorAll(".btn-ako-rem").forEach((b) => {
    b.addEventListener("click", () => {
      state.ako.legs.splice(Number(b.dataset.akoIdx), 1);
      state.ako.result = null;
      renderEvView();
    });
  });
  document.getElementById("btn-ako-clear")?.addEventListener("click", () => {
    state.ako.legs = [];
    state.ako.result = null;
    renderEvView();
  });
  document.getElementById("btn-ako-calc")?.addEventListener("click", async () => {
    if (state.ako.legs.length < 2) {
      showToast("Dodaj co najmniej 2 zdarzenia z różnych meczów", true);
      return;
    }
    try {
      state.ako.result = await apiFetch("/api/ako", {
        method: "POST",
        body: JSON.stringify({
          legs: state.ako.legs,
          promo_preset: state.ako.promoPreset,
          bankroll: state.ev.bankroll,
          kelly_frac: 0.25,
        }),
      });
      renderEvView();
    } catch (err) {
      showToast(err.message, true);
    }
  });
  document.getElementById("btn-ako-log")?.addEventListener("click", async () => {
    if (!staticEngine || !state.ako.result) return;
    try {
      const res = staticEngine.logAkoBet({
        legs: state.ako.legs,
        promo_preset: state.ako.promoPreset,
        bankroll: state.ev.bankroll,
        stake_units: state.ako.result.stake_units > 0 ? state.ako.result.stake_units : 1.0,
      });
      state.ako.legs = [];
      state.ako.result = null;
      showToast(`Zaksięgowano kupon ${res.entry.bet_id}`);
      await loadBootstrap(true);
    } catch (err) {
      showToast(err.message, true);
    }
  });
}

function wireEvLogButtons() {
  document.querySelectorAll(".btn-add-ako").forEach((btn) => {
    btn.addEventListener("click", () => {
      const r = state.ev.result;
      if (!r) return;
      const sel = r.selections[Number(btn.dataset.selIdx)];
      if (state.ako.legs.some((l) => l.match_id === r.match_id)) {
        showToast("Ten mecz jest już na kuponie AKO (zakaz korelacji!)", true);
        return;
      }
      const mObj = (state.bootstrap?.matches || []).find((x) => x.match_id === r.match_id);
      state.ako.legs.push({
        match_id: r.match_id,
        short_match: `${shortTeam(r.home_team)}–${shortTeam(r.away_team)}`,
        date: mObj?.date || "",
        market: r.market,
        selection: sel.selection,
        line: r.line,
        odds_raw: sel.odds_raw,
        p_model: sel.p_model,
        rd_sum: r.rd_sum || 102,
        label: `${shortTeam(r.home_team)} vs ${shortTeam(r.away_team)} (${sel.selection})`,
      });
      state.ako.result = null;
      showToast(`Dodano do AKO (${state.ako.legs.length} zd.)`);
      renderEvView();
    });
  });

  document.querySelectorAll(".btn-log-selection").forEach((btn) => {
    btn.addEventListener("click", () => {
      const r = state.ev.result;
      if (!r) return;
      const sel = r.selections[Number(btn.dataset.selIdx)];
      state.pendingLogBet = {
        match_id: r.match_id,
        home_team: r.home_team,
        away_team: r.away_team,
        market: r.market,
        selection: sel.selection,
        odds_taken: sel.odds_raw,
        odds_eff: sel.odds_eff,
        p_model: sel.p_model,
        ev_pct: sel.ev_pct,
        edge_vs_devig: sel.edge_vs_mkt_pp != null ? sel.edge_vs_mkt_pp / 100.0 : null,
        line: r.line,
        tax_rate: r.tax_rate,
        bankroll_at_bet: state.ev.bankroll,
        suggested_stake: sel.stake_units > 0 ? sel.stake_units : 1.0,
        home_absent: [...state.ev.homeAbsent],
        away_absent: [...state.ev.awayAbsent],
        allow_top1_opposite_stack: state.ev.allowStack,
      };
      document.getElementById("logbet-desc").textContent = `${shortTeam(r.home_team)} vs ${shortTeam(r.away_team)}`;
      document.getElementById("logbet-summary-box").innerHTML = `
        <div>Rynek: <strong>${esc(r.market.toUpperCase())}</strong> · Typ: <strong>${esc(sel.selection)}</strong></div>
        <div>Kurs: <strong>${num(sel.odds_raw)}</strong> → Eff: <strong>${num(sel.odds_eff)}</strong> (podatek ${Math.round(r.tax_rate * 100)}%)</div>
        <div>Model: <strong>${pct(sel.p_model)}</strong> · EV: <strong>${sel.ev_pct >= 0 ? "+" : ""}${num(sel.ev_pct)}%</strong></div>
      `;
      document.getElementById("logbet-stake").value = state.pendingLogBet.suggested_stake;
      openModal("modal-log-bet");
    });
  });
}

async function confirmLogBet() {
  const b = state.pendingLogBet;
  if (!b) return;
  const stake = Number(document.getElementById("logbet-stake").value);
  const bookmaker = document.getElementById("logbet-book").value.trim() || "PL_Book";
  if (!Number.isFinite(stake) || stake <= 0) {
    showToast("Podaj poprawną stawkę > 0", true);
    return;
  }
  const btn = document.getElementById("btn-logbet-confirm");
  btn.disabled = true;
  try {
    const res = await apiFetch("/api/bets", {
      method: "POST",
      body: JSON.stringify({
        match_id: b.match_id,
        market: b.market,
        selection: b.selection,
        odds_taken: b.odds_taken,
        stake_units: stake,
        p_model: b.p_model,
        line: b.line,
        bankroll_at_bet: b.bankroll_at_bet,
        tax_rate: b.tax_rate,
        bookmaker,
        edge_vs_devig: b.edge_vs_devig,
        home_absent: b.home_absent,
        away_absent: b.away_absent,
        allow_top1_opposite_stack: b.allow_top1_opposite_stack,
        ai_mode: state.ev.useAi ? "full" : "off",
      }),
    });
    closeModal("modal-log-bet");
    if (res.warnings?.length) {
      showToast(res.warnings[0], true);
    } else {
      showToast(`Zaksięgowano ${res.entry.bet_id}`);
    }
    await loadBootstrap(true);
  } catch (err) {
    showToast(err.message, true);
  } finally {
    btn.disabled = false;
  }
}

// ── Screen 5: Bet Ledger & CLV Tracker ──────────────────────────────────────

function renderEquitySvg(entries) {
  const settled = [...entries].reverse().filter((e) => ["won", "lost", "void"].includes(e.status));
  if (settled.length < 2) return "";
  let cum = 0;
  const pts = [0];
  for (const e of settled) {
    cum += Number(e.pnl_units || 0);
    pts.push(cum);
  }
  const minV = Math.min(...pts, 0);
  const maxV = Math.max(...pts, 0.5);
  const span = maxV - minV || 1;
  const W = 320;
  const H = 86;
  const coords = pts.map((v, i) => {
    const x = (i / (pts.length - 1)) * (W - 12) + 6;
    const y = H - 8 - ((v - minV) / span) * (H - 16);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  const zeroY = (H - 8 - ((0 - minV) / span) * (H - 16)).toFixed(1);
  const color = cum >= 0 ? "#10B981" : "#FB7185";
  return `
    <div class="card">
      <div class="card-header">
        <h2 class="card-title">Krzywa PnL (rozliczone zakłady)</h2>
        <span class="card-meta" style="color:${color}">${cum >= 0 ? "+" : ""}${cum.toFixed(2)} j.</span>
      </div>
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="86" style="display:block">
        <line x1="6" y1="${zeroY}" x2="${W - 6}" y2="${zeroY}" stroke="#24324A" stroke-dasharray="4 4" stroke-width="1"/>
        <polyline fill="none" stroke="${color}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round" points="${coords.join(" ")}"/>
      </svg>
    </div>
  `;
}

// ── Ty vs Model AI (1-Tap Typer persisted in localStorage) ──────────────────

function getTyperStorageKey() {
  return state.activeLeague === "IT_M" ? "it_typer_picks_v1" : "pl_typer_picks_v1";
}

function loadTyperPicks() {
  try {
    const raw = localStorage.getItem(getTyperStorageKey());
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? parsed : {};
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
    row.addEventListener("click", () => openMatchDetail(row.dataset.openMatch));
  });

  document.getElementById("btn-typer-export")?.addEventListener("click", () => {
    const blob = new Blob([JSON.stringify({ picks: loadTyperPicks(), exported_at: new Date().toISOString() }, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `plusliga_typer_${new Date().toISOString().slice(0, 10)}.json`;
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
      const incoming = data?.picks && typeof data.picks === "object" ? data.picks : data;
      const merged = { ...loadTyperPicks(), ...incoming };
      saveTyperPicksMap(merged);
      renderLedgerView();
      showToast(`Zaimportowano ${Object.keys(incoming).length} typów`);
    } catch {
      showToast("Nieprawidłowy plik JSON", true);
    }
  });
}

function _legacyRenderLedgerViewUnused() {
  const rep = state.bootstrap.ledger_report || {};
  const ov = rep.overall || {};
  const entries = state.bootstrap.ledger_entries || [];

  const filtered = entries.filter((e) => {
    if (state.ledgerFilter === "open") return e.status === "open";
    if (state.ledgerFilter === "settled") return e.status !== "open";
    return true;
  });

  const settledCntTotal = Object.keys(state.bootstrap.settled_results || {}).length;
  const syncTs = state.bootstrap.bundle_generated_at_utc ? formatUtcShort(state.bootstrap.bundle_generated_at_utc) : "live";
  const el = document.getElementById("ledger-content");
  el.innerHTML = `
    <div class="kpi-grid">
      <div class="kpi-card primary">
        <div class="kpi-label">Śr. CLV (Główny KPI)</div>
        <div class="kpi-value" style="color:var(--home)">${ov.mean_clv_pct != null ? `${ov.mean_clv_pct >= 0 ? "+" : ""}${num(ov.mean_clv_pct)}%` : "—"}</div>
        <div class="kpi-sub">Bicie linii: ${ov.clv_beat_rate_pct != null ? `${num(ov.clv_beat_rate_pct, 0)}%` : "—"} (n=${ov.n_clv || 0})</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">PnL / ROI</div>
        <div class="kpi-value" style="color:${(ov.pnl_units || 0) >= 0 ? "var(--away)" : "var(--danger)"}">${ov.pnl_units != null ? `${ov.pnl_units >= 0 ? "+" : ""}${num(ov.pnl_units)} j.` : "0.00 j."}</div>
        <div class="kpi-sub">ROI: ${ov.roi_pct != null ? `${num(ov.roi_pct)}%` : "—"} · Max DD: ${num(ov.max_drawdown_units || 0)} j.</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Expected EV</div>
        <div class="kpi-value">${ov.expected_ev_pct != null ? `${ov.expected_ev_pct >= 0 ? "+" : ""}${num(ov.expected_ev_pct)}%` : "—"}</div>
        <div class="kpi-sub">Łącznie zakładów: ${ov.n_bets || 0}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Bankroll (${state.ev.autoBankroll ? "Auto" : "Stały"})</div>
        <div class="kpi-value">${num(state.ev.bankroll, 1)} j.</div>
        <div class="kpi-sub">Otwarte: ${rep.n_open || 0} · Rozl.: ${rep.n_settled || 0} · Hit: ${ov.hit_rate_pct != null ? `${num(ov.hit_rate_pct, 0)}%` : "—"}</div>
      </div>
    </div>

    ${renderEquitySvg(entries)}

    ${
      state.bootstrap.health?.static_mode
        ? `<div class="card ledger-tools-card">
            <div class="ledger-tools-top">
              <span class="muted-xs">Sync: <strong>${esc(syncTs)}</strong> · Baza wyników 26/27: <strong>${settledCntTotal}</strong></span>
              <label class="ledger-auto-br">
                <input type="checkbox" id="chk-auto-bankroll" ${state.ev.autoBankroll ? "checked" : ""} />
                <span>Auto-bankroll (+PnL)</span>
              </label>
            </div>
            <div class="ledger-tools-actions">
              <button id="btn-ledger-export" class="btn-secondary" style="padding:7px 10px; font-size:12px;">⬇ Eksport JSON</button>
              <button id="btn-ledger-import" class="btn-secondary" style="padding:7px 10px; font-size:12px;">⬆ Import / Scal JSON</button>
              <input id="inp-ledger-import" type="file" accept="application/json,.json" class="hidden" />
            </div>
          </div>`
        : ""
    }

    <div style="display:flex; gap:8px; align-items:center;">
      <div class="segmented-control" style="flex:1">
        <button class="seg-btn ${state.ledgerFilter === "all" ? "active" : ""}" data-lf="all">Wszystkie (${entries.length})</button>
        <button class="seg-btn ${state.ledgerFilter === "open" ? "active" : ""}" data-lf="open">Otwarte (${rep.n_open || 0})</button>
        <button class="seg-btn ${state.ledgerFilter === "settled" ? "active" : ""}" data-lf="settled">Rozliczone (${rep.n_settled || 0})</button>
      </div>
      <button id="btn-settle-all" class="btn-cyan-sm" style="height:40px; white-space:nowrap;">Auto-rozlicz</button>
    </div>

    ${
      filtered.length === 0
        ? `<div class="empty-state">Dziennik jest pusty. Możesz zaimportować swoją historię z pliku JSON powyżej.</div>`
        : `<div class="detail-stack">${filtered
            .map(
              (b) => `
          <div class="bet-card">
            <div class="ev-sel-top">
              <div>
                <div style="font-size:13.5px; font-weight:700">${esc(shortTeam(b.home_team))} vs ${esc(shortTeam(b.away_team))}</div>
                <div class="muted-xs">${esc(b.date)} · ${esc(b.bookmaker)} · ${esc(String(b.market || "").toUpperCase())}: <strong>${esc(b.selection)}</strong></div>
              </div>
              <span class="bet-status ${esc(b.status)}">${esc(b.status)}</span>
            </div>
            <div class="ev-metrics-grid">
              <div class="ev-m-cell">
                <div class="ev-m-lbl">Kurs / Eff (${Math.round((b.tax_rate || 0) * 100)}%)</div>
                <div class="ev-m-val">${num(b.odds_taken)} / ${num(b.odds_eff)}</div>
              </div>
              <div class="ev-m-cell">
                <div class="ev-m-lbl">Stawka / EV</div>
                <div class="ev-m-val">${num(b.stake_units)} j. · ${(b.ev_at_bet * 100).toFixed(1)}%</div>
              </div>
              <div class="ev-m-cell">
                <div class="ev-m-lbl">${b.pnl_units != null ? "PnL" : "CLV"}</div>
                <div class="ev-m-val ${(b.pnl_units ?? b.clv_odds_pct ?? 0) >= 0 ? "pos" : "neg"}">
                  ${
                    b.pnl_units != null
                      ? `${b.pnl_units >= 0 ? "+" : ""}${num(b.pnl_units)} j.`
                      : b.clv_odds_pct != null
                      ? `${b.clv_odds_pct >= 0 ? "+" : ""}${num(b.clv_odds_pct)}%`
                      : "—"
                  }
                </div>
              </div>
            </div>
            ${
              b.clv_odds_pct == null
                ? `<button class="btn-secondary btn-open-closing" data-bet-id="${esc(b.bet_id)}" data-bet-desc="${esc(shortTeam(b.home_team))} vs ${esc(shortTeam(b.away_team))} (${esc(b.selection)})" style="padding:8px 10px; font-size:12px;">+ Dodaj kurs zamknięcia (CLV)</button>`
                : `<div class="muted-xs">CLV: <strong>${b.clv_odds_pct >= 0 ? "+" : ""}${num(b.clv_odds_pct)}%</strong> (p_close=${pct(b.p_close_devig)})</div>`
            }
            ${
              state.bootstrap.health?.static_mode
                ? `<div style="display:grid; grid-template-columns:${b.status === "open" ? "repeat(4,1fr)" : "1fr"}; gap:6px;">
                     ${
                       b.status === "open"
                         ? `<button class="btn-secondary btn-static-settle" data-bet-id="${esc(b.bet_id)}" data-outcome="won" style="padding:7px; font-size:11.5px; color:var(--away)">✓ Wygr.</button>
                            <button class="btn-secondary btn-static-settle" data-bet-id="${esc(b.bet_id)}" data-outcome="lost" style="padding:7px; font-size:11.5px; color:var(--danger)">✕ Przegr.</button>
                            <button class="btn-secondary btn-static-settle" data-bet-id="${esc(b.bet_id)}" data-outcome="void" style="padding:7px; font-size:11.5px;">↺ Zwrot</button>`
                         : ""
                     }
                     <button class="btn-secondary btn-static-delete" data-bet-id="${esc(b.bet_id)}" style="padding:7px; font-size:11.5px; color:var(--muted);">🗑 Usuń</button>
                   </div>`
                : ""
            }
          </div>
        `
            )
            .join("")}</div>`
    }
  `;

  el.querySelectorAll(".btn-static-settle").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!staticEngine) return;
      staticEngine.settleManual(btn.dataset.betId, btn.dataset.outcome);
      showToast("Zakład rozliczony w dzienniku telefonu");
      await loadBootstrap(true);
    });
  });

  el.querySelectorAll(".btn-static-delete").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!staticEngine) return;
      if (!window.confirm("Usunąć ten wpis z dziennika telefonu?")) return;
      try {
        staticEngine.deleteBet(btn.dataset.betId);
        showToast("Usunięto wpis z dziennika");
        await loadBootstrap(true);
      } catch (err) {
        showToast(err.message, true);
      }
    });
  });

  document.getElementById("chk-auto-bankroll")?.addEventListener("change", (ev) => {
    state.ev.autoBankroll = Boolean(ev.target.checked);
    localStorage.setItem("pl_auto_bankroll", state.ev.autoBankroll ? "1" : "0");
    syncEffectiveBankroll();
    renderLedgerView();
    showToast(state.ev.autoBankroll ? `Auto-bankroll aktywny (${num(state.ev.bankroll, 1)} j.)` : "Stały bankroll");
  });

  document.getElementById("btn-ledger-export")?.addEventListener("click", () => {
    if (!staticEngine) return;
    const jsonStr = staticEngine.exportLedgerJson();
    const blob = new Blob([jsonStr], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `plusliga-dziennik-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
    showToast("Wyeksportowano kopię dziennika JSON");
  });

  document.getElementById("btn-ledger-import")?.addEventListener("click", () => {
    document.getElementById("inp-ledger-import")?.click();
  });

  document.getElementById("inp-ledger-import")?.addEventListener("change", async (ev) => {
    const file = ev.target.files?.[0];
    if (!file || !staticEngine) return;
    try {
      const txt = await file.text();
      const res = staticEngine.importLedgerJson(txt);
      showToast(`Scalono kopię: +${res.added} nowych (łącznie ${res.total})`);
      await loadBootstrap(true);
    } catch (err) {
      showToast(err.message || "Błąd importu JSON", true);
    } finally {
      ev.target.value = "";
    }
  });

  el.querySelectorAll("[data-lf]").forEach((b) => {
    b.addEventListener("click", () => {
      state.ledgerFilter = b.dataset.lf;
      renderLedgerView();
    });
  });

  document.getElementById("btn-settle-all")?.addEventListener("click", async () => {
    try {
      const res = await apiFetch("/api/bets/settle", { method: "POST" });
      showToast(`Rozliczono: ${res.settlement.settled_now}, otwarte: ${res.settlement.still_open}`);
      await loadBootstrap(true);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  el.querySelectorAll(".btn-open-closing").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("closing-bet-id").value = btn.dataset.betId;
      document.getElementById("closing-bet-desc").textContent = btn.dataset.betDesc;
      const ownEl = document.getElementById("closing-own-odds");
      const oppEl = document.getElementById("closing-opp-odds");
      if (ownEl) ownEl.value = "";
      if (oppEl) oppEl.value = "";
      openModal("modal-closing");
    });
  });
}

async function saveClosingOdds() {
  const betId = document.getElementById("closing-bet-id").value;
  const ownVal = Number(String(document.getElementById("closing-own-odds")?.value || "").trim().replace(",", "."));
  const oppRaw = String(document.getElementById("closing-opp-odds")?.value || "").trim().replace(",", ".");
  if (!Number.isFinite(ownVal) || ownVal <= 1.0) {
    showToast("Podaj poprawny kurs zamknięcia dla Twojego typu (> 1.00)", true);
    return;
  }
  let oppVal = oppRaw ? Number(oppRaw) : null;
  if (oppVal !== null && (!Number.isFinite(oppVal) || oppVal <= 1.0)) {
    showToast("Kurs przeciwny musi być > 1.00 (lub zostaw puste dla szac. 5% marży)", true);
    return;
  }
  if (oppVal === null) {
    // Estimate opposite side assuming ~5% standard 2-way overround (1/own + 1/opp = 1.05)
    const impOpp = Math.max(0.02, 1.05 - 1.0 / ownVal);
    oppVal = Number((1.0 / impOpp).toFixed(3));
  }
  const devig = document.getElementById("closing-devig").value;
  try {
    const res = await apiFetch(`/api/bets/${encodeURIComponent(betId)}/closing`, {
      method: "POST",
      body: JSON.stringify({ closing_odds: [ownVal, oppVal], selection_index: 0, devig_method: devig }),
    });
    closeModal("modal-closing");
    showToast(`CLV zapisany: ${res.entry.clv_odds_pct >= 0 ? "+" : ""}${num(res.entry.clv_odds_pct)}%`);
    await loadBootstrap(true);
  } catch (err) {
    showToast(err.message, true);
  }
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
    const next = state.theme === "light" ? "dark" : "light";
    applyTheme(next);
    showToast(next === "light" ? "Motyw dzienny: Court Paper" : "Motyw nocny: Arena Broadcast");
  });
  applyTheme(state.theme);
  document.getElementById("btn-pin").addEventListener("click", () => {
    document.getElementById("pin-input").value = state.pin;
    openModal("modal-pin");
  });

  document.getElementById("match-search").addEventListener("input", (ev) => {
    state.matchSearch = ev.target.value;
    renderMatchesView();
  });

  document.getElementById("accuracy-trust-strip")?.addEventListener("click", () => {
    state.rankingSubtab = "accuracy";
    setActiveTab("ranking");
  });

  document.querySelectorAll("#league-switcher [data-league]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const nextLg = btn.dataset.league === "IT_M" ? "IT_M" : "PL_M";
      if (state.activeLeague === nextLg) return;
      state.activeLeague = nextLg;
      try {
        localStorage.setItem("vb_active_league", nextLg);
      } catch {}
      state.detailMatchId = null;
      state.detailData = null;
      state.recaps = null;
      state.ev.matchId = "";
      state.ev.result = null;
      state.matchFilter = "all";
      state.matchSearch = "";
      state.matchesMode = "upcoming";
      _playoffSimCache = null;
      const inp = document.getElementById("match-search");
      if (inp) {
        inp.value = "";
        inp.placeholder =
          nextLg === "IT_M"
            ? "Szukaj klubu (np. Perugia, Trentino, Lube, Milano)..."
            : "Szukaj drużyny (np. Lublin, ZAKSA, Zawiercie)...";
      }
      if (window.location.hash) history.replaceState(null, "", window.location.pathname);
      await loadBootstrap(true);
      showToast(nextLg === "IT_M" ? "Przełączono na 🇮🇹 SuperLega (Włochy)" : "Przełączono na 🇵🇱 PlusLiga (Polska)");
    });
  });

  document.querySelectorAll("[data-ranking-sub]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.rankingSubtab = btn.dataset.rankingSub;
      renderRankingView();
    });
  });

  // Match Detail Floating Dock & Shock Sheet removed in v7.12 (guarded safely)
  document.getElementById("btn-open-shock")?.addEventListener("click", openShockSheet);
  document.getElementById("btn-detail-to-ev")?.addEventListener("click", () => setActiveTab("matches"));
  document.getElementById("shock-player-search")?.addEventListener("input", handlePlayerSearchInput);
  document.getElementById("btn-shock-clear")?.addEventListener("click", () => {
    state.shockDraft.home = [];
    state.shockDraft.away = [];
    state.shockDraft.allowStack = false;
    const chk = document.getElementById("shock-allow-stack");
    if (chk) chk.checked = false;
    renderShockSheetContent();
  });
  document.getElementById("btn-shock-apply")?.addEventListener("click", applyShockFromSheet);

  // Closing Odds & Log Bet & PIN Modals
  document.getElementById("btn-closing-save").addEventListener("click", saveClosingOdds);
  document.getElementById("btn-logbet-confirm").addEventListener("click", confirmLogBet);

  document.getElementById("btn-pin-save").addEventListener("click", async () => {
    state.pin = document.getElementById("pin-input").value.trim();
    localStorage.setItem("pl_app_pin", state.pin);
    try {
      await apiFetch("/api/auth/verify", { method: "POST" });
      closeModal("modal-pin");
      showToast("PIN zweryfikowany poprawnie");
    } catch (err) {
      showToast(err.message, true);
    }
  });
  document.getElementById("btn-pin-clear").addEventListener("click", () => {
    state.pin = "";
    localStorage.removeItem("pl_app_pin");
    closeModal("modal-pin");
    showToast("Usunięto zapisany PIN");
  });

  // Close overlays on backdrop or X button
  document.querySelectorAll("[data-close-modal]").forEach((b) => {
    b.addEventListener("click", () => closeModal(b.dataset.closeModal));
  });
  document.querySelectorAll(".sheet-overlay").forEach((ov) => {
    ov.addEventListener("click", (ev) => {
      if (ev.target === ov) ov.classList.add("hidden");
    });
  });

  // PWA Service Worker & Install Prompt
  if ("serviceWorker" in navigator) {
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
