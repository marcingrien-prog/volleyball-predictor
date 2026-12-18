/* ==========================================================================
   PlusLiga v7.0 — Native Visual UI Components (0 PLN, Zero CDN, 60 FPS SVG)
   - 14 Official Club Logos (local offline cache + instant SVG shield fallback)
   - Semicircular 180° SVG Split-Gauge for 1/2 Win Probabilities
   - 2-Column Probability Bar Matrix for Exact Set Scores (3:0..0:3)
   - Vertical Mini-Bars for Match Length (3 / 4 / 5 sets)
   - True 3-Modal Gaussian Density Curve (SVG + 60 FPS ClipPath O/U slider)
   ========================================================================== */

export const ASSET_VERSION = "7.10";

export const CLUB_BRANDING = {
  pl_m_luk_lublin: {
    short: "LUK Lublin",
    code: "LUK",
    primary: "#FFB800",
    accent: "#F8FAFC",
    arena: "Hala Globus · Lublin",
    keywords: ["lublin", "bogdanka", "luk"],
  },
  pl_m_warta_zawiercie: {
    short: "Warta Zawiercie",
    code: "ZAW",
    primary: "#22C55E",
    accent: "#FDE047",
    arena: "Zawiercie",
    keywords: ["zawiercie", "warta", "aluron"],
  },
  pl_m_projekt_warszawa: {
    short: "Projekt Warszawa",
    code: "PRW",
    primary: "#6366F1",
    accent: "#F43F5E",
    arena: "Torwar · Warszawa",
    keywords: ["warszawa", "projekt"],
  },
  pl_m_asseco_resovia_rzeszow: {
    short: "Resovia Rzeszów",
    code: "RES",
    primary: "#E11D48",
    accent: "#F8FAFC",
    arena: "Podpromie · Rzeszów",
    keywords: ["rzeszow", "resovia", "asseco"],
  },
  pl_m_zaksa_kedzierzyn_kozle: {
    short: "ZAKSA K-Koźle",
    code: "ZAK",
    primary: "#2E7CF6",
    accent: "#EF4444",
    arena: "Hala Azoty · K-Koźle",
    keywords: ["zaksa", "kedzierzyn"],
  },
  pl_m_skra_belchatow: {
    short: "Skra Bełchatów",
    code: "SKR",
    primary: "#FDE047",
    accent: "#94A3B8",
    arena: "Hala Energia · Bełchatów",
    keywords: ["skra", "belchatow"],
  },
  pl_m_trefl_gdansk: {
    short: "Trefl Gdańsk",
    code: "TRE",
    primary: "#F59E0B",
    accent: "#0EA5E9",
    arena: "Ergo Arena · Gdańsk",
    keywords: ["trefl", "gdansk"],
  },
  pl_m_slepsk_suwalki: {
    short: "Ślepsk Suwałki",
    code: "SLE",
    primary: "#38BDF8",
    accent: "#F0F9FF",
    arena: "Suwałki Arena",
    keywords: ["slepsk", "suwalki"],
  },
  pl_m_azs_olsztyn: {
    short: "AZS Olsztyn",
    code: "OLS",
    primary: "#10B981",
    accent: "#ECFDF5",
    arena: "Urania · Olsztyn",
    keywords: ["olsztyn", "indykpol", "azs"],
  },
  pl_m_barkom_kazany_lwow: {
    short: "Jastrz. Barkom",
    code: "BAR",
    primary: "#F97316",
    accent: "#FDBA74",
    arena: "HWS Jastrzębie-Zdrój",
    keywords: ["barkom", "lwow"],
  },
  pl_m_norwid_czestochowa: {
    short: "Norwid Częst.",
    code: "NOR",
    primary: "#06B6D4",
    accent: "#BAE6FD",
    arena: "Hala Częstochowa",
    keywords: ["norwid", "czestochowa"],
  },
  pl_m_chks_chelm: {
    short: "ChKS Chełm",
    code: "CHE",
    primary: "#84CC16",
    accent: "#F1F5F9",
    arena: "MOSiR · Chełm",
    keywords: ["chelm", "chks"],
  },
  pl_m_cuprum_stilon_gorzow: {
    short: "Stilon Gorzów",
    code: "GOR",
    primary: "#60A5FA",
    accent: "#FB923C",
    arena: "Arena Gorzów",
    keywords: ["gorzow", "stilon", "cuprum"],
  },
  pl_m_gks_katowice: {
    short: "GKS Katowice",
    code: "GKS",
    primary: "#EAB308",
    accent: "#16A34A",
    arena: "Szopienice · Katowice",
    keywords: ["katowice", "gks"],
  },
};

function normText(s) {
  return String(s || "")
    .replace(/ł/g, "l")
    .replace(/Ł/g, "L")
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .trim();
}

function escAttr(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

export function getClubMeta(clubId, teamName = "") {
  if (clubId && CLUB_BRANDING[clubId]) {
    return { club_id: clubId, ...CLUB_BRANDING[clubId] };
  }
  const n = normText(teamName || clubId);
  for (const [cid, meta] of Object.entries(CLUB_BRANDING)) {
    if (meta.keywords.some((kw) => n.includes(kw))) {
      return { club_id: cid, ...meta };
    }
  }
  const clean = String(teamName || "KLUB").trim();
  const code = normText(clean).replace(/[^a-z0-9]/g, "").slice(0, 3).toUpperCase() || "PL";
  return {
    club_id: clubId || "",
    short: clean.slice(0, 16),
    code,
    primary: "#38BDF8",
    accent: "#E2E8F0",
    arena: "",
    keywords: [],
  };
}

export function shortClubName(clubId, teamName = "") {
  const meta = getClubMeta(clubId, teamName);
  if (meta.club_id && CLUB_BRANDING[meta.club_id]) return meta.short;
  return String(teamName || meta.short)
    .replace("Podziemia Kredowe ", "")
    .replace("Energa Indykpol ", "")
    .replace("PGE GiEK ", "")
    .replace("Aluron CMC ", "")
    .replace("BOGDANKA ", "")
    .replace("NEONET ", "")
    .replace("Energa ", "")
    .replace("Asseco ", "")
    .replace("PGE ", "")
    .trim();
}

/**
 * Render an official club crest inside a glass OLED medallion with instant inline SVG fallback.
 * Sizes: 'xs' (22px), 'sm' (28px), 'md' (36px), 'lg' (56px)
 */
export function renderClubBadge(clubId, teamName = "", size = "md") {
  const meta = getClubMeta(clubId, teamName);
  const hasLocalLogo = Boolean(meta.club_id && CLUB_BRANDING[meta.club_id]);
  const logoSrc = hasLocalLogo ? `/static/logos/${meta.club_id}.png?v=${ASSET_VERSION}` : "";
  const fallbackSvg = `
    <svg class="club-svg-fb" viewBox="0 0 40 40" aria-hidden="true">
      <defs>
        <linearGradient id="g-${escAttr(meta.code)}" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="${escAttr(meta.primary)}" stop-opacity="0.95"/>
          <stop offset="100%" stop-color="${escAttr(meta.primary)}" stop-opacity="0.35"/>
        </linearGradient>
      </defs>
      <path d="M20 3 L34 8.5 V20.5 C34 29 27.6 34.8 20 37.5 C12.4 34.8 6 29 6 20.5 V8.5 Z"
            fill="#101829" stroke="url(#g-${escAttr(meta.code)})" stroke-width="2.2"/>
      <text x="20" y="24" text-anchor="middle" fill="#F8FAFC" font-size="10.5" font-weight="800" font-family="system-ui,sans-serif">${escAttr(meta.code)}</text>
    </svg>
  `;

  if (!hasLocalLogo) {
    return `<span class="club-medallion sz-${size} is-svg" style="--club-c:${escAttr(meta.primary)}">${fallbackSvg}</span>`;
  }

  return `
    <span class="club-medallion sz-${size}" style="--club-c:${escAttr(meta.primary)}">
      <img src="${escAttr(logoSrc)}" alt="${escAttr(meta.short)}" loading="lazy" decoding="async"
           onerror="this.style.display='none'; this.nextElementSibling.style.display='block';" />
      <span class="club-fb-wrap" style="display:none">${fallbackSvg}</span>
    </span>
  `;
}

/**
 * Semicircular 180° SVG Split-Gauge for 1/2 Win Probabilities (Arena Broadcast + Court Paper).
 */
export function renderSemiGaugeSvg(pHome, pRawHome = null, showRawMarker = false) {
  const ph = Math.min(Math.max(Number(pHome || 0.5), 0.01), 0.99);
  const pa = 1 - ph;
  const cx = 110;
  const cy = 84;
  const r = 68;
  // Semicircle path from left (42,84) -> top -> right (178,84) with pathLength="100"
  const arcD = `M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`;
  const homeLen = (ph * 100).toFixed(2);
  const awayLen = (pa * 100).toFixed(2);

  // Optional raw 1C tick marker along the arc when AI or Shock shifted the probability
  let rawMarkerSvg = "";
  if (showRawMarker && pRawHome != null && Math.abs(Number(pRawHome) - ph) >= 0.005) {
    const pr = Math.min(Math.max(Number(pRawHome), 0.02), 0.98);
    const angleRad = Math.PI * (1 - pr); // pi = left (0%), 0 = right (100%)
    const x1 = (cx + (r - 8.5) * Math.cos(angleRad)).toFixed(1);
    const y1 = (cy - (r - 8.5) * Math.sin(angleRad)).toFixed(1);
    const x2 = (cx + (r + 8.5) * Math.cos(angleRad)).toFixed(1);
    const y2 = (cy - (r + 8.5) * Math.sin(angleRad)).toFixed(1);
    rawMarkerSvg = `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#FFFFFF" stroke-width="2.5" stroke-linecap="round" opacity="0.92"><title>Surowa 1C: ${(pr * 100).toFixed(1)}%</title></line>`;
  }

  return `
    <div class="hero-gauge-wrap">
      <svg class="hero-gauge-svg" viewBox="0 0 220 96" aria-label="Szanse 1/2">
        <defs>
          <linearGradient id="gauge-home-g" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stop-color="var(--home)"/>
            <stop offset="100%" stop-color="var(--home-strong, var(--home))"/>
          </linearGradient>
          <linearGradient id="gauge-away-g" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stop-color="var(--away)"/>
            <stop offset="100%" stop-color="var(--away-strong, var(--away))"/>
          </linearGradient>
        </defs>
        <path d="${arcD}" fill="none" stroke="var(--gauge-track, rgba(255,255,255,0.08))" stroke-width="11" stroke-linecap="round"/>
        <path d="${arcD}" pathLength="100" fill="none" stroke="url(#gauge-home-g)" stroke-width="11" stroke-linecap="round"
              stroke-dasharray="${homeLen} 100" class="gauge-arc-home"/>
        <path d="${arcD}" pathLength="100" fill="none" stroke="url(#gauge-away-g)" stroke-width="11" stroke-linecap="round"
              stroke-dasharray="${awayLen} 100" stroke-dashoffset="-${homeLen}" class="gauge-arc-away"/>
        ${rawMarkerSvg}
        <text x="${cx}" y="${cy - 8}" text-anchor="middle" class="gauge-inner-label">1 / 2</text>
      </svg>
      <div class="hero-gauge-pcts">
        <span class="g-home">${(ph * 100).toFixed(1)}%</span>
        <span class="g-sep">:</span>
        <span class="g-away">${(pa * 100).toFixed(1)}%</span>
      </div>
    </div>
  `;
}

/**
 * 2-Column Visual Probability Bar Matrix for Exact Set Scores (3:0..0:3).
 */
export function renderExactBarsMatrix(exactScores, homeClubId, homeTeam, awayClubId, awayTeam) {
  const scores = exactScores || [];
  const maxP = Math.max(...scores.map((e) => Number(e.prob || 0)), 0.01);
  const homeRows = scores.filter((e) => e.side === "home"); // 3:0, 3:1, 3:2
  const awayRows = [...scores.filter((e) => e.side === "away")].reverse(); // 0:3, 1:3, 2:3

  const renderRow = (e, sideCls) => {
    const p = Number(e.prob || 0);
    const isLeader = Math.abs(p - maxP) < 1e-6;
    const barPct = Math.max(8, Math.min(100, (p / maxP) * 100)).toFixed(1);
    const fair = p > 0.001 ? (1 / p).toFixed(2) : "—";
    return `
      <div class="ex-bar-tile ${sideCls} ${isLeader ? "is-leader" : ""}">
        <div class="ex-bar-bg" style="width:${barPct}%"></div>
        <div class="ex-bar-content">
          <span class="ex-bar-score">${isLeader ? "★ " : ""}${escAttr(e.score)}</span>
          <span class="ex-bar-right">
            <strong class="ex-bar-pct">${(p * 100).toFixed(1)}%</strong>
            <span class="ex-bar-fair">@${fair}</span>
          </span>
        </div>
      </div>
    `;
  };

  return `
    <div class="exact-bars-grid">
      <div class="exact-bars-col">
        <div class="exact-col-head">
          ${renderClubBadge(homeClubId, homeTeam, "xs")}
          <span>${escAttr(shortClubName(homeClubId, homeTeam))}</span>
        </div>
        ${homeRows.map((e) => renderRow(e, "home")).join("")}
      </div>
      <div class="exact-bars-col">
        <div class="exact-col-head">
          ${renderClubBadge(awayClubId, awayTeam, "xs")}
          <span>${escAttr(shortClubName(awayClubId, awayTeam))}</span>
        </div>
        ${awayRows.map((e) => renderRow(e, "away")).join("")}
      </div>
    </div>
  `;
}

/**
 * 3 Vertical Mini-Bars for Match Length Distribution (3 / 4 / 5 sets).
 */
export function renderSetsMiniBars(p3, p4, p5) {
  const vals = [
    { label: "3 sety", p: Number(p3 || 0), cls: "s3" },
    { label: "4 sety", p: Number(p4 || 0), cls: "s4" },
    { label: "5 setów", p: Number(p5 || 0), cls: "s5" },
  ];
  const maxP = Math.max(...vals.map((v) => v.p), 0.01);
  return `
    <div class="sets-mini-grid">
      ${vals
        .map((v) => {
          const isTop = Math.abs(v.p - maxP) < 1e-6;
          const hPct = Math.max(18, Math.round((v.p / maxP) * 100));
          return `
            <div class="sets-mini-card ${v.cls} ${isTop ? "is-top" : ""}">
              <div class="sets-mini-bar-wrap">
                <div class="sets-mini-bar" style="height:${hPct}%"></div>
              </div>
              <div class="sets-mini-pct">${(v.p * 100).toFixed(0)}%</div>
              <div class="sets-mini-lbl">${v.label}</div>
            </div>
          `;
        })
        .join("")}
    </div>
  `;
}

/**
 * True 3-Modal Gaussian Mixture Density Curve (SVG) for Total Points O/U.
 * Supports 60 FPS slider scrubbing by only moving the clipPath rect & cut line!
 */
export const OU_X_MIN = 115;
export const OU_X_MAX = 235;
const OU_W = 320;
const OU_H = 88;
const OU_PAD_B = 18;
const OU_PLOT_H = OU_H - OU_PAD_B - 6;

function gaussPdf(x, mu, sd) {
  const s = Math.max(Number(sd || 8.5), 1.0);
  const z = (x - Number(mu || 180)) / s;
  return Math.exp(-0.5 * z * z) / (s * 2.5066282746);
}

export function ouLineToSvgX(line) {
  const t = Math.min(Math.max((Number(line) - OU_X_MIN) / (OU_X_MAX - OU_X_MIN), 0), 1);
  return Number((t * OU_W).toFixed(2));
}

export function renderOuDensitySvg(tp, cutLine) {
  const w3 = Number(tp?.w3 ?? 0.35);
  const w4 = Number(tp?.w4 ?? 0.38);
  const w5 = Number(tp?.w5 ?? 0.27);
  const wSum = w3 + w4 + w5 || 1;
  const mu3 = Number(tp?.mu3 ?? 137);
  const mu4 = Number(tp?.mu4 ?? 183);
  const mu5 = Number(tp?.mu5 ?? 211);
  const sd3 = Number(tp?.sd3 ?? 8.0);
  const sd4 = Number(tp?.sd4 ?? 8.6);
  const sd5 = Number(tp?.sd5 ?? 9.9);

  const steps = 64;
  const pts = [];
  let maxY = 1e-6;
  for (let i = 0; i <= steps; i++) {
    const xVal = OU_X_MIN + (i / steps) * (OU_X_MAX - OU_X_MIN);
    const yVal =
      (w3 / wSum) * gaussPdf(xVal, mu3, sd3) +
      (w4 / wSum) * gaussPdf(xVal, mu4, sd4) +
      (w5 / wSum) * gaussPdf(xVal, mu5, sd5);
    if (yVal > maxY) maxY = yVal;
    pts.push([xVal, yVal]);
  }

  const baseY = OU_H - OU_PAD_B;
  const polyCoords = pts.map(([xv, yv]) => {
    const sx = ((xv - OU_X_MIN) / (OU_X_MAX - OU_X_MIN)) * OU_W;
    const sy = baseY - (yv / maxY) * OU_PLOT_H;
    return `${sx.toFixed(1)},${sy.toFixed(1)}`;
  });

  const linePath = `M ${polyCoords.join(" L ")}`;
  const areaPath = `${linePath} L ${OU_W},${baseY} L 0,${baseY} Z`;
  const cutX = ouLineToSvgX(cutLine);

  const ticks = [135, 160, 180, 200, 220];

  return `
    <div class="ou-density-wrap">
      <svg class="ou-density-svg" viewBox="0 0 ${OU_W} ${OU_H}" preserveAspectRatio="xMidYMid meet" aria-hidden="true">
        <defs>
          <linearGradient id="ou-grad-under" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="var(--away)" stop-opacity="0.45"/>
            <stop offset="100%" stop-color="var(--away)" stop-opacity="0.04"/>
          </linearGradient>
          <linearGradient id="ou-grad-over" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="var(--home)" stop-opacity="0.52"/>
            <stop offset="100%" stop-color="var(--home)" stop-opacity="0.05"/>
          </linearGradient>
          <clipPath id="ou-clip-under">
            <rect id="ou-clip-under-rect" x="0" y="0" width="${cutX}" height="${OU_H}"/>
          </clipPath>
          <clipPath id="ou-clip-over">
            <rect id="ou-clip-over-rect" x="${cutX}" y="0" width="${(OU_W - cutX).toFixed(2)}" height="${OU_H}"/>
          </clipPath>
        </defs>
        <path d="${areaPath}" fill="url(#ou-grad-under)" clip-path="url(#ou-clip-under)"/>
        <path d="${areaPath}" fill="url(#ou-grad-over)" clip-path="url(#ou-clip-over)"/>
        <path d="${linePath}" fill="none" stroke="var(--away)" stroke-width="1.8" clip-path="url(#ou-clip-under)"/>
        <path d="${linePath}" fill="none" stroke="var(--home)" stroke-width="2" clip-path="url(#ou-clip-over)"/>
        <line x1="0" y1="${baseY}" x2="${OU_W}" y2="${baseY}" stroke="var(--border)" stroke-width="1"/>
        <line id="ou-cut-line" x1="${cutX}" y1="3" x2="${cutX}" y2="${baseY}" stroke="var(--amber)" stroke-width="2.2" stroke-dasharray="3 2"/>
        <circle id="ou-cut-dot" cx="${cutX}" cy="6" r="3.2" fill="var(--amber)"/>
        ${ticks
          .map((t) => {
            const tx = ouLineToSvgX(t);
            return `<text x="${tx}" y="${OU_H - 4}" text-anchor="middle" fill="var(--muted-dim)" font-size="9" font-family="system-ui,sans-serif">${t}</text>`;
          })
          .join("")}
      </svg>
    </div>
  `;
}

export function updateOuDensityCutLine(cutLine) {
  const cutX = ouLineToSvgX(cutLine);
  const underRect = document.getElementById("ou-clip-under-rect");
  const overRect = document.getElementById("ou-clip-over-rect");
  const cutEl = document.getElementById("ou-cut-line");
  const dotEl = document.getElementById("ou-cut-dot");
  if (underRect) underRect.setAttribute("width", String(cutX));
  if (overRect) {
    overRect.setAttribute("x", String(cutX));
    overRect.setAttribute("width", String(Math.max(0, OU_W - cutX).toFixed(2)));
  }
  if (cutEl) {
    cutEl.setAttribute("x1", String(cutX));
    cutEl.setAttribute("x2", String(cutX));
  }
  if (dotEl) dotEl.setAttribute("cx", String(cutX));
}
