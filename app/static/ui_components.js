/* ==========================================================================
   PlusLiga v7.0 — Native Visual UI Components (0 PLN, Zero CDN, 60 FPS SVG)
   - 14 Official Club Logos (local offline cache + instant SVG shield fallback)
   - Semicircular 180° SVG Split-Gauge for 1/2 Win Probabilities
   - 2-Column Probability Bar Matrix for Exact Set Scores (3:0..0:3)
   - Vertical Mini-Bars for Match Length (3 / 4 / 5 sets)
   - True 3-Modal Gaussian Density Curve (SVG + 60 FPS ClipPath O/U slider)
   ========================================================================== */

export const ASSET_VERSION = "12.1";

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
  // ── Italian SuperLega (IT_M 2026-27) ──
  it_m_sir_safety_perugia: {
    short: "Sir Perugia",
    code: "PER",
    primary: "#F59E0B",
    accent: "#1E293B",
    arena: "PalaBarton · Perugia",
    keywords: ["perugia", "sir safety", "susa"],
  },
  it_m_itas_trentino: {
    short: "Itas Trentino",
    code: "TRE",
    primary: "#38BDF8",
    accent: "#FACC15",
    arena: "ilT Quotidiano Arena · Trento",
    keywords: ["trentino", "trento", "itas"],
  },
  it_m_cucine_lube_civitanova: {
    short: "Lube Civitanova",
    code: "LUB",
    primary: "#E11D48",
    accent: "#F8FAFC",
    arena: "Eurosuole Forum · Civitanova",
    keywords: ["civitanova", "lube", "cucine"],
  },
  it_m_gas_sales_bluenergy_piacenza: {
    short: "Piacenza",
    code: "PIA",
    primary: "#EF4444",
    accent: "#38BDF8",
    arena: "PalabancaSport · Piacenza",
    keywords: ["piacenza", "gas sales", "bluenergy"],
  },
  it_m_powervolley_milano: {
    short: "Allianz Milano",
    code: "MIL",
    primary: "#2563EB",
    accent: "#F8FAFC",
    arena: "Allianz Cloud · Mediolan",
    keywords: ["milano", "allianz", "powervolley"],
  },
  it_m_verona_volley: {
    short: "Rana Verona",
    code: "VER",
    primary: "#0EA5E9",
    accent: "#FACC15",
    arena: "Pala AGSM AIM · Werona",
    keywords: ["verona", "rana"],
  },
  it_m_modena_volley: {
    short: "Modena Volley",
    code: "MOD",
    primary: "#FACC15",
    accent: "#3B82F6",
    arena: "PalaPanini · Modena",
    keywords: ["modena", "valsa"],
  },
  it_m_vero_volley_monza: {
    short: "Monza",
    code: "MON",
    primary: "#3B82F6",
    accent: "#F43F5E",
    arena: "Opiquad Arena · Monza",
    keywords: ["monza", "vero volley", "mint"],
  },
  it_m_pallavolo_padova: {
    short: "Padova",
    code: "PAD",
    primary: "#3B82F6",
    accent: "#F8FAFC",
    arena: "Kioene Arena · Padwa",
    keywords: ["padova", "sonepar", "kioene"],
  },
  it_m_top_volley_latina_cisterna_volley: {
    short: "Cisterna",
    code: "CIS",
    primary: "#06B6D4",
    accent: "#F8FAFC",
    arena: "Palasport · Cisterna",
    keywords: ["cisterna", "latina"],
  },
  it_m_cuneo_volley: {
    short: "Cuneo Volley",
    code: "CUN",
    primary: "#38BDF8",
    accent: "#E2E8F0",
    arena: "PalaSport · Cuneo",
    keywords: ["cuneo", "sant'anna", "ma acqua"],
  },
  it_m_tinet_prata_di_pordenone: {
    short: "Prata Pordenone",
    code: "PRA",
    primary: "#F59E0B",
    accent: "#0EA5E9",
    arena: "PalaPrata · Pordenone",
    keywords: ["prata", "pordenone", "tinet"],
  },
  it_m_m_g_grottazzolina: {
    short: "Grottazzolina",
    code: "GRO",
    primary: "#60A5FA",
    accent: "#F8FAFC",
    arena: "PalaSavelli · Porto San Giorgio",
    keywords: ["grottazzolina", "yuasa"],
  },
  // ── Italian Serie A1 Femminile (IT_W 2026-27) ──
  it_w_imoco_volley_conegliano: {
    short: "Imoco Conegliano",
    code: "CON",
    primary: "#FACC15",
    accent: "#1D4ED8",
    arena: "PalaVerde · Villorba",
    keywords: ["conegliano", "imoco", "prosecco"],
  },
  it_w_vero_volley_monza_milano: {
    short: "Vero Volley Milano",
    code: "VVM",
    primary: "#EC4899",
    accent: "#3B82F6",
    arena: "Allianz Cloud · Mediolan",
    keywords: ["numia", "vero volley milano"],
  },
  it_w_savino_del_bene_scandicci: {
    short: "Scandicci",
    code: "SCA",
    primary: "#2563EB",
    accent: "#F8FAFC",
    arena: "Palazzo Wanny · Florencja",
    keywords: ["scandicci", "savino"],
  },
  it_w_igor_gorgonzola_novara: {
    short: "Igor Novara",
    code: "NOV",
    primary: "#38BDF8",
    accent: "#1E293B",
    arena: "Pala Igor · Novara",
    keywords: ["novara", "igor", "gorgonzola"],
  },
  it_w_chieri_76_volleyball: {
    short: "Chieri '76",
    code: "CHI",
    primary: "#2563EB",
    accent: "#FACC15",
    arena: "PalaFenera · Chieri",
    keywords: ["chieri", "fenera", "reale mutua"],
  },
  it_w_megabox_vallefoglia: {
    short: "Vallefoglia",
    code: "VAL",
    primary: "#10B981",
    accent: "#F8FAFC",
    arena: "PalaMegabox · Pesaro",
    keywords: ["vallefoglia", "megabox"],
  },
  it_w_volley_bergamo: {
    short: "Volley Bergamo",
    code: "BER",
    primary: "#E11D48",
    accent: "#38BDF8",
    arena: "PalaFacchetti · Treviglio",
    keywords: ["bergamo", "choruslife"],
  },
  it_w_uyba_volley_busto_arsizio: {
    short: "UYBA Busto",
    code: "UYB",
    primary: "#EF4444",
    accent: "#F8FAFC",
    arena: "e-work Arena · Busto Arsizio",
    keywords: ["uyba", "busto", "arsizio", "laica"],
  },
  it_w_il_bisonte_firenze: {
    short: "Bisonte Firenze",
    code: "FIR",
    primary: "#0EA5E9",
    accent: "#E2E8F0",
    arena: "Palazzo Wanny · Florencja",
    keywords: ["firenze", "bisonte"],
  },
  it_w_cuneo_granda_volley: {
    short: "Cuneo Granda",
    code: "CUN",
    primary: "#E11D48",
    accent: "#F8FAFC",
    arena: "Pala Cuneo",
    keywords: ["granda volley", "cuneo granda"],
  },
  it_w_omag_mt_san_giovanni_in_marignano: {
    short: "San Giovanni",
    code: "SGM",
    primary: "#F59E0B",
    accent: "#1E293B",
    arena: "PalaMarignano",
    keywords: ["marignano", "omag", "consolini", "san giovanni"],
  },
  it_w_cda_volley_talmassons: {
    short: "Talmassons",
    code: "TAL",
    primary: "#EC4899",
    accent: "#38BDF8",
    arena: "Palasport · Latisana",
    keywords: ["talmassons", "cda volley"],
  },
  it_w_helvia_recina_macerata: {
    short: "Macerata",
    code: "MAC",
    primary: "#F97316",
    accent: "#1E293B",
    arena: "Banca Macerata Forum",
    keywords: ["macerata", "balducci", "helvia"],
  },
  it_w_millenium_brescia: {
    short: "Brescia",
    code: "BRE",
    primary: "#FACC15",
    accent: "#1E293B",
    arena: "PalaGeorge · Montichiari",
    keywords: ["brescia", "millenium", "valsabbina"],
  },
  // ── Polish TAURON Liga Kobiet (PL_W 2026-27) ──
  pl_w_developres_rzeszow: {
    short: "DevelopRes",
    code: "DEV",
    primary: "#F97316",
    accent: "#2563EB",
    arena: "Podpromie · Rzeszów",
    keywords: ["developres"],
  },
  pl_w_lks_lodz: {
    short: "ŁKS Łódź",
    code: "LKS",
    primary: "#E11D48",
    accent: "#F8FAFC",
    arena: "Sport Arena · Łódź",
    keywords: ["lks", "commercecon"],
  },
  pl_w_budowlani_lodz: {
    short: "Budowlani Łódź",
    code: "BUD",
    primary: "#3B82F6",
    accent: "#F8FAFC",
    arena: "Sport Arena · Łódź",
    keywords: ["budowlani", "grot"],
  },
  pl_w_bks_bielsko_biala: {
    short: "BKS Bielsko",
    code: "BKS",
    primary: "#E11D48",
    accent: "#FACC15",
    arena: "Hala pod Dębowcem · Bielsko",
    keywords: ["bks", "bielsko", "bostik"],
  },
  pl_w_chemik_police: {
    short: "Chemik Police",
    code: "CHE",
    primary: "#2563EB",
    accent: "#FACC15",
    arena: "Netto Arena · Szczecin",
    keywords: ["chemik", "police"],
  },
  pl_w_radomka_radom: {
    short: "Radomka",
    code: "RAD",
    primary: "#E11D48",
    accent: "#F8FAFC",
    arena: "RCS · Radom",
    keywords: ["radomka", "moya", "radom"],
  },
  pl_w_uni_opole: {
    short: "UNI Opole",
    code: "OPO",
    primary: "#06B6D4",
    accent: "#1E293B",
    arena: "Stegu Arena · Opole",
    keywords: ["opole", "uni opole"],
  },
  pl_w_mks_kalisz: {
    short: "MKS Kalisz",
    code: "KAL",
    primary: "#22C55E",
    accent: "#F8FAFC",
    arena: "Arena Kalisz",
    keywords: ["kalisz", "mks kalisz"],
  },
  pl_w_palac_bydgoszcz: {
    short: "Pałac Bydgoszcz",
    code: "BYD",
    primary: "#38BDF8",
    accent: "#FACC15",
    arena: "Łuczniczka · Bydgoszcz",
    keywords: ["bydgoszcz", "palac", "metalkas"],
  },
  pl_w_volley_wroclaw: {
    short: "Volley Wrocław",
    code: "WRO",
    primary: "#22C55E",
    accent: "#FACC15",
    arena: "Orbita · Wrocław",
    keywords: ["wroclaw", "volley wroclaw"],
  },
  pl_w_stal_mielec: {
    short: "Stal Mielec",
    code: "MIE",
    primary: "#3B82F6",
    accent: "#F8FAFC",
    arena: "MOSiR · Mielec",
    keywords: ["mielec", "stal mielec", "ita tools"],
  },
  pl_w_sokol_mogilno: {
    short: "Sokół Mogilno",
    code: "MOG",
    primary: "#10B981",
    accent: "#F8FAFC",
    arena: "Hala Widowiskowa · Mogilno",
    keywords: ["mogilno", "sokol"],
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

export function renderSportIcon(name, size = 14) {
  const s = Number(size || 14);
  const paths = {
    volleyball: `<circle cx="12" cy="12" r="9.5"/><path d="M12 2.5a14 14 0 0 1 0 19"/><path d="M3.5 8.5a14 14 0 0 1 17 0"/><path d="M3.5 15.5a14 14 0 0 0 17 0"/>`,
    timer: `<circle cx="12" cy="13" r="8"/><path d="M12 9v4l2.5 1.5"/><path d="M9 2h6"/><path d="M12 2v3"/>`,
    pin: `<path d="M12 21s-6.5-5.2-6.5-10.5a6.5 6.5 0 1 1 13 0C18.5 15.8 12 21 12 21z"/><circle cx="12" cy="10.5" r="2.2"/>`,
    ai: `<path d="M12 3l2.2 5.8L20 11l-5.8 2.2L12 19l-2.2-5.8L4 11l5.8-2.2z"/>`,
    chart: `<path d="M4 19h16"/><rect x="6" y="11" width="3" height="8" rx="1"/><rect x="11" y="7" width="3" height="12" rx="1"/><rect x="16" y="4" width="3" height="15" rx="1"/>`,
    radar: `<polygon points="12 3 20.5 9.2 17.2 19.5 6.8 19.5 3.5 9.2"/><polygon points="12 7.5 16.2 10.6 14.6 15.6 9.4 15.6 7.8 10.6"/>`,
    flame: `<path d="M12 2.5c2.2 2.6 5.5 5.4 5.5 9.5a5.5 5.5 0 1 1-11 0c0-2 .9-3.9 2.3-5.4.2 1.5 1 2.4 2.1 2.8-.4-2.4-.1-4.8 1.1-6.9z"/>`,
    layers: `<polygon points="12 3 21 8 12 13 3 8 12 3"/><polyline points="3 13 12 18 21 13"/><polyline points="3 17.5 12 22.5 21 17.5"/>`,
  };
  const d = paths[name] || paths.volleyball;
  return `<svg class="sport-ico" width="${s}" height="${s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${d}</svg>`;
}

export function renderHeroCourtBgSvg() {
  return `
    <svg class="hero-court-bg" viewBox="0 0 420 200" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
      <defs>
        <linearGradient id="court-net-g" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#22D3EE" stop-opacity="0.45"/>
          <stop offset="50%" stop-color="#ffffff" stop-opacity="0.22"/>
          <stop offset="100%" stop-color="#A78BFA" stop-opacity="0.06"/>
        </linearGradient>
        <linearGradient id="kinetic-slash-g" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#22D3EE" stop-opacity="0.24"/>
          <stop offset="50%" stop-color="#ffffff" stop-opacity="0.08"/>
          <stop offset="100%" stop-color="#A78BFA" stop-opacity="0.24"/>
        </linearGradient>
      </defs>
      <!-- Diagonal kinetic broadcast speed slashes -->
      <polygon points="184,0 206,0 162,200 140,200" fill="url(#kinetic-slash-g)" opacity="0.55"/>
      <polygon points="222,0 230,0 186,200 178,200" fill="rgba(255,255,255,0.045)"/>
      <!-- Perspective volleyball court blueprint -->
      <polygon points="44,188 376,188 334,94 86,94" fill="none" stroke="rgba(255,255,255,0.10)" stroke-width="1.2"/>
      <line x1="156" y1="94" x2="142" y2="188" stroke="rgba(34,211,238,0.14)" stroke-width="1" stroke-dasharray="4 4"/>
      <line x1="264" y1="94" x2="278" y2="188" stroke="rgba(167,139,250,0.14)" stroke-width="1" stroke-dasharray="4 4"/>
      <!-- Center court net -->
      <line x1="210" y1="42" x2="210" y2="188" stroke="url(#court-net-g)" stroke-width="1.8"/>
      <path d="M196 54 L224 54 M196 66 L224 66 M196 78 L224 78 M196 90 L224 90" stroke="rgba(255,255,255,0.09)" stroke-width="0.9"/>
      <circle cx="210" cy="42" r="2.4" fill="#22D3EE" opacity="0.65"/>
    </svg>
  `;
}

export function renderVolleyballWatermarkSvg() {
  return `
    <svg class="hit-vb-watermark" viewBox="0 0 120 120" fill="none" stroke="currentColor" stroke-width="2.2" aria-hidden="true">
      <circle cx="60" cy="60" r="52"/>
      <path d="M60 8 C84 26, 84 94, 60 112"/>
      <path d="M14 36 C42 46, 78 46, 106 36"/>
      <path d="M14 84 C42 74, 78 74, 106 84"/>
      <path d="M24 22 C44 48, 44 72, 24 98"/>
    </svg>
  `;
}

function _hexToRgb(hex) {
  const clean = String(hex || "").replace("#", "");
  if (clean.length !== 6) return [6, 182, 212];
  return [
    parseInt(clean.slice(0, 2), 16),
    parseInt(clean.slice(2, 4), 16),
    parseInt(clean.slice(4, 6), 16),
  ];
}

function _rgbDist(hexA, hexB) {
  const [r1, g1, b1] = _hexToRgb(hexA);
  const [r2, g2, b2] = _hexToRgb(hexB);
  return Math.sqrt((r1 - r2) ** 2 + (g1 - g2) ** 2 + (b1 - b2) ** 2);
}

function _hexLuminance(hex) {
  const [r, g, b] = _hexToRgb(hex);
  return (0.299 * r + 0.587 * g + 0.114 * b) / 255;
}

/**
 * True Club Broadcast Palette with automatic perceptual clash avoidance!
 * Uses authentic club jersey colors (e.g. LUK Gold vs Resovia Crimson, Perugia Gold vs Trentino Sky)
 * and falls back to away club accent / vibrant contrast when two clubs share similar hues.
 */
export function resolveMatchPalette(homeClubId, homeTeam, awayClubId, awayTeam) {
  const hMeta = getClubMeta(homeClubId, homeTeam);
  const aMeta = getClubMeta(awayClubId, awayTeam);
  const homeColor = hMeta.primary || "#22D3EE";
  let awayColor = aMeta.primary || "#A78BFA";

  if (_rgbDist(homeColor, awayColor) < 95) {
    const acc = aMeta.accent || "";
    const accLum = _hexLuminance(acc);
    if (acc && accLum > 0.25 && accLum < 0.88 && _rgbDist(homeColor, acc) >= 95) {
      awayColor = acc;
    } else {
      const candidates = ["#A78BFA", "#22D3EE", "#F59E0B", "#FB7185", "#10B981"];
      awayColor =
        candidates.find((c) => _rgbDist(homeColor, c) >= 120) || "#A78BFA";
    }
  }
  return {
    homeColor,
    awayColor,
    hMeta,
    aMeta,
  };
}

/**
 * Human-friendly live Polish countdown for upcoming match cards & carousel.
 */
export function formatCountdownPL(dateStr, timeStr = "", now = new Date()) {
  const ds = String(dateStr || "").slice(0, 10);
  if (!/^\d{4}-\d{2}-\d{2}$/.test(ds)) return { text: timeStr || "", urgent: false };
  const [y, mo, dy] = ds.split("-").map(Number);
  const tm = String(timeStr || "").trim().match(/^(\d{1,2}):(\d{2})$/);
  const hh = tm ? Number(tm[1]) : 18;
  const mi = tm ? Number(tm[2]) : 0;
  const kickoff = new Date(y, mo - 1, dy, hh, mi, 0);
  const todayStart = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  const matchDayStart = new Date(y, mo - 1, dy);
  const dayDiff = Math.round((matchDayStart.getTime() - todayStart.getTime()) / 86400000);
  const diffMin = Math.round((kickoff.getTime() - now.getTime()) / 60000);

  if (dayDiff === 0) {
    if (diffMin <= 0 && diffMin >= -165) {
      return { text: "NA ŻYWO · trwa mecz", urgent: true };
    }
    if (diffMin > 0 && diffMin <= 60) {
      return { text: `DZISIAJ · za ${diffMin} min`, urgent: true };
    }
    if (diffMin > 60 && diffMin <= 720) {
      const h = Math.floor(diffMin / 60);
      const m = diffMin % 60;
      return { text: `DZISIAJ · za ${h}h ${String(m).padStart(2, "0")}m`, urgent: true };
    }
    return { text: `DZISIAJ · ${tm ? `${String(hh).padStart(2, "0")}:${String(mi).padStart(2, "0")}` : "dziś"}`, urgent: true };
  }
  if (dayDiff === 1) {
    return { text: `Jutro${tm ? ` · ${String(hh).padStart(2, "0")}:${String(mi).padStart(2, "0")}` : ""}`, urgent: false };
  }
  if (dayDiff >= 2 && dayDiff <= 6) {
    return { text: `Za ${dayDiff} dni${tm ? ` · ${String(hh).padStart(2, "0")}:${String(mi).padStart(2, "0")}` : ""}`, urgent: false };
  }
  return {
    text: `${String(dy).padStart(2, "0")}.${String(mo).padStart(2, "0")}${tm ? ` · ${String(hh).padStart(2, "0")}:${String(mi).padStart(2, "0")}` : ""}`,
    urgent: false,
  };
}

export function renderSkeletonCards(count = 4) {
  return Array.from({ length: count })
    .map(
      () => `
      <div class="skeleton-card" aria-hidden="true">
        <div class="skel-row top"><span class="skel-bar w30"></span><span class="skel-bar w20"></span></div>
        <div class="skel-versus">
          <div class="skel-side"><span class="skel-circle"></span><span class="skel-bar w60"></span></div>
          <div class="skel-mid"><span class="skel-bar w40"></span><span class="skel-bar w25"></span></div>
          <div class="skel-side"><span class="skel-circle"></span><span class="skel-bar w60"></span></div>
        </div>
        <div class="skel-bar full"></div>
      </div>`
    )
    .join("");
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

export function renderGhostCrest(clubId, teamName = "", side = "home", variant = "hero") {
  const meta = getClubMeta(clubId, teamName);
  const hasLocalLogo = Boolean(meta.club_id && CLUB_BRANDING[meta.club_id]);
  if (!hasLocalLogo) return "";
  const logoSrc = `/static/logos/${meta.club_id}.png?v=${ASSET_VERSION}`;
  return `<img class="ghost-crest ${escAttr(side)} ${escAttr(variant)}" src="${escAttr(logoSrc)}" alt="" aria-hidden="true" loading="lazy" decoding="async" data-crest-fb="ghost" />`;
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
      <img src="${escAttr(logoSrc)}" alt="${escAttr(meta.short)}" loading="lazy" decoding="async" data-crest-fb="badge" />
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
        <text x="${cx}" y="${cy - 8}" text-anchor="middle" class="gauge-inner-label">SZANSA 1 / 2</text>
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
    return `
      <div class="ex-bar-tile ${sideCls} ${isLeader ? "is-leader" : ""}">
        <div class="ex-bar-bg" style="width:${barPct}%"></div>
        <div class="ex-bar-content">
          <span class="ex-bar-score">${isLeader ? "★ " : ""}${escAttr(e.score)}</span>
          <span class="ex-bar-right">
            <strong class="ex-bar-pct">${(p * 100).toFixed(1)}%</strong>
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
    { label: "3 sety", n: 3, p: Number(p3 || 0), cls: "s3" },
    { label: "4 sety", n: 4, p: Number(p4 || 0), cls: "s4" },
    { label: "5 setów", n: 5, p: Number(p5 || 0), cls: "s5" },
  ];
  const maxP = Math.max(...vals.map((v) => v.p), 0.01);
  return `
    <div class="sets-mini-grid">
      ${vals
        .map((v) => {
          const isTop = Math.abs(v.p - maxP) < 1e-6;
          const isHotTb = v.n === 5 && v.p >= 0.25;
          const hPct = Math.max(18, Math.round((v.p / maxP) * 100));
          const pips = Array.from({ length: v.n }, () => `<span class="set-pip"></span>`).join("");
          return `
            <div class="sets-mini-card ${v.cls} ${isTop ? "is-top" : ""} ${isHotTb ? "is-hot-tb" : ""}">
              <div class="set-pips-row" aria-hidden="true">${pips}</div>
              <div class="sets-mini-bar-wrap">
                <div class="sets-mini-bar" style="height:${hPct}%"></div>
              </div>
              <div class="sets-mini-pct">${(v.p * 100).toFixed(0)}%</div>
              <div class="sets-mini-lbl">${isHotTb ? "🔥 Tie-break" : v.label}</div>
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

/**
 * Shared DataVolley + DCO 5-Axis tactical calculation (used by both Radar SVG & Advantage Zones).
 */
function _computeTacticalAxes(m) {
  const hp = m.home_profile || {};
  const ap = m.away_profile || {};
  const hb = hp.box_stats || {};
  const ab = ap.box_stats || {};
  const s9 = m.stage9_consensus || {};
  const sp = s9.exact_specialist || {};
  const vx = s9.vortex || {};
  const midStr = String(m.match_id || "");
  const isIt = midStr.startsWith("IT_M_");
  const isW = midStr.includes("_W_");

  const hasBoxH = hb.aces_per_set != null && hb.att_perf_pct != null && hb.blk_per_set != null;
  const hasBoxA = ab.aces_per_set != null && ab.att_perf_pct != null && ab.blk_per_set != null;
  if (!hasBoxH && !hasBoxA && sp.home_kappa_close == null) {
    return null;
  }

  const clampScore = (val, lo, hi) => {
    const t = (Number(val) - lo) / Math.max(hi - lo, 1e-6);
    return Math.round(Math.max(18, Math.min(96, 18 + t * 78)));
  };

  const netServe = (b) =>
    b.aces_per_set != null
      ? Number(b.aces_per_set) - 0.045 * Number(b.serve_err_pct ?? (isW ? 12.5 : 18.5))
      : null;
  const nsH = netServe(hb);
  const nsA = netServe(ab);
  const serveLo = isW ? -0.05 : isIt ? -0.2 : -0.1;
  const serveHi = isW ? 1.10 : isIt ? 1.45 : 1.25;
  const serveH = nsH != null ? clampScore(nsH, serveLo, serveHi) : 50;
  const serveA = nsA != null ? clampScore(nsA, serveLo, serveHi) : 50;

  const attLo = isW ? 31.0 : isIt ? 43.5 : 44.0;
  const attHi = isW ? 49.5 : isIt ? 57.5 : 56.5;
  const attH = hb.att_perf_pct != null ? clampScore(hb.att_perf_pct, attLo, attHi) : 50;
  const attA = ab.att_perf_pct != null ? clampScore(ab.att_perf_pct, attLo, attHi) : 50;

  const blkLo = isW ? 1.65 : 1.55;
  const blkHi = isW ? 3.38 : 2.95;
  const blkH = hb.blk_per_set != null ? clampScore(hb.blk_per_set, blkLo, blkHi) : 50;
  const blkA = ab.blk_per_set != null ? clampScore(ab.blk_per_set, blkLo, blkHi) : 50;

  const psychRawH =
    (Number(sp.home_kappa_close || 0) + Number(sp.home_rho_res || 0) + Number(sp.home_tau_tb || 0)) / 3;
  const psychRawA =
    (Number(sp.away_kappa_close || 0) + Number(sp.away_rho_res || 0) + Number(sp.away_tau_tb || 0)) / 3;
  const psychH = sp.home_kappa_close != null ? clampScore(psychRawH, -0.35, 0.35) : 50;
  const psychA = sp.away_kappa_close != null ? clampScore(psychRawA, -0.35, 0.35) : 50;

  const netRec = (b) =>
    b.rec_pos_pct != null
      ? 0.65 * Number(b.rec_pos_pct) + 0.35 * (2.0 * Number(b.rec_perf_pct ?? Number(b.rec_pos_pct) * 0.42))
      : null;
  const nrH = netRec(hb);
  const nrA = netRec(ab);
  const recLo = isW ? 45.5 : 34.0;
  const recHi = isW ? 67.5 : 56.0;
  const recH =
    nrH != null ? clampScore(nrH, recLo, recHi) : vx.p_so_home != null ? clampScore(vx.p_so_home, 0.58, 0.72) : 50;
  const recA =
    nrA != null ? clampScore(nrA, recLo, recHi) : vx.p_so_away != null ? clampScore(vx.p_so_away, 0.58, 0.72) : 50;

  const fmt1 = (v, suf = "") => (v != null ? `${Number(v).toFixed(1)}${suf}` : "—");
  const fmt2 = (v, suf = "") => (v != null ? `${Number(v).toFixed(2)}${suf}` : "—");

  return [
    { key: "Zagrywka", icon: "⚡", h: serveH, a: serveA, hRaw: fmt2(hb.aces_per_set, " as/s"), aRaw: fmt2(ab.aces_per_set, " as/s") },
    { key: "Atak", icon: "💥", h: attH, a: attA, hRaw: fmt1(hb.att_perf_pct, "%"), aRaw: fmt1(ab.att_perf_pct, "%") },
    { key: "Blok", icon: "🧱", h: blkH, a: blkA, hRaw: fmt2(hb.blk_per_set, "/s"), aRaw: fmt2(ab.blk_per_set, "/s") },
    { key: "Psychika", icon: "🧠", h: psychH, a: psychA, hRaw: `${psychRawH >= 0 ? "+" : ""}${psychRawH.toFixed(2)}`, aRaw: `${psychRawA >= 0 ? "+" : ""}${psychRawA.toFixed(2)}` },
    { key: "Przyjęcie", icon: "🛡️", h: recH, a: recA, hRaw: fmt1(hb.rec_pos_pct, "%"), aRaw: fmt1(ab.rec_pos_pct, "%") },
  ];
}

/**
 * 5-Axis Tactical Volleyball Radar SVG (Zero-CDN, DataVolley Net Efficiencies).
 * Axes: Zagrywka (Net Serve), Atak (Att Perf%), Blok (Blk/set), Psychika (DCO), Przyjęcie (Net Rec).
 */
export function renderTacticalRadarSvg(m, hShort, aShort) {
  const axes = _computeTacticalAxes(m);
  if (!axes) {
    return `<div class="muted-xs" style="padding:12px 4px; text-align:center;">Brak zweryfikowanych danych boxscore (DataVolley) dla obu zespołów — radar taktyczny wymaga aktualnych statystyk meczowych.</div>`;
  }

  const cx = 140;
  const cy = 114;
  const maxR = 76;
  const angleFor = (i) => -Math.PI / 2 + (i * 2 * Math.PI) / 5;
  const pt = (i, r) => [cx + r * Math.cos(angleFor(i)), cy + r * Math.sin(angleFor(i))];

  const ringPolys = [0.25, 0.5, 0.75, 1.0]
    .map((frac) => {
      const coords = axes.map((_, i) => pt(i, maxR * frac).map((v) => v.toFixed(1)).join(",")).join(" ");
      return `<polygon points="${coords}" class="radar-ring ${frac === 1.0 ? "outer" : ""}"/>`;
    })
    .join("");

  const spokes = axes
    .map((_, i) => {
      const [x, y] = pt(i, maxR);
      return `<line x1="${cx}" y1="${cy}" x2="${x.toFixed(1)}" y2="${y.toFixed(1)}" class="radar-spoke"/>`;
    })
    .join("");

  const labels = axes
    .map((ax, i) => {
      const [x, y] = pt(i, maxR + 17);
      const anchor = i === 0 ? "middle" : i === 1 || i === 2 ? "start" : "end";
      const dy = i === 0 ? "-2" : i === 2 || i === 3 ? "9" : "4";
      return `<text x="${x.toFixed(1)}" y="${y.toFixed(1)}" dy="${dy}" text-anchor="${anchor}" class="radar-axis-lbl">${escAttr(ax.key)}</text>`;
    })
    .join("");

  const buildPoly = (vals) =>
    vals.map((v, i) => pt(i, (v / 100) * maxR).map((n) => n.toFixed(1)).join(",")).join(" ");

  const homeVals = axes.map((x) => x.h);
  const awayVals = axes.map((x) => x.a);
  const homeDots = homeVals
    .map((v, i) => {
      const [x, y] = pt(i, (v / 100) * maxR);
      return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.4" class="radar-dot home"/>`;
    })
    .join("");
  const awayDots = awayVals
    .map((v, i) => {
      const [x, y] = pt(i, (v / 100) * maxR);
      return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.4" class="radar-dot away"/>`;
    })
    .join("");

  // Find biggest edge for a 1-line human takeaway
  let bestAxis = axes[0];
  let bestDiff = 0;
  for (const ax of axes) {
    const d = ax.h - ax.a;
    if (Math.abs(d) > Math.abs(bestDiff)) {
      bestDiff = d;
      bestAxis = ax;
    }
  }
  const edgeText =
    Math.abs(bestDiff) >= 6
      ? `Największa przewaga: <strong>${escAttr(bestDiff > 0 ? hShort : aShort)}</strong> w elemencie <strong>${escAttr(bestAxis.key)}</strong>`
      : "Wyrównany profil taktyczny obu zespołów";

  const avgH = Math.round(homeVals.reduce((s, v) => s + v, 0) / 5);
  const avgA = Math.round(awayVals.reduce((s, v) => s + v, 0) / 5);

  return `
    <div class="radar-wrap">
      <svg class="radar-svg" viewBox="0 0 280 232" role="img" aria-label="5-osiowy radar taktyczny: ${escAttr(hShort)} vs ${escAttr(aShort)}">
        ${ringPolys}
        ${spokes}
        <polygon points="${buildPoly(awayVals)}" class="radar-poly away"/>
        <polygon points="${buildPoly(homeVals)}" class="radar-poly home"/>
        ${awayDots}
        ${homeDots}
        ${labels}
      </svg>
      <div class="radar-legend">
        <span class="radar-leg-pill home"><span class="radar-swatch home"></span>${escAttr(hShort)} <strong>${avgH}</strong></span>
        <span class="radar-leg-pill away"><span class="radar-swatch away"></span>${escAttr(aShort)} <strong>${avgA}</strong></span>
      </div>
      <div class="radar-takeaway">${edgeText}</div>
    </div>
  `;
}

/**
 * Circular SVG Progress Ring for Accuracy Hero KPIs (Zero-CDN, 60 FPS).
 */
export function renderAccuracyRingSvg(pctVal, variant = "home", title = "", sub = "") {
  const p = Math.max(0, Math.min(100, Number(pctVal || 0)));
  const r = 42;
  const cx = 52;
  const cy = 52;
  const ringD = `M ${cx} ${cy - r} A ${r} ${r} 0 1 1 ${cx - 0.01} ${cy - r}`;
  return `
    <div class="acc-ring-card ${escAttr(variant)}">
      <div class="acc-ring-wrap">
        <svg class="acc-ring-svg" viewBox="0 0 104 104" aria-label="${escAttr(title)}: ${p.toFixed(1)}%">
          <path d="${ringD}" fill="none" stroke="rgba(148,163,184,0.14)" stroke-width="8" stroke-linecap="round"/>
          <path d="${ringD}" pathLength="100" fill="none" class="acc-ring-arc ${escAttr(variant)}" stroke-width="8" stroke-linecap="round"
                stroke-dasharray="${p.toFixed(1)} 100"/>
        </svg>
        <div class="acc-ring-center">
          <strong class="acc-ring-val">${p.toFixed(1)}%</strong>
        </div>
      </div>
      <div class="acc-ring-title">${escAttr(title)}</div>
      <div class="acc-ring-sub">${escAttr(sub)}</div>
    </div>
  `;
}

/**
 * v11.0: 6-Engine Dispersion Spectrum SVG (Tug-of-War: Home Left 100% <-> 50% <-> Away Right 100%).
 * Instantly visualizes engine agreement, dispersion spread, and Hybrid diamond target.
 */
export function renderEngineSpectrumSvg(engines, pHybrid, hShort, aShort, cH = "#22D3EE", cA = "#A78BFA") {
  if (!engines || !engines.length) return "";
  const W = 320;
  const H = 82;
  const padX = 16;
  const trackW = W - padX * 2;
  const trackY = 42;
  // Left = 100% Home (p=1), Center = 50/50 (p=0.5), Right = 100% Away (p=0)
  const pToX = (p) => padX + (1 - Math.min(Math.max(Number(p ?? 0.5), 0.02), 0.98)) * trackW;

  const probs = engines.map((e) => Number(e.p ?? 0.5));
  const minP = Math.min(...probs);
  const maxP = Math.max(...probs);
  const spreadPp = Math.round((maxP - minP) * 100);
  const bandX1 = pToX(maxP);
  const bandX2 = pToX(minP);
  const bandW = Math.max(4, bandX2 - bandX1);

  const shortTag = (name) => {
    const n = String(name || "");
    if (n === "1C") return "1C";
    if (n === "Ridge") return "GR";
    if (n === "Vortex") return "VX";
    if (n === "Hodge") return "HG";
    if (n.includes("IT")) return "IT";
    if (n === "Bio") return "BO";
    return n.slice(0, 2).toUpperCase();
  };

  // Sort by x position to stagger overlapping labels cleanly above / below the track
  const items = engines
    .map((e) => ({
      code: shortTag(e.name),
      name: e.name,
      p: Number(e.p ?? 0.5),
      x: pToX(e.p),
    }))
    .sort((a, b) => a.x - b.x);

  const placed = [];
  let lastTopX = -999;
  let lastBotX = -999;
  for (const it of items) {
    let tier = "top";
    if (it.x - lastTopX < 24) {
      if (it.x - lastBotX >= 22) tier = "bot";
      else tier = it.x - lastTopX >= it.x - lastBotX ? "top" : "bot";
    }
    if (tier === "top") lastTopX = it.x;
    else lastBotX = it.x;
    placed.push({ ...it, tier });
  }

  const hybX = pToX(pHybrid);
  const hybCol = pHybrid >= 0.5 ? cH : cA;

  const pinsSvg = placed
    .map((it) => {
      const col = it.p >= 0.5 ? cH : cA;
      const lblY = it.tier === "top" ? trackY - 14 : trackY + 23;
      const stemY = it.tier === "top" ? trackY - 9 : trackY + 9;
      return `
        <g class="spec-pin">
          <line x1="${it.x.toFixed(1)}" y1="${trackY}" x2="${it.x.toFixed(1)}" y2="${stemY}" stroke="${escAttr(col)}" stroke-width="1.3" opacity="0.78"/>
          <circle cx="${it.x.toFixed(1)}" cy="${trackY}" r="3.6" fill="${escAttr(col)}" stroke="var(--bg-oled, #050811)" stroke-width="1.3"/>
          <text x="${it.x.toFixed(1)}" y="${lblY}" text-anchor="middle" fill="${escAttr(col)}" font-size="8.5" font-weight="800" font-family="system-ui,sans-serif">${escAttr(it.code)}</text>
        </g>`;
    })
    .join("");

  const spreadLabel =
    spreadPp <= 8 ? "Bardzo ciasny konsensus" : spreadPp <= 18 ? "Umiarkowany rozrzut" : "Szeroki rozrzut modeli";

  return `
    <div class="engine-spectrum-wrap">
      <div class="spec-head-row">
        <span class="spec-club-lbl" style="--tc:${escAttr(cH)}">◄ ${escAttr(hShort)}</span>
        <span class="spec-spread-pill">Rozrzut: <strong>${spreadPp} pp</strong> · ${spreadLabel}</span>
        <span class="spec-club-lbl" style="--tc:${escAttr(cA)}">${escAttr(aShort)} ►</span>
      </div>
      <svg class="engine-spectrum-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Spektrum rozrzutu ${engines.length} modeli: rozrzut ${spreadPp} pp">
        <defs>
          <linearGradient id="spec-track-g" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stop-color="${escAttr(cH)}" stop-opacity="0.34"/>
            <stop offset="50%" stop-color="#94A3B8" stop-opacity="0.12"/>
            <stop offset="100%" stop-color="${escAttr(cA)}" stop-opacity="0.34"/>
          </linearGradient>
        </defs>
        <!-- Full tug-of-war track -->
        <rect x="${padX}" y="${trackY - 4}" width="${trackW}" height="8" rx="4" fill="url(#spec-track-g)"/>
        <!-- 50% centerline -->
        <line x1="${W / 2}" y1="${trackY - 12}" x2="${W / 2}" y2="${trackY + 12}" stroke="rgba(148,163,184,0.45)" stroke-width="1" stroke-dasharray="2 2"/>
        <!-- Dispersion span band -->
        <rect x="${bandX1.toFixed(1)}" y="${trackY - 5.5}" width="${bandW.toFixed(1)}" height="11" rx="5.5" fill="rgba(255,255,255,0.14)" stroke="rgba(255,255,255,0.34)" stroke-width="1"/>
        ${pinsSvg}
        <!-- Hybrid final target diamond -->
        <polygon points="${hybX.toFixed(1)},${trackY - 7.5} ${(hybX + 6.5).toFixed(1)},${trackY} ${hybX.toFixed(1)},${trackY + 7.5} ${(hybX - 6.5).toFixed(1)},${trackY}"
                 fill="${escAttr(hybCol)}" stroke="#FFFFFF" stroke-width="1.6"/>
        <!-- Axis ticks -->
        <text x="${padX}" y="${H - 3}" text-anchor="start" fill="var(--muted-dim)" font-size="8.5" font-family="system-ui,sans-serif">100%</text>
        <text x="${W / 2}" y="${H - 3}" text-anchor="middle" fill="var(--muted-dim)" font-size="8.5" font-family="system-ui,sans-serif">50/50</text>
        <text x="${W - padX}" y="${H - 3}" text-anchor="end" fill="var(--muted-dim)" font-size="8.5" font-family="system-ui,sans-serif">100%</text>
      </svg>
    </div>
  `;
}

/**
 * v11.0: Dual-Club Form Momentum Sparkline SVG (last 8-10 match-by-match ratings).
 */
export function renderFormSparklineSvg(homeTrend, awayTrend, hShort, aShort, cH = "#22D3EE", cA = "#A78BFA") {
  const hArr = (Array.isArray(homeTrend) ? homeTrend : []).map(Number).filter(Number.isFinite);
  const aArr = (Array.isArray(awayTrend) ? awayTrend : []).map(Number).filter(Number.isFinite);
  if (hArr.length < 2 && aArr.length < 2) {
    return `<div class="muted-xs" style="padding:10px 4px; text-align:center;">Zbyt mało rozegranych meczów w sezonie, aby wykreślić trend siły.</div>`;
  }

  const allVals = [...hArr, ...aArr];
  let minV = Math.min(...allVals);
  let maxV = Math.max(...allVals);
  const span = Math.max(maxV - minV, 35);
  minV -= span * 0.14;
  maxV += span * 0.14;

  const W = 320;
  const H = 108;
  const padL = 32;
  const padR = 14;
  const padT = 12;
  const padB = 20;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const maxLen = Math.max(hArr.length, aArr.length, 2);

  const mapY = (v) => padT + (1 - (v - minV) / Math.max(maxV - minV, 1)) * plotH;
  const buildSeries = (arr) => {
    if (arr.length < 2) return null;
    const offset = maxLen - arr.length;
    const pts = arr.map((v, i) => {
      const x = padL + ((i + offset) / Math.max(maxLen - 1, 1)) * plotW;
      const y = mapY(v);
      return [x, y, v];
    });
    const line = `M ${pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" L ")}`;
    const baseY = padT + plotH;
    const area = `${line} L ${pts[pts.length - 1][0].toFixed(1)},${baseY} L ${pts[0][0].toFixed(1)},${baseY} Z`;
    const delta = Math.round(arr[arr.length - 1] - arr[0]);
    return { pts, line, area, last: pts[pts.length - 1], delta };
  };

  const sH = buildSeries(hArr);
  const sA = buildSeries(aArr);
  const midV = Math.round((minV + maxV) / 2);
  const gridVals = [Math.round(maxV), midV, Math.round(minV)];

  const fmtDelta = (d) => {
    if (d == null) return "";
    const cls = d >= 6 ? "up" : d <= -6 ? "down" : "flat";
    const arrow = d >= 6 ? "▲" : d <= -6 ? "▼" : "•";
    return `<span class="spark-delta ${cls}">${arrow} ${d >= 0 ? "+" : ""}${d}</span>`;
  };

  return `
    <div class="sparkline-wrap">
      <div class="spark-legend-row">
        <span class="spark-leg-item">
          <span class="spark-dot" style="background:${escAttr(cH)}"></span>
          <strong>${escAttr(hShort)}</strong>
          ${sH ? fmtDelta(sH.delta) : ""}
        </span>
        <span class="spark-leg-item">
          <span class="spark-dot" style="background:${escAttr(cA)}"></span>
          <strong>${escAttr(aShort)}</strong>
          ${sA ? fmtDelta(sA.delta) : ""}
        </span>
      </div>
      <svg class="sparkline-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Trend formy ostatnich ${maxLen} meczów: ${escAttr(hShort)} vs ${escAttr(aShort)}">
        <defs>
          <linearGradient id="spk-h-g" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="${escAttr(cH)}" stop-opacity="0.28"/>
            <stop offset="100%" stop-color="${escAttr(cH)}" stop-opacity="0.0"/>
          </linearGradient>
          <linearGradient id="spk-a-g" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="${escAttr(cA)}" stop-opacity="0.24"/>
            <stop offset="100%" stop-color="${escAttr(cA)}" stop-opacity="0.0"/>
          </linearGradient>
        </defs>
        ${gridVals
          .map((gv) => {
            const gy = mapY(gv);
            return `
              <line x1="${padL}" y1="${gy.toFixed(1)}" x2="${W - padR}" y2="${gy.toFixed(1)}" stroke="rgba(148,163,184,0.14)" stroke-width="1" stroke-dasharray="3 3"/>
              <text x="${padL - 5}" y="${(gy + 3).toFixed(1)}" text-anchor="end" fill="var(--muted-dim)" font-size="8.5" font-family="system-ui,sans-serif">${gv}</text>`;
          })
          .join("")}
        ${sA ? `<path d="${sA.area}" fill="url(#spk-a-g)"/>` : ""}
        ${sH ? `<path d="${sH.area}" fill="url(#spk-h-g)"/>` : ""}
        ${sA ? `<path d="${sA.line}" fill="none" stroke="${escAttr(cA)}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="4 2.5"/>` : ""}
        ${sH ? `<path d="${sH.line}" fill="none" stroke="${escAttr(cH)}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>` : ""}
        ${sA ? `<circle cx="${sA.last[0].toFixed(1)}" cy="${sA.last[1].toFixed(1)}" r="3.8" fill="${escAttr(cA)}" stroke="var(--bg-oled, #050811)" stroke-width="1.5"/>` : ""}
        ${sH ? `<circle cx="${sH.last[0].toFixed(1)}" cy="${sH.last[1].toFixed(1)}" r="4.2" fill="${escAttr(cH)}" stroke="var(--bg-oled, #050811)" stroke-width="1.6"/>` : ""}
        <text x="${padL}" y="${H - 4}" text-anchor="start" fill="var(--muted-dim)" font-size="8.5" font-family="system-ui,sans-serif">−${maxLen - 1} meczów</text>
        <text x="${W - padR}" y="${H - 4}" text-anchor="end" fill="var(--muted-dim)" font-size="8.5" font-family="system-ui,sans-serif">Teraz (Live)</text>
      </svg>
    </div>
  `;
}

/**
 * v11.0: Compact 54x20 inline sparkline for Ranking table rows.
 */
export function renderMiniSparklineSvg(trend) {
  const arr = (Array.isArray(trend) ? trend : []).map(Number).filter(Number.isFinite);
  if (arr.length < 2) return "";
  const minV = Math.min(...arr);
  const maxV = Math.max(...arr);
  const span = Math.max(maxV - minV, 8);
  const W = 54;
  const H = 20;
  const pad = 3;
  const pts = arr.map((v, i) => {
    const x = pad + (i / (arr.length - 1)) * (W - pad * 2);
    const y = pad + (1 - (v - minV) / span) * (H - pad * 2);
    return [x, y];
  });
  const delta = arr[arr.length - 1] - arr[0];
  const stroke = delta >= 6 ? "#10B981" : delta <= -6 ? "#FB7185" : "#64748B";
  const last = pts[pts.length - 1];
  const d = `M ${pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" L ")}`;
  return `
    <svg class="mini-spark-svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" aria-hidden="true">
      <path d="${d}" fill="none" stroke="${stroke}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="${last[0].toFixed(1)}" cy="${last[1].toFixed(1)}" r="2.3" fill="${stroke}"/>
    </svg>
  `;
}

/**
 * v11.0: Tactical Advantage Zones (5-zone head-to-head breakdown with automatic edge badges).
 */
export function renderTacticalAdvantageZones(m, hShort, aShort, cH = "#22D3EE", cA = "#A78BFA") {
  const axes = _computeTacticalAxes(m);
  if (!axes) return "";
  const hMeta = getClubMeta(m.home_club_id, m.home_team);
  const aMeta = getClubMeta(m.away_club_id, m.away_team);
  let hWins = 0;
  let aWins = 0;

  const rowsHtml = axes
    .map((ax) => {
      const diff = ax.h - ax.a;
      let edgeBadge = `<span class="adv-edge-pill even">REMIS</span>`;
      if (diff >= 5) {
        hWins++;
        edgeBadge = `<span class="adv-edge-pill home" style="--ec:${escAttr(cH)}">▲ ${escAttr(hMeta.code)}</span>`;
      } else if (diff <= -5) {
        aWins++;
        edgeBadge = `<span class="adv-edge-pill away" style="--ec:${escAttr(cA)}">▲ ${escAttr(aMeta.code)}</span>`;
      }
      return `
        <div class="adv-zone-row">
          <div class="adv-zone-top">
            <span class="adv-val home">${escAttr(ax.hRaw)}</span>
            <span class="adv-zone-lbl">${ax.icon} ${escAttr(ax.key)}</span>
            <span class="adv-val away">${escAttr(ax.aRaw)}</span>
          </div>
          <div class="adv-zone-mid">
            <div class="adv-bar-half left"><div class="adv-bar-fill" style="width:${ax.h}%; background:${escAttr(cH)}"></div></div>
            ${edgeBadge}
            <div class="adv-bar-half right"><div class="adv-bar-fill" style="width:${ax.a}%; background:${escAttr(cA)}"></div></div>
          </div>
        </div>
      `;
    })
    .join("");

  return `
    <div class="adv-zones-wrap">
      <div class="adv-zones-summary">
        <span class="adv-sum-side" style="--tc:${escAttr(cH)}">${escAttr(hShort)}: <strong>${hWins}</strong> stref</span>
        <span class="muted-xs">Bilans stref taktycznych</span>
        <span class="adv-sum-side" style="--tc:${escAttr(cA)}">${escAttr(aShort)}: <strong>${aWins}</strong> stref</span>
      </div>
      <div class="adv-zones-list">${rowsHtml}</div>
    </div>
  `;
}

/**
 * v11.0: Visual Play-Off Tournament Bracket SVG (QF 1v8/4v5/2v7/3v6 -> SF -> Final 🏆).
 * Driven 100% by 10,000 correlated Monte Carlo simulations in mc_worker.js.
 */
export function renderPlayoffBracketSvg(bracket, activeLeague = "PL_M") {
  if (!bracket || !bracket.qfPairs || bracket.qfPairs.length < 4) return "";
  const { qfPairs, sfPairs, finalPair, champion } = bracket;
  const champMeta = getClubMeta(champion.club_id, champion.team);
  const LEAGUE_TITLES = {
    PL_M: "Mistrzostwo · PlusLiga",
    IT_M: "Scudetto · SuperLega",
    IT_W: "Scudetto · Serie A1 K",
    PL_W: "Mistrzostwo · TAURON Liga",
  };
  const leagueTitle = LEAGUE_TITLES[activeLeague] || "Mistrzostwo · PlusLiga";

  const drawBox = (x, y, w, h, teamA, teamB, metric, isFinal = false) => {
    const mA = getClubMeta(teamA.club_id, teamA.team);
    const mB = getClubMeta(teamB.club_id, teamB.team);
    const pA = Math.round(teamA[metric] || 0);
    const pB = Math.round(teamB[metric] || 0);
    const aFav = pA >= pB;
    const midY = y + h / 2;
    return `
      <g class="po-b-node ${isFinal ? "is-final" : ""}">
        <rect x="${x}" y="${y}" width="${w}" height="${h}" rx="7" class="po-b-rect"/>
        <line x1="${x + 4}" y1="${midY}" x2="${x + w - 4}" y2="${midY}" class="po-b-div"/>
        <rect x="${x}" y="${y + 2}" width="3.2" height="${h / 2 - 4}" rx="1.5" fill="${escAttr(mA.primary)}"/>
        <rect x="${x}" y="${midY + 2}" width="3.2" height="${h / 2 - 4}" rx="1.5" fill="${escAttr(mB.primary)}"/>
        <text x="${x + 7}" y="${y + 13.5}" class="po-b-code ${aFav ? "fav" : ""}">${teamA.seed ? `#${teamA.seed} ` : ""}${escAttr(mA.code)}</text>
        <text x="${x + w - 6}" y="${y + 13.5}" text-anchor="end" class="po-b-pct ${aFav ? "fav" : ""}">${pA}%</text>
        <text x="${x + 7}" y="${midY + 13.5}" class="po-b-code ${!aFav ? "fav" : ""}">${teamB.seed ? `#${teamB.seed} ` : ""}${escAttr(mB.code)}</text>
        <text x="${x + w - 6}" y="${midY + 13.5}" text-anchor="end" class="po-b-pct ${!aFav ? "fav" : ""}">${pB}%</text>
      </g>`;
  };

  const qfX = 6;
  const qfW = 104;
  const qfH = 38;
  const qfYs = [22, 68, 122, 168];

  const sfX = 132;
  const sfW = 98;
  const sfH = 38;
  const sfYs = [45, 145];

  const finX = 250;
  const finW = 104;
  const finH = 44;
  const finY = 92;

  const conn = (x1, y1, x2, y2) => {
    const mx = ((x1 + x2) / 2).toFixed(1);
    return `<path d="M ${x1} ${y1} H ${mx} V ${y2} H ${x2}" fill="none" class="po-b-line"/>`;
  };

  return `
    <section class="card po-bracket-card">
      <div class="po-bracket-head">
        <div>
          <div class="po-bracket-kicker">PROJEKCJA DRABINKI PLAY-OFF</div>
          <h2 class="card-title">${escAttr(leagueTitle)}</h2>
        </div>
        <div class="po-champ-pill" style="--champ-c:${escAttr(champMeta.primary)}">
          <span class="po-champ-trophy">🏆</span>
          <div>
            <div class="po-champ-name">${escAttr(champMeta.short)}</div>
            <div class="po-champ-pct">${Math.round(champion.pTitle)}% Mistrz</div>
          </div>
        </div>
      </div>

      <svg class="po-bracket-svg" viewBox="0 0 360 218" role="img" aria-label="Drabinka Play-Off: ćwierćfinały, półfinały i finał">
        <!-- Round column captions -->
        <text x="${qfX + qfW / 2}" y="13" text-anchor="middle" class="po-b-col">ĆWIERĆFINAŁ (% SF)</text>
        <text x="${sfX + sfW / 2}" y="13" text-anchor="middle" class="po-b-col">PÓŁFINAŁ (% FIN)</text>
        <text x="${finX + finW / 2}" y="13" text-anchor="middle" class="po-b-col">FINAŁ 🏆 (% MISTRZ)</text>

        <!-- Bracket connectors QF -> SF -->
        ${conn(qfX + qfW, qfYs[0] + qfH / 2, sfX, sfYs[0] + sfH / 2)}
        ${conn(qfX + qfW, qfYs[1] + qfH / 2, sfX, sfYs[0] + sfH / 2)}
        ${conn(qfX + qfW, qfYs[2] + qfH / 2, sfX, sfYs[1] + sfH / 2)}
        ${conn(qfX + qfW, qfYs[3] + qfH / 2, sfX, sfYs[1] + sfH / 2)}

        <!-- Bracket connectors SF -> Final -->
        ${conn(sfX + sfW, sfYs[0] + sfH / 2, finX, finY + finH / 2)}
        ${conn(sfX + sfW, sfYs[1] + sfH / 2, finX, finY + finH / 2)}

        <!-- QF Boxes -->
        ${qfPairs.map(([a, b], idx) => drawBox(qfX, qfYs[idx], qfW, qfH, a, b, "pSf", false)).join("")}

        <!-- SF Boxes -->
        ${sfPairs.map(([a, b], idx) => drawBox(sfX, sfYs[idx], sfW, sfH, a, b, "pFinal", false)).join("")}

        <!-- Final Box -->
        ${drawBox(finX, finY, finW, finH, finalPair[0], finalPair[1], "pTitle", true)}
      </svg>
    </section>
  `;
}
