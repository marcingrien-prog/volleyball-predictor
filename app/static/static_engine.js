/* ==========================================================================
   Client-Side Static Stage 3 Engine for 100% FREE Hugging Face Static Spaces
   Exact JS port of:
     - CoherentBo5SetModel (15-pt Gauss-Hermite + damped Newton-Raphson + c_rd)
     - ThreeModalTotalPointsModel (Ridge conditional mu3..5 + mixture quantiles)
     - PreMatchShockAdjuster (role presets + named-player lookup + guard)
     - betting_math (devig power/shin/mult, 12% Polish tax, RD-aware Kelly)
     - Local Bet Ledger & CLV tracker (persisted in phone localStorage)
   ========================================================================== */

const GH_NODES = [
  -6.36394788883, -5.190093591305, -4.196207711269, -3.289082424399,
  -2.43243682701, -1.606710069029, -0.799129068325, 0.0,
  0.799129068325, 1.606710069029, 2.43243682701, 3.289082424399,
  4.196207711269, 5.190093591305, 6.36394788883,
];
const GH_WEIGHTS = [
  8.59e-10, 5.97542e-7, 5.6421464e-5, 0.001567357504,
  0.017365774492, 0.0894177954, 0.23246229361, 0.31825951826,
  0.23246229361, 0.0894177954, 0.017365774492, 0.001567357504,
  5.6421464e-5, 5.97542e-7, 8.59e-10,
];
const RD_REF_SQ = 0.8;

export const MARKET_KELLY_MULT = {
  ml: 1.0,
  hcp_m15: 0.85,
  hcp_m25: 0.7,
  sets_ou_35: 0.8,
  sets_ou_45: 0.7,
  sets_3way: 0.55,
  ou: 0.75,
  exact: 0.4,
};
export const MARKET_MIN_EV = {
  ml: 0.025,
  hcp_m15: 0.03,
  hcp_m25: 0.035,
  sets_ou_35: 0.03,
  sets_ou_45: 0.035,
  sets_3way: 0.04,
  ou: 0.035,
  exact: 0.05,
};
export const MARKET_MAX_BET_PCT = {
  ml: 0.02,
  hcp_m15: 0.02,
  hcp_m25: 0.015,
  sets_ou_35: 0.02,
  sets_ou_45: 0.015,
  sets_3way: 0.012,
  ou: 0.02,
  exact: 0.01,
};
const DEFAULT_PER_MATCH_CAP = 0.03;
const DEFAULT_EV_HOLD_THRESHOLD = 0.15;
const DEFAULT_EV_ANOMALY_THRESHOLD = 0.25;
const MIN_EFF_ODDS_FOR_BET = 1.25;
const HIGH_WIN_TAX_THRESHOLD_PLN = 2280.0;
const DEFAULT_AKO_MAX_PCT = 0.01;
const LEDGER_STORAGE_KEY = "pl_static_bet_ledger_v1";

export const AKO_PROMO_PRESETS = {
  totalbet_ako_0: {
    label: "TOTALbet AKO 0% (≥3×1.30)",
    tax_rate: 0.0,
    min_legs: 3,
    min_leg_odds: 1.3,
    bonus_tiers: {},
  },
  betclic_ako_0: {
    label: "Betclic 2.0 AKO 0% (≥2×1.20)",
    tax_rate: 0.0,
    min_legs: 2,
    min_leg_odds: 1.2,
    bonus_tiers: {},
  },
  fortuna_ako: {
    label: "Fortuna AKO Bonus (≥1.35)",
    tax_rate: 0.12,
    min_legs: 2,
    min_leg_odds: 1.35,
    bonus_tiers: { 2: 1.1, 3: 1.1, 4: 1.15, 5: 1.15, 6: 1.2 },
  },
  standard_12: {
    label: "Standard PL AKO (12%)",
    tax_rate: 0.12,
    min_legs: 2,
    min_leg_odds: 1.01,
    bonus_tiers: {},
  },
};

export function ouLineDensity(tp, line) {
  if (!tp) return null;
  const wSum = Math.max((tp.w3 || 0) + (tp.w4 || 0) + (tp.w5 || 0), 1e-12);
  const ws = [(tp.w3 || 0) / wSum, (tp.w4 || 0) / wSum, (tp.w5 || 0) / wSum];
  const mus = [Number(tp.mu3 || 136), Number(tp.mu4 || 184), Number(tp.mu5 || 212)];
  const sds = [Math.max(Number(tp.sd3 || 8), 1), Math.max(Number(tp.sd4 || 8.8), 1), Math.max(Number(tp.sd5 || 10), 1)];
  const invS2p = 1.0 / Math.sqrt(2.0 * Math.PI);
  let pdf = 0.0;
  for (let i = 0; i < 3; i++) {
    const z = (Number(line) - mus[i]) / sds[i];
    pdf += ws[i] * (invS2p / sds[i]) * Math.exp(-0.5 * z * z);
  }
  const zone = pdf < 0.0085 ? "valley" : pdf > 0.0185 ? "steep_slope" : "normal";
  return {
    density: Number(pdf.toFixed(5)),
    zone,
    kelly_mult: zone === "steep_slope" ? 0.85 : 1.0,
  };
}

export function bayesianShrinkProbs(pModel, qMkt, rdSum = 102.0, vigPct = 5.0) {
  const rdEff = Number.isFinite(rdSum) ? rdSum : 102.0;
  const varModel = (Math.max(rdEff, 60.0) / 100.0) ** 2;
  const vigVal = vigPct !== null && vigPct !== undefined && Number.isFinite(Number(vigPct)) ? Number(vigPct) : 5.0;
  const varMkt = 0.35 + 0.06 * clip(vigVal, 0.0, 15.0);
  const wM = clip(varMkt / Math.max(varMkt + varModel, 1e-9), 0.25, 0.65);
  const logs = pModel.map((p, i) => wM * Math.log(clip(p, 1e-6, 1 - 1e-6)) + (1 - wM) * Math.log(clip(qMkt[i], 1e-6, 1 - 1e-6)));
  const maxL = Math.max(...logs);
  const raw = logs.map((v) => Math.exp(v - maxL));
  const sumR = raw.reduce((a, b) => a + b, 0) || 1.0;
  const clipped = raw.map((v) => clip(v / sumR, 1e-6, 1 - 1e-6));
  const sumC = clipped.reduce((a, b) => a + b, 0) || 1.0;
  return { probs: clipped.map((v) => v / sumC), modelWeight: wM };
}

export function superPrzewagaProbs(pHome, pAway, p32, p23, hysteresisShare = 1.0 / 6.0) {
  const share = clip(Number(hysteresisShare ?? 1.0 / 6.0), 0.05, 1.0 / 3.0);
  return [
    clip(Number(pHome) + Number(p23 || 0) * share, 1e-6, 0.9999),
    clip(Number(pAway) + Number(p32 || 0) * share, 1e-6, 0.9999),
  ];
}

export function minPlayableOdds(prob, market = "ml", taxRate = 0.12) {
  const mkt = String(market || "ml").toLowerCase();
  const minEv = MARKET_MIN_EV[mkt] ?? 0.025;
  const t = clip(Number(taxRate ?? 0.12), 0.0, 0.49);
  const p = clip(Number(prob), 1e-6, 1.0 - 1e-6);
  const minEff = Math.max((1.0 + minEv) / p, MIN_EFF_ODDS_FOR_BET);
  const rawMin = minEff / (1.0 - t);
  return Number((Math.ceil(rawMin * 100.0 - 1e-12) / 100.0).toFixed(2));
}

export function holdAnomalyOdds(prob, taxRate = 0.12) {
  const t = clip(Number(taxRate ?? 0.12), 0.0, 0.49);
  const p = clip(Number(prob), 1e-6, 1.0 - 1e-6);
  return Number((((1.0 + DEFAULT_EV_HOLD_THRESHOLD) / p) / (1.0 - t)).toFixed(2));
}

function clip(x, lo, hi) {
  return Math.min(Math.max(x, lo), hi);
}

function sigmoid(x) {
  return 1.0 / (1.0 + Math.exp(-clip(x, -30.0, 30.0)));
}

function logit(p) {
  const pc = clip(p, 1e-6, 1.0 - 1e-6);
  return Math.log(pc / (1.0 - pc));
}

export const STAGE9_WEIGHTS = { c1: 0.55, vortex: 0.27, bio: 0.18 };
export const STAGE9_W2_WEIGHTS = { c1: 0.45, vortex: 0.18, bio: 0.12, hodge: 0.15, cross: 0.10 };
export const STAGE11_LOGIT_WEIGHTS = {
  c1: 0.4983,
  vortex: 0.0895,
  bio: 0.0896,
  hodge: 0.0908,
  cross: 0.0974,
  global_ridge: 0.2174,
};
export const STAGE11_W2_TEMP_SCALE = 1.1525;

export function stage9HybridProbs(
  p1cHome,
  pVortexHome,
  pBioHome,
  pHodgeHome = null,
  pCrossHome = null,
  pGlobalRidgeHome = null,
  rosterDeltaLogit = 0.0
) {
  let z = 0.0;
  if (pHodgeHome !== null && pCrossHome !== null && pGlobalRidgeHome !== null) {
    const w = STAGE11_LOGIT_WEIGHTS;
    z =
      w.c1 * logit(p1cHome) +
      w.vortex * logit(pVortexHome) +
      w.bio * logit(pBioHome) +
      w.hodge * logit(pHodgeHome) +
      w.cross * logit(pCrossHome) +
      w.global_ridge * logit(pGlobalRidgeHome) +
      Number(rosterDeltaLogit || 0.0);
  } else if (pHodgeHome !== null && pCrossHome !== null) {
    const w = STAGE9_W2_WEIGHTS;
    const wSum = w.c1 + w.vortex + w.bio + w.hodge + w.cross;
    z =
      STAGE11_W2_TEMP_SCALE *
        ((w.c1 / wSum) * logit(p1cHome) +
          (w.vortex / wSum) * logit(pVortexHome) +
          (w.bio / wSum) * logit(pBioHome) +
          (w.hodge / wSum) * logit(pHodgeHome) +
          (w.cross / wSum) * logit(pCrossHome)) +
      Number(rosterDeltaLogit || 0.0);
  } else {
    const wSum = STAGE9_WEIGHTS.c1 + STAGE9_WEIGHTS.vortex + STAGE9_WEIGHTS.bio;
    z =
      (STAGE9_WEIGHTS.c1 / wSum) * logit(p1cHome) +
      (STAGE9_WEIGHTS.vortex / wSum) * logit(pVortexHome) +
      (STAGE9_WEIGHTS.bio / wSum) * logit(pBioHome);
  }
  const ph = clip(sigmoid(z), 1e-5, 1.0 - 1e-5);
  return { p_home: ph, p_away: 1.0 - ph };
}

export function computeMatchRiskProfile(
  pHybridHome,
  votesHome,
  totalEngines,
  { fatHome = 0, fatAway = 0, curlEnergy = 0, rEff = 1, engineProbs = null } = {}
) {
  const pH = clip(Number(pHybridHome ?? 0.5), 1e-5, 1.0 - 1e-5);
  const favIsHome = pH >= 0.5;
  const pFav = favIsHome ? pH : 1.0 - pH;
  const baseErr = (1.0 - pFav) * 100.0;
  const voteSplit = votesHome !== 0 && votesHome !== totalEngines;
  let stdP = 0.0;
  if (Array.isArray(engineProbs) && engineProbs.length >= 2) {
    const nums = engineProbs.map((x) => Number(x));
    const mean = nums.reduce((a, b) => a + b, 0) / nums.length;
    stdP = Math.sqrt(nums.reduce((a, x) => a + (x - mean) ** 2, 0) / nums.length);
  } else if (voteSplit) {
    stdP = 0.08;
  }
  const score = Number(clip(baseErr + 15.0 * stdP, 5.0, 95.0).toFixed(1));
  let tier = "caution";
  let labelPl = "Ostrożnie";
  if (pFav >= 0.72 && !voteSplit && score <= 30.0) {
    tier = "clean";
    labelPl = "Pewny sygnał";
  } else if (pFav < 0.62 || score >= 39.0 || (voteSplit && pFav < 0.67)) {
    tier = "minefield";
    labelPl = "Ryzyko błędu";
  }
  return {
    tier,
    label_pl: labelPl,
    error_risk_score: score,
    base_error_pct: Number(baseErr.toFixed(1)),
    engine_std_pp: Number((stdP * 100.0).toFixed(2)),
    is_minefield: tier === "minefield",
  };
}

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

function mixtureCdf(x, w, mu, sd) {
  const wSum = w[0] + w[1] + w[2] || 1.0;
  return (
    (w[0] / wSum) * normalCdf(x, mu[0], sd[0]) +
    (w[1] / wSum) * normalCdf(x, mu[1], sd[1]) +
    (w[2] / wSum) * normalCdf(x, mu[2], sd[2])
  );
}

function mixtureQuantile(q, w, mu, sd) {
  let lo = 90.0;
  let hi = 260.0;
  for (let i = 0; i < 40; i++) {
    const mid = 0.5 * (lo + hi);
    if (mixtureCdf(mid, w, mu, sd) < q) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}

function normQuery(str) {
  return String(str || "")
    .replace(/ł/g, "l")
    .replace(/Ł/g, "L")
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/-/g, " ")
    .split(/\s+/)
    .filter(Boolean)
    .join(" ");
}

// ── CoherentBo5SetModel (Exact 1C Port) ─────────────────────────────────────

function predictBo5SetModel(pHome, hcaMatchLogit, rdRss, cfg) {
  const sigmaU = cfg.sigma_u;
  const tau5 = cfg.tau_5;
  const hca5Mult = cfg.hca_5_mult;
  const set4Bias = cfg.set4_bias;
  const cRd = cfg.c_rd || 0.0;
  const sweepBias = cfg.sweep_bias || 0.0;

  const rdSq = Number.isFinite(rdRss) ? (rdRss / 100.0) ** 2 : RD_REF_SQ;
  const sig = Math.sqrt(Math.max(sigmaU * sigmaU + cRd * Math.max(0, rdSq - RD_REF_SQ), 0));
  const hcaSet = 0.62 * (Number.isFinite(hcaMatchLogit) ? hcaMatchLogit : 0.0);
  const target = clip(pHome, 1e-6, 1.0 - 1e-6);

  function probsFromEta(eta) {
    let p30 = 0, p31 = 0, p32 = 0, p23 = 0, p13 = 0, p03 = 0;
    const etaNoHca = eta - hcaSet;
    for (let i = 0; i < 15; i++) {
      const u = sig * GH_NODES[i];
      const w = GH_WEIGHTS[i];
      const q = sigmoid(eta + u);
      const omq = 1.0 - q;
      const q2 = q * q;
      const q3 = q2 * q;
      const omq2 = omq * omq;
      const omq3 = omq2 * omq;
      const q5 = sigmoid(tau5 * (etaNoHca + u) + hca5Mult * hcaSet);
      const p22 = 6.0 * q2 * omq2;
      p30 += w * q3;
      p31 += w * (3.0 * q3 * omq);
      p32 += w * (p22 * q5);
      p23 += w * (p22 * (1.0 - q5));
      p13 += w * (3.0 * q * omq3);
      p03 += w * omq3;
    }
    let arr = [p30, p31, p32, p23, p13, p03];
    if (Math.abs(set4Bias) > 1e-9) {
      const mult = Math.exp(set4Bias);
      const ph = arr[0] + arr[1] + arr[2];
      const pa = arr[3] + arr[4] + arr[5];
      const hRaw = [arr[0], arr[1] * mult, arr[2]];
      const hSum = Math.max(hRaw[0] + hRaw[1] + hRaw[2], 1e-12);
      const aRaw = [arr[3], arr[4] * mult, arr[5]];
      const aSum = Math.max(aRaw[0] + aRaw[1] + aRaw[2], 1e-12);
      arr = [
        (hRaw[0] / hSum) * ph, (hRaw[1] / hSum) * ph, (hRaw[2] / hSum) * ph,
        (aRaw[0] / aSum) * pa, (aRaw[1] / aSum) * pa, (aRaw[2] / aSum) * pa,
      ];
    }
    if (Math.abs(sweepBias) > 1e-9) {
      const smult = Math.exp(sweepBias);
      const ph = arr[0] + arr[1] + arr[2];
      const pa = arr[3] + arr[4] + arr[5];
      const hRaw = [arr[0] * smult, arr[1], arr[2]];
      const hSum = Math.max(hRaw[0] + hRaw[1] + hRaw[2], 1e-12);
      const aRaw = [arr[3], arr[4], arr[5] * smult];
      const aSum = Math.max(aRaw[0] + aRaw[1] + aRaw[2], 1e-12);
      arr = [
        (hRaw[0] / hSum) * ph, (hRaw[1] / hSum) * ph, (hRaw[2] / hSum) * ph,
        (aRaw[0] / aSum) * pa, (aRaw[1] / aSum) * pa, (aRaw[2] / aSum) * pa,
      ];
    }
    const tot = arr.reduce((a, b) => a + b, 0) || 1.0;
    return arr.map((v) => clip(v / tot, 1e-12, 1.0));
  }

  let eta = clip(0.62 * logit(target) * Math.sqrt(1.0 + 0.35 * sig * sig), -10.0, 10.0);
  for (let it = 0; it < 10; it++) {
    let pw = 0, dp = 0;
    const etaNoHca = eta - hcaSet;
    for (let i = 0; i < 15; i++) {
      const u = sig * GH_NODES[i];
      const w = GH_WEIGHTS[i];
      const q = sigmoid(eta + u);
      const omq = 1.0 - q;
      const dq = q * omq;
      const q5 = sigmoid(tau5 * (etaNoHca + u) + hca5Mult * hcaSet);
      const dq5 = tau5 * q5 * (1.0 - q5);
      const q2 = q * q;
      const q3 = q2 * q;
      const omq2 = omq * omq;
      pw += w * (q3 * (4.0 - 3.0 * q) + 6.0 * q2 * omq2 * q5);
      const dpDq = 12.0 * q2 * omq + 12.0 * q * omq * (1.0 - 2.0 * q) * q5;
      dp += w * (dpDq * dq + 6.0 * q2 * omq2 * dq5);
    }
    const step = clip((pw - target) / Math.max(dp, 1e-9), -2.0, 2.0);
    eta = clip(eta - step, -12.0, 12.0);
  }

  let probs = probsFromEta(eta);
  if (Math.abs(probs[0] + probs[1] + probs[2] - target) > 1e-10) {
    let lo = -12.0, hi = 12.0;
    for (let it = 0; it < 36; it++) {
      const mid = 0.5 * (lo + hi);
      const pr = probsFromEta(mid);
      if (pr[0] + pr[1] + pr[2] < target) lo = mid;
      else hi = mid;
    }
    probs = probsFromEta(0.5 * (lo + hi));
  }

  const pH = probs[0] + probs[1] + probs[2];
  return {
    p_home: pH,
    p_away: 1.0 - pH,
    p_home_m15: probs[0] + probs[1],
    p_away_m15: probs[4] + probs[5],
    p_exact: probs,
    p_3sets: probs[0] + probs[5],
    p_4sets: probs[1] + probs[4],
    p_5sets: probs[2] + probs[3],
  };
}

// ── ThreeModalTotalPointsModel (Exact Ridge Port) ───────────────────────────

function predictTotalPoints(pHome, avgPps, w3, w4, w5, tpModelCfg, isPl = 1, isMen = 1) {
  const absLogit = Math.min(Math.abs(logit(pHome)), 3.0);
  const ppsCentered = Number.isFinite(avgPps) ? clip(avgPps - 45.2, -4.0, 4.0) : 0.0;
  const menBit = isMen ? 1 : 0;
  // Tier 1 post-covid feature vector: [is_men, is_pl, is_t2=0, is_t3=0, post_covid=1, |z|, |z|^2, is_men*|z|, pps_c]
  const x = [menBit, isPl ? 1 : 0, 0, 0, 1, absLogit, absLogit * absLogit, menBit * absLogit, ppsCentered];
  const TP_BOUNDS = { 3: [105.0, 160.0], 4: [155.0, 210.0], 5: [185.0, 240.0] };
  const mu = [3, 4, 5].map((k) => {
    const m = tpModelCfg.models[String(k)];
    let v = m.intercept;
    for (let i = 0; i < x.length; i++) v += x[i] * m.coef[i];
    const [loB, hiB] = TP_BOUNDS[k];
    return clip(v, loB, hiB);
  });
  // Exact Python parity: enforce strict monotonicity mu3 < mu4 < mu5
  mu[1] = Math.max(mu[1], mu[0] + 20.0);
  mu[2] = Math.max(mu[2], mu[1] + 10.0);
  const gp = menBit ? "M" : "W";
  const sd = [
    tpModelCfg.stds[`${gp}_3`] ?? tpModelCfg.stds.M_3,
    tpModelCfg.stds[`${gp}_4`] ?? tpModelCfg.stds.M_4,
    tpModelCfg.stds[`${gp}_5`] ?? tpModelCfg.stds.M_5,
  ];
  const w = [w3, w4, w5];
  const tpMean = w[0] * mu[0] + w[1] * mu[1] + w[2] * mu[2];
  return {
    mean: Number(tpMean.toFixed(1)),
    median: Number(mixtureQuantile(0.5, w, mu, sd).toFixed(1)),
    iqr_low: Number(mixtureQuantile(0.25, w, mu, sd).toFixed(1)),
    iqr_high: Number(mixtureQuantile(0.75, w, mu, sd).toFixed(1)),
    w3, w4, w5,
    mu3: Number(mu[0].toFixed(3)), mu4: Number(mu[1].toFixed(3)), mu5: Number(mu[2].toFixed(3)),
    sd3: Number(sd[0].toFixed(3)), sd4: Number(sd[1].toFixed(3)), sd5: Number(sd[2].toFixed(3)),
    p_over_175_5: Number((1.0 - mixtureCdf(175.5, w, mu, sd)).toFixed(4)),
    p_over_180_5: Number((1.0 - mixtureCdf(180.5, w, mu, sd)).toFixed(4)),
    p_over_185_5: Number((1.0 - mixtureCdf(185.5, w, mu, sd)).toFixed(4)),
  };
}

// ── Betting Math (Devig Power/Shin/Mult + Tax 12% + RD-Kelly) ───────────────

function devigOdds(odds, method) {
  const imp = odds.map((o) => 1.0 / o);
  const s = imp.reduce((a, b) => a + b, 0);
  const vigPct = (s - 1.0) * 100.0;
  if (method === "multiplicative" || Math.abs(s - 1.0) < 1e-12) {
    return { probs: imp.map((v) => v / s), vigPct };
  }
  if (method === "power") {
    let lo = s < 1.0 ? 1e-4 : 1.0;
    let hi = s < 1.0 ? 1.0 : 20.0;
    for (let i = 0; i < 80; i++) {
      const mid = 0.5 * (lo + hi);
      const val = imp.reduce((acc, p) => acc + Math.pow(p, mid), 0);
      if (val > 1.0) lo = mid; else hi = mid;
      if (Math.abs(val - 1.0) < 1e-12) break;
    }
    const k = 0.5 * (lo + hi);
    const q = imp.map((p) => Math.pow(p, k));
    const qSum = q.reduce((a, b) => a + b, 0);
    return { probs: q.map((v) => v / qSum), vigPct };
  }
  // Shin
  function shinProbs(z) {
    return imp.map((p) => {
      const disc = Math.max(z * z + (4.0 * (1.0 - z) * p * p) / s, 0);
      return (Math.sqrt(disc) - z) / Math.max(2.0 * (1.0 - z), 1e-12);
    });
  }
  let lo = 0.0, hi = 0.9999;
  for (let i = 0; i < 80; i++) {
    const mid = 0.5 * (lo + hi);
    const tot = shinProbs(mid).reduce((a, b) => a + b, 0);
    if (tot > 1.0) lo = mid; else hi = mid;
    if (Math.abs(tot - 1.0) < 1e-12) break;
  }
  const q = shinProbs(0.5 * (lo + hi)).map((v) => clip(v, 1e-12, 1.0));
  const qSum = q.reduce((a, b) => a + b, 0);
  return { probs: q.map((v) => v / qSum), vigPct };
}

function rdKellyMultiplier(rdSum) {
  if (!Number.isFinite(rdSum)) return 0.75;
  return clip((90.0 / Math.max(rdSum, 90.0)) ** 2, 0.35, 1.0);
}

// ── Static Engine Facade (Drop-in Replacement for FastAPI Endpoints) ────────

export class StaticVolleyballEngine {
  constructor(bundle) {
    this.bundle = bundle;
    this.matchesById = new Map();
    for (const m of bundle.matches_detailed || []) {
      this.matchesById.set(m.match_id, m);
    }
    this.presetMap = new Map();
    for (const p of bundle.bootstrap.shock_presets || []) {
      this.presetMap.set(p.key, p.shock_logit);
    }
    this.players = bundle.players || [];
    this.aiInsights = bundle.ai_insights || {};
    this.recaps = bundle.post_match_recaps || {};
  }

  getRecaps() {
    return { recaps: this.recaps };
  }

  _readLocalLedger() {
    try {
      const raw = localStorage.getItem(LEDGER_STORAGE_KEY);
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  _writeLocalLedger(entries) {
    try {
      localStorage.setItem(LEDGER_STORAGE_KEY, JSON.stringify(entries));
    } catch {}
  }

  _openExposurePct(matchId) {
    return this._readLocalLedger()
      .filter((e) => e.match_id === matchId && e.status === "open")
      .reduce((acc, e) => acc + Number(e.stake_units || 0) / Math.max(Number(e.bankroll_at_bet || 100), 1e-6), 0);
  }

  _reportLocalLedger() {
    const entries = this._readLocalLedger();
    if (!entries.length) return { n_total: 0, n_open: 0, n_settled: 0, n_with_clv: 0, overall: {} };
    const settled = entries.filter((e) => ["won", "lost", "void"].includes(e.status));
    const decidedArr = settled.filter((e) => e.status === "won" || e.status === "lost");
    const clvArr = entries.filter((e) => e.clv_odds_pct != null);
    const staked = decidedArr.reduce((a, b) => a + Number(b.stake_units || 0), 0);
    const pnl = settled.reduce((a, b) => a + Number(b.pnl_units || 0), 0);
    const wins = settled.filter((e) => e.status === "won").length;
    const decided = decidedArr.length;
    const settledOrd = [...settled].sort((a, b) => {
      const d = String(a.date || "").localeCompare(String(b.date || ""));
      if (d !== 0) return d;
      return String(a.settled_at_utc || a.timestamp_utc || "").localeCompare(
        String(b.settled_at_utc || b.timestamp_utc || "")
      );
    });
    let cum = 0, peak = 0, maxDd = 0;
    for (const s of settledOrd) {
      cum += Number(s.pnl_units || 0);
      if (cum > peak) peak = cum;
      if (peak - cum > maxDd) maxDd = peak - cum;
    }
    return {
      n_open: entries.filter((e) => e.status === "open").length,
      n_settled: settled.length,
      n_with_clv: clvArr.length,
      overall: {
        n_bets: entries.length,
        n_settled: settled.length,
        hit_rate_pct: decided > 0 ? Number(((100.0 * wins) / decided).toFixed(2)) : null,
        staked_units: Number(staked.toFixed(2)),
        pnl_units: Number(pnl.toFixed(2)),
        roi_pct: staked > 0 ? Number(((100.0 * pnl) / staked).toFixed(2)) : null,
        expected_ev_pct: Number(((entries.reduce((a, b) => a + Number(b.ev_at_bet || 0), 0) / entries.length) * 100.0).toFixed(2)),
        n_clv: clvArr.length,
        mean_clv_pct: clvArr.length ? Number((clvArr.reduce((a, b) => a + Number(b.clv_odds_pct), 0) / clvArr.length).toFixed(2)) : null,
        clv_beat_rate_pct: clvArr.length ? Number(((100.0 * clvArr.filter((e) => e.clv_odds_pct > 0).length) / clvArr.length).toFixed(2)) : null,
        max_drawdown_units: Number(maxDd.toFixed(2)),
      },
    };
  }

  getBootstrap() {
    const b = structuredClone(this.bundle.bootstrap);
    b.health = {
      ...b.health,
      storage_backend: "static_pwa",
      hf_sync_active: false,
      pin_required: false,
      static_mode: true,
    };
    b.ledger_entries = [...this._readLocalLedger()].reverse();
    b.ledger_report = this._reportLocalLedger();
    return b;
  }

  getMatchDetail(matchId) {
    const m = this.matchesById.get(matchId);
    if (!m) throw new Error(`Nie znaleziono meczu ${matchId}`);
    const copy = structuredClone(m);
    if (!copy.ai_analysis && this.aiInsights[matchId]) {
      copy.ai_analysis = structuredClone(this.aiInsights[matchId]);
    }
    return {
      ...copy,
      open_match_exposure_pct: Number((this._openExposurePct(matchId) * 100.0).toFixed(2)),
    };
  }

  searchPlayers(query, limit = 12) {
    const q = normQuery(query);
    if (!q) return { players: this.players.slice(0, limit) };
    const qTokens = q.split(" ");
    const scored = [];
    for (const p of this.players) {
      const name = normQuery(p.player_name || p.display_name || "");
      const tk = normQuery(p.token_key || "");
      const words = name.split(" ");
      if (name === q || (qTokens.length === 1 && words.includes(q))) scored.push([0, p]);
      else if (name.startsWith(q)) scored.push([1, p]);
      else if (name.includes(q) || tk.includes(q)) scored.push([2, p]);
      else if (qTokens.every((t) => name.includes(t) || tk.includes(t))) scored.push([3, p]);
    }
    scored.sort((a, b) => a[0] - b[0] || Math.abs(b[1].shock_logit) - Math.abs(a[1].shock_logit) || b[1].matches - a[1].matches);
    return { players: scored.slice(0, limit).map((x) => x[1]) };
  }

  _resolveTeamPenalty(tags, allowStack) {
    const warnings = [];
    const resolved = [];
    let cleaned = (tags || []).map((x) => String(x).trim()).filter(Boolean);
    if (!cleaned.length) return { penalty: 0.0, warnings, resolved };

    const lowerSet = new Set(cleaned.map((x) => x.toLowerCase()));
    const hasTop1 = ["top1", "top1_dominant", "top1_balanced"].some((t) => lowerSet.has(t));
    if (hasTop1 && lowerSet.has("opposite") && !allowStack) {
      warnings.push("Double-counting guard: pominięto 'opposite', ponieważ wybrano już 'top1*'.");
      cleaned = cleaned.filter((x) => x.toLowerCase() !== "opposite");
    }

    const penalties = [];
    for (const raw of cleaned) {
      const tl = raw.toLowerCase();
      if (this.presetMap.has(tl)) {
        const pen = this.presetMap.get(tl);
        penalties.push(pen);
        resolved.push({ tag: tl, shock_logit: pen });
      } else if (tl.startsWith("player:") || raw.includes(" ")) {
        const q = normQuery(tl.startsWith("player:") ? raw.slice(7) : raw);
        const hits = this.searchPlayers(q, 5).players;
        const exact = hits.find((p) => p.player_name === q || p.token_key === q.split(" ").sort().join(" ")) || hits[0];
        if (!exact) throw new Error(`Nie znaleziono zawodnika '${raw}' w bazie PMS <= 2025-26.`);
        penalties.push(exact.shock_logit);
        resolved.push({ tag: `player:${exact.player_name}`, shock_logit: exact.shock_logit, meta: exact });
      } else {
        const val = Number(tl);
        if (!Number.isFinite(val)) throw new Error(`Nieznany tag absencji: ${raw}`);
        penalties.push(-Math.abs(val));
        resolved.push({ tag: `numeric:${val.toFixed(3)}`, shock_logit: -Math.abs(val) });
      }
    }
    if (!penalties.length) return { penalty: 0.0, warnings, resolved };
    penalties.sort((a, b) => a - b); // most negative first
    let total = penalties[0];
    for (let i = 1; i < penalties.length; i++) total += penalties[i] * Math.pow(0.85, i);
    return { penalty: Math.max(total, -0.85), warnings, resolved };
  }

  _dedupeWarnings(aiTags, manTags, allowStack) {
    const warnings = [];
    const manClean = (manTags || []).map((x) => String(x).trim()).filter(Boolean);
    const aiClean = (aiTags || []).map((x) => String(x).trim()).filter(Boolean);
    if (!manClean.length || !aiClean.length) return warnings;
    const toToks = (t) => {
      const s = normQuery(t.toLowerCase().startsWith("player:") ? t.slice(7) : t);
      return new Set(s.split(" ").filter((w) => w.length >= 2));
    };
    const manLower = new Set(manClean.map((x) => x.toLowerCase()));
    const manTokSets = manClean.map(toToks);
    const manHasTop1 = ["top1", "top1_dominant", "top1_balanced"].some((t) => manLower.has(t));
    const manHasOpp = manLower.has("opposite");
    const manHasNamed = [...manLower].some((t) => t.startsWith("player:") || t.includes(" "));
    for (const tag of aiClean) {
      const tl = tag.toLowerCase();
      const aiToks = toToks(tag);
      const tokenMatch = tl.startsWith("player:") && manTokSets.some((mt) => {
        if (!mt.size) return false;
        let overlap = 0;
        for (const w of mt) if (aiToks.has(w)) overlap++;
        return overlap >= 2 || overlap === mt.size || overlap === aiToks.size;
      });
      if (manLower.has(tl)) {
        warnings.push(`Deduplikacja AI+Shock: pominięto duplikat '${tag}' (już wybrany ręcznie).`);
      } else if (tokenMatch) {
        warnings.push(`Deduplikacja AI+Shock: pominięto '${tag}' (dopasowano do ręcznego wpisu).`);
      } else if (!allowStack) {
        if (["top1", "top1_dominant", "top1_balanced"].includes(tl) && (manHasOpp || manHasNamed)) {
          warnings.push(`Guard AI+Shock: pominięto preset '${tag}' (nakłada się z ręcznym Shockiem).`);
        } else if (tl === "opposite" && manHasTop1) {
          warnings.push("Guard AI+Shock: pominięto preset 'opposite' (wybrano już ręczne 'top1*').");
        }
      }
    }
    return warnings;
  }

  computeShock(req) {
    const m = this.matchesById.get(req.match_id);
    if (!m) throw new Error(`Nie znaleziono meczu ${req.match_id}`);
    const hRes = this._resolveTeamPenalty(req.home_absent, req.allow_top1_opposite_stack);
    const aRes = this._resolveTeamPenalty(req.away_absent, req.allow_top1_opposite_stack);
    const hasManual = (req.home_absent?.length || 0) + (req.away_absent?.length || 0) > 0;
    const manualDelta = hRes.penalty - aRes.penalty;

    const calMode = this.bundle.bootstrap?.health?.ai_calibration_mode || "active";
    const aiMode = calMode === "shadow" ? "off" : (req.ai_mode || "off");
    const aiRec = aiMode !== "off" ? (m.ai_analysis || this.aiInsights[req.match_id] || null) : null;
    const aiActive = Boolean(aiRec && ["ok", "no_news"].includes(aiRec.status));

    const extraWarnings = [];
    let usedAiDelta = aiActive ? Number(aiRec.effective_delta_logit || 0.0) : 0.0;
    const aiHcaDelta = aiActive ? Number(aiRec.delta_hca_logit || 0.0) : 0.0;
    const aiRdDelta = aiActive ? Math.max(0.0, Number(aiRec.delta_rd || 0.0)) : 0.0;

    if (aiActive && hasManual) {
      if (aiMode === "context_only") {
        usedAiDelta = Number(aiRec.context_delta_logit || 0.0);
      } else {
        const dwH = this._dedupeWarnings(aiRec.home_absent_tags, req.home_absent, req.allow_top1_opposite_stack);
        const dwA = this._dedupeWarnings(aiRec.away_absent_tags, req.away_absent, req.allow_top1_opposite_stack);
        if (dwH.length || dwA.length) {
          extraWarnings.push(...dwH, ...dwA);
          usedAiDelta = Number(aiRec.context_delta_logit || 0.0);
        }
      }
    }

    const deltaLogit = clip(manualDelta + usedAiDelta, -0.85, 0.85);
    const pBase = Number.isFinite(m.p_home_exact) ? m.p_home_exact : m.p_home;
    const rdBase = Number.isFinite(m.rd_rss_exact) ? m.rd_rss_exact : m.rd_sum;
    const rdEff = Math.max(60.0, rdBase + aiRdDelta);
    const hcaBase = Number(m.core_hca_logit || 0.0);
    const hcaEff = hcaBase >= 0.0 ? Math.max(0.0, hcaBase + aiHcaDelta) : hcaBase + aiHcaDelta;
    const adjP = sigmoid(clip(logit(pBase) + deltaLogit, -10.0, 10.0));

    const lgId = String(this.bundle?.league_id || "PL_M");
    const isPl = lgId.startsWith("PL_") ? 1 : 0;
    const isMen = lgId.endsWith("_M") ? 1 : 0;
    const setRes = predictBo5SetModel(adjP, hcaEff, rdEff, this.bundle.artifacts.set_model_pl_m);
    const tp = predictTotalPoints(
      setRes.p_home,
      m.avg_pts_per_set_ewma,
      setRes.p_3sets,
      setRes.p_4sets,
      setRes.p_5sets,
      this.bundle.artifacts.total_points_model,
      isPl,
      isMen
    );
    const labels = ["3:0", "3:1", "3:2", "2:3", "1:3", "0:3"];
    const exactScores = labels.map((lbl, i) => ({
      score: lbl,
      prob: Number(setRes.p_exact[i].toFixed(4)),
      side: i < 3 ? "home" : "away",
    }));
    const topExact = exactScores.reduce((a, b) => (b.prob > a.prob ? b : a), exactScores[0]);
    const ouLine = Number(req.ou_line || 180.5);
    const pUnder = clip(mixtureCdf(ouLine, [tp.w3, tp.w4, tp.w5], [tp.mu3, tp.mu4, tp.mu5], [tp.sd3, tp.sd4, tp.sd5]), 1e-6, 1 - 1e-6);
    const pOver = 1.0 - pUnder;
    const hasAiApplied = Boolean(aiActive && (Math.abs(usedAiDelta) >= 1e-6 || aiRdDelta > 0.0));
    const probSource = hasManual && hasAiApplied
      ? "ai_plus_manual_1c"
      : hasManual
      ? "manual_shock_1c"
      : hasAiApplied
      ? "ai_1c"
      : "raw_1c";

    return {
      match_id: req.match_id,
      has_shock: hasManual || hasAiApplied,
      has_manual_shock: hasManual,
      ai_applied: hasAiApplied,
      prob_source: probSource,
      delta_shock_logit: Number(deltaLogit.toFixed(4)),
      delta_ai_logit: Number(usedAiDelta.toFixed(4)),
      delta_p_home_pp: Number(((setRes.p_home - pBase) * 100.0).toFixed(2)),
      p_home: Number(setRes.p_home.toFixed(4)),
      p_away: Number(setRes.p_away.toFixed(4)),
      fair_odds_home: Number((1.0 / setRes.p_home).toFixed(2)),
      fair_odds_away: Number((1.0 / setRes.p_away).toFixed(2)),
      p_home_m15: Number(setRes.p_home_m15.toFixed(4)),
      fair_odds_home_m15: Number((1.0 / Math.max(setRes.p_home_m15, 1e-4)).toFixed(2)),
      p_away_m15: Number(setRes.p_away_m15.toFixed(4)),
      fair_odds_away_m15: Number((1.0 / Math.max(setRes.p_away_m15, 1e-4)).toFixed(2)),
      p_home_p15: Number((1.0 - setRes.p_away_m15).toFixed(4)),
      p_away_p15: Number((1.0 - setRes.p_home_m15).toFixed(4)),
      exact_scores: exactScores,
      top_exact_score: topExact.score,
      top_exact_prob: topExact.prob,
      p_3sets: Number(setRes.p_3sets.toFixed(4)),
      p_4sets: Number(setRes.p_4sets.toFixed(4)),
      p_5sets: Number(setRes.p_5sets.toFixed(4)),
      rd_sum_eff: Number(rdEff.toFixed(1)),
      tp,
      ou: {
        line: ouLine,
        p_over: Number(pOver.toFixed(4)),
        p_under: Number(pUnder.toFixed(4)),
        fair_odds_over: Number((1.0 / pOver).toFixed(2)),
        fair_odds_under: Number((1.0 / pUnder).toFixed(2)),
      },
      warnings: [...hRes.warnings, ...aRes.warnings, ...extraWarnings],
      resolved_tags: [...hRes.resolved, ...aRes.resolved],
    };
  }

  computePrice(req) {
    const m = this.matchesById.get(req.match_id);
    if (!m) throw new Error(`Nie znaleziono meczu ${req.match_id}`);
    const hasManual = (req.home_absent?.length || 0) + (req.away_absent?.length || 0) > 0;
    const aiMode = req.ai_mode || "off";
    const needOverlay = hasManual || aiMode !== "off";
    let snap = needOverlay ? this.computeShock({ ...req, ou_line: req.line || 180.5 }) : m;
    const hasShock = Boolean(needOverlay ? snap.has_shock : false);
    const aiApplied = Boolean(needOverlay ? snap.ai_applied : false);
    let probSource = needOverlay ? snap.prob_source : "raw_1c";
    const rdEff = Number(needOverlay && snap.rd_sum_eff ? snap.rd_sum_eff : m.rd_sum);

    // Optional Market-Implied 1C: anchor p_home to liquid ML market odds and re-derive full 1C matrix
    let marketAnchored = false;
    let anchorMlPHome = null;
    const shrinkMode = String(req.shrink_mode || "raw").toLowerCase();
    if (
      shrinkMode === "market_implied" &&
      Array.isArray(req.market_anchor_ml_odds) &&
      req.market_anchor_ml_odds.length === 2 &&
      req.market_anchor_ml_odds.every((o) => Number.isFinite(Number(o)) && Number(o) > 1.0)
    ) {
      const mlOdds = req.market_anchor_ml_odds.map(Number);
      const { probs: qMl, vigPct: vigMl } = devigOdds(mlOdds, req.devig || "power");
      const { probs: pAnc } = bayesianShrinkProbs([snap.p_home, snap.p_away], qMl, rdEff, vigMl);
      anchorMlPHome = Number(pAnc[0].toFixed(4));
      const setRes = predictBo5SetModel(
        pAnc[0],
        Number(m.core_hca_logit || 0.0),
        rdEff,
        this.bundle.artifacts.set_model_pl_m
      );
      const lgIdAnc = String(this.bundle?.league_id || "PL_M");
      const isPlAnc = lgIdAnc.startsWith("PL_") ? 1 : 0;
      const isMenAnc = lgIdAnc.endsWith("_M") ? 1 : 0;
      const tpAnc = predictTotalPoints(
        setRes.p_home,
        m.avg_pts_per_set_ewma,
        setRes.p_3sets,
        setRes.p_4sets,
        setRes.p_5sets,
        this.bundle.artifacts.total_points_model,
        isPlAnc,
        isMenAnc
      );
      const exactLabels = ["3:0", "3:1", "3:2", "2:3", "1:3", "0:3"];
      snap = {
        ...snap,
        p_home: setRes.p_home,
        p_away: setRes.p_away,
        p_home_m15: setRes.p_home_m15,
        p_away_m15: setRes.p_away_m15,
        exact_scores: exactLabels.map((s, idx) => ({ score: s, prob: setRes.p_exact[idx], side: idx < 3 ? "home" : "away" })),
        p_3sets: setRes.p_3sets,
        p_4sets: setRes.p_4sets,
        p_5sets: setRes.p_5sets,
        tp: tpAnc,
      };
      marketAnchored = true;
      probSource = "market_implied_1c";
    }

    let probs, labels;
    const mkt = req.market;
    if (mkt === "ml") {
      probs = [snap.p_home, snap.p_away];
      labels = ["home", "away"];
    } else if (mkt === "hcp_m15") {
      if (req.side === "away") {
        probs = [snap.p_away_m15, 1.0 - snap.p_away_m15];
        labels = ["away_m15", "home_p15"];
      } else {
        probs = [snap.p_home_m15, 1.0 - snap.p_home_m15];
        labels = ["home_m15", "away_p15"];
      }
    } else if (mkt === "hcp_m25") {
      const p30 = snap.exact_scores?.[0]?.prob ?? 0.25;
      const p03 = snap.exact_scores?.[5]?.prob ?? 0.15;
      if (req.side === "away") {
        probs = [p03, 1.0 - p03];
        labels = ["away_m25", "home_p25"];
      } else {
        probs = [p30, 1.0 - p30];
        labels = ["home_m25", "away_p25"];
      }
    } else if (mkt === "sets_ou_35") {
      const pU35 = Number(snap.p_3sets ?? snap.tp?.w3 ?? 0.4);
      probs = [1.0 - pU35, pU35];
      labels = ["over_3.5", "under_3.5"];
    } else if (mkt === "sets_ou_45") {
      const pO45 = Number(snap.p_5sets ?? snap.tp?.w5 ?? 0.22);
      probs = [pO45, 1.0 - pO45];
      labels = ["over_4.5", "under_4.5"];
    } else if (mkt === "sets_3way") {
      probs = [
        Number(snap.p_3sets ?? snap.tp?.w3 ?? 0.4),
        Number(snap.p_4sets ?? snap.tp?.w4 ?? 0.36),
        Number(snap.p_5sets ?? snap.tp?.w5 ?? 0.24),
      ];
      labels = ["3_sets", "4_sets", "5_sets"];
    } else if (mkt === "exact") {
      probs = snap.exact_scores.map((e) => e.prob);
      labels = snap.exact_scores.map((e) => e.score);
    } else {
      const line = Number(req.line || 180.5);
      const tp = snap.tp;
      const pUnder = clip(mixtureCdf(line, [tp.w3, tp.w4, tp.w5], [tp.mu3, tp.mu4, tp.mu5], [tp.sd3, tp.sd4, tp.sd5]), 1e-6, 1 - 1e-6);
      probs = [1.0 - pUnder, pUnder];
      labels = [`over_${line.toFixed(1)}`, `under_${line.toFixed(1)}`];
    }

    const rawOdds = (req.odds || []).map((o) => (o != null && Number.isFinite(Number(o)) && Number(o) > 1.0 ? Number(o) : null));
    if (!rawOdds.some((o) => o !== null)) {
      throw new Error("Podaj co najmniej jeden poprawny kurs dziesiętny (> 1.00).");
    }
    const isFullMarket = rawOdds.length === labels.length && rawOdds.every((o) => o !== null);

    let devigMethod = "single_quote";
    let qMkt = labels.map(() => null);
    let vigPct = null;
    if (isFullMarket) {
      devigMethod = req.devig || (mkt === "exact" || Math.min(...rawOdds) < 1.3 ? "shin" : "power");
      const dv = devigOdds(rawOdds, devigMethod);
      qMkt = dv.probs;
      vigPct = Number(dv.vigPct.toFixed(2));
    }

    const rawProbs = probs.map((p) => clip(p, 1e-6, 1.0 - 1e-6));
    let usedProbs = [...rawProbs];
    let modelWeight = null;
    if (!marketAnchored && shrinkMode === "bayesian" && isFullMarket && vigPct !== null && vigPct <= 12.0) {
      const sh = bayesianShrinkProbs(rawProbs, qMkt, rdEff, vigPct);
      usedProbs = sh.probs;
      modelWeight = Number(sh.modelWeight.toFixed(3));
    }

    const p32Raw = snap.exact_scores?.[2]?.prob ?? 0.11;
    const p23Raw = snap.exact_scores?.[3]?.prob ?? 0.11;
    const spActive = Boolean(req.super_przewaga && mkt === "ml" && usedProbs.length === 2);
    let evalProbs = [...usedProbs];
    if (spActive) {
      const scaleH = usedProbs[0] / Math.max(rawProbs[0], 1e-6);
      const scaleA = usedProbs[1] / Math.max(rawProbs[1], 1e-6);
      const p32 = clip(p32Raw * scaleH, 0.0, usedProbs[0]);
      const p23 = clip(p23Raw * scaleA, 0.0, usedProbs[1]);
      evalProbs = superPrzewagaProbs(usedProbs[0], usedProbs[1], p32, p23);
    }

    const taxRate = Number(req.tax_rate ?? 0.12);
    const kellyFrac = Number(req.kelly_frac ?? 0.25);
    const bankroll = Number(req.bankroll ?? 100.0);
    const priorExp = this._openExposurePct(m.match_id);

    const mRd = rdKellyMultiplier(rdEff);
    const hasLiveBox = Boolean(req.has_live_boxscore);
    const mMode = m.model_mode === "Core_MatchOnly" || !hasLiveBox ? 0.85 : 1.0;
    const mMkt = MARKET_KELLY_MULT[mkt];
    const mShock = hasShock ? 0.8 : 1.0;
    const minEv = MARKET_MIN_EV[mkt];
    const maxSingle = MARKET_MAX_BET_PCT[mkt];
    const remCap = Math.max(0.0, DEFAULT_PER_MATCH_CAP - priorExp);

    const selections = [];
    for (let i = 0; i < labels.length; i++) {
      if (rawOdds[i] === null) continue;
      const lbl = labels[i];
      const pRaw = rawProbs[i];
      const pBase = usedProbs[i];
      const p = evalProbs[i];
      const oRaw = rawOdds[i];
      const oEff = oRaw * (1.0 - taxRate);
      const ev = p * oEff - 1.0;
      const edgeRaw = p - 1.0 / oEff;
      const edgeMkt = qMkt[i] !== null ? p - qMkt[i] : null;
      const fFull = ev > 0 && oEff > 1.001 ? ev / (oEff - 1.0) : 0.0;
      const flags = [];
      if (ev > DEFAULT_EV_ANOMALY_THRESHOLD) flags.push("WARNING: EV>25% CHECK_LINEUPS");
      if (ev > DEFAULT_EV_HOLD_THRESHOLD) flags.push("HOLD_CHECK_LINEUPS");
      if (priorExp > 0) flags.push(`CORRELATED_MATCH_EXPOSURE(${(priorExp * 100).toFixed(2)}%)`);
      if (aiApplied) flags.push("AI_ADJUSTED");
      if (modelWeight !== null) flags.push(`BAYESIAN_SHRINK(w=${modelWeight.toFixed(2)})`);
      if (marketAnchored) flags.push(`MARKET_IMPLIED_1C(pH=${anchorMlPHome})`);
      if (spActive) flags.push("SUPER_PRZEWAGA_2_0");

      let fStake = 0.0;
      let action = "PASS";
      const ouDens = mkt === "ou" ? ouLineDensity(snap.tp, Number(req.line || 180.5)) : null;
      const favTrapCtx = Boolean(m.context_guards?.favorite_trap_risk);
      if (ev > DEFAULT_EV_HOLD_THRESHOLD) {
        fStake = 0.0;
        action = "HOLD_CHECK_LINEUPS";
      } else if (ev >= minEv && oEff < MIN_EFF_ODDS_FOR_BET) {
        flags.push("MIN_ODDS_GUARD(<1.25)");
        fStake = 0.0;
        action = "PASS";
      } else if (ev >= minEv && fFull > 0) {
        let mTrap = 1.0;
        if (["ml", "hcp_m15", "hcp_m25"].includes(mkt) && p >= 0.76) {
          const mktDivTrap = edgeMkt !== null && edgeMkt > 0.05;
          if (favTrapCtx || rdEff > 110.0 || mktDivTrap) {
            mTrap = 0.5;
            flags.push("FAVORITE_TRAP_GUARD(sprawdź +2.5/+1.5 seta lub O 3.5s)");
          }
        }
        let mSlope = 1.0;
        if (mkt === "ou" && ouDens && ouDens.zone === "steep_slope") {
          mSlope = ouDens.kelly_mult;
          flags.push(`OU_STEEP_SLOPE(f=${ouDens.density})`);
        }
        const fAdj = kellyFrac * mRd * mMode * mMkt * mShock * mTrap * mSlope * fFull;
        fStake = Math.min(fAdj, maxSingle * mTrap, remCap);
        action = fStake > 1e-5 ? "BET" : "CAP_REACHED";
      }
      const stakeUnits = Number((fStake * bankroll).toFixed(2));
      const potPayout = stakeUnits * oEff;
      let splitCoupons = 1;
      if (potPayout > HIGH_WIN_TAX_THRESHOLD_PLN) {
        splitCoupons = Math.ceil(potPayout / 2275.0);
        flags.push(`HIGH_WIN_TAX_10PCT(>2280: rozbij na ${splitCoupons} kup.)`);
      }

      let spComparison = null;
      if (mkt === "ml") {
        const spPair = superPrzewagaProbs(usedProbs[0], usedProbs[1], p32, p23);
        const pSpSide = spPair[i];
        spComparison = {
          ev_betclic_0_pct: Number(((pBase * oRaw - 1.0) * 100.0).toFixed(2)),
          ev_betclic_6_pct: Number(((pBase * oRaw * 0.94 - 1.0) * 100.0).toFixed(2)),
          ev_superbet_12_sp_pct: Number(((pSpSide * oRaw * 0.88 - 1.0) * 100.0).toFixed(2)),
        };
      }

      selections.push({
        selection: lbl,
        p_model: Number(p.toFixed(4)),
        p_model_raw: Number(pRaw.toFixed(4)),
        fair_odds: Number((1.0 / p).toFixed(3)),
        min_odds: minPlayableOdds(p, mkt, taxRate),
        p_market_devig: qMkt[i] !== null ? Number(qMkt[i].toFixed(4)) : null,
        odds_raw: Number(oRaw.toFixed(3)),
        odds_eff: Number(oEff.toFixed(4)),
        ev_pct: Number((ev * 100.0).toFixed(2)),
        edge_raw_pp: Number((edgeRaw * 100.0).toFixed(2)),
        edge_vs_mkt_pp: edgeMkt !== null ? Number((edgeMkt * 100.0).toFixed(2)) : null,
        kelly_full_pct: Number((fFull * 100.0).toFixed(2)),
        stake_pct: Number((fStake * 100.0).toFixed(2)),
        stake_units: stakeUnits,
        split_coupons: splitCoupons,
        sp_comparison: spComparison,
        action,
        flags,
      });
    }

    return {
      match_id: m.match_id,
      home_team: m.home_team,
      away_team: m.away_team,
      market: mkt,
      devig_method: devigMethod,
      vig_pct: vigPct,
      tax_rate: taxRate,
      kelly_frac: kellyFrac,
      shrink_mode: shrinkMode,
      model_weight: modelWeight,
      market_anchored: marketAnchored,
      anchor_ml_p_home: anchorMlPHome,
      super_przewaga: spActive,
      has_shock: hasShock,
      prob_source: probSource,
      ai_applied: aiApplied,
      ai_mode: aiMode,
      ai_delta_logit: needOverlay ? snap.delta_ai_logit || 0.0 : 0.0,
      rd_sum: rdEff,
      rd_sum_base: m.rd_sum,
      existing_match_exposure_pct: Number((priorExp * 100.0).toFixed(2)),
      per_match_cap_pct: 3.0,
      shock_warnings: needOverlay ? snap.warnings || [] : [],
      line: req.line ?? null,
      selections,
    };
  }

  computeAko(req) {
    const legs = req.legs || [];
    if (legs.length < 2) throw new Error("Kupon AKO wymaga co najmniej 2 zdarzeń z różnych meczów.");
    const presetKey = String(req.promo_preset || "totalbet_ako_0").toLowerCase();
    const preset = AKO_PROMO_PRESETS[presetKey] || AKO_PROMO_PRESETS.totalbet_ako_0;
    const bankroll = Number(req.bankroll ?? 100.0);
    const kellyFrac = Number(req.kelly_frac ?? 0.25);

    const flags = [];
    const mids = legs.map((l) => String(l.match_id || ""));
    const hasDupMatch = new Set(mids).size < mids.length;
    if (hasDupMatch) flags.push("BLOCKED_CORRELATED_LEGS: każdy typ na AKO musi pochodzić z innego meczu");

    const qualifies =
      legs.length >= preset.min_legs && legs.every((l) => Number(l.odds_raw) >= preset.min_leg_odds);
    const effTax = qualifies ? preset.tax_rate : 0.12;
    let bonusMult = 1.0;
    if (qualifies && preset.bonus_tiers) {
      for (const [reqN, mult] of Object.entries(preset.bonus_tiers)) {
        if (legs.length >= Number(reqN)) bonusMult = Number(mult);
      }
    }
    if (!qualifies) {
      flags.push(
        `PROMO_UNQUALIFIED: wymaga ≥${preset.min_legs} zdarzeń po kursie ≥${preset.min_leg_odds.toFixed(2)} (naliczono 12%)`
      );
    }

    let pAko = 1.0;
    let oRawAko = 1.0;
    let mRdProd = 1.0;
    let negEvLegs = 0;
    const legRows = legs.map((l) => {
      const pI = clip(Number(l.p_model), 1e-6, 1.0 - 1e-6);
      const oI = Number(l.odds_raw);
      const rdI = Number(l.rd_sum ?? 102.0);
      const ev0 = pI * oI - 1.0;
      const ev12 = pI * (oI * 0.88) - 1.0;
      if (ev0 < -0.005) negEvLegs++;
      pAko *= pI;
      oRawAko *= oI;
      mRdProd *= rdKellyMultiplier(rdI);
      return {
        match_id: String(l.match_id || ""),
        label: String(l.label || l.selection || ""),
        p_model: Number(pI.toFixed(4)),
        odds_raw: Number(oI.toFixed(3)),
        ev_0_pct: Number((ev0 * 100.0).toFixed(2)),
        ev_12_pct: Number((ev12 * 100.0).toFixed(2)),
        qualifies_odds: oI >= preset.min_leg_odds,
      };
    });
    if (negEvLegs > 0) flags.push(`NEGATIVE_EV_LEG(${negEvLegs}): nie dokładaj nóg o ujemnym EV_0% do AKO`);

    const oEffAko = oRawAko * (1.0 - effTax) * bonusMult;
    const evAko = pAko * oEffAko - 1.0;
    const evAko12 = pAko * (oRawAko * 0.88) - 1.0;
    const fFull = evAko > 0 && oEffAko > 1.001 ? evAko / (oEffAko - 1.0) : 0.0;
    const mRdAko = Math.pow(mRdProd, 1.0 / Math.sqrt(legs.length));

    let action = "PASS";
    let fStake = 0.0;
    if (hasDupMatch) {
      action = "BLOCKED_CORRELATED";
    } else if (negEvLegs > 0) {
      action = "HOLD_NEGATIVE_EV_LEG";
    } else if (evAko > 0.35) {
      flags.push("HOLD_CHECK_LINEUPS");
      action = "HOLD_CHECK_LINEUPS";
    } else if (evAko >= 0.035 && fFull > 0) {
      fStake = Math.min(kellyFrac * 0.5 * mRdAko * fFull, DEFAULT_AKO_MAX_PCT);
      action = fStake > 1e-5 ? "BET_AKO" : "PASS";
    }

    const stakeUnits = Number((fStake * bankroll).toFixed(2));
    const potPayout = stakeUnits * oEffAko;
    let splitCoupons = 1;
    if (potPayout > HIGH_WIN_TAX_THRESHOLD_PLN) {
      splitCoupons = Math.ceil(potPayout / 2275.0);
      flags.push(`HIGH_WIN_TAX_10PCT(>2280: rozbij na ${splitCoupons} kup.)`);
    }
    let logGrowth = 0.0;
    if (fStake > 0 && 1 + fStake * (oEffAko - 1) > 0 && 1 - fStake > 0) {
      logGrowth = pAko * Math.log(1 + fStake * (oEffAko - 1)) + (1 - pAko) * Math.log(1 - fStake);
    }
    const avgSingleEv12 = legRows.reduce((a, b) => a + b.ev_12_pct, 0) / legRows.length;

    return {
      promo_preset: presetKey,
      promo_label: preset.label,
      qualifies_promo: qualifies,
      eff_tax_rate: Number(effTax.toFixed(4)),
      bonus_mult: Number(bonusMult.toFixed(3)),
      n_legs: legs.length,
      p_ako: Number(pAko.toFixed(4)),
      fair_odds_ako: Number((1.0 / Math.max(pAko, 1e-6)).toFixed(2)),
      odds_raw_ako: Number(oRawAko.toFixed(3)),
      odds_eff_ako: Number(oEffAko.toFixed(3)),
      ev_ako_pct: Number((evAko * 100.0).toFixed(2)),
      ev_ako_12_pct: Number((evAko12 * 100.0).toFixed(2)),
      avg_single_ev12_pct: Number(avgSingleEv12.toFixed(2)),
      expected_log_growth_bps: Number((logGrowth * 10000.0).toFixed(2)),
      stake_pct: Number((fStake * 100.0).toFixed(2)),
      stake_units: stakeUnits,
      split_coupons: splitCoupons,
      action,
      flags,
      legs: legRows,
    };
  }

  logAkoBet(req) {
    const res = this.computeAko(req);
    const entries = this._readLocalLedger();
    const stake = Number(req.stake_units || res.stake_units || 1.0);
    const entry = {
      bet_id: `AKO_${Date.now().toString(36).toUpperCase()}`,
      timestamp_utc: new Date().toISOString(),
      match_id: `AKO:${req.legs.map((l) => l.match_id).join("|")}`,
      date: req.legs[0]?.date || new Date().toISOString().slice(0, 10),
      home_team: `AKO (${req.legs.length} zd.)`,
      away_team: res.promo_label,
      market: "ako",
      selection: req.legs.map((l) => `${l.short_match || l.match_id}:${l.selection}`).join(" + "),
      ako_legs: req.legs.map((l) => ({
        match_id: l.match_id,
        market: l.market,
        selection: l.selection,
        line: l.line ?? null,
        odds_raw: Number(l.odds_raw),
      })),
      line: null,
      bookmaker: req.bookmaker || res.promo_label,
      model_mode: "AKO_1C",
      prob_source: "ako_1c",
      p_model: res.p_ako,
      fair_odds: res.fair_odds_ako,
      odds_taken: res.odds_raw_ako,
      tax_rate: res.eff_tax_rate,
      odds_eff: res.odds_eff_ako,
      ev_at_bet: Number((res.ev_ako_pct / 100.0).toFixed(5)),
      stake_units: Number(stake.toFixed(2)),
      bankroll_at_bet: Number(req.bankroll || 100),
      closing_odds: null,
      p_close_devig: null,
      clv_odds_pct: null,
      status: "open",
      pnl_units: null,
    };
    entries.push(entry);
    this._writeLocalLedger(entries);
    return { entry, warnings: res.flags, ledger_report: this._reportLocalLedger() };
  }

  logBet(req) {
    const m = this.matchesById.get(req.match_id);
    if (!m) throw new Error(`Nie znaleziono meczu ${req.match_id}`);
    const entries = this._readLocalLedger();
    const priorExp = this._openExposurePct(m.match_id);
    const warnings = [];
    const newExp = priorExp + req.stake_units / Math.max(req.bankroll_at_bet || 100, 1e-6);
    if (priorExp > 0) {
      warnings.push(`Ekspozycja skorelowana: mecz ma już ${(priorExp * 100).toFixed(2)}% otwarte (łącznie ${(newExp * 100).toFixed(2)}%, limit 3.0%).`);
    }
    const oEff = Number(req.odds_taken) * (1.0 - Number(req.tax_rate ?? 0.12));
    const pModel = Number(req.p_model || m.p_home);
    const entry = {
      bet_id: `BET_${Date.now().toString(36).toUpperCase()}`,
      timestamp_utc: new Date().toISOString(),
      match_id: m.match_id,
      date: m.date,
      home_team: m.home_team,
      away_team: m.away_team,
      market: req.market,
      selection: req.selection,
      line: req.line ?? null,
      bookmaker: req.bookmaker || "PL_Book",
      model_mode: m.model_mode,
      prob_source: req.ai_mode && req.ai_mode !== "off" ? "ai_1c" : "raw_1c",
      shock_tags: req.shock_tags || (req.ai_mode && req.ai_mode !== "off" ? `AI[${req.ai_mode}]` : null),
      p_model: Number(pModel.toFixed(5)),
      fair_odds: Number((1.0 / Math.max(pModel, 1e-6)).toFixed(4)),
      odds_taken: Number(req.odds_taken),
      tax_rate: Number(req.tax_rate ?? 0.12),
      odds_eff: Number(oEff.toFixed(4)),
      ev_at_bet: Number((pModel * oEff - 1.0).toFixed(5)),
      stake_units: Number(req.stake_units),
      bankroll_at_bet: Number(req.bankroll_at_bet || 100),
      closing_odds: null,
      p_close_devig: null,
      clv_odds_pct: null,
      status: "open",
      pnl_units: null,
    };
    entries.push(entry);
    this._writeLocalLedger(entries);
    return { entry, warnings, ledger_report: this._reportLocalLedger() };
  }

  setClosingOdds(betId, req) {
    const entries = this._readLocalLedger();
    const idx = entries.findIndex((e) => e.bet_id === betId);
    if (idx < 0) throw new Error(`Nie znaleziono zakładu ${betId}`);
    const { probs } = devigOdds(req.closing_odds, req.devig_method || "power");
    const pClose = probs[req.selection_index || 0];
    const oEff = Number(entries[idx].odds_eff);
    entries[idx].closing_odds = req.closing_odds;
    entries[idx].p_close_devig = Number(pClose.toFixed(5));
    entries[idx].clv_odds_pct = Number(((oEff * pClose - 1.0) * 100.0).toFixed(3));
    this._writeLocalLedger(entries);
    return { entry: entries[idx], ledger_report: this._reportLocalLedger() };
  }

  settleManual(betId, outcome) {
    const entries = this._readLocalLedger();
    const idx = entries.findIndex((e) => e.bet_id === betId);
    if (idx < 0) throw new Error(`Nie znaleziono zakładu ${betId}`);
    const e = entries[idx];
    e.status = outcome;
    if (outcome === "won") e.pnl_units = Number((e.stake_units * (e.odds_eff - 1.0)).toFixed(4));
    else if (outcome === "lost") e.pnl_units = Number((-e.stake_units).toFixed(4));
    else e.pnl_units = 0.0;
    e.settled_at_utc = new Date().toISOString();
    this._writeLocalLedger(entries);
    return { entry: e, ledger_report: this._reportLocalLedger() };
  }

  _buildSettledLookup() {
    const map = new Map();
    const sr = this.bundle.bootstrap?.settled_results || {};
    for (const [mid, rec] of Object.entries(sr)) {
      map.set(mid, rec);
    }
    for (const rec of this.bundle.bootstrap?.live_records || []) {
      const mid = String(rec.match_id || "");
      const st = String(rec.status || "").toLowerCase();
      if (!mid || (st !== "played" && st !== "walkover")) continue;
      if (!map.has(mid) || st === "walkover" || (rec.set_scores && !map.get(mid)?.set_scores)) {
        map.set(mid, { ...(map.get(mid) || {}), ...rec });
      }
    }
    return map;
  }

  _evaluateBetOutcome(bet, res) {
    const st = String(res.status || "played").toLowerCase();
    if (st === "walkover") return "void";
    if (st !== "played") return null;
    const hs = Number(res.home_sets);
    const as_ = Number(res.away_sets);
    if (!Number.isFinite(hs) || !Number.isFinite(as_) || Math.max(hs, as_) !== 3) return null;
    const totSets = hs + as_;
    const mkt = String(bet.market || "").toLowerCase();
    const sel = String(bet.selection || "").toLowerCase().trim();

    if (mkt === "ml") {
      if (sel === "home" || sel === "1") return hs > as_ ? "won" : "lost";
      if (sel === "away" || sel === "2") return as_ > hs ? "won" : "lost";
    } else if (mkt === "hcp_m15") {
      if (["home_m15", "home-1.5", "1-1.5"].includes(sel)) return hs - as_ >= 2 ? "won" : "lost";
      if (["away_p15", "away+1.5", "2+1.5"].includes(sel)) return hs - as_ < 2 ? "won" : "lost";
      if (["away_m15", "away-1.5", "2-1.5"].includes(sel)) return as_ - hs >= 2 ? "won" : "lost";
      if (["home_p15", "home+1.5", "1+1.5"].includes(sel)) return as_ - hs < 2 ? "won" : "lost";
    } else if (mkt === "hcp_m25") {
      if (["home_m25", "home-2.5", "1-2.5"].includes(sel)) return hs === 3 && as_ === 0 ? "won" : "lost";
      if (["away_p25", "away+2.5", "2+2.5"].includes(sel)) return as_ >= 1 ? "won" : "lost";
      if (["away_m25", "away-2.5", "2-2.5"].includes(sel)) return as_ === 3 && hs === 0 ? "won" : "lost";
      if (["home_p25", "home+2.5", "1+2.5"].includes(sel)) return hs >= 1 ? "won" : "lost";
    } else if (mkt === "sets_ou_35") {
      if (["over_3.5", "over3.5", "btts_yes", "obie_tak", "tak"].includes(sel)) return totSets >= 4 ? "won" : "lost";
      if (["under_3.5", "under3.5", "btts_no", "obie_nie", "nie"].includes(sel)) return totSets === 3 ? "won" : "lost";
    } else if (mkt === "sets_ou_45") {
      if (["over_4.5", "over4.5", "tb_yes", "tiebreak_tak"].includes(sel)) return totSets === 5 ? "won" : "lost";
      if (["under_4.5", "under4.5", "tb_no", "tiebreak_nie"].includes(sel)) return totSets <= 4 ? "won" : "lost";
    } else if (mkt === "sets_3way") {
      if (["3_sets", "3", "3_sety"].includes(sel)) return totSets === 3 ? "won" : "lost";
      if (["4_sets", "4", "4_sety"].includes(sel)) return totSets === 4 ? "won" : "lost";
      if (["5_sets", "5", "5_sety"].includes(sel)) return totSets === 5 ? "won" : "lost";
    } else if (mkt === "exact") {
      return sel.replace("-", ":") === `${hs}:${as_}` ? "won" : "lost";
    } else if (mkt === "ou") {
      let tot = Number(res.total_points_true);
      if (!Number.isFinite(tot) && Array.isArray(res.set_scores) && res.set_scores.length) {
        let sum = 0;
        let ok = true;
        for (const s of res.set_scores) {
          const parts = String(s).split(/[:\-]/).map(Number);
          if (parts.length !== 2 || !Number.isFinite(parts[0]) || !Number.isFinite(parts[1])) {
            ok = false;
            break;
          }
          sum += parts[0] + parts[1];
        }
        if (ok && sum > 0) tot = sum;
      }
      if (!Number.isFinite(tot) || tot <= 0) return null;
      let line = bet.line != null ? Number(bet.line) : Number(sel.replace(/\s+/g, "_").split("_").pop());
      if (!Number.isFinite(line)) return null;
      if (Math.abs(tot - line) < 1e-9) return "void";
      if (sel.startsWith("over")) return tot > line ? "won" : "lost";
      if (sel.startsWith("under")) return tot < line ? "won" : "lost";
    }
    return null;
  }

  autoSettleLedger() {
    const lookup = this._buildSettledLookup();
    const entries = this._readLocalLedger();
    let settledNow = 0;
    let stillOpen = 0;
    let pnlDelta = 0.0;
    const nowIso = new Date().toISOString();

    for (const e of entries) {
      if (e.status !== "open") continue;
      if (e.market === "ako" && Array.isArray(e.ako_legs) && e.ako_legs.length >= 2) {
        let anyLost = false;
        let allResolved = true;
        let adjOddsRaw = 1.0;
        let nonVoidCount = 0;
        for (const leg of e.ako_legs) {
          const rLeg = lookup.get(String(leg.match_id || ""));
          if (!rLeg) {
            allResolved = false;
            continue;
          }
          const outLeg = this._evaluateBetOutcome(leg, rLeg);
          if (!outLeg) {
            allResolved = false;
            continue;
          }
          if (outLeg === "lost") anyLost = true;
          else if (outLeg === "won") {
            adjOddsRaw *= Number(leg.odds_raw || 1.0);
            nonVoidCount++;
          }
        }
        if (anyLost) {
          e.status = "lost";
          e.pnl_units = Number((-Number(e.stake_units)).toFixed(4));
          e.settled_at_utc = nowIso;
          pnlDelta += e.pnl_units;
          settledNow++;
        } else if (allResolved) {
          if (nonVoidCount === 0) {
            e.status = "void";
            e.pnl_units = 0.0;
          } else {
            const effRatio = Number(e.odds_eff || e.odds_taken) / Math.max(Number(e.odds_taken || 1.0), 1e-6);
            const effAdj = adjOddsRaw * effRatio;
            e.status = "won";
            e.pnl_units = Number((Number(e.stake_units) * (effAdj - 1.0)).toFixed(4));
          }
          e.settled_at_utc = nowIso;
          pnlDelta += e.pnl_units;
          settledNow++;
        } else {
          stillOpen++;
        }
        continue;
      }
      const res = lookup.get(String(e.match_id || ""));
      if (!res) {
        stillOpen++;
        continue;
      }
      const outcome = this._evaluateBetOutcome(e, res);
      if (!outcome) {
        stillOpen++;
        continue;
      }
      e.status = outcome;
      if (outcome === "won") e.pnl_units = Number((Number(e.stake_units) * (Number(e.odds_eff) - 1.0)).toFixed(4));
      else if (outcome === "lost") e.pnl_units = Number((-Number(e.stake_units)).toFixed(4));
      else e.pnl_units = 0.0;
      e.settled_at_utc = nowIso;
      pnlDelta += Number(e.pnl_units || 0);
      settledNow++;
    }

    if (settledNow > 0) {
      this._writeLocalLedger(entries);
    }
    return {
      settlement: {
        settled_now: settledNow,
        still_open: stillOpen,
        pnl_delta: Number(pnlDelta.toFixed(2)),
      },
      ledger_report: this._reportLocalLedger(),
      ledger_entries: [...entries].reverse(),
    };
  }

  deleteBet(betId) {
    const entries = this._readLocalLedger();
    const filtered = entries.filter((e) => e.bet_id !== betId);
    if (filtered.length === entries.length) throw new Error(`Nie znaleziono zakładu ${betId}`);
    this._writeLocalLedger(filtered);
    return { deleted: betId, ledger_report: this._reportLocalLedger() };
  }

  exportLedgerJson() {
    return JSON.stringify(
      {
        schema: "plusliga_static_ledger_v1",
        exported_at_utc: new Date().toISOString(),
        entries: this._readLocalLedger(),
      },
      null,
      2
    );
  }

  importLedgerJson(rawText) {
    const parsed = JSON.parse(rawText);
    const incoming = Array.isArray(parsed) ? parsed : Array.isArray(parsed?.entries) ? parsed.entries : null;
    if (!incoming) throw new Error("Nieprawidłowy format pliku kopii dziennika JSON.");
    const existing = this._readLocalLedger();
    const byId = new Map(existing.map((e) => [String(e.bet_id), e]));
    let added = 0;
    for (const item of incoming) {
      if (!item || typeof item !== "object" || !item.bet_id || !item.match_id) continue;
      if (!item.market || !item.selection) continue;
      const sanitized = {
        ...item,
        market: String(item.market),
        selection: String(item.selection),
        status: ["open", "won", "lost", "void"].includes(String(item.status)) ? String(item.status) : "open",
        stake_units: Number.isFinite(Number(item.stake_units)) ? Number(item.stake_units) : 0,
        ev_at_bet: Number.isFinite(Number(item.ev_at_bet)) ? Number(item.ev_at_bet) : 0,
      };
      if (!byId.has(String(item.bet_id))) added++;
      byId.set(String(item.bet_id), sanitized);
    }
    const merged = [...byId.values()].sort((a, b) =>
      String(a.timestamp_utc || "").localeCompare(String(b.timestamp_utc || ""))
    );
    this._writeLocalLedger(merged);
    return { added, total: merged.length, ledger_report: this._reportLocalLedger() };
  }
}
