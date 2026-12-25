/* ==========================================================================
   FiveThirtyEight-Grade Volleyball Season & Play-Off Monte Carlo Web Worker
   Runs 10,000 correlated simulations off the main UI thread (0ms UI jank):
     1. Draws per-sim latent club strength theta_i ~ N(mu_i, (0.85 * RD_i)^2)
        so uncertainty correlates across all remaining matches of a club.
     2. Applies lightweight round-by-round rating drift during the season.
     3. Uses full volleyball tiebreakers: Points -> Wins -> Set Ratio (sa=0->Inf)
        -> Small-Points Proxy -> Head-to-Head.
     4. Simulates full Play-Off Bracket (QF 1v8/4v5/2v7/3v6 -> SF -> Final)
        to estimate % Title (Mistrz) and % Final alongside TOP 8 / TOP 4 / 1st / Relegation.
   ========================================================================== */

const SCORE_OUTCOMES = [
  [3, 0, 3, 0], // 3:0
  [3, 1, 3, 0], // 3:1
  [3, 2, 2, 1], // 3:2
  [2, 3, 1, 2], // 2:3
  [1, 3, 0, 3], // 1:3
  [0, 3, 0, 3], // 0:3
];

function sigmoid(x) {
  if (x >= 12) return 0.999994;
  if (x <= -12) return 0.000006;
  return 1.0 / (1.0 + Math.exp(-x));
}

function logit(p) {
  const c = Math.min(Math.max(p, 1e-5), 1.0 - 1e-5);
  return Math.log(c / (1.0 - c));
}

function shiftExactProbs(baseProbs, deltaLogit) {
  if (Math.abs(deltaLogit) < 1e-4) return baseProbs;
  const pH0 = Math.min(Math.max(baseProbs[0] + baseProbs[1] + baseProbs[2], 1e-4), 1 - 1e-4);
  const pH1 = sigmoid(logit(pH0) + deltaLogit);
  const pA0 = 1.0 - pH0;
  const pA1 = 1.0 - pH1;
  // Reweight home-win & away-win exact scores preserving conditional 3:0/3:1/3:2 sharpness
  const sharp = Math.exp(0.35 * deltaLogit);
  const h0 = baseProbs[0] * sharp;
  const h1 = baseProbs[1];
  const h2 = baseProbs[2] / sharp;
  const hSum = Math.max(h0 + h1 + h2, 1e-9);
  const a0 = baseProbs[3] * sharp;
  const a1 = baseProbs[4];
  const a2 = baseProbs[5] / sharp;
  const aSum = Math.max(a0 + a1 + a2, 1e-9);
  return [
    (pH1 * h0) / hSum,
    (pH1 * h1) / hSum,
    (pH1 * h2) / hSum,
    (pA1 * a0) / aSum,
    (pA1 * a1) / aSum,
    (pA1 * a2) / aSum,
  ];
}

function simSeriesWinner(iA, iB, theta, bestOf, rand, hcaElo = 48.0) {
  const need = Math.ceil(bestOf / 2);
  let wA = 0;
  let wB = 0;
  let g = 0;
  // Higher seed iA hosts games 0, 2, 4...
  while (wA < need && wB < need) {
    const aHosts = g % 2 === 0;
    const diff = theta[iA] - theta[iB] + (aHosts ? hcaElo : -hcaElo);
    const pA = sigmoid(diff / 173.7178);
    if (rand() < pA) wA++;
    else wB++;
    g++;
  }
  return wA >= need ? iA : iB;
}

export function runCorrelatedMonteCarlo(payload) {
  const { ratings = [], matches = [], nSims = 10000, isShadow = false, seedOffset = 0 } = payload || {};
  const clubs = ratings.map((r) => ({
    club_id: String(r.club_id),
    team: String(r.team || r.club_id),
    pts0: Number(r.league_points || 0),
    wins0: Number(r.wins || 0),
    sf0: Number(r.sets_for || 0),
    sa0: Number(r.sets_against || 0),
    rating0: Number(r.rating ?? 1500),
    rd0: Math.min(Math.max(Number(r.rd ?? 55), 25), 115),
  }));
  const nC = clubs.length;
  if (!nC) return { rows: [], nFixtures: 0, nSims: 0 };

  const idxById = new Map(clubs.map((c, i) => [c.club_id, i]));

  // Keep ALL unplayed regular-season matches (exclude Play-Off matches!)
  const fixtures = [];
  for (const m of matches) {
    const mid = String(m.match_id || "");
    const phase = String(m.phase || "").toLowerCase();
    if (mid.includes("_PO_") || m.is_playoff || phase.startsWith("play")) continue;
    const hi = idxById.get(String(m.home_club_id));
    const ai = idxById.get(String(m.away_club_id));
    if (hi == null || ai == null) continue;

    const ex = m.exact_scores || [];
    let probs = [0.22, 0.18, 0.12, 0.11, 0.17, 0.20];
    if (ex.length === 6) {
      probs = ex.map((e) => Math.max(1e-5, Number(e.prob || 0)));
      const s = probs.reduce((a, b) => a + b, 0) || 1;
      probs = probs.map((p) => p / s);
    } else if (m.p_home != null) {
      const ph = Number(m.p_home);
      const pa = 1 - ph;
      probs = [ph * 0.45, ph * 0.35, ph * 0.20, pa * 0.20, pa * 0.35, pa * 0.45];
    }

    // Apply active AI shift if present and not in Shadow Mode
    const badge = m.ai_badge;
    if (!isShadow && badge && badge.has_material_shift && badge.ai_p_home != null && m.p_home != null) {
      const dLogit = logit(Number(badge.ai_p_home)) - logit(Number(m.p_home));
      probs = shiftExactProbs(probs, dLogit);
    }

    fixtures.push({
      hi,
      ai,
      date: String(m.date || ""),
      baseProbs: probs,
      basePH: probs[0] + probs[1] + probs[2],
    });
  }
  fixtures.sort((a, b) => a.date.localeCompare(b.date));

  // Deterministic fast Mulberry32 PRNG + Box-Muller Gaussian
  let seed = (20262701 + fixtures.length * 997 + nC * 31 + seedOffset) >>> 0;
  const rand = () => {
    seed = (seed + 0x6d2b79f5) >>> 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let spareG = null;
  const randn = () => {
    if (spareG !== null) {
      const v = spareG;
      spareG = null;
      return v;
    }
    const u1 = Math.max(rand(), 1e-12);
    const u2 = rand();
    const r = Math.sqrt(-2.0 * Math.log(u1));
    const th = 2.0 * Math.PI * u2;
    spareG = r * Math.sin(th);
    return r * Math.cos(th);
  };

  const sumPts = new Float64Array(nC);
  const sumRank = new Float64Array(nC);
  const cntTop8 = new Int32Array(nC);
  const cntTop4 = new Int32Array(nC);
  const cntFirst = new Int32Array(nC);
  const cntLast = new Int32Array(nC);
  const cntSf = new Int32Array(nC);
  const cntFinal = new Int32Array(nC);
  const cntTitle = new Int32Array(nC);
  const order = Array.from({ length: nC }, (_, i) => i);

  const pts = new Int32Array(nC);
  const wins = new Int32Array(nC);
  const sf = new Int32Array(nC);
  const sa = new Int32Array(nC);
  const ptDiffProxy = new Float64Array(nC);
  const theta = new Float64Array(nC);
  const h2hNet = new Int8Array(nC * nC);

  for (let sim = 0; sim < nSims; sim++) {
    h2hNet.fill(0);
    for (let i = 0; i < nC; i++) {
      pts[i] = clubs[i].pts0;
      wins[i] = clubs[i].wins0;
      sf[i] = clubs[i].sf0;
      sa[i] = clubs[i].sa0;
      // Draw correlated season-level latent club strength perturbation from Glicko-2 RD
      const shock = Math.max(-150, Math.min(150, randn() * clubs[i].rd0 * 0.72));
      theta[i] = clubs[i].rating0 + shock;
      ptDiffProxy[i] = (clubs[i].sf0 - clubs[i].sa0) * 4.5 + shock * 0.01;
    }

    for (let f = 0; f < fixtures.length; f++) {
      const fx = fixtures[f];
      const hi = fx.hi;
      const ai = fx.ai;
      // Correlated delta logit from latent club strength perturbation + mid-season drift
      const driftDiff = (theta[hi] - clubs[hi].rating0) - (theta[ai] - clubs[ai].rating0);
      const dLogit = Math.max(-1.6, Math.min(1.6, driftDiff / 173.7178));
      const probs = shiftExactProbs(fx.baseProbs, dLogit);

      const u = rand();
      let acc = probs[0];
      let k = 0;
      while (k < 5 && u > acc) {
        k++;
        acc += probs[k];
      }
      const [hs, as_, hp, ap] = SCORE_OUTCOMES[k];
      pts[hi] += hp;
      pts[ai] += ap;
      sf[hi] += hs;
      sa[hi] += as_;
      sf[ai] += as_;
      sa[ai] += hs;
      const setMarg = hs - as_;
      ptDiffProxy[hi] += setMarg * 4.5;
      ptDiffProxy[ai] -= setMarg * 4.5;
      if (hs > as_) {
        wins[hi] += 1;
        h2hNet[hi * nC + ai] += 1;
        h2hNet[ai * nC + hi] -= 1;
      } else {
        wins[ai] += 1;
        h2hNet[ai * nC + hi] += 1;
        h2hNet[hi * nC + ai] -= 1;
      }

      // Lightweight round-by-round rating drift (FiveThirtyEight SPI updating)
      const pExp = sigmoid(logit(fx.basePH) + dLogit);
      const yH = hs > as_ ? 1.0 : 0.0;
      const upd = 9.0 * (yH - pExp);
      theta[hi] += upd;
      theta[ai] -= upd;
    }

    // Full volleyball tiebreakers: Points -> Wins -> Set Ratio (sa==0 -> Infinity) -> Small-Points -> H2H
    order.sort((a, b) => {
      if (pts[b] !== pts[a]) return pts[b] - pts[a];
      if (wins[b] !== wins[a]) return wins[b] - wins[a];
      const ra = sa[a] === 0 ? (sf[a] > 0 ? Infinity : 1.0) : sf[a] / sa[a];
      const rb = sa[b] === 0 ? (sf[b] > 0 ? Infinity : 1.0) : sf[b] / sa[b];
      if (rb !== ra) return rb > ra ? 1 : -1;
      if (Math.abs(ptDiffProxy[b] - ptDiffProxy[a]) > 1e-6) return ptDiffProxy[b] - ptDiffProxy[a];
      return h2hNet[b * nC + a];
    });

    for (let rank = 0; rank < nC; rank++) {
      const ci = order[rank];
      sumPts[ci] += pts[ci];
      sumRank[ci] += rank + 1;
      if (rank === 0) cntFirst[ci]++;
      if (rank < 4) cntTop4[ci]++;
      if (rank < 8) cntTop8[ci]++;
      if (rank === nC - 1) cntLast[ci]++;
    }

    // Simulate Play-Off Bracket (QF 1v8, 4v5, 2v7, 3v6 -> SF -> Final)
    if (nC >= 8) {
      const qf1 = simSeriesWinner(order[0], order[7], theta, 3, rand);
      const qf2 = simSeriesWinner(order[3], order[4], theta, 3, rand);
      const qf3 = simSeriesWinner(order[1], order[6], theta, 3, rand);
      const qf4 = simSeriesWinner(order[2], order[5], theta, 3, rand);
      cntSf[qf1]++;
      cntSf[qf2]++;
      cntSf[qf3]++;
      cntSf[qf4]++;
      const sf1 = simSeriesWinner(qf1, qf2, theta, 3, rand);
      const sf2 = simSeriesWinner(qf3, qf4, theta, 3, rand);
      cntFinal[sf1]++;
      cntFinal[sf2]++;
      const champ = simSeriesWinner(sf1, sf2, theta, 5, rand);
      cntTitle[champ]++;
    }
  }

  const rows = clubs
    .map((c, i) => ({
      club_id: c.club_id,
      team: c.team,
      curPts: c.pts0,
      avgPts: Math.round(sumPts[i] / nSims),
      avgRank: Number((sumRank[i] / nSims).toFixed(2)),
      pTop8: (cntTop8[i] / nSims) * 100,
      pTop4: (cntTop4[i] / nSims) * 100,
      pFirst: (cntFirst[i] / nSims) * 100,
      pSf: (cntSf[i] / nSims) * 100,
      pFinal: (cntFinal[i] / nSims) * 100,
      pTitle: (cntTitle[i] / nSims) * 100,
      pLast: (cntLast[i] / nSims) * 100,
    }))
    .sort((a, b) => b.avgPts - a.avgPts || a.avgRank - b.avgRank || b.pTitle - a.pTitle || b.pTop8 - a.pTop8);

  // Build projected Play-Off bracket from top-8 average seeds
  let bracket = null;
  if (rows.length >= 8) {
    const seeds = rows.slice(0, 8).map((r, idx) => ({
      seed: idx + 1,
      club_id: r.club_id,
      team: r.team,
      pTop8: r.pTop8,
      pSf: r.pSf,
      pFinal: r.pFinal,
      pTitle: r.pTitle,
    }));
    const pickAdv = (a, b, metric) => ((a[metric] || 0) >= (b[metric] || 0) ? a : b);
    const qfPairs = [
      [seeds[0], seeds[7]], // 1 vs 8
      [seeds[3], seeds[4]], // 4 vs 5
      [seeds[1], seeds[6]], // 2 vs 7
      [seeds[2], seeds[5]], // 3 vs 6
    ];
    const qfWinners = qfPairs.map(([a, b]) => pickAdv(a, b, "pSf"));
    const sfPairs = [
      [qfWinners[0], qfWinners[1]],
      [qfWinners[2], qfWinners[3]],
    ];
    const sfWinners = sfPairs.map(([a, b]) => pickAdv(a, b, "pFinal"));
    const champ = [...rows].sort((a, b) => b.pTitle - a.pTitle)[0] || sfWinners[0];
    bracket = {
      seeds,
      qfPairs,
      sfPairs,
      finalPair: sfWinners,
      champion: {
        club_id: champ.club_id,
        team: champ.team,
        pTitle: champ.pTitle,
        pFinal: champ.pFinal,
      },
    };
  }

  return { rows, nFixtures: fixtures.length, nSims, bracket };
}

if (typeof self !== "undefined" && typeof self.postMessage === "function" && typeof window === "undefined") {
  self.onmessage = (ev) => {
    const { id, payload } = ev.data || {};
    try {
      const res = runCorrelatedMonteCarlo(payload);
      self.postMessage({ id, ok: true, result: res });
    } catch (err) {
      self.postMessage({ id, ok: false, error: String(err?.message || err) });
    }
  };
}
