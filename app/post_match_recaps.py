"""
Post-Match AI Recaps for PlusLiga 2026-27 (Etap 8.5, 100% FREE, 0,00 PLN).

Two-layer architecture (zero hallucinations by design):

  1. Deterministic Diagnostics Engine (always on, no API key, no network):
       - Compares the strictly causal PRE-MATCH 1C forecast (walk-forward Glicko-2, computed only from
         matches played before the whistle) with the real result & small set points.
       - Classifies each match into a verdict (`as_expected` / `winner_ok` / `surprise` / `upset`).
       - Extracts verified causal signals: close / extended sets, "points paradox" (loser scored more
         small points), dominance, comebacks, tie-break, O/U miss vs forecast, CEV / Puchar fatigue,
         official match protocol absences, pre-match AI correction quality.
       - Derives a "lesson for the model" (natural volleyball variance vs real strength shift).
       - Builds a truthful Polish narrative from those facts only.

  2. Optional Gemini Free-Tier Narrator (only when `GEMINI_API_KEY` is set):
       - Receives ONLY the verified facts JSON + closed registry of real Polish post-match articles.
       - Output passes strict guards (final-score guard, number guard, injury-claim guard,
         closed source-id registry). Any violation -> the deterministic narrative is kept.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from app.external_data_store import DEFAULT_POST_MATCH_RECAPS_PATH

EXACT_LABELS: Tuple[str, ...] = ("3:0", "3:1", "3:2", "2:3", "1:3", "0:3")

RECAP_FACTOR_TAGS: Tuple[str, ...] = (
    "Skład / absencje",
    "Zmęczenie pucharowe",
    "Końcówki setów",
    "Zagrywka / przyjęcie",
    "Atak / blok",
    "Forma drużyny",
    "Taktyka / trener",
    "Losowość",
    "Inne",
)
# Tags describing on-court facts NOT derivable from set scores -> must be backed by a real article
_TAGS_REQUIRING_SOURCE = {"Skład / absencje", "Zagrywka / przyjęcie", "Atak / blok", "Taktyka / trener"}

_SPONSOR_PREFIXES = (
    "Podziemia Kredowe ",
    "Aluron CMC ",
    "BOGDANKA ",
    "NEONET ",
    "Energa Indykpol ",
    "Energa ",
    "Asseco ",
    "PGE GiEK ",
    "PGE ",
    "Ślepsk Malow ",
)

_INJURY_RE = re.compile(r"(kontuzj|uraz|chor[oy]b|absencj|nieobecn|nie zagra|zabrak[lł]o|wypad[lł])", re.I)


# ── Storage ────────────────────────────────────────────────────────────────


DEFAULT_IT_POST_MATCH_RECAPS_PATH = DEFAULT_POST_MATCH_RECAPS_PATH.parent / "post_match_recaps_it_m_2026_27.jsonl"


def build_team_recap_memory(
    recaps_by_match: Dict[str, Dict[str, Any]],
    *,
    home_club_id: str,
    away_club_id: str,
    home_team: str,
    away_team: str,
) -> str:
    """
    Stage-11 Recap Memory: summarize each team's recent post-match recap residuals & variance profile
    (actual minus expected 1C wins, tiebreak/close-set variance ratio, last-5 verdicts) as concise
    factual context for Gemini narrative & uncertainty warnings (NEVER double-counted in logit!).
    """
    if not recaps_by_match:
        return ""
    lines: List[str] = []
    recs_sorted = sorted(
        recaps_by_match.values(),
        key=lambda r: (str(r.get("date") or ""), str(r.get("match_id") or "")),
    )
    for cid, tname in ((home_club_id, home_team), (away_club_id, away_team)):
        team_recs = [
            r for r in recs_sorted
            if str(r.get("home_club_id") or "") == cid or str(r.get("away_club_id") or "") == cid
        ]
        if not team_recs:
            continue
        actual_w = 0.0
        exp_w = 0.0
        n_tb = 0
        n_var_miss = 0
        n_real_miss = 0
        verdicts: List[str] = []
        for r in team_recs:
            is_h = str(r.get("home_club_id") or "") == cid
            act = r.get("actual") if isinstance(r.get("actual"), dict) else {}
            hs = int(act.get("home_sets", r.get("home_sets", 0)) or 0)
            as_ = int(act.get("away_sets", r.get("away_sets", 0)) or 0)
            if hs + as_ == 5:
                n_tb += 1
            won = (hs > as_) if is_h else (as_ > hs)
            actual_w += 1.0 if won else 0.0
            pre = r.get("pre") if isinstance(r.get("pre"), dict) else {}
            if pre.get("p_home_pct") is not None:
                ph = float(pre["p_home_pct"]) / 100.0
            elif r.get("p_home_prematch") is not None:
                ph = float(r["p_home_prematch"])
            elif isinstance(r.get("forecast"), dict) and r["forecast"].get("p_home") is not None:
                ph = float(r["forecast"]["p_home"])
            else:
                ph = 0.5
            exp_w += ph if is_h else (1.0 - ph)
            raw_v = r.get("verdict")
            v_code = str(raw_v.get("key") or "") if isinstance(raw_v, dict) else str(raw_v or "")
            verdicts.append(v_code)
            raw_l = r.get("lesson")
            lesson = (
                str(raw_l.get("key") or raw_l.get("type") or "")
                if isinstance(raw_l, dict)
                else str(r.get("lesson_type") or "")
            )
            if v_code in ("surprise", "upset", "big_upset"):
                if lesson == "variance":
                    n_var_miss += 1
                elif lesson in ("real_shift", "shift", "strength_shift"):
                    n_real_miss += 1
        resid = actual_w - exp_w
        last5 = ", ".join(verdicts[-5:])
        lines.append(
            f"- {short_team(tname)} (n={len(team_recs)}): residual wygranych {resid:+.2f} W vs 1C "
            f"| tie-breaki {n_tb}/{len(team_recs)} | wpadki: wariancja={n_var_miss}, zmiana_sily={n_real_miss} | ost.5: [{last5}]"
        )
    return "\n".join(lines)


def read_post_match_recaps_latest(path: Path = DEFAULT_POST_MATCH_RECAPS_PATH) -> Dict[str, Dict[str, Any]]:
    """Latest stored (enriched) recap record per `match_id`."""
    if not path.exists():
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s:
            continue
        try:
            rec = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict) and rec.get("match_id"):
            out[str(rec["match_id"])] = rec
    return out


def append_post_match_recap(record: Dict[str, Any], path: Path = DEFAULT_POST_MATCH_RECAPS_PATH) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = dict(record)
    rec.setdefault("recorded_at_utc", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return 1


# ── Helpers ────────────────────────────────────────────────────────────────


def short_team(name: str) -> str:
    n = str(name or "").strip()
    for pfx in _SPONSOR_PREFIXES:
        if n.startswith(pfx):
            return n[len(pfx):].strip()
    return n


def parse_set_scores(set_scores: Optional[Sequence[str]]) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for raw in set_scores or []:
        m = re.match(r"^\s*(\d{1,2})\s*[:\-]\s*(\d{1,2})\s*$", str(raw))
        if not m:
            return []
        out.append((int(m.group(1)), int(m.group(2))))
    return out


def _pct(p: Optional[float]) -> Optional[float]:
    return None if p is None else round(float(p) * 100.0, 1)


def _pl_sets_word(n: int) -> str:
    return "set" if n == 1 else ("sety" if 2 <= n <= 4 else "setów")


def _times_per_100(p: float) -> int:
    return int(max(1, min(99, round(p * 100.0))))


# ── 1. Deterministic diagnostics ───────────────────────────────────────────


def build_post_match_diagnostics(
    *,
    match_id: str,
    date: str,
    home_team: str,
    away_team: str,
    home_club_id: str,
    away_club_id: str,
    home_sets: int,
    away_sets: int,
    set_scores: Optional[Sequence[str]],
    p_home: float,
    p_exact: Sequence[float],
    tp_mean: Optional[float] = None,
    ai_snapshot: Optional[Dict[str, Any]] = None,
    fatigue_home: Optional[Dict[str, Any]] = None,
    fatigue_away: Optional[Dict[str, Any]] = None,
    protocol: Optional[Dict[str, Any]] = None,
    mvp: Optional[str] = None,
) -> Dict[str, Any]:
    """Deterministic, strictly pre-match-vs-reality diagnostics of one finished match."""
    hs, as_ = int(home_sets), int(away_sets)
    p_h = float(min(max(p_home, 1e-6), 1.0 - 1e-6))
    p_ex = [float(x) for x in p_exact]
    s = sum(p_ex) or 1.0
    p_ex = [x / s for x in p_ex]

    h_short, a_short = short_team(home_team), short_team(away_team)
    winner_side = "home" if hs > as_ else "away"
    winner_team = home_team if winner_side == "home" else away_team
    loser_team = away_team if winner_side == "home" else home_team
    w_short = h_short if winner_side == "home" else a_short
    l_short = a_short if winner_side == "home" else h_short

    fav_side = "home" if p_h >= 0.5 else "away"
    fav_prob = p_h if fav_side == "home" else 1.0 - p_h
    fav_short = h_short if fav_side == "home" else a_short
    p_actual_winner = p_h if winner_side == "home" else 1.0 - p_h
    winner_hit = fav_side == winner_side

    actual_score = f"{hs}:{as_}"
    actual_idx = EXACT_LABELS.index(actual_score) if actual_score in EXACT_LABELS else None
    order = sorted(range(6), key=lambda i: -p_ex[i])
    top_exact = EXACT_LABELS[order[0]]
    top2 = [EXACT_LABELS[order[0]], EXACT_LABELS[order[1]]]
    p_actual_exact = p_ex[actual_idx] if actual_idx is not None else None
    actual_rank = (order.index(actual_idx) + 1) if actual_idx is not None else None

    p_sets = {3: p_ex[0] + p_ex[5], 4: p_ex[1] + p_ex[4], 5: p_ex[2] + p_ex[3]}
    pred_sets_mode = max(p_sets, key=lambda k: p_sets[k])
    n_sets = hs + as_

    # Small points
    sets = parse_set_scores(set_scores)
    if len(sets) != n_sets:
        sets = []
    pts_h = sum(x[0] for x in sets) if sets else None
    pts_a = sum(x[1] for x in sets) if sets else None
    total_points = (pts_h + pts_a) if sets else None
    pts_w = (pts_h if winner_side == "home" else pts_a) if sets else None
    pts_l = (pts_a if winner_side == "home" else pts_h) if sets else None
    w_share = (pts_w / total_points) if sets and total_points else None

    # Verdict
    in_top2 = actual_idx is not None and actual_idx in order[:2]
    if winner_hit and in_top2:
        verdict = {"key": "as_expected", "label_pl": "Zgodnie z prognozą", "icon": "✓"}
    elif winner_hit:
        verdict = {"key": "winner_ok", "label_pl": "Zwycięzca trafiony, inny przebieg", "icon": "≈"}
    elif p_actual_winner >= 0.35:
        verdict = {"key": "surprise", "label_pl": "Niespodzianka", "icon": "⚡"}
    else:
        verdict = {"key": "upset", "label_pl": "Sensacja", "icon": "🔥"}
    verdict["surprise_pct"] = int(round(100.0 * (1.0 - p_actual_winner)))

    signals: List[Dict[str, Any]] = []

    def add(key: str, tag: str, text: str, impact: str = "medium") -> None:
        signals.append({"key": key, "tag": tag, "text_pl": text, "impact": impact})

    # Set-level analysis
    close_total = 0
    close_won_by_winner = 0
    close_won_by_loser = 0
    extended = 0
    set_details: List[Dict[str, Any]] = []
    running_h = running_a = 0
    loser_max_lead = 0
    winner_lost_first = False
    for i, (ph_pts, pa_pts) in enumerate(sets, start=1):
        is_tb = i == 5
        target = 15 if is_tb else 25
        diff = abs(ph_pts - pa_pts)
        is_close = diff <= 2
        is_ext = max(ph_pts, pa_pts) > target
        set_winner = "home" if ph_pts > pa_pts else "away"
        if is_close:
            close_total += 1
            if set_winner == winner_side:
                close_won_by_winner += 1
            else:
                close_won_by_loser += 1
        if is_ext:
            extended += 1
        if set_winner == "home":
            running_h += 1
        else:
            running_a += 1
        if i == 1 and set_winner != winner_side:
            winner_lost_first = True
        lw = running_h if winner_side == "away" else running_a  # loser's running sets
        ww = running_a if winner_side == "away" else running_h
        loser_max_lead = max(loser_max_lead, lw - ww)
        set_details.append(
            {
                "n": i,
                "score": f"{ph_pts}:{pa_pts}",
                "winner": set_winner,
                "close": is_close,
                "extended": is_ext,
            }
        )

    if sets:
        # Points paradox / tight match
        if pts_w is not None and pts_l is not None and pts_l >= pts_w:
            add(
                "points_paradox",
                "Losowość",
                f"Paradoks punktowy: przegrany {l_short} zdobył więcej lub tyle samo małych punktów "
                f"({pts_l}:{pts_w}) — o wyniku zdecydowały końcówki, a nie ogólna przewaga.",
                "high",
            )
        elif w_share is not None and w_share >= 0.54:
            add(
                "dominance",
                "Forma drużyny",
                f"Wyraźna dominacja: {w_short} zdobył {round(w_share * 100.0, 1)}% wszystkich punktów ({pts_w}:{pts_l}).",
                "high" if not winner_hit else "medium",
            )
        elif w_share is not None and w_share < 0.515:
            add(
                "tight_points",
                "Losowość",
                f"Mecz na styku: bilans małych punktów {pts_w}:{pts_l} — różnica poziomu na boisku była minimalna.",
                "medium",
            )

        if close_total >= 1:
            parts = f"{close_total} z {n_sets} {_pl_sets_word(n_sets) if n_sets != 1 else 'setu'}"
            who = ""
            if close_won_by_winner and not close_won_by_loser:
                who = f" — wszystkie wygrał {w_short}"
            elif close_won_by_loser and not close_won_by_winner:
                who = f" — wszystkie wygrał przegrany {l_short}"
            else:
                who = f" ({w_short} {close_won_by_winner}, {l_short} {close_won_by_loser})"
            add(
                "close_sets",
                "Końcówki setów",
                f"{parts} rozstrzygnęło się różnicą 2 pkt lub na przewagi{who}.",
                "high" if close_won_by_winner >= 2 and not winner_hit else "medium" if close_total >= 2 else "low",
            )

        if loser_max_lead >= 2:
            add("comeback", "Forma drużyny", f"Wielki powrót: {w_short} odrobił stratę 0:2 w setach.", "high")
        elif loser_max_lead == 1 and winner_lost_first:
            add("comeback", "Forma drużyny", f"{w_short} przegrał pierwszego seta, ale odwrócił losy meczu.", "low")

        if n_sets == 5:
            tb = sets[4]
            add("tiebreak", "Końcówki setów", f"Tie-break rozstrzygnięty wynikiem {tb[0]}:{tb[1]}.", "medium")

        if tp_mean is not None and total_points is not None:
            diff_tp = total_points - float(tp_mean)
            if abs(diff_tp) >= 12.0:
                more = "więcej" if diff_tp > 0 else "mniej"
                reason = ""
                if n_sets != pred_sets_mode:
                    reason = f" — głównie przez {n_sets} {_pl_sets_word(n_sets)} zamiast najbardziej prawdopodobnych {pred_sets_mode}"
                elif extended:
                    reason = " — sety na przewagi wydłużyły mecz"
                add(
                    "ou_miss",
                    "Inne",
                    f"Suma punktów {total_points} vs prognoza ok. {round(float(tp_mean))} ({abs(round(diff_tp))} pkt {more}){reason}.",
                    "low",
                )

    # Pre-match exact score context
    if actual_idx is not None and p_actual_exact is not None:
        add(
            "exact_prob",
            "Inne",
            f"Wynik {actual_score} model dawał {round(p_actual_exact * 100.0, 1)}% "
            f"(#{actual_rank} z 6 możliwych; typ nr 1 to {top_exact}).",
            "low",
        )

    # Base-rate framing for misses
    if not winner_hit:
        add(
            "base_rate",
            "Losowość",
            f"Zwycięstwo {w_short} model widział na {round(p_actual_winner * 100.0, 1)}% — "
            f"taki wynik zdarza się średnio ok. {_times_per_100(p_actual_winner)} razy na 100 podobnych meczów.",
            "medium",
        )

    # CEV / Puchar fatigue (strictly pre-match, deterministic)
    for side, fat, short in (("home", fatigue_home, h_short), ("away", fatigue_away, a_short)):
        if not fat or not fat.get("has_fatigue") or not fat.get("summary_pl"):
            continue
        lost = side != winner_side
        sev = fat.get("severity") or "low"
        if lost:
            txt = f"Zmęczenie pucharowe {short}: {fat['summary_pl']} — mogło ważyć na przegranej."
            imp = "high" if sev in ("high", "medium") else "medium"
        else:
            txt = f"{short} wygrał mimo obciążenia pucharowego ({fat['summary_pl']})."
            imp = "low"
        add(f"fatigue_{side}", "Zmęczenie pucharowe", txt, imp)

    # Official match protocol absences (14-player protocol from plusliga.pl)
    if protocol:
        for side, short in (("home", h_short), ("away", a_short)):
            missing = protocol.get(f"{side}_missing_key_players") or []
            names = [str(m.get("player_name") or "").strip() for m in missing if m.get("player_name")]
            if not names:
                continue
            chronic = [m for m in missing if int(m.get("missed_recent_matches") or 0) >= 2]
            lost = side != winner_side
            if chronic and len(chronic) == len(missing):
                txt = (
                    f"W protokole {short} zabrakło: {', '.join(names[:3])} — to dłuższa absencja "
                    f"(nie grał także wcześniej), więc była już częściowo wliczona w formę drużyny."
                )
                imp = "low"
            else:
                txt = f"W oficjalnym protokole meczowym {short} zabrakło: {', '.join(names[:3])}."
                imp = "high" if lost else "medium"
            add(f"absence_{side}", "Skład / absencje", txt, imp)

    # Pre-match AI correction quality
    if ai_snapshot and ai_snapshot.get("p_home") is not None:
        d_pp = float(ai_snapshot.get("delta_pp") or 0.0)
        if abs(d_pp) >= 1.0:
            toward_winner = (d_pp > 0) == (winner_side == "home")
            factors = [str(f) for f in (ai_snapshot.get("factors") or []) if f][:2]
            f_txt = f" ({'; '.join(factors)})" if factors else ""
            add(
                "ai_correction",
                "Inne",
                f"Przedmeczowa analiza AI przesunęła szanse o {abs(round(d_pp, 1))} pp w stronę "
                f"{h_short if d_pp > 0 else a_short}{f_txt} — korekta okazała się "
                f"{'trafna' if toward_winner else 'nietrafna'}.",
                "medium",
            )

    impact_rank = {"high": 0, "medium": 1, "low": 2}
    signals.sort(key=lambda x: impact_rank.get(x["impact"], 3))

    # Lesson for the model
    sig_keys = {x["key"] for x in signals}
    has_fresh_absence_loser = any(
        x["key"] == f"absence_{'away' if winner_side == 'home' else 'home'}" and x["impact"] == "high" for x in signals
    )
    has_fatigue_loser = any(
        x["key"] == f"fatigue_{'away' if winner_side == 'home' else 'home'}" and x["impact"] == "high" for x in signals
    )
    if verdict["key"] == "as_expected":
        lesson = {
            "key": "confirmed",
            "text_pl": "Mecz potwierdził prognozę — ocena siły obu drużyn w modelu pozostaje trafna.",
        }
    elif verdict["key"] == "winner_ok":
        if n_sets > pred_sets_mode:
            lesson = {
                "key": "closer_than_expected",
                "text_pl": f"Faworyt wygrał, ale {l_short} postawił się mocniej niż zakładano — "
                "ranking lekko zbliży obie drużyny.",
            }
        else:
            lesson = {
                "key": "stronger_than_expected",
                "text_pl": f"{w_short} był jeszcze mocniejszy niż zakładano — ranking dodatkowo podniesie jego ocenę.",
            }
    elif has_fresh_absence_loser or has_fatigue_loser:
        lesson = {
            "key": "context",
            "text_pl": "Wynik w dużej mierze wyjaśnia kontekst (skład / zmęczenie), którego nie było w czystej "
            "matematyce — to nie musi oznaczać trwałej zmiany siły drużyn.",
        }
    elif "points_paradox" in sig_keys or "tight_points" in sig_keys or (
        close_won_by_winner >= 2 and (w_share or 0.5) < 0.53
    ):
        lesson = {
            "key": "variance",
            "text_pl": "Typowa losowość siatkówki — mecz rozstrzygnęły końcówki setów, a nie wyraźna różnica "
            "poziomu. Model nie powinien mocno zmieniać oceny drużyn.",
        }
    elif w_share is not None and w_share >= 0.53:
        lesson = {
            "key": "real_shift",
            "text_pl": f"{w_short} był realnie lepszy na boisku — to sygnał zmiany formy. Konsensus silników "
            "(Glicko-2 + 5 modeli taktycznych) automatycznie podniósł już jego ocenę na kolejne mecze.",
        }
    else:
        lesson = {
            "key": "mixed",
            "text_pl": "Wynik mieści się w naturalnej zmienności — ranking automatycznie uwzględnił go w ocenach "
            "drużyn na kolejne mecze.",
        }

    diag = {
        "match_id": match_id,
        "date": date,
        "home_team": home_team,
        "away_team": away_team,
        "home_club_id": home_club_id,
        "away_club_id": away_club_id,
        "actual": {
            "score": actual_score,
            "home_sets": hs,
            "away_sets": as_,
            "set_scores": [d["score"] for d in set_details],
            "sets": set_details,
            "winner_side": winner_side,
            "winner_team": winner_team,
            "loser_team": loser_team,
            "n_sets": n_sets,
            "pts_home": pts_h,
            "pts_away": pts_a,
            "total_points": total_points,
            "winner_pts_share_pct": _pct(w_share),
            "close_sets": close_total,
            "extended_sets": extended,
            "mvp": (mvp or None),
        },
        "pre": {
            "p_home_pct": _pct(p_h),
            "p_away_pct": _pct(1.0 - p_h),
            "fav_side": fav_side,
            "fav_team": home_team if fav_side == "home" else away_team,
            "fav_prob_pct": _pct(fav_prob),
            "p_actual_winner_pct": _pct(p_actual_winner),
            "top_exact": top_exact,
            "top_exact_prob_pct": _pct(p_ex[order[0]]),
            "top2": top2,
            "p_actual_exact_pct": _pct(p_actual_exact),
            "actual_exact_rank": actual_rank,
            "pred_sets_mode": pred_sets_mode,
            "p_sets_pct": {str(k): _pct(v) for k, v in p_sets.items()},
            "tp_mean": round(float(tp_mean), 1) if tp_mean is not None else None,
            "ai_p_home_pct": _pct(ai_snapshot.get("p_home")) if ai_snapshot and ai_snapshot.get("p_home") is not None else None,
            "ai_delta_pp": round(float(ai_snapshot.get("delta_pp") or 0.0), 1) if ai_snapshot else None,
        },
        "verdict": verdict,
        "winner_hit": winner_hit,
        "exact_hit": actual_idx is not None and actual_idx == order[0],
        "signals": signals[:7],
        "lesson": lesson,
    }
    diag["narrative"] = build_deterministic_recap_narrative(diag)
    return diag


def build_deterministic_recap_narrative(diag: Dict[str, Any]) -> Dict[str, Any]:
    """Truthful Polish recap built only from verified diagnostic facts (Tier-3, 0 hallucinations)."""
    a, p, v = diag["actual"], diag["pre"], diag["verdict"]
    h, aw = short_team(diag["home_team"]), short_team(diag["away_team"])
    w = h if a["winner_side"] == "home" else aw
    l_ = aw if a["winner_side"] == "home" else h
    fav = h if p["fav_side"] == "home" else aw
    sets_txt = f" ({', '.join(a['set_scores'])})" if a.get("set_scores") else ""

    if v["key"] == "as_expected":
        headline = f"Zgodnie z planem: {w} wygrywa {a['score']} jako faworyt ({p['fav_prob_pct']}%)."
    elif v["key"] == "winner_ok":
        headline = f"{w} wygrywa {a['score']} — faworyt trafiony, ale przebieg inny niż typ {p['top_exact']}."
    elif v["key"] == "surprise":
        headline = f"Niespodzianka: {w} pokonuje {l_} {a['score']} (szansa przed meczem {p['p_actual_winner_pct']}%)."
    else:
        headline = f"Sensacja: {w} ogrywa faworyta {l_} {a['score']} (szansa przed meczem tylko {p['p_actual_winner_pct']}%)."

    summary = (
        f"Przed meczem model widział faworyta w {fav} ({p['fav_prob_pct']}%), a najbardziej prawdopodobnym "
        f"wynikiem było {p['top_exact']} ({p['top_exact_prob_pct']}%). Mecz zakończył się wynikiem "
        f"{a['home_sets']}:{a['away_sets']}{sets_txt}"
    )
    if a.get("total_points") is not None and p.get("tp_mean") is not None:
        summary += f", a suma małych punktów wyniosła {a['total_points']} (prognoza ok. {round(p['tp_mean'])})."
    else:
        summary += "."

    top_sig = [s["text_pl"] for s in diag.get("signals", []) if s["key"] not in ("exact_prob",)][:3]
    if top_sig:
        why = " ".join(top_sig)
    else:
        why = "Przebieg meczu nie odbiegał istotnie od prognozy — brak sygnałów wymagających wyjaśnienia."

    return {
        "headline_pl": headline[:200],
        "summary_pl": summary[:600],
        "why_pl": why[:900],
        "lesson_pl": diag["lesson"]["text_pl"][:400],
        "mode": "deterministic",
    }


# ── 2. Optional Gemini narrator with strict guards ─────────────────────────


RECAP_LLM_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "headline_pl": {"type": "string"},
        "summary_pl": {"type": "string"},
        "why_pl": {"type": "string"},
        "lesson_pl": {"type": "string"},
        "key_factors": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "tag": {"type": "string", "enum": list(RECAP_FACTOR_TAGS)},
                    "text_pl": {"type": "string"},
                    "source_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["tag", "text_pl", "source_ids"],
            },
        },
    },
    "required": ["headline_pl", "summary_pl", "why_pl", "lesson_pl", "key_factors"],
}

RECAP_SYSTEM_INSTRUCTION = (
    "Jesteś rzetelnym polskim analitykiem siatkarskim PlusLigi. Piszesz krótkie podsumowanie ROZEGRANEGO meczu, "
    "porównując prognozę przedmeczową z rzeczywistym przebiegiem i wyjaśniając, DLACZEGO mecz potoczył się tak, a nie inaczej.\n"
    "ŻELAZNE ZASADY:\n"
    "1. Używaj WYŁĄCZNIE faktów z JSON `facts` oraz treści artykułów z rejestru `sources` (S1..Sn). Nie wymyślaj statystyk, "
    "nazwisk, kontuzji, cytatów ani liczb.\n"
    "2. Wynik meczu, wyniki setów i procenty przepisuj DOKŁADNIE z `facts` (procenty prognozy możesz zaokrąglić do całości).\n"
    "3. Informacje o składach, kontuzjach, zagrywce, przyjęciu, ataku, bloku czy decyzjach trenera podawaj TYLKO, jeśli "
    "wynikają z artykułu, i wpisz jego ID w `source_ids`. Bez źródła — pomiń.\n"
    "4. Jeśli artykułów brak, oprzyj wyjaśnienie wyłącznie na `facts.signals` (końcówki setów, bilans punktów, zmęczenie, protokół).\n"
    "5. `lesson_pl`: 1-2 zdania, czy to naturalna losowość siatkówki, czy realny sygnał zmiany formy (zgodnie z `facts.lesson`).\n"
    "6. Pisz prostym językiem dla kibica, bez żargonu (nie używaj słów: logit, 1C, Glicko, RD, kalibracja). "
    "headline_pl max 140 znaków, summary_pl max 450, why_pl max 700, lesson_pl max 250, key_factors max 4."
)


def _facts_for_llm(diag: Dict[str, Any], sources: List[Dict[str, Any]]) -> Dict[str, Any]:
    a, p = diag["actual"], diag["pre"]
    return {
        "facts": {
            "date": diag["date"],
            "home_team": diag["home_team"],
            "away_team": diag["away_team"],
            "final_score_home_away": a["score"],
            "winner": a["winner_team"],
            "set_scores_home_away": a.get("set_scores") or [],
            "small_points_home_away": [a.get("pts_home"), a.get("pts_away")] if a.get("pts_home") is not None else None,
            "total_points": a.get("total_points"),
            "mvp": a.get("mvp"),
            "pre_match": {
                "favourite": p["fav_team"],
                "favourite_win_chance_pct": p["fav_prob_pct"],
                "actual_winner_chance_pct": p["p_actual_winner_pct"],
                "most_likely_score": p["top_exact"],
                "most_likely_score_pct": p["top_exact_prob_pct"],
                "actual_score_chance_pct": p["p_actual_exact_pct"],
                "expected_total_points": p.get("tp_mean"),
                "ai_correction_pp": p.get("ai_delta_pp"),
            },
            "verdict": diag["verdict"]["label_pl"],
            "signals": [{"tag": s["tag"], "fact": s["text_pl"]} for s in diag.get("signals", [])],
            "lesson": diag["lesson"]["text_pl"],
        },
        "sources": [
            {
                "id": s["id"],
                "title": s.get("title", ""),
                "published": s.get("published_at_utc"),
                "text": str(s.get("snippet") or "")[:1400],
            }
            for s in sources
        ],
    }


_NUM_RE = re.compile(r"(?<![\w.,])(\d+(?:[.,]\d+)?)(?![\w])")
_SCORE_PAIR_RE = re.compile(r"\b(\d{1,2})\s*[:\-–]\s*(\d{1,2})\b")


def _collect_numbers(obj: Any, acc: set) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        if math.isfinite(float(obj)):
            acc.add(round(float(obj), 1))
        return
    if isinstance(obj, str):
        for m in _NUM_RE.finditer(obj):
            try:
                acc.add(round(float(m.group(1).replace(",", ".")), 1))
            except ValueError:
                pass
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_numbers(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_numbers(v, acc)


def validate_llm_recap(
    payload: Dict[str, Any],
    diag: Dict[str, Any],
    sources: List[Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Strict anti-hallucination guards. Returns `(narrative or None, warnings)`."""
    warnings: List[str] = []
    try:
        texts = {k: str(payload.get(k) or "").strip() for k in ("headline_pl", "summary_pl", "why_pl", "lesson_pl")}
    except Exception:
        return None, ["invalid_payload"]
    if any(not t for t in texts.values()):
        return None, ["empty_fields"]

    a, p = diag["actual"], diag["pre"]
    facts_blob = _facts_for_llm(diag, sources)
    src_text = " ".join(f"{s.get('title', '')} {s.get('snippet', '')}" for s in sources)

    # 1. Score-pair guard:
    #    (a) headline_pl + summary_pl MUST mention the true final score (e.g. 3:2 or 2:3)
    #    (b) every X:Y pair in text must match a real set score, final score, or exact pre-match typ
    m_fin = _SCORE_PAIR_RE.match(a["score"])
    fin_pairs = set()
    if m_fin:
        fx, fy = int(m_fin.group(1)), int(m_fin.group(2))
        fin_pairs.add((fx, fy))
        fin_pairs.add((fy, fx))
    head_sum_pairs = {(int(m.group(1)), int(m.group(2))) for m in _SCORE_PAIR_RE.finditer(texts["headline_pl"] + " " + texts["summary_pl"])}
    if fin_pairs and not (head_sum_pairs & fin_pairs):
        return None, [f"score_guard:missing_actual_{a['score']}"]

    allowed_pairs = set(fin_pairs)
    for sc in [p["top_exact"], *p.get("top2", [])]:
        m = _SCORE_PAIR_RE.match(sc)
        if m:
            allowed_pairs.add((int(m.group(1)), int(m.group(2))))
    for sc in (a.get("set_scores") or []):
        m = _SCORE_PAIR_RE.match(sc)
        if m:
            x, y = int(m.group(1)), int(m.group(2))
            allowed_pairs.add((x, y))
            allowed_pairs.add((y, x))
    if a.get("pts_home") is not None:
        allowed_pairs.add((a["pts_home"], a["pts_away"]))
        allowed_pairs.add((a["pts_away"], a["pts_home"]))
    for m in _SCORE_PAIR_RE.finditer(src_text):
        x, y = int(m.group(1)), int(m.group(2))
        allowed_pairs.add((x, y))
        allowed_pairs.add((y, x))
    # running set scores (e.g. "prowadził 2:0", "1:1") are legit narrative
    for x in range(0, 3):
        for y in range(0, 3):
            allowed_pairs.add((x, y))

    joined = " ".join(texts.values()) + " " + " ".join(
        str(f.get("text_pl") or "") for f in (payload.get("key_factors") or []) if isinstance(f, dict)
    )
    for m in _SCORE_PAIR_RE.finditer(joined):
        pair = (int(m.group(1)), int(m.group(2)))
        if pair not in allowed_pairs:
            return None, [f"score_guard:{m.group(0)}"]

    # 2. Number guard (outside score pairs): numbers must exist in facts or sources (±0.6 tolerance for rounding)
    allowed_nums: set = set()
    _collect_numbers(facts_blob, allowed_nums)
    _collect_numbers(src_text, allowed_nums)
    allowed_nums.update(float(i) for i in range(0, 11))
    allowed_nums.update({100.0, 2026.0, 2027.0})
    stripped = _SCORE_PAIR_RE.sub(" ", joined)
    for m in _NUM_RE.finditer(stripped):
        try:
            val = round(float(m.group(1).replace(",", ".")), 1)
        except ValueError:
            continue
        if not any(abs(val - x) <= 0.6 for x in allowed_nums):
            return None, [f"number_guard:{m.group(1)}"]

    # 3. Injury / absence claim guard
    has_absence_facts = any(s["tag"] == "Skład / absencje" for s in diag.get("signals", []))
    if _INJURY_RE.search(joined) and not has_absence_facts and not _INJURY_RE.search(src_text):
        return None, ["injury_claim_without_evidence"]

    # 4. Closed source registry for factors
    valid_ids = {s["id"] for s in sources}
    factors_out: List[Dict[str, Any]] = []
    for f in (payload.get("key_factors") or [])[:4]:
        if not isinstance(f, dict):
            continue
        tag = str(f.get("tag") or "Inne")
        if tag not in RECAP_FACTOR_TAGS:
            tag = "Inne"
        sids = [str(x) for x in (f.get("source_ids") or []) if str(x) in valid_ids]
        txt = str(f.get("text_pl") or "").strip()
        if not txt:
            continue
        if tag in _TAGS_REQUIRING_SOURCE and not sids:
            warnings.append(f"factor_dropped_no_source:{tag}")
            continue
        factors_out.append({"tag": tag, "text_pl": txt[:260], "source_ids": sids})

    narrative = {
        "headline_pl": texts["headline_pl"][:200],
        "summary_pl": texts["summary_pl"][:600],
        "why_pl": texts["why_pl"][:900],
        "lesson_pl": texts["lesson_pl"][:400],
        "mode": "gemini",
    }
    return {"narrative": narrative, "key_factors": factors_out}, warnings


def generate_llm_recap(
    diag: Dict[str, Any],
    sources: List[Dict[str, Any]],
    *,
    api_key: str,
    models: Sequence[str],
    llm_caller: Optional[Callable[..., Tuple[str, List[Dict[str, str]]]]] = None,
) -> Tuple[Optional[Dict[str, Any]], List[str], Optional[str]]:
    """Call Gemini Free Tier; returns `(validated_result | None, warnings, model_used)`."""
    if llm_caller is None:
        from app.ai_analyzer import _call_gemini_interactions as llm_caller  # lazy import

    from app.ai_analyzer import _extract_json_from_text

    prompt = (
        "Na podstawie poniższych zweryfikowanych danych napisz pomeczowe podsumowanie w formacie JSON.\n\n"
        + json.dumps(_facts_for_llm(diag, sources), ensure_ascii=False, indent=1)
    )
    warnings: List[str] = []
    for model in models:
        try:
            text, _ = llm_caller(
                api_key=api_key,
                model=model,
                system_instruction=RECAP_SYSTEM_INSTRUCTION,
                prompt=prompt,
                response_schema=RECAP_LLM_SCHEMA,
                use_google_search=False,
            )
            payload = _extract_json_from_text(text)
        except Exception as exc:  # 429 / network / parse -> try next model
            warnings.append(f"llm_error:{model}:{type(exc).__name__}")
            continue
        res, w = validate_llm_recap(payload, diag, sources)
        warnings.extend(w)
        if res is not None:
            return res, warnings, model
    return None, warnings, None


def merge_recap(diag: Dict[str, Any], stored: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Overlay stored enrichment (MVP, protocol-free sources, validated Gemini narrative) on a fresh diagnostic."""
    out = dict(diag)
    if not stored:
        out["sources"] = []
        out["key_factors"] = []
        return out
    if stored.get("mvp") and not out["actual"].get("mvp"):
        out["actual"] = {**out["actual"], "mvp": stored["mvp"]}
    nar = stored.get("narrative")
    # Only trust a stored LLM narrative if it was written for the exact same final score
    if isinstance(nar, dict) and nar.get("mode") == "gemini" and stored.get("score") == out["actual"]["score"]:
        out["narrative"] = nar
        out["key_factors"] = list(stored.get("key_factors") or [])
    else:
        out["key_factors"] = []
    out["sources"] = [
        {k: s.get(k) for k in ("id", "title", "url", "domain", "published_at_utc")}
        for s in (stored.get("sources") or [])
    ]
    out["generated_at_utc"] = stored.get("generated_at_utc")
    return out


def compact_recap_for_bundle(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Drop heavy/internal fields for the static PWA bundle."""
    out = dict(rec)
    act = dict(out.get("actual") or {})
    act.pop("loser_team", None)
    out["actual"] = act
    return out


def iter_signal_tags(recaps: Iterable[Dict[str, Any]]) -> List[str]:
    tags: List[str] = []
    for r in recaps:
        for s in r.get("signals", []):
            if s["tag"] not in tags:
                tags.append(s["tag"])
    return tags
