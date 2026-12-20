r"""
100% FREE Multi-Channel Push Notifier (0,00 PLN) for PlusLiga 2026-27 GitHub Actions.

Supports three zero-cost channels simultaneously (auto-enables whichever secrets are set):
  1. WhatsApp (CallMeBot personal free API): `WHATSAPP_PHONE` + `WHATSAPP_CALLMEBOT_KEY`
  2. Telegram Bot API (official, 0 PLN):     `TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID`
  3. Discord Webhook (official, 0 PLN):      `DISCORD_WEBHOOK_URL`

Zero-spam guarantees:
  - Persistent deduplication log in `data_live/alerts_sent_log.jsonl` (synced via HF Dataset).
  - Fires ONLY on high-signal events:
      a) Pre-whistle 14-player protocol shock (`missed_recent_matches < 3` or positional crisis)
      b) Major verified AI probability shift (`|delta_p_home_pp| >= 4.0 pp`)
      c) Post-round new results synced (`--event results_sync`)
  - Graceful NOOP (exit 0) when no notification secrets are configured.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.runtime_paths import ensure_portable_project_root

ensure_portable_project_root()

from app.ai_insights_store import DEFAULT_AI_INSIGHTS_PATH, read_ai_insights_latest
from app.external_data_store import DEFAULT_PREMATCH_LINEUPS_PATH, read_prematch_lineups_latest
from app.persistence import LivePersistenceSync
from src.stage2.betting_math import min_playable_odds
from src.stage2.live_store import DATA_LIVE_DIR

DEFAULT_ALERTS_LOG_PATH = DATA_LIVE_DIR / "alerts_sent_log.jsonl"
PWA_BASE_URL = "https://stopiszon-plusliga-predictor.static.hf.space"


def _read_sent_hashes(log_path: Path = DEFAULT_ALERTS_LOG_PATH) -> Set[str]:
    if not log_path.exists():
        return set()
    out: Set[str] = set()
    for line in log_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            rec = json.loads(s)
            if rec.get("event_hash"):
                out.add(str(rec["event_hash"]))
        except Exception:
            continue
    return out


def _append_sent_hash(event_hash: str, kind: str, match_id: str, log_path: Path = DEFAULT_ALERTS_LOG_PATH) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "event_hash": event_hash,
        "kind": kind,
        "match_id": match_id,
        "sent_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _make_hash(kind: str, key_parts: List[str]) -> str:
    raw = f"{kind}::{'|'.join(str(x) for x in key_parts)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def send_whatsapp_callmebot(text: str, phone: str, apikey: str, timeout: int = 15) -> bool:
    qs = urllib.parse.urlencode({"phone": phone.strip(), "text": text, "apikey": apikey.strip()})
    url = f"https://api.callmebot.com/whatsapp.php?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "PlusLigaPredictor/7.3"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return 200 <= resp.status < 300


def send_telegram_bot(text: str, token: str, chat_id: str, timeout: int = 15) -> bool:
    url = f"https://api.telegram.org/bot{token.strip()}/sendMessage"
    payload = json.dumps(
        {
            "chat_id": chat_id.strip(),
            "text": text,
            "disable_web_page_preview": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": "PlusLigaPredictor/7.3"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return 200 <= resp.status < 300


def send_discord_webhook(text: str, webhook_url: str, timeout: int = 15) -> bool:
    payload = json.dumps({"content": text[:1950]}).encode("utf-8")
    req = urllib.request.Request(
        webhook_url.strip(),
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": "PlusLigaPredictor/7.3"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return 200 <= resp.status < 300


def send_ntfy_push(text: str, topic: str, title: str = "PlusLiga · Analiza AI", click_url: str = PWA_BASE_URL, timeout: int = 15) -> bool:
    """100% free, zero-registration push via https://ntfy.sh/<topic> (official Android/iOS ntfy app)."""
    clean_topic = topic.strip().strip("/")
    url = clean_topic if clean_topic.startswith("http") else f"https://ntfy.sh/{urllib.parse.quote(clean_topic)}"
    req = urllib.request.Request(
        url,
        data=text.encode("utf-8"),
        headers={
            "Title": title,
            "Click": click_url,
            "Tags": "volleyball",
            "User-Agent": "PlusLigaPredictor/7.16",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return 200 <= resp.status < 300


def dispatch_message(text: str, dry_run: bool = False, title: str = "PlusLiga · Analiza AI", click_url: str = PWA_BASE_URL) -> Dict[str, bool]:
    """Send `text` to all configured zero-cost channels."""
    wa_phone = os.environ.get("WHATSAPP_PHONE", "").strip()
    wa_key = os.environ.get("WHATSAPP_CALLMEBOT_KEY", "").strip()
    tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    dc_url = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    ntfy_topic = os.environ.get("NTFY_TOPIC", "").strip()

    configured = {
        "ntfy": bool(ntfy_topic),
        "whatsapp": bool(wa_phone and wa_key),
        "telegram": bool(tg_token and tg_chat),
        "discord": bool(dc_url),
    }
    if not any(configured.values()):
        return {}
    if dry_run:
        print(f"[ALERTS][DRY-RUN] channels={[k for k, v in configured.items() if v]}\n{text}\n---")
        return {k: True for k, v in configured.items() if v}

    results: Dict[str, bool] = {}
    if configured["ntfy"]:
        try:
            results["ntfy"] = send_ntfy_push(text, ntfy_topic, title=title, click_url=click_url)
        except Exception as exc:
            print(f"[ALERTS] ntfy error: {exc}")
            results["ntfy"] = False
    if configured["whatsapp"]:
        try:
            results["whatsapp"] = send_whatsapp_callmebot(text, wa_phone, wa_key)
            time.sleep(2.2)  # Respect CallMeBot 1 msg / 2s rate limit
        except Exception as exc:
            print(f"[ALERTS] WhatsApp error: {exc}")
            results["whatsapp"] = False
    if configured["telegram"]:
        try:
            results["telegram"] = send_telegram_bot(text, tg_token, tg_chat)
        except Exception as exc:
            print(f"[ALERTS] Telegram error: {exc}")
            results["telegram"] = False
    if configured["discord"]:
        try:
            results["discord"] = send_discord_webhook(text, dc_url)
        except Exception as exc:
            print(f"[ALERTS] Discord error: {exc}")
            results["discord"] = False
    return results


def build_prematch_alerts(
    *,
    ai_insights_path: Path = DEFAULT_AI_INSIGHTS_PATH,
    lineups_path: Path = DEFAULT_PREMATCH_LINEUPS_PATH,
    min_shift_pp: float = 4.0,
) -> List[Dict[str, str]]:
    """Build deduplicated alert payloads for protocol shocks and major AI shifts."""
    insights = read_ai_insights_latest(ai_insights_path)
    lineups = read_prematch_lineups_latest(lineups_path)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    alerts: List[Dict[str, str]] = []

    for mid, rec in insights.items():
        m_date = str(rec.get("match_date") or "")
        if m_date and m_date < now_iso:
            continue
        ht = str(rec.get("home_team") or "Gosp")
        at = str(rec.get("away_team") or "Gość")
        raw1c = rec.get("raw_1c") or {}
        ai1c = rec.get("ai_1c") or {}
        p_raw = float(raw1c.get("p_home") or 0.5)
        p_ai = float(ai1c.get("p_home") or p_raw)
        delta_pp = round((p_ai - p_raw) * 100.0, 1)
        min_h_0 = min_playable_odds(p_ai, "ml", 0.0)
        min_a_0 = min_playable_odds(1.0 - p_ai, "ml", 0.0)
        min_h_12 = min_playable_odds(p_ai, "ml", 0.12)
        min_a_12 = min_playable_odds(1.0 - p_ai, "ml", 0.12)
        link = f"{PWA_BASE_URL}/#match={urllib.parse.quote(mid)}"

        # Trigger 1: Official 14-player protocol shock (fresh absence or positional crisis)
        lp = lineups.get(mid)
        if lp:
            fresh_miss: List[str] = []
            for side_lbl, lst in (
                (ht, lp.get("home_missing_key_players") or []),
                (at, lp.get("away_missing_key_players") or []),
            ):
                for mp in lst:
                    if int(mp.get("missed_recent_matches") or 0) < 3:
                        fresh_miss.append(f"{mp.get('player_name')} ({side_lbl})")
            crisis = list(lp.get("home_positional_crisis_flags") or []) + list(
                lp.get("away_positional_crisis_flags") or []
            )
            if fresh_miss or crisis:
                sig = _make_hash("protocol_shock", [mid, ",".join(sorted(fresh_miss)), ",".join(sorted(crisis))])
                lines = [
                    f"🚨 PROTOKÓŁ 14-OS.: {ht} vs {at} ({m_date} {rec.get('match_time', '')})",
                ]
                if fresh_miss:
                    lines.append(f"Brak w składzie: {', '.join(fresh_miss)}")
                if crisis:
                    lines.append(f"Alarm kadrowy: {', '.join(crisis)}")
                lines.append(
                    f"1C: {round(p_raw*100)}% → {round(p_ai*100)}% ({delta_pp:+.1f} pp)"
                )
                lines.append(
                    f"Min kurs 0%: 1≥@{min_h_0:.2f} / 2≥@{min_a_0:.2f} | 12%: 1≥@{min_h_12:.2f} / 2≥@{min_a_12:.2f}"
                )
                lines.append(link)
                alerts.append({"event_hash": sig, "kind": "protocol_shock", "match_id": mid, "text": "\n".join(lines)})
                continue

        # Trigger 2: Major verified AI shift (|delta_p| >= min_shift_pp)
        if rec.get("status") == "ok" and abs(delta_pp) >= min_shift_pp:
            sig = _make_hash("ai_shift", [mid, str(round(delta_pp, 0))])
            headline = str(rec.get("headline_pl") or "").strip()
            lines = [
                f"⚡ DUŻY SHIFT AI ({delta_pp:+.1f} pp): {ht} vs {at} ({m_date})",
                headline or "Potwierdzona korekta kontekstu przedmeczowego 1C.",
                f"Szansa 1: {round(p_raw*100)}% → {round(p_ai*100)}% | Min 0%: 1≥@{min_h_0:.2f} / 2≥@{min_a_0:.2f}",
                link,
            ]
            alerts.append({"event_hash": sig, "kind": "ai_shift", "match_id": mid, "text": "\n".join(lines)})

    return alerts


def build_matchday_digest(preds_parquet: Optional[Path] = None) -> List[Dict[str, str]]:
    """Build 1 concise daily matchday digest for today's PlusLiga games (deduplicated per date)."""
    import pandas as pd

    p_path = preds_parquet or (PROJECT_ROOT / "outputs" / "stage3" / "live" / "pl_m_2026_27_live_predictions.parquet")
    if not p_path.exists():
        return []
    df = pd.read_parquet(p_path)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    sub = df.loc[df["date"].astype(str) == today].copy()
    if sub.empty:
        return []
    sub = sub.sort_values(["time", "match_id"]) if "time" in sub.columns else sub.sort_values(["match_id"])
    lines = [f"Dzisiejsze mecze PlusLigi ({today}):"]
    for _, r in sub.iterrows():
        ht = str(r.get("home_team") or "")
        at = str(r.get("away_team") or "")
        tm = str(r.get("time") or "")
        ph = float(r.get("p_home") or 0.5)
        fav = ht if ph >= 0.5 else at
        fav_pct = round(max(ph, 1.0 - ph) * 100)
        top_sc = str(r.get("top_exact_score") or "")
        p5 = float(r.get("p_5sets") or 0.0)
        tag = "🟢 Pewny" if fav_pct >= 72 else ("🔥 TB?" if p5 >= 0.25 else "⚖️ Równy")
        lines.append(f"• {tm} {ht} – {at}: {tag} {fav} {fav_pct}% ({top_sc})")
    lines.append(f"Otwórz aplikację: {PWA_BASE_URL}")
    sig = _make_hash("matchday_digest", [today, str(len(sub))])
    return [{"event_hash": sig, "kind": "matchday_digest", "match_id": f"DAY_{today}", "text": "\n".join(lines)}]


def main() -> None:
    parser = argparse.ArgumentParser(description="100% FREE Multi-Channel Push Alerts (ntfy.sh/WhatsApp/Telegram/Discord)")
    parser.add_argument("--event", choices=["prematch", "matchday_digest", "results_sync"], default="prematch")
    parser.add_argument("--results-summary", default="", help="Optional summary line for results_sync event")
    parser.add_argument("--min-shift-pp", type=float, default=4.0)
    parser.add_argument("--dataset-repo", default=os.environ.get("HF_DATASET_REPO", ""))
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN", ""))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    has_any_channel = bool(
        os.environ.get("NTFY_TOPIC", "").strip()
        or (os.environ.get("WHATSAPP_PHONE", "").strip() and os.environ.get("WHATSAPP_CALLMEBOT_KEY", "").strip())
        or (os.environ.get("TELEGRAM_BOT_TOKEN", "").strip() and os.environ.get("TELEGRAM_CHAT_ID", "").strip())
        or os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    )
    if not has_any_channel and not args.dry_run:
        print("[ALERTS] Brak skonfigurowanych sekretów powiadomień (ntfy/WhatsApp/Telegram/Discord) — NOOP.")
        return

    token = (args.token or "").strip().strip('"').strip("'")
    persistence = LivePersistenceSync(
        storage_backend="hf_dataset" if (args.dataset_repo and token) else "local",
        hf_dataset_repo=args.dataset_repo or None,
        hf_token=token or None,
        enable_backups=True,
    )
    if persistence.is_hf_active and not args.dry_run:
        persistence.pull_on_startup([DEFAULT_ALERTS_LOG_PATH])

    sent_hashes = _read_sent_hashes(DEFAULT_ALERTS_LOG_PATH)
    to_send: List[Dict[str, str]] = []

    if args.event == "prematch":
        to_send = [a for a in build_prematch_alerts(min_shift_pp=args.min_shift_pp) if a["event_hash"] not in sent_hashes]
    elif args.event == "matchday_digest":
        to_send = [a for a in build_matchday_digest() if a["event_hash"] not in sent_hashes]
    elif args.event == "results_sync" and args.results_summary.strip():
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        sig = _make_hash("results_sync", [today, args.results_summary.strip()[:80]])
        if sig not in sent_hashes:
            txt = (
                f"✅ PLUSLIGA SYNC ({today})\n"
                f"{args.results_summary.strip()}\n"
                f"Otwórz Dziennik, aby automatycznie rozliczyć zakłady: {PWA_BASE_URL}"
            )
            to_send = [{"event_hash": sig, "kind": "results_sync", "match_id": "ROUND", "text": txt}]

    if not to_send:
        print(f"[ALERTS] Brak nowych alertów do wysłania ({args.event}).")
        return

    delivered = 0
    for item in to_send[:5]:
        res = dispatch_message(item["text"], dry_run=args.dry_run)
        if any(res.values()):
            delivered += 1
            if not args.dry_run:
                _append_sent_hash(item["event_hash"], item["kind"], item["match_id"], DEFAULT_ALERTS_LOG_PATH)

    print(f"[ALERTS] Wysłano {delivered}/{len(to_send)} powiadomień ({args.event}).")
    if delivered > 0 and persistence.is_hf_active and not args.dry_run and DEFAULT_ALERTS_LOG_PATH.exists():
        persistence.push_file(DEFAULT_ALERTS_LOG_PATH, f"Update sent alerts log ({delivered})")


if __name__ == "__main__":
    main()
