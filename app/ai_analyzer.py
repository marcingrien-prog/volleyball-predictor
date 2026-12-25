"""
100% FREE AI Match Analyzer & Polish Volleyball Web Collector for PlusLiga 2026-27.

Architecture (0,00 PLN / Zero Credit Card Required by Default):
  1. Multi-Source Polish Volleyball News Collector (stdlib + httpx, 0 PLN):
       - Polsat Sport Volleyball RSS (`https://www.polsatsport.pl/rss/siatkowka.xml`)
       - Official PlusLiga News (`https://www.plusliga.pl/message/section/news.html`)
       - Google News PL Search RSS (`https://news.google.com/rss/search?...&hl=pl&gl=PL&ceid=PL:pl`)
         covering siatka.org, przegladsportowy.onet.pl, sportowefakty.wp.pl, sport.tvp.pl, club portals.
     Builds a closed, verified Source Registry (`S1..Sn`) with real URLs & publication dates.
  2. Gemini Free Tier Structured Fact Extractor & Polish Narrator:
       - Uses `google-genai` SDK (`v1` Interactions API: `gemini-4-hydrogen` / `gemini-3.5-flash-lite`)
         when installed, or lightweight `httpx` REST fallback to `/v1/interactions` (0 extra deps).
       - Optional Google Search Grounding ONLY when `AI_ENABLE_GOOGLE_SEARCH=1` (or `mode="hybrid"`),
         with automatic fallback to 100% FREE `rss_only` on HTTP 429 / billing errors.
       - LLM NEVER generates probabilities or URLs — only verified `source_ids` + structured factors
         + Polish match-flow & reasoning narrative.
  3. Deterministic Quant Guardrails (`app/ai_guardrails.py`) + 1C Coherent Projection (`app/coherent_overlay.py`).
  4. Tier-3 Zero-Key Fallback: when `GEMINI_API_KEY` is absent, generates a clean, truthful
     Polish match-flow narrative directly from Stage 3 1C math + attaches real Polish news links
     with `delta_logit = 0.0` (0 hallucinations, 0 PLN).
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from html import unescape
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import httpx
import pandas as pd

from app.ai_guardrails import (
    build_club_aliases,
    classify_source_tier,
    evaluate_factors_with_guardrails,
    extract_domain,
    norm_ascii,
    parse_iso_utc,
    sanitize_narrative_against_1c,
)
from app.coherent_overlay import (
    project_1c_from_delta,
    serialize_compact_1c_snapshot,
)
from app.schemas import (
    AiExtractedFactor,
    AiLlmExtractionPayload,
    AiMatchInsightRecord,
    AiSourceItem,
)

logger = logging.getLogger("volleyball_app.ai_analyzer")

POLSAT_RSS_URL = "https://www.polsatsport.pl/rss/siatkowka.xml"
PLUSLIGA_NEWS_URL = "https://www.plusliga.pl/message/section/news.html"
SIATKA_PLUSLIGA_URL = "https://siatka.org/pokaz/plusliga/"
GOOGLE_NEWS_RSS_TMPL = (
    "https://news.google.com/rss/search?q={query}&hl=pl&gl=PL&ceid=PL:pl"
)
GOOGLE_NEWS_IT_RSS_TMPL = (
    "https://news.google.com/rss/search?q={query}&hl=it&gl=IT&ceid=IT:it"
)
IT_VOLLEY_RSS_FEEDS: Tuple[Tuple[str, str, str], ...] = (
    ("https://www.ivolleymagazine.it/feed/", "ivolleymagazine.it", "rss_ivolley"),
    ("https://www.volleynews.it/feed/", "volleynews.it", "rss_volleynews"),
    ("https://www.oasport.it/category/pallavolo/feed/", "oasport.it", "rss_oasport"),
    ("https://www.legavolley.it/feed/", "legavolley.it", "rss_legavolley"),
)

DEFAULT_PRIMARY_MODEL = "gemini-4-hydrogen"
DEFAULT_FAST_MODEL = "gemini-3.5-flash-lite"
DEFAULT_DECISION_MODEL = "gemini-decision-1"

_HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    "Accept-Language": "pl-PL,pl;q=0.9,en;q=0.5",
}


# Note: do NOT filter bare "tauron liga" because siatka.org & plusliga.pl use "TAURON Liga" in men's 2026-27 slugs!
_WOMEN_LEAGUE_NOISE_RE = re.compile(
    r"(?:tauron\s+liga\s+kobiet|siatkarek|siatkarki|liga\s+mistrzy[nń]|developres|chemik\s+police|budowlani\s+[lł][oó]d[zź]|lks\s+commercecon|bks\s+bostik|uni\s+opole|radomka|volleywroclaw|mks\s+kalisz|pa[lł]ac\s+bydgoszcz)",
    re.I,
)

_GARBAGE_ARTICLE_RE = re.compile(
    r"(?:gdzie\s+ogl[aą]da[cć]|gdzie\s+obejrze[cć]|gdzie\s+transmisja|transmisja\s+tv|transmisja\s+na\s+[zż]ywo|stream\s+online|skr[oó]t\s+meczu|relacja\s+live|relacja\s+na\s+[zż]ywo|wynik\s+na\s+[zż]ywo|top\s*10\s+akcji|in\s+diretta\s+su|kiedy\s+mecz\s+o\s+kt[oó]rej|o\s+kt[oó]rej\s+(?:dzisiaj\s+)?mecz|bilety\s*!|sprzeda[zż]\s+bilet[oó]w|ekstraklas|pi[łl]karz|pi[łl]k[aąi]\s+no[zż]n|koszyk[oó]wk|[łl]a[nń]cucki\s+sok[oó][łl]|pko\s+bp|betclic\s+1\s+liga|serie\s+a\s+calcio|calciomercato|bigliet)",
    re.I,
)

_IT_WOMEN_NOISE_RE = re.compile(
    r"(?:serie\s+a[12]\s+femminile|\ba2\s+femminile\b|\ba2f\b|bartoccini|pallavolo\s+femminile|volley\s+femminile|imoco|conegliano|scandicci|igor\s+novara|chieri|busto\s+arsizio|vallefoglia|pinerolo|cuneo\s+granda|firenze\s+femminile|vero\s+volley\s+milano\s+femminile|numia\s+vero)",
    re.I,
)

_HIGH_SIGNAL_KW = (
    "kontuzj",
    "uraz",
    "absenc",
    "chorob",
    "wirus",
    "nie zagra",
    "wypad",
    "powrot",
    "wraca",
    "liga mistrzow",
    "challenge cup",
    "puchar cev",
    "puchar polski",
    "trener",
    "transfer",
    "sklad",
    "szostk",
    "protokol",
    "hala",
    # Italian high-signal keywords
    "infortun",
    "assenz",
    "forfait",
    "recuper",
    "rientr",
    "champions league",
    "coppa italia",
    "allenator",
    "formazion",
    "sestett",
    "indisponibil",
    "stop ",
)


def _strip_html(raw: str) -> str:
    txt = re.sub(r"<script[^>]*>.*?</script>", " ", str(raw or ""), flags=re.S | re.I)
    txt = re.sub(r"<style[^>]*>.*?</style>", " ", txt, flags=re.S | re.I)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = unescape(txt)
    return re.sub(r"\s+", " ", txt).strip()


def _parse_rss_date(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        dt = parsedate_to_datetime(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        iso = parse_iso_utc(s)
        return iso.strftime("%Y-%m-%dT%H:%M:%SZ") if iso else None


class PolishVolleyballNewsCollector:
    """100% FREE multi-source Polish volleyball news collector (Polsat Sport, PlusLiga.pl, Google News PL)."""

    def __init__(self, timeout: float = 12.0) -> None:
        self.timeout = timeout
        self._shared_pool: Optional[List[Dict[str, Any]]] = None

    def _fetch_text(self, url: str) -> str:
        with httpx.Client(headers=_HTTP_HEADERS, follow_redirects=True, timeout=self.timeout) as client:
            resp = client.get(url)
            resp.raise_for_status()
            return resp.text

    def _fetch_polsat_rss(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        try:
            xml_txt = self._fetch_text(POLSAT_RSS_URL)
            root = ET.fromstring(xml_txt)
            for item in root.findall(".//item")[:50]:
                title = _strip_html(item.findtext("title") or "")
                link = (item.findtext("link") or "").strip()
                desc = _strip_html(item.findtext("description") or "")[:360]
                pub = _parse_rss_date(item.findtext("pubDate"))
                if title and link:
                    out.append(
                        {
                            "title": title[:170],
                            "url": link,
                            "domain": extract_domain(link) or "polsatsport.pl",
                            "published_at_utc": pub,
                            "snippet": desc,
                            "retrieved_via": "rss_polsatsport",
                        }
                    )
        except Exception as exc:
            logger.debug("Polsat Sport RSS fetch skipped: %s", exc)
        return out

    def _fetch_siatka_plusliga_news(self, now_utc: datetime) -> List[Dict[str, Any]]:
        """Direct 0-PLN HTML news collector from siatka.org/pokaz/plusliga/ (skips retired 404 /feed/)."""
        out: List[Dict[str, Any]] = []
        seen = set()

        # Direct HTML scrape of siatka.org/pokaz/plusliga/
        try:
            html = self._fetch_text(SIATKA_PLUSLIGA_URL)
            links = re.findall(
                r'<a[^>]+href="(https://siatka\.org/(?:pokaz|wiadomosci)/[^"]+)"[^>]*>(.*?)</a>',
                html,
                re.S | re.I,
            )
            for href, inner in links:
                title = _strip_html(inner)
                if len(title) < 20 or href in seen:
                    continue
                if "ranking-fivb" in href or "transfery-siatkarskie-05022025" in href:
                    continue
                if _WOMEN_LEAGUE_NOISE_RE.search(f"{title} {href}") or _GARBAGE_ARTICLE_RE.search(title):
                    continue
                seen.add(href)
                out.append(
                    {
                        "title": title[:170],
                        "url": href,
                        "domain": "siatka.org",
                        "published_at_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "needs_real_date": True,
                        "snippet": title[:260],
                        "retrieved_via": "html_siatka",
                    }
                )
                if len(out) >= 35:
                    break
        except Exception as exc:
            logger.debug("siatka.org/pokaz/plusliga fetch skipped: %s", exc)
        return out

    def _fetch_plusliga_news(self, now_utc: datetime) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        try:
            html = self._fetch_text(PLUSLIGA_NEWS_URL)
            seen = set()
            pattern = re.compile(
                r'href="(https?://www\.(?:plusliga|tauronliga)\.pl/news,[^"]+\.html|/news,[^"]+\.html)"[^>]*>(.*?)</a>',
                re.S | re.I,
            )
            for href, inner in pattern.findall(html):
                title = _strip_html(inner)
                if len(title) < 18:
                    continue
                full_url = f"https://www.plusliga.pl{href}" if href.startswith("/") else href
                if full_url in seen:
                    continue
                seen.add(full_url)
                out.append(
                    {
                        "title": title[:170],
                        "url": full_url,
                        "domain": "plusliga.pl",
                        "published_at_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "needs_real_date": True,
                        "snippet": title[:260],
                        "retrieved_via": "html_plusliga",
                    }
                )
                if len(out) >= 40:
                    break
        except Exception as exc:
            logger.debug("PlusLiga news HTML fetch skipped: %s", exc)
        return out

    def _fetch_google_news_pl(self, home_team: str, away_team: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []

        def _short(name: str) -> str:
            for pfx in (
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
            ):
                if name.startswith(pfx):
                    return name[len(pfx):].strip()
            return name.strip()

        h_s = _short(home_team)
        a_s = _short(away_team)
        # Dual volleyball-scoped query: prevents Ekstraklasa football / basketball contamination (Stage-11 BUG AI-3 fix)
        queries = (
            (f'("{h_s}" OR "{a_s}") (PlusLiga OR siatkówka OR "TAURON Liga") when:10d', 12),
            (
                f'("{h_s}" OR "{a_s}") (PlusLiga OR siatkówka OR CEV) (kontuzja OR uraz OR absencja OR chory OR "nie zagra" OR wraca OR skład OR CEV) when:10d',
                10,
            ),
        )
        seen_links = set()
        for q_raw, lim in queries:
            url = GOOGLE_NEWS_RSS_TMPL.format(query=urllib.parse.quote(q_raw))
            try:
                xml_txt = self._fetch_text(url)
                root = ET.fromstring(xml_txt)
                for item in root.findall(".//item")[:lim]:
                    title = _strip_html(item.findtext("title") or "")
                    link = (item.findtext("link") or "").strip()
                    if not title or not link or link in seen_links:
                        continue
                    seen_links.add(link)
                    pub = _parse_rss_date(item.findtext("pubDate"))
                    src_el = item.find("source")
                    src_url = src_el.attrib.get("url", "") if src_el is not None else ""
                    src_dom = extract_domain(src_url) if src_url else extract_domain(link)
                    desc = _strip_html(item.findtext("description") or "")[:360]
                    out.append(
                        {
                            "title": title[:170],
                            "url": link,
                            "domain": src_dom or "news.google.com",
                            "published_at_utc": pub,
                            "snippet": desc or title,
                            "retrieved_via": "rss_google_news_pl",
                        }
                    )
            except Exception as exc:
                logger.debug("Google News PL RSS fetch skipped: %s", exc)
        return out

    def _enrich_article_snippet_and_date(
        self,
        url: str,
        domain: str,
        *,
        max_chars: int = 2200,
    ) -> Tuple[str, Optional[str]]:
        """
        Fetch full signal-bearing paragraphs (up to 2,200 chars) AND exact `datePublished` ISO date
        from direct Tier-1 PL sites (plusliga.pl, polsatsport.pl, siatka.org) at 0 PLN.
        """
        if "news.google.com" in url or domain not in ("plusliga.pl", "polsatsport.pl", "siatka.org"):
            return "", None
        try:
            html = self._fetch_text(url)
            # 1. Extract real publication date (JSON-LD datePublished / article:published_time / <time datetime>)
            real_pub: Optional[str] = None
            for pat in (
                r'"datePublished"\s*:\s*"([^"]+)"',
                r'property="article:published_time"\s+content="([^"]+)"',
                r'<time[^>]+datetime="([^"]+)"',
            ):
                m_dt = re.search(pat, html, re.I)
                if m_dt:
                    parsed_dt = parse_iso_utc(m_dt.group(1))
                    if parsed_dt is not None:
                        real_pub = parsed_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
                        break

            # 2. Extract paragraphs and prioritize injury / roster / CEV paragraphs before lead fill
            paras = re.findall(r"<p[^>]*>(.*?)</p>", html, flags=re.S | re.I)
            clean_p = [_strip_html(p) for p in paras]
            good = [
                p
                for p in clean_p
                if len(p) >= 55
                and "cookies" not in p.lower()
                and "polityka prywatności" not in p.lower()
                and "wszelkie prawa zastrzeżone" not in p.lower()
            ]
            priority_p = [p for p in good if any(k in norm_ascii(p) for k in _HIGH_SIGNAL_KW)]
            other_p = [p for p in good if p not in priority_p]
            # Stage-11 BUG AI-1 fix: put high-signal injury/roster/CEV paragraphs FIRST before lead fill!
            lead_p = [p for p in good[:2] if p not in priority_p]
            rest_p = [p for p in other_p if p not in lead_p]
            ordered = priority_p + lead_p + rest_p
            joined = " ".join(ordered)[:max_chars]
            return joined, real_pub
        except Exception:
            return "", None

    def collect_for_match(
        self,
        *,
        home_club_id: str,
        home_team: str,
        away_club_id: str,
        away_team: str,
        now_utc: Optional[datetime] = None,
        max_sources: int = 8,
        enrich_top: int = 5,
    ) -> List[AiSourceItem]:
        now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        if self._shared_pool is None:
            self._shared_pool = (
                self._fetch_polsat_rss()
                + self._fetch_plusliga_news(now)
                + self._fetch_siatka_plusliga_news(now)
            )

        candidates = list(self._shared_pool) + self._fetch_google_news_pl(home_team, away_team)
        h_aliases = build_club_aliases(home_club_id, home_team)
        a_aliases = build_club_aliases(away_club_id, away_team)
        all_aliases = set(h_aliases + a_aliases)

        scored: List[Tuple[int, float, Dict[str, Any]]] = []
        seen_urls = set()
        for item in candidates:
            u = str(item.get("url") or "").strip()
            if not u or u in seen_urls:
                continue
            tier = classify_source_tier(u, domain_override=item.get("domain"))
            if tier == "banned":
                continue

            pub_dt = parse_iso_utc(item.get("published_at_utc"))
            if pub_dt is not None and (now - pub_dt) > timedelta(days=14):
                continue

            raw_text = f"{item.get('title', '')} {item.get('snippet', '')}"
            if _WOMEN_LEAGUE_NOISE_RE.search(raw_text) or _GARBAGE_ARTICLE_RE.search(raw_text):
                continue
            blob = norm_ascii(raw_text)
            hits = sum(1 for al in all_aliases if al in blob)
            if hits == 0:
                continue
            seen_urls.add(u)

            kw_bonus = 2 if any(k in blob for k in _HIGH_SIGNAL_KW) else 0
            tier_score = 3 if tier == "tier1" else 1
            age_hours = (now - pub_dt).total_seconds() / 3600.0 if pub_dt else 72.0
            scored.append((tier_score + kw_bonus + min(hits, 2), -age_hours, {**item, "source_tier": tier}))

        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)

        sources: List[AiSourceItem] = []
        enriched_count = 0
        for _, _, raw in scored[: max_sources + 3]:
            if len(sources) >= max_sources:
                break
            snippet = str(raw.get("snippet") or "")
            pub_iso = raw.get("published_at_utc")
            if enriched_count < enrich_top and raw["source_tier"] == "tier1" and "news.google.com" not in raw["url"]:
                lead, real_pub = self._enrich_article_snippet_and_date(raw["url"], raw["domain"])
                if real_pub:
                    pub_iso = real_pub
                    # Re-check freshness with real article datePublished (prevents old recycled articles!)
                    real_dt = parse_iso_utc(real_pub)
                    if real_dt is not None and (now - real_dt) > timedelta(days=14):
                        continue
                if lead:
                    snippet = lead
                    enriched_count += 1
            sources.append(
                AiSourceItem(
                    id=f"S{len(sources) + 1}",
                    title=str(raw["title"])[:175],
                    url=str(raw["url"])[:495],
                    domain=str(raw["domain"])[:115],
                    published_at_utc=pub_iso,
                    source_tier=raw["source_tier"],
                    retrieved_via=str(raw.get("retrieved_via", "rss")),
                    snippet=snippet[:2350],
                )
            )
        return sources


class ItalianVolleyballNewsCollector:
    """100% FREE multi-source Italian SuperLega volleyball collector (volleyball.it, ivolleymagazine, volleynews, legavolley, Google News IT)."""

    def __init__(self, timeout: float = 12.0) -> None:
        self.timeout = timeout
        self._shared_pool: Optional[List[Dict[str, Any]]] = None

    def _fetch_text(self, url: str) -> str:
        headers = {**_HTTP_HEADERS, "Accept-Language": "it-IT,it;q=0.9,en;q=0.5"}
        with httpx.Client(headers=headers, follow_redirects=True, timeout=self.timeout) as client:
            resp = client.get(url)
            resp.raise_for_status()
            return resp.text

    def _fetch_it_rss_feeds(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for feed_url, dom, tag in IT_VOLLEY_RSS_FEEDS:
            try:
                xml_txt = self._fetch_text(feed_url)
                root = ET.fromstring(xml_txt)
                for item in root.findall(".//item")[:40]:
                    title = _strip_html(item.findtext("title") or "")
                    link = (item.findtext("link") or "").strip()
                    enc_txt = item.findtext("{http://purl.org/rss/1.0/modules/content/}encoded") or ""
                    desc_raw = enc_txt if len(enc_txt) > len(item.findtext("description") or "") else (item.findtext("description") or "")
                    desc = _strip_html(desc_raw)[:1400]
                    pub = _parse_rss_date(item.findtext("pubDate"))
                    if title and link:
                        out.append(
                            {
                                "title": title[:170],
                                "url": link,
                                "domain": extract_domain(link) or dom,
                                "published_at_utc": pub,
                                "snippet": desc or title[:260],
                                "retrieved_via": tag,
                            }
                        )
            except Exception as exc:
                logger.debug("Italian RSS feed %s skipped: %s", dom, exc)
        return out

    def _fetch_google_news_it(self, home_team: str, away_team: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []

        def _short_it(name: str) -> str:
            for pfx in (
                "Sir Susa Vim ",
                "Sir Safety ",
                "Cucine Lube ",
                "Gas Sales Bluenergy ",
                "Allianz ",
                "Rana ",
                "Valsa Group ",
                "Mint Vero Volley ",
                "Sonepar ",
                "MA Acqua S.Bernardo ",
                "Tinet ",
                "Yuasa Battery ",
            ):
                if name.startswith(pfx):
                    return name[len(pfx):].strip()
            return name.strip()

        h_s = _short_it(home_team)
        a_s = _short_it(away_team)
        queries = (
            (f'("{h_s}" OR "{a_s}") (SuperLega OR pallavolo OR volley) when:10d', 12),
            (
                f'("{h_s}" OR "{a_s}") (SuperLega OR pallavolo OR volley) (infortunio OR assenza OR forfait OR recupera OR rientra OR "Champions League" OR CEV OR formazione) when:10d',
                10,
            ),
        )
        seen_links = set()
        for q_raw, lim in queries:
            url = GOOGLE_NEWS_IT_RSS_TMPL.format(query=urllib.parse.quote(q_raw))
            try:
                xml_txt = self._fetch_text(url)
                root = ET.fromstring(xml_txt)
                for item in root.findall(".//item")[:lim]:
                    title = _strip_html(item.findtext("title") or "")
                    link = (item.findtext("link") or "").strip()
                    if not title or not link or link in seen_links:
                        continue
                    seen_links.add(link)
                    pub = _parse_rss_date(item.findtext("pubDate"))
                    src_el = item.find("source")
                    src_url = src_el.attrib.get("url", "") if src_el is not None else ""
                    src_dom = extract_domain(src_url) if src_url else extract_domain(link)
                    desc = _strip_html(item.findtext("description") or "")[:450]
                    out.append(
                        {
                            "title": title[:170],
                            "url": link,
                            "domain": src_dom or "news.google.com",
                            "published_at_utc": pub,
                            "snippet": desc or title,
                            "retrieved_via": "rss_google_news_it",
                        }
                    )
            except Exception as exc:
                logger.debug("Google News IT RSS fetch skipped: %s", exc)
        return out

    def _enrich_it_article(self, url: str, domain: str, *, max_chars: int = 2200) -> Tuple[str, Optional[str]]:
        if "news.google.com" in url or domain not in ("volleyball.it", "ivolleymagazine.it", "volleynews.it", "oasport.it", "legavolley.it"):
            return "", None
        try:
            html = self._fetch_text(url)
            real_pub: Optional[str] = None
            for pat in (
                r'"datePublished"\s*:\s*"([^"]+)"',
                r'property="article:published_time"\s+content="([^"]+)"',
                r'<time[^>]+datetime="([^"]+)"',
            ):
                m_dt = re.search(pat, html, re.I)
                if m_dt:
                    parsed_dt = parse_iso_utc(m_dt.group(1))
                    if parsed_dt is not None:
                        real_pub = parsed_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
                        break
            paras = re.findall(r"<p[^>]*>(.*?)</p>", html, flags=re.S | re.I)
            clean_p = [_strip_html(p) for p in paras]
            good = [p for p in clean_p if len(p) >= 55 and "cookie" not in p.lower() and "privacy" not in p.lower()]
            priority_p = [p for p in good if any(k in norm_ascii(p) for k in _HIGH_SIGNAL_KW)]
            lead_p = [p for p in good[:2] if p not in priority_p]
            rest_p = [p for p in good if p not in priority_p and p not in lead_p]
            return " ".join(priority_p + lead_p + rest_p)[:max_chars], real_pub
        except Exception:
            return "", None

    def collect_for_match(
        self,
        *,
        home_club_id: str,
        home_team: str,
        away_club_id: str,
        away_team: str,
        now_utc: Optional[datetime] = None,
        max_sources: int = 8,
        enrich_top: int = 5,
    ) -> List[AiSourceItem]:
        now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        if self._shared_pool is None:
            self._shared_pool = self._fetch_it_rss_feeds()

        candidates = list(self._shared_pool) + self._fetch_google_news_it(home_team, away_team)
        h_aliases = build_club_aliases(home_club_id, home_team)
        a_aliases = build_club_aliases(away_club_id, away_team)
        all_aliases = set(h_aliases + a_aliases)

        scored: List[Tuple[int, float, Dict[str, Any]]] = []
        seen_urls = set()
        for item in candidates:
            u = str(item.get("url") or "").strip()
            if not u or u in seen_urls:
                continue
            tier = classify_source_tier(u, domain_override=item.get("domain"))
            if tier == "banned":
                continue
            pub_dt = parse_iso_utc(item.get("published_at_utc"))
            if pub_dt is not None and (now - pub_dt) > timedelta(days=14):
                continue
            raw_text = f"{item.get('title', '')} {item.get('snippet', '')}"
            if _IT_WOMEN_NOISE_RE.search(raw_text) or _GARBAGE_ARTICLE_RE.search(raw_text):
                continue
            blob = norm_ascii(raw_text)
            hits = sum(1 for al in all_aliases if al in blob)
            if hits == 0:
                continue
            seen_urls.add(u)
            kw_bonus = 2 if any(k in blob for k in _HIGH_SIGNAL_KW) else 0
            tier_score = 3 if tier == "tier1" else 1
            age_hours = (now - pub_dt).total_seconds() / 3600.0 if pub_dt else 72.0
            scored.append((tier_score + kw_bonus + min(hits, 2), -age_hours, {**item, "source_tier": tier}))

        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        sources: List[AiSourceItem] = []
        enriched_count = 0
        for _, _, raw in scored[: max_sources + 3]:
            if len(sources) >= max_sources:
                break
            snippet = str(raw.get("snippet") or "")
            pub_iso = raw.get("published_at_utc")
            if enriched_count < enrich_top and raw["source_tier"] == "tier1" and "news.google.com" not in raw["url"]:
                lead, real_pub = self._enrich_it_article(raw["url"], raw["domain"])
                if real_pub:
                    pub_iso = real_pub
                    real_dt = parse_iso_utc(real_pub)
                    if real_dt is not None and (now - real_dt) > timedelta(days=14):
                        continue
                if lead:
                    snippet = lead
                    enriched_count += 1
            sources.append(
                AiSourceItem(
                    id=f"S{len(sources) + 1}",
                    title=str(raw["title"])[:175],
                    url=str(raw["url"])[:495],
                    domain=str(raw["domain"])[:115],
                    published_at_utc=pub_iso,
                    source_tier=raw["source_tier"],
                    retrieved_via=str(raw.get("retrieved_via", "rss")),
                    snippet=snippet[:2350],
                )
            )
        return sources


def _build_deterministic_polish_narrative(
    *,
    home_team: str,
    away_team: str,
    raw_1c: Dict[str, Any],
    ai_1c: Dict[str, Any],
    factors_accepted: List[Dict[str, Any]],
    sources: List[AiSourceItem],
    home_profile: Optional[Dict[str, Any]] = None,
    away_profile: Optional[Dict[str, Any]] = None,
    h2h: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """Generate a crisp, 100% 1C-grounded Polish match preview (used as fallback or Narrative Guard replacement)."""
    p_h = float(ai_1c.get("p_home", raw_1c.get("p_home", 0.5)))
    p_a = 1.0 - p_h
    p_raw = float(raw_1c.get("p_home", p_h))
    delta_pp = (p_h - p_raw) * 100.0
    fav_team = home_team if p_h >= 0.5 else away_team
    dog_team = away_team if p_h >= 0.5 else home_team
    fav_p = max(p_h, p_a) * 100.0
    top_ex = str(ai_1c.get("top_exact_score") or raw_1c.get("top_exact_score") or "3:1")
    p3 = float(ai_1c.get("p_3sets", raw_1c.get("p_3sets", 0.35))) * 100.0
    p45 = (float(ai_1c.get("p_4sets", raw_1c.get("p_4sets", 0.38))) + float(ai_1c.get("p_5sets", raw_1c.get("p_5sets", 0.27)))) * 100.0
    tp_med = float((ai_1c.get("tp") or raw_1c.get("tp") or {}).get("median", 182.0))

    if abs(delta_pp) >= 2.0 and factors_accepted:
        headline = (
            f"Korekta AI ({delta_pp:+.1f} pp dla gospodarzy): "
            f"{fav_team} faworytem ({fav_p:.1f}%), typ {top_ex}."
        )
    elif fav_p >= 72.0:
        headline = f"Wyraźna przewaga {fav_team} ({fav_p:.1f}%) — model 1C faworyzuje {top_ex}."
    elif fav_p >= 58.0:
        headline = f"{fav_team} lekkim faworytem ({fav_p:.1f}%), ale zapowiada się walka na dystansie."
    else:
        headline = f"Bardzo wyrównane starcie (faworyt {fav_team} {fav_p:.1f}%) — realny scenariusz 4–5 setów."

    if p3 >= 44.0:
        flow = (
            f"Matematyka 1C wskazuje, że {fav_team} ma wyraźną przewagę i dużą szansę na zamknięcie meczu "
            f"w 3 setach ({p3:.0f}%), przy najczęściej prognozowanym wyniku {top_ex}. "
            f"Mediana sumy punktów wynosi ok. {tp_med:.0f} pkt — {dog_team} potrzebuje ryzykownej zagrywki, by urwać seta."
        )
    else:
        top_clause = (
            f"choć pojedynczym najbardziej prawdopodobnym dokładnym wynikiem pozostaje {top_ex}"
            if top_ex in ("3:0", "0:3")
            else f"ze wskazaniem na wynik {top_ex}"
        )
        flow = (
            f"Rozkład setowy faworyzuje pojedynek na dystansie 4–5 partii ({p45:.0f}% szans na min. 4 sety), "
            f"{top_clause}, przy medianie ok. {tp_med:.0f} małych punktów. "
            f"{fav_team} ma przewagę jakościową, ale {dog_team} ma narzędzia, by mocno postawić się w tym starciu."
        )

    h_rank = (home_profile or {}).get("rank")
    a_rank = (away_profile or {}).get("rank")
    h_form = "".join((home_profile or {}).get("form") or [])
    a_form = "".join((away_profile or {}).get("form") or [])
    rank_part = (
        f"W rankingu Glicko-2 gospodarze zajmują #{h_rank} (forma: {h_form or '—'}), "
        f"a goście #{a_rank} (forma: {a_form or '—'}). "
        if (h_rank and a_rank)
        else ""
    )
    h2h_part = ""
    if h2h and int(h2h.get("total", 0)) > 0:
        h2h_part = f"Bilans bezpośredni H2H to {h2h.get('home_wins', 0)}:{h2h.get('away_wins', 0)} dla gospodarzy. "

    if factors_accepted:
        f_txt = "; ".join(f["label_pl"] for f in factors_accepted[:3])
        reason = (
            f"{rank_part}{h2h_part}Zweryfikowane doniesienia medialne ({f_txt}) korygują surową matematykę 1C "
            f"z {p_raw * 100.0:.1f}% do {p_h * 100.0:.1f}% dla gospodarzy przy pełnej spójności wszystkich rynków."
        )
    else:
        src_note = (
            f"Przegląd {len(sources)} aktualnych publikacji z polskich mediów siatkarskich nie wykazał "
            "potwierdzonych nowych absencji ani czynników pozaligowych wymagających korekty."
            if sources
            else "Brak nowych potwierdzonych doniesień kadrowych wymagających korekty względem bazy."
        )
        reason = f"{rank_part}{h2h_part}{src_note} Obowiązuje czysta prognoza matematyczna 1C ({p_h * 100.0:.1f}% dla gospodarzy)."

    watch = (
        "Przed pierwszym gwizdkiem warto sprawdzić oficjalny protokół wyjściowych szóstek na 30 min przed startem."
    )
    return {
        "headline_pl": headline[:178],
        "match_flow_pl": flow[:595],
        "reasoning_pl": reason[:645],
        "watch_before_whistle_pl": watch[:235],
    }


def _extract_json_from_text(raw_text: str) -> Dict[str, Any]:
    s = str(raw_text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        s = s[start : end + 1]
    return json.loads(s)


def _build_gemini_safe_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    """
    Stage-11 BUG AI-2 fix: inline Pydantic `$defs`/`$ref` and simplify `anyOf: [T, {"type":"null"}]`
    so `gemini-4-hydrogen` structured JSON output avoids HTTP 500 InternalServerError.
    """
    defs = dict(schema.get("$defs") or {})

    def _resolve(node: Any) -> Any:
        if isinstance(node, list):
            return [_resolve(x) for x in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            ref_name = str(node["$ref"]).split("/")[-1]
            target = defs.get(ref_name)
            if isinstance(target, dict):
                merged = {**target, **{k: v for k, v in node.items() if k != "$ref"}}
                return _resolve(merged)
        if "anyOf" in node and isinstance(node["anyOf"], list):
            non_null = [x for x in node["anyOf"] if not (isinstance(x, dict) and x.get("type") == "null")]
            if non_null:
                chosen = dict(non_null[0])
                for k, v in node.items():
                    if k not in ("anyOf", "default", "title"):
                        chosen.setdefault(k, v)
                return _resolve(chosen)
        out: Dict[str, Any] = {}
        for k, v in node.items():
            if k in ("$defs", "title", "default"):
                continue
            out[k] = _resolve(v)
        return out

    return _resolve(schema)


def _call_gemini_interactions(
    *,
    api_key: str,
    model: str,
    system_instruction: str,
    prompt: str,
    response_schema: Optional[Dict[str, Any]] = None,
    use_google_search: bool = False,
    timeout: float = 45.0,
) -> Tuple[str, List[Dict[str, str]]]:
    """
    Call Gemini v1 Interactions API via `google-genai` SDK if available, else via direct `httpx` REST.
    Uses flat Gemini-safe JSON schema + `thinking_level="low"` + 1 retry on transient 5xx/429.
    Returns `(output_text, grounded_web_citations)`.
    """
    citations: List[Dict[str, str]] = []
    flat_schema = _build_gemini_safe_schema(response_schema) if response_schema is not None else None

    # Path A: Official google-genai >= 3.8.0 SDK (Interactions API on stable v1)
    try:
        from google import genai  # type: ignore

        client = genai.Client(api_key=api_key)
        kwargs: Dict[str, Any] = {
            "model": model,
            "input": prompt,
            "system_instruction": system_instruction,
            "store": False,
        }
        if "gemini-4" in model:
            kwargs["generation_config"] = {"thinking_level": "low"}
        if use_google_search:
            kwargs["tools"] = [{"type": "google_search"}]
        if flat_schema is not None and not use_google_search:
            kwargs["response_format"] = {
                "type": "text",
                "mime_type": "application/json",
                "schema": flat_schema,
            }
        last_exc: Optional[Exception] = None
        interaction = None
        for attempt in range(2):
            try:
                interaction = client.interactions.create(**kwargs)
                break
            except Exception as exc:
                last_exc = exc
                if attempt == 0 and any(tok in type(exc).__name__.lower() for tok in ("internal", "rate", "timeout", "unavailable", "server")):
                    time.sleep(1.2)
                    continue
                raise
        if interaction is None and last_exc is not None:
            raise last_exc
        text = str(getattr(interaction, "output_text", "") or "")
        for step in getattr(interaction, "steps", None) or []:
            st_type = getattr(step, "type", "") or (step.get("type") if isinstance(step, dict) else "")
            if st_type == "google_search_result":
                res_items = getattr(step, "result", None) or (step.get("result") if isinstance(step, dict) else [])
                if isinstance(res_items, list):
                    for it in res_items:
                        u = getattr(it, "url", None) or (it.get("url") if isinstance(it, dict) else None)
                        t = getattr(it, "title", None) or (it.get("title") if isinstance(it, dict) else "")
                        if u:
                            citations.append({"url": str(u), "title": str(t or u)})
            if st_type == "model_output":
                contents = getattr(step, "content", None) or (step.get("content") if isinstance(step, dict) else [])
                for c in contents or []:
                    anns = getattr(c, "annotations", None) or (c.get("annotations") if isinstance(c, dict) else [])
                    for ann in anns or []:
                        u = getattr(ann, "url", None) or (ann.get("url") if isinstance(ann, dict) else None)
                        t = getattr(ann, "title", None) or (ann.get("title") if isinstance(ann, dict) else "")
                        if u:
                            citations.append({"url": str(u), "title": str(t or u)})
        return text, citations
    except ImportError:
        pass

    # Path B: Lightweight zero-extra-dependency httpx REST call to Gemini v1 Interactions API
    payload: Dict[str, Any] = {
        "model": model,
        "input": prompt,
        "system_instruction": system_instruction,
        "store": False,
    }
    if "gemini-4" in model:
        payload["generation_config"] = {"thinking_level": "low"}
    if use_google_search:
        payload["tools"] = [{"type": "google_search"}]
    if flat_schema is not None and not use_google_search:
        payload["response_format"] = {
            "type": "text",
            "mime_type": "application/json",
            "schema": flat_schema,
        }

    with httpx.Client(timeout=timeout) as client:
        resp = None
        for attempt in range(2):
            resp = client.post(
                "https://generativelanguage.googleapis.com/v1/interactions",
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                json=payload,
            )
            if resp.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                time.sleep(1.2)
                continue
            resp.raise_for_status()
            break
        assert resp is not None
        data = resp.json()

    text_parts: List[str] = []
    for step in data.get("steps") or []:
        st_type = step.get("type")
        if st_type == "google_search_result":
            for it in step.get("result") or []:
                if isinstance(it, dict) and it.get("url"):
                    citations.append({"url": str(it["url"]), "title": str(it.get("title") or it["url"])})
        elif st_type == "model_output":
            for c in step.get("content") or []:
                if isinstance(c, dict) and c.get("type") == "text" and c.get("text"):
                    text_parts.append(str(c["text"]))
                for ann in (c.get("annotations") or []) if isinstance(c, dict) else []:
                    if isinstance(ann, dict) and ann.get("url"):
                        citations.append({"url": str(ann["url"]), "title": str(ann.get("title") or ann["url"])})

    return "".join(text_parts), citations


def _verify_factor_with_gemini_decision_1(
    *,
    api_key: str,
    factor: AiExtractedFactor,
    evidence_text: str,
    target_team: str,
    today_iso: str,
    league_id: str = "PL_M",
    timeout: float = 12.0,
) -> Tuple[bool, str]:
    """
    100% FREE `gemini-decision-1` (v1beta Decisions API, 0 output tokens) 4-question `noul`
    anti-hallucination gate. Fail-open on network/API errors so free pipeline never stalls.
    """
    if not api_key or not evidence_text.strip():
        return True, "skip"
    lg_name = "Italian SuperLega" if league_id == "IT_M" else "PlusLiga"
    doc = (
        f"TODAY: {today_iso} ({lg_name} 2026-27)\n"
        f"PROPOSED FACTOR: category={factor.category}, team={target_team}, "
        f"player={factor.player_name or 'N/A'}, status={factor.confirmation_status}, "
        f"quote={factor.evidence_quote}\n"
        f"EVIDENCE:\n{evidence_text[:2400]}"
    )
    questions = {
        "is_current_season": {
            "type": "noul",
            "instructions": "Does the evidence clearly refer to the current 2026-27 season (not 2024-25 or 2025-26)?",
        },
        "is_confirmed_fact": {
            "type": "noul",
            "instructions": "Does the evidence confirm a concrete pre-match absence/event rather than vague speculation or rumor?",
        },
        "matches_target_team": {
            "type": "noul",
            "instructions": f"Does the evidence directly apply to {target_team} (men's {lg_name}, not another club or women's team)?",
        },
        "is_new_non_form": {
            "type": "noul",
            "instructions": "Is this a fresh non-standings factor (new injury, return, CEV fatigue, venue, rotation) rather than general league form/table?",
        },
    }

    answers: Dict[str, Tuple[float, float]] = {}
    try:
        from google import genai  # type: ignore

        client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
        res = client.decisions.create(
            model=DEFAULT_DECISION_MODEL,
            input=doc,
            questions=questions,
        )
        for qk, ans in (getattr(res, "answers", None) or {}).items():
            p_yes = getattr(ans, "noul", None)
            conf = getattr(ans, "confidence", 0.0)
            if p_yes is not None:
                answers[str(qk)] = (float(p_yes), float(conf or 0.0))
    except Exception:
        # REST v1beta fallback (0 extra deps)
        try:
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(
                    "https://generativelanguage.googleapis.com/v1beta/decisions",
                    headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                    json={"model": DEFAULT_DECISION_MODEL, "input": doc, "questions": questions},
                )
                resp.raise_for_status()
                raw_ans = resp.json().get("answers") or {}
                for qk, ans in raw_ans.items():
                    if isinstance(ans, dict) and ans.get("noul") is not None:
                        answers[str(qk)] = (float(ans["noul"]), float(ans.get("confidence", 0.0)))
        except Exception:
            return True, "decision_api_unavailable_fail_open"

    for qk, (p_yes, conf) in answers.items():
        if p_yes < 0.45 and conf >= 0.65:
            return False, f"REJECT_DECISION_API_{qk.upper()}(p={p_yes:.2f})"
    return True, "verified"


def _build_extraction_prompts(
    *,
    match_detail: Dict[str, Any],
    sources: Sequence[AiSourceItem],
    today_iso: str,
    research_notes: str = "",
    roster_context: str = "",
    deterministic_context: str = "",
    recap_memory: str = "",
    league_id: str = "PL_M",
) -> Tuple[str, str]:
    league_label = "włoska SuperLega 2026-27" if league_id == "IT_M" else "PlusLiga 2026-27"
    system_instruction = (
        f"Jesteś elitarnym analitykiem ilościowym siatkówki ({league_label}) współpracującym ze skalibrowanym "
        "silnikiem matematycznym Stage-11 (rdzeń 1C Glicko-2 + 6-silnikowy konsensus: GlobalRidge, Vortex, Hodge, Bio, CrossLeague). "
        "Twoim zadaniem NIE JEST zgadywanie procentów ani ręczne ustalanie korekty — zwracasz WYŁĄCZNIE zweryfikowane fakty "
        "spoza bazy ligowej oraz krótki, rzeczowy opis przebiegu meczu po polsku.\n"
        "TWARDE ZASADY ANTY-HALUCYNACYJNE:\n"
        f"1. Dzisiejsza data: {today_iso} (sezon {league_label}). IGNORUJ stare artykuły z 2024/2025 lub sezonu 2025-26!\n"
        "2. ZAKAZ double-countingu: forma ligowa, serie zwycięstw/porażek, tabela, H2H, normalna przewaga własnej hali, "
        "Pamięć Recapów oraz stare kontuzje (>=3 mecze pauzy) są JUŻ w modelach — nie zwracaj ich jako czynników korekty!\n"
        "3. Zwracaj czynniki WYŁĄCZNIE gdy wynikają wprost z dostarczonych źródeł [S1..Sn]. W polu `source_ids` "
        "wolno używać TYLKO identyfikatorów z listy źródeł. Gdy brak istotnych newsów (kontuzje, choroby, zmęczenie CEV/Puchar, "
        "rotacja, zmiana hali/trenera, świeży transfer) — zwróć pustą listę `factors: []`! Brak sensacji to dobra analiza.\n"
        "4. Gdy silniki konsensusu są podzielone (`split vote`) lub wykryto wysokie ryzyko błędu (`minefield`), "
        "wyjaśnij krótko w `reasoning_pl` i `watch_before_whistle_pl`, skąd wynika niepewność i na co patrzeć przed pierwszym gwizdkiem.\n"
        "5. NIE wymyślaj liczb sprzecznych z podanym snapshotem 1C (również w `watch_before_whistle_pl`). Odpowiadaj zawsze po polsku."
    )

    h_prof = match_detail.get("home_profile") or {}
    a_prof = match_detail.get("away_profile") or {}
    h2h = match_detail.get("h2h") or {}
    tp = match_detail.get("tp") or {}
    s9 = match_detail.get("stage9_consensus") or {}
    cg = match_detail.get("context_guards") or {}

    src_lines = []
    for s in sources:
        src_lines.append(
            f"[{s.id}] ({s.domain}, tier={s.source_tier}, data={s.published_at_utc or 'brak'}) "
            f"{s.title} | {s.snippet}"
        )
    sources_block = "\n".join(src_lines) if src_lines else "(Brak świeżych artykułów w źródłach RSS dla tych drużyn.)"

    # Stage-11: Fuse 6-engine consensus + split-vote signal + context guards + live box_stats into AI prompt
    s9_lines: List[str] = []
    if s9:
        p_hyb = float(s9.get("p_hybrid_home", match_detail.get("p_home", 0.5)))
        v_h = int(s9.get("votes_home", 0))
        tot_e = int(s9.get("total_engines", 5))
        ag = str(s9.get("agreement") or "")
        rp = s9.get("risk_profile") or {}
        s9_lines.append(
            f"- Hybryda Stage-11: Gospodarz {p_hyb*100:.1f}% ({v_h}/{tot_e} silników za gosp., zgoda={ag})"
        )
        eng_parts = []
        for ek, lbl in (
            ("global_ridge", "Ridge"),
            ("vortex", "Vortex"),
            ("hodge", "Hodge"),
            ("biologistic", "Bio"),
            ("cross_league", "Cross"),
        ):
            sub = s9.get(ek) or {}
            if sub.get("p_home") is not None:
                eng_parts.append(f"{lbl}={float(sub['p_home'])*100:.0f}%")
        if eng_parts:
            s9_lines.append(f"- Rozkład silników: {', '.join(eng_parts)}")
        if rp:
            s9_lines.append(
                f"- Profil ryzyka (Minefield v2): {rp.get('label_pl', rp.get('tier'))} "
                f"(score={rp.get('error_risk_score')}%, rozrzut={rp.get('engine_std_pp', 0)} pp) "
                f"| powody: {'; '.join(rp.get('reasons_pl') or []) or 'brak'}"
            )
        if ag == "divergence":
            s9_lines.append(
                "- UWAGA SPLIT-VOTE: silniki są podzielone (historycznie skuteczność 1C spada tu z 75.7% do 35.7%!) — "
                "zwróć szczególną uwagę na kontuzje, zmęczenie i dopasowanie stylów."
            )

    box_lines: List[str] = []
    for side_lbl, prof in (("Gospodarz", h_prof), ("Gość", a_prof)):
        bs = prof.get("box_stats") or {}
        if bs:
            box_lines.append(
                f"- {side_lbl} boxscore: atak {bs.get('att_perf_pct', '?')}%, przyj.poz {bs.get('rec_pos_pct', '?')}%, "
                f"asy/set {bs.get('aces_per_set', '?')}, bloki/set {bs.get('blk_per_set', '?')}"
            )

    cg_flags = []
    if cg:
        if cg.get("favorite_trap_risk"):
            cg_flags.append(f"pułapka faworyta ({cg.get('favorite_trap_risk')})")
        if cg.get("sandwich_risk"):
            cg_flags.append(f"efekt kanapki CEV ({cg.get('sandwich_risk')})")
        for mf in (cg.get("motivation_flags") or [])[:3]:
            cg_flags.append(str(mf))

    base_1c_p = (
        float(s9["p_1c_home"])
        if isinstance(s9, dict) and s9.get("p_1c_home") is not None
        else float(match_detail.get("raw_1c_p_home", match_detail["p_home"]))
    )
    prompt = (
        f"LIGA: {league_label}\n"
        f"MECZ: {match_detail['home_team']} (GOSPODARZ) vs {match_detail['away_team']} (GOŚĆ)\n"
        f"DATA: {match_detail['date']} {match_detail.get('time') or '(brak godz.)'} | ID: {match_detail['match_id']}\n\n"
        f"PROGNOZA GŁÓWNA ({match_detail.get('model_mode', 'v9_Champion_1C')} — 100% koherentna 1C):\n"
        f"- Szanse 1/2 (konsensus główny): Gospodarz {match_detail['p_home']*100:.1f}% (fair {match_detail['fair_odds_home']}) vs "
        f"Gość {match_detail['p_away']*100:.1f}% (fair {match_detail['fair_odds_away']}) "
        f"[bazowy Glicko-2 1C solo: {base_1c_p*100:.1f}% vs {(1.0-base_1c_p)*100:.1f}%]\n"
        f"- Najbardziej prawdopodobny wynik: {match_detail['top_exact_score']} ({match_detail['top_exact_prob']*100:.1f}%)\n"
        f"- Rozkład setów: 3 sety {match_detail['p_3sets']*100:.0f}% | 4 sety {match_detail['p_4sets']*100:.0f}% | 5 setów {match_detail['p_5sets']*100:.0f}%\n"
        f"- Suma punktów (mediana / IQR): {tp.get('median')} pkt ({tp.get('iqr_low')}–{tp.get('iqr_high')})\n"
        f"- Ranking Glicko-2: Gospodarz #{h_prof.get('rank')} ({match_detail['home_rating']}, forma {''.join(h_prof.get('form') or [])}, dom {h_prof.get('home_record')}) | "
        f"Gość #{a_prof.get('rank')} ({match_detail['away_rating']}, forma {''.join(a_prof.get('form') or [])}, wyjazd {a_prof.get('away_record')})\n"
        f"- H2H: {h2h.get('home_wins', 0)}:{h2h.get('away_wins', 0)} (łącznie {h2h.get('total', 0)} meczów)\n"
    )
    if s9_lines:
        prompt += "\nKONSENSUS 6 SILNIKÓW STAGE-11:\n" + "\n".join(s9_lines) + "\n"
    if box_lines:
        prompt += "\nSTATYSTYKI TAKTYCZNE (LIVE BOXSCORE):\n" + "\n".join(box_lines) + "\n"
    if cg_flags:
        prompt += "\nSTRAŻNICY KONTEKSTU:\n- " + "; ".join(cg_flags) + "\n"
    if recap_memory:
        prompt += (
            "\nPAMIĘĆ RECAPÓW POMECZOWYCH (TYLKO do narracji i oceny wariancji — NIE zwracaj jako czynników korekty w `factors`!):\n"
            f"{recap_memory[:700]}\n"
        )
    prompt += f"\nZAMKNIĘTY REJESTR ZWERYFIKOWANYCH ŹRÓDEŁ (cytuj wyłącznie ID S1..Sn):\n{sources_block}\n"
    if roster_context:
        prompt += f"\nKADRY LIVE 2026-27 (pomoc w weryfikacji nazwisk i ról):\n{roster_context[:900]}\n"
    if deterministic_context:
        prompt += (
            "\nZWERYFIKOWANE FAKTY DETERMINISTYCZNE (protokół meczowy / kalendarz CEV-PP — "
            "już ujęte przez silnik quant, opisz je w narracji BEZ ponownego dublowania w `factors`):\n"
            f"{deterministic_context[:800]}\n"
        )
    if research_notes:
        prompt += f"\nDODATKOWE NOTATKI Z WYSZUKIWARKI:\n{research_notes[:1800]}\n"
    prompt += "\nZwróć wyłącznie poprawny JSON zgodny ze schematem `AiLlmExtractionPayload`."
    return system_instruction, prompt


def _build_devils_advocate_prompts(
    *,
    match_detail: Dict[str, Any],
    pass1_payload: AiLlmExtractionPayload,
    sources: Sequence[AiSourceItem],
    today_iso: str,
    league_id: str = "PL_M",
) -> Tuple[str, str]:
    """Pass 2 (Adwokat Diabła): adversarial self-audit on minefield / split-vote / shifted matches."""
    league_label = "włoska SuperLega 2026-27" if league_id == "IT_M" else "PlusLiga 2026-27"
    sys_inst = (
        f"Jesteś niezależnym recenzentem (Adwokat Diabła) w systemie predykcyjnym siatkówki ({league_label}, dziś {today_iso}). "
        "Sprawdź wstępną ekstrakcję Pass 1 pod kątem 3 pułapek:\n"
        "1. Czy któryś czynnik z `factors` jest stary (sezon 2024/25 lub 2025/26), niepotwierdzony, albo dubluje formę/tabelę/H2H z Glicko-2? Jeśli tak — USUŃ go.\n"
        "2. Czy w źródłach [S1..Sn] pominięto kluczową, potwierdzoną absencję/uraz lub zmęczenie CEV z ostatnich dni? Jeśli tak — DODAJ ją wyłącznie z poprawnym `source_ids`.\n"
        "3. Zaostrz `reasoning_pl` i `watch_before_whistle_pl` tak, by jasno pokazać największe ryzyko dla faworyta i (jeśli występuje) rozjazd silników.\n"
        "Zwróć finalny, poprawiony JSON `AiLlmExtractionPayload` po polsku bez zmyślania liczb."
    )
    s9 = match_detail.get("stage9_consensus") or {}
    s9_summary = ""
    if s9:
        rp = s9.get("risk_profile") or {}
        engs = ", ".join(
            f"{lbl}={float((s9.get(ek) or {})['p_home'])*100:.0f}%"
            for ek, lbl in (("global_ridge", "Ridge"), ("vortex", "Vortex"), ("hodge", "Hodge"), ("biologistic", "Bio"), ("cross_league", "Cross"))
            if (s9.get(ek) or {}).get("p_home") is not None
        )
        s9_summary = (
            f"KONSENSUS v9.0: Gosp. {float(s9.get('p_hybrid_home', match_detail['p_home']))*100:.1f}% "
            f"({s9.get('votes_home', 0)}/{s9.get('total_engines', 6)} za gosp., zgoda={s9.get('agreement')}) | "
            f"Ryzyko={rp.get('label_pl', rp.get('tier', ''))} ({rp.get('error_risk_score', 0)}%) | Silniki: {engs}\n"
        )
    src_compact = "\n".join(f"[{s.id}] ({s.domain}, {s.published_at_utc or 'brak'}) {s.title} | {s.snippet[:1800]}" for s in sources[:6])
    prompt = (
        f"MECZ: {match_detail['home_team']} vs {match_detail['away_team']} ({match_detail['date']})\n"
        f"PROGNOZA v9.0 (1C): Gosp. {match_detail['p_home']*100:.1f}% vs Gość {match_detail['p_away']*100:.1f}%\n"
        f"{s9_summary}\n"
        f"WSTĘPNA EKSTRAKCJA PASS 1:\n{json.dumps(pass1_payload.model_dump(), ensure_ascii=False)[:2400]}\n\n"
        f"ŹRÓDŁA [S1..Sn]:\n{src_compact or '(brak)'}\n\n"
        "Zwróć zweryfikowany JSON `AiLlmExtractionPayload`."
    )
    return sys_inst, prompt


class MatchAiAnalyzer:
    """Orchestrates 0-PLN Polish news collection, Gemini Free Tier extraction, guardrails & 1C projection."""

    def __init__(
        self,
        *,
        news_collector: Optional[Any] = None,
        llm_caller: Optional[Callable[..., Tuple[str, List[Dict[str, str]]]]] = None,
        api_key: Optional[str] = None,
        primary_model: Optional[str] = None,
        fast_model: Optional[str] = None,
        league_id: str = "PL_M",
    ) -> None:
        self.league_id = str(league_id or "PL_M")
        if news_collector is not None:
            self.news_collector = news_collector
        elif self.league_id == "IT_M":
            self.news_collector = ItalianVolleyballNewsCollector()
        else:
            self.news_collector = PolishVolleyballNewsCollector()
        self.llm_caller = llm_caller or _call_gemini_interactions
        self.api_key = (
            api_key
            if api_key is not None
            else (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
        )
        self.primary_model = (primary_model or os.environ.get("GEMINI_MODEL") or DEFAULT_PRIMARY_MODEL).strip()
        self.fast_model = (fast_model or os.environ.get("GEMINI_FAST_MODEL") or DEFAULT_FAST_MODEL).strip()

    def analyze_match(
        self,
        *,
        row: pd.Series,
        match_detail: Dict[str, Any],
        set_model: Any,
        tp_model: Any,
        mode: str = "auto",
        ai_lambda: float = 1.0,
        ai_lambda_hard: Optional[float] = None,
        ai_lambda_soft: Optional[float] = None,
        now_utc: Optional[datetime] = None,
        pre_fetched_sources: Optional[List[AiSourceItem]] = None,
        deterministic_factors: Optional[List[AiExtractedFactor]] = None,
        deterministic_sources: Optional[List[AiSourceItem]] = None,
        roster_context: str = "",
        deterministic_context: str = "",
        recap_memory: str = "",
        use_decision_gate: bool = False,
        enable_two_pass_reasoning: bool = True,
    ) -> AiMatchInsightRecord:
        now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        today_iso = now.strftime("%Y-%m-%d")

        match_id = str(row["match_id"])
        home_cid = str(row["home_club_id"])
        away_cid = str(row["away_club_id"])
        home_team = str(row["home_team"])
        away_team = str(row["away_team"])
        match_date = str(row["date"])
        time_raw = row.get("time", "")
        match_time = "" if pd.isna(time_raw) or str(time_raw).lower() == "nan" else str(time_raw).strip()
        # Anchor AI on unified v9.0 Champion probability when match_detail carries it
        row_anchor = row.copy()
        det_p_home = match_detail.get("p_home")
        if det_p_home is not None and abs(float(det_p_home) - float(row["p_home"])) > 1e-4:
            row_anchor["p_home"] = float(det_p_home)
            row_anchor["p_away"] = 1.0 - float(det_p_home)
        base_p_home = float(row_anchor["p_home"])

        raw_1c = serialize_compact_1c_snapshot(row_anchor.to_dict(), base_p_home=base_p_home)

        # 1. Collect 100% FREE Polish volleyball sources
        sources = (
            list(pre_fetched_sources)
            if pre_fetched_sources is not None
            else self.news_collector.collect_for_match(
                home_club_id=home_cid,
                home_team=home_team,
                away_club_id=away_cid,
                away_team=away_team,
                now_utc=now,
            )
        )
        sources_by_id: Dict[str, AiSourceItem] = {s.id: s for s in sources}
        if deterministic_sources:
            for ds in deterministic_sources:
                if ds.id not in sources_by_id:
                    sources.append(ds)
                    sources_by_id[ds.id] = ds

        want_search = (
            mode == "hybrid"
            or (mode == "auto" and os.environ.get("AI_ENABLE_GOOGLE_SEARCH", "0") == "1")
        )
        grounding_mode = "deterministic_free_rss"
        model_used = "deterministic_1c_fallback"
        llm_payload: Optional[AiLlmExtractionPayload] = None
        extra_warnings: List[str] = []

        # 2. Call Gemini Free Tier (or Hybrid if explicitly enabled), with automatic 429/error fallback
        if self.api_key:
            research_notes = ""
            if want_search:
                try:
                    lg_disp = "włoskiej SuperLegi" if self.league_id == "IT_M" else "PlusLigi"
                    lang_src = "włoskie lub polskie" if self.league_id == "IT_M" else "polskie"
                    cup_lbl = "CEV / Coppa Italia" if self.league_id == "IT_M" else "CEV / Pucharu Polski"
                    r_sys = (
                        f"Dzisiejsza data: {today_iso} (sezon {lg_disp} 2026-27). Wyszukaj wyłącznie świeże "
                        f"(ostatnie 10 dni) {lang_src} informacje przedmeczowe: kontuzje, choroby, powroty do składu, "
                        f"zmęczenie meczami {cup_lbl}, rotację lub zmianę hali. Ignoruj stare sezony 2024/2025."
                    )
                    r_prompt = f"Sprawdź najnowsze doniesienia przed meczem {lg_disp}: {home_team} vs {away_team} ({match_date})."
                    r_text, web_cits = self.llm_caller(
                        api_key=self.api_key,
                        model=self.primary_model,
                        system_instruction=r_sys,
                        prompt=r_prompt,
                        response_schema=None,
                        use_google_search=True,
                    )
                    research_notes = r_text
                    grounding_mode = "hybrid_google_search"
                    existing_urls = {s.url for s in sources}
                    for cit in web_cits[:5]:
                        u = cit.get("url", "").strip()
                        if not u or u in existing_urls:
                            continue
                        dom = extract_domain(u)
                        tier = classify_source_tier(u, domain_override=dom)
                        if tier == "banned":
                            continue
                        sid = f"S{len(sources) + 1}"
                        item = AiSourceItem(
                            id=sid,
                            title=str(cit.get("title") or dom)[:170],
                            url=u[:495],
                            domain=dom[:115],
                            published_at_utc=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                            source_tier=tier,
                            retrieved_via="google_search",
                            snippet=str(cit.get("title") or "")[:300],
                        )
                        sources.append(item)
                        sources_by_id[sid] = item
                        existing_urls.add(u)
                except Exception as exc:
                    extra_warnings.append(f"GOOGLE_SEARCH_FALLBACK_FREE_RSS: {type(exc).__name__}")
                    grounding_mode = "free_rss_gemini"

            sys_inst, prompt = _build_extraction_prompts(
                match_detail=match_detail,
                sources=sources,
                today_iso=today_iso,
                research_notes=research_notes,
                roster_context=roster_context,
                deterministic_context=deterministic_context,
                recap_memory=recap_memory,
                league_id=self.league_id,
            )
            schema = AiLlmExtractionPayload.model_json_schema()
            reasoning_passes = 1

            cand_order = [self.fast_model, self.primary_model] if want_search else [self.primary_model, self.fast_model]
            candidate_models = list(dict.fromkeys(cand_order))
            for candidate_model in candidate_models:
                try:
                    raw_out, _ = self.llm_caller(
                        api_key=self.api_key,
                        model=candidate_model,
                        system_instruction=sys_inst,
                        prompt=prompt,
                        response_schema=schema,
                        use_google_search=False,
                    )
                    parsed_dict = _extract_json_from_text(raw_out)
                    llm_payload = AiLlmExtractionPayload.model_validate(parsed_dict)
                    model_used = candidate_model
                    if grounding_mode == "deterministic_free_rss":
                        grounding_mode = "free_rss_gemini"
                    break
                except Exception as exc:
                    logger.warning("Gemini extraction failed on %s: %s", candidate_model, exc)
                    extra_warnings.append(f"LLM_FALLBACK({candidate_model}): {type(exc).__name__}")
                    continue

            # Stage-12 Pass 2 (Adwokat Diabła): run adversarial challenge on high-leverage matches with evidence
            s9_ctx = match_detail.get("stage9_consensus") or {}
            rp_ctx = s9_ctx.get("risk_profile") or {}
            has_evidence_or_factors = bool(sources) or (llm_payload is not None and len(llm_payload.factors) >= 1)
            is_high_leverage = (
                bool(rp_ctx.get("is_minefield"))
                or str(s9_ctx.get("agreement") or "") == "divergence"
                or (llm_payload is not None and len(llm_payload.factors) >= 1)
            )
            if enable_two_pass_reasoning and llm_payload is not None and is_high_leverage and has_evidence_or_factors:
                try:
                    da_sys, da_prompt = _build_devils_advocate_prompts(
                        match_detail=match_detail,
                        pass1_payload=llm_payload,
                        sources=sources,
                        today_iso=today_iso,
                        league_id=self.league_id,
                    )
                    raw_da, _ = self.llm_caller(
                        api_key=self.api_key,
                        model=self.primary_model,
                        system_instruction=da_sys,
                        prompt=da_prompt,
                        response_schema=schema,
                        use_google_search=False,
                    )
                    da_payload = AiLlmExtractionPayload.model_validate(_extract_json_from_text(raw_da))
                    llm_payload = da_payload
                    reasoning_passes = 2
                except Exception as exc:
                    logger.debug("Pass-2 Devil's Advocate skipped (kept Pass-1): %s", exc)
        else:
            reasoning_passes = 0

        # 3. Merge deterministic pre-whistle/CEV factors + optional FREE gemini-decision-1 verification gate
        llm_factors: List[AiExtractedFactor] = list(llm_payload.factors) if llm_payload else []
        det_factors: List[AiExtractedFactor] = list(deterministic_factors or [])
        det_keys = {(f.side, f.category) for f in det_factors}

        verified_llm_factors: List[AiExtractedFactor] = []
        decision_rejected: List[Dict[str, Any]] = []
        for f in llm_factors:
            # Prevent double-counting deterministic CEV/lineup factors already injected by Python
            if (f.side, f.category) in det_keys and f.category in ("european_cup_fatigue", "venue_hca_change"):
                continue
            if use_decision_gate and self.api_key and f.source_ids:
                ev_txt = " | ".join(
                    f"{sources_by_id[sid].title}: {sources_by_id[sid].snippet}"
                    for sid in f.source_ids
                    if sid in sources_by_id
                )
                target_t = home_team if f.side == "home" else away_team
                ok_dec, dec_reason = _verify_factor_with_gemini_decision_1(
                    api_key=self.api_key,
                    factor=f,
                    evidence_text=ev_txt,
                    target_team=target_t,
                    today_iso=today_iso,
                    league_id=self.league_id,
                )
                if not ok_dec:
                    decision_rejected.append(
                        {
                            "category": f.category,
                            "side": f.side,
                            "player_name": f.player_name,
                            "label_pl": f.label_pl or f.category,
                            "reason": dec_reason,
                        }
                    )
                    continue
            verified_llm_factors.append(f)

        factors_in = det_factors + verified_llm_factors
        guard = evaluate_factors_with_guardrails(
            factors=factors_in,
            sources_by_id=sources_by_id,
            home_club_id=home_cid,
            home_team=home_team,
            away_club_id=away_cid,
            away_team=away_team,
            base_p_home=base_p_home,
            match_date=match_date,
            match_time=match_time,
            now_utc=now,
            ai_lambda=ai_lambda,
            ai_lambda_hard=ai_lambda_hard,
            ai_lambda_soft=ai_lambda_soft,
        )
        if decision_rejected:
            guard["factors_rejected"] = list(guard["factors_rejected"]) + decision_rejected

        # 4. Project through frozen 1C engine (100% coherence)
        eff_delta = float(guard["effective_delta_logit"])
        shadow_delta = float(guard["shadow_delta_logit"])
        d_hca = float(guard["delta_hca_logit"])
        d_rd = float(guard["delta_rd"])

        if abs(eff_delta) >= 1e-6 or d_rd > 0.0:
            ai_snap_full = project_1c_from_delta(
                row_anchor,
                set_model,
                tp_model,
                delta_logit=eff_delta,
                delta_hca_logit=d_hca,
                delta_rd=d_rd,
            )
            ai_1c = serialize_compact_1c_snapshot(ai_snap_full, base_p_home=base_p_home)
        else:
            ai_1c = dict(raw_1c)

        shadow_ai_1c: Optional[Dict[str, Any]] = None
        if abs(shadow_delta - eff_delta) >= 1e-5:
            sh_snap = project_1c_from_delta(
                row_anchor, set_model, tp_model, delta_logit=shadow_delta, delta_hca_logit=d_hca, delta_rd=d_rd
            )
            shadow_ai_1c = serialize_compact_1c_snapshot(sh_snap, base_p_home=base_p_home)

        # Properly shrunk + subadditive non-absence context delta (single source of truth from guardrails)
        ctx_delta = float(guard.get("context_delta_logit", 0.0))

        # 5. Polish Narrative + Narrative Number Guard (Gate 4)
        det_narr = _build_deterministic_polish_narrative(
            home_team=home_team,
            away_team=away_team,
            raw_1c=raw_1c,
            ai_1c=ai_1c,
            factors_accepted=guard["factors_accepted"],
            sources=sources,
            home_profile=match_detail.get("home_profile"),
            away_profile=match_detail.get("away_profile"),
            h2h=match_detail.get("h2h"),
        )

        # Stage-12 Narrative Number Guard allowlist: consensus sub-engines, risk score & live box_stats %
        extra_allowed_pcts: List[float] = []
        s9_allow = match_detail.get("stage9_consensus") or {}
        if s9_allow:
            for k_p in ("p_hybrid_home", "p_hybrid_away", "p_1c_home", "p_1c_v1_home"):
                if s9_allow.get(k_p) is not None:
                    extra_allowed_pcts.append(float(s9_allow[k_p]) * 100.0)
                    extra_allowed_pcts.append((1.0 - float(s9_allow[k_p])) * 100.0)
            for ek in ("global_ridge", "vortex", "hodge", "biologistic", "cross_league", "deuce_oscillator", "exact_specialist"):
                sub_p = (s9_allow.get(ek) or {}).get("p_home")
                if sub_p is not None:
                    extra_allowed_pcts.append(float(sub_p) * 100.0)
                    extra_allowed_pcts.append((1.0 - float(sub_p)) * 100.0)
                sub_t5 = (s9_allow.get(ek) or {}).get("p_5sets")
                if sub_t5 is not None:
                    extra_allowed_pcts.append(float(sub_t5) * 100.0)
                sub_top = (s9_allow.get(ek) or {}).get("top_exact_prob")
                if sub_top is not None:
                    extra_allowed_pcts.append(float(sub_top) * 100.0)
            rp_allow = s9_allow.get("risk_profile") or {}
            for rk in ("error_risk_score", "base_error_pct", "engine_std_pp"):
                if rp_allow.get(rk) is not None:
                    extra_allowed_pcts.append(float(rp_allow[rk]))
        for prof_k in ("home_profile", "away_profile"):
            bs_allow = (match_detail.get(prof_k) or {}).get("box_stats") or {}
            for bk in ("att_perf_pct", "rec_pos_pct", "rec_perf_pct", "serve_err_pct"):
                if bs_allow.get(bk) is not None:
                    extra_allowed_pcts.append(float(bs_allow[bk]))

        if llm_payload is not None:
            headline_pl, san_h = sanitize_narrative_against_1c(
                llm_payload.headline_pl, raw_1c, ai_1c, det_narr["headline_pl"], extra_allowed_pcts=extra_allowed_pcts
            )
            match_flow_pl, san_f = sanitize_narrative_against_1c(
                llm_payload.match_flow_pl, raw_1c, ai_1c, det_narr["match_flow_pl"], extra_allowed_pcts=extra_allowed_pcts
            )
            reasoning_pl, san_r = sanitize_narrative_against_1c(
                llm_payload.reasoning_pl, raw_1c, ai_1c, det_narr["reasoning_pl"], extra_allowed_pcts=extra_allowed_pcts
            )
            watch_raw = (llm_payload.watch_before_whistle_pl or det_narr["watch_before_whistle_pl"]).strip()[:235]
            watch_pl, san_w = sanitize_narrative_against_1c(
                watch_raw, raw_1c, ai_1c, det_narr["watch_before_whistle_pl"], extra_allowed_pcts=extra_allowed_pcts
            )
            if san_h or san_f or san_r or san_w:
                extra_warnings.append("NARRATIVE_NUMBER_GUARD_SANITIZED")
            conf = llm_payload.overall_confidence
            status = "ok" if guard["factors_accepted"] else "no_news"
        else:
            headline_pl = det_narr["headline_pl"]
            match_flow_pl = det_narr["match_flow_pl"]
            reasoning_pl = det_narr["reasoning_pl"]
            watch_pl = det_narr["watch_before_whistle_pl"]
            conf = "medium"
            status = "fallback" if not self.api_key else "error"

        # Prioritize sources cited by accepted factors, then top collected PL sources
        used_ids = set(guard["used_source_ids"])
        ordered_sources = [s for s in sources if s.id in used_ids] + [s for s in sources if s.id not in used_ids]

        return AiMatchInsightRecord(
            match_id=match_id,
            match_date=match_date,
            match_time=match_time,
            home_team=home_team,
            away_team=away_team,
            generated_at_utc=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            kickoff_utc=guard["kickoff_utc"],
            pre_match_locked_at_utc=guard["pre_match_locked_at_utc"],
            eligible_for_ab=bool(guard["eligible_for_ab"]),
            status=status,
            grounding_mode=grounding_mode,
            model_name=model_used,
            confidence=conf,
            ai_lambda_applied=float(ai_lambda),
            ai_lambda_hard=float(ai_lambda_hard if ai_lambda_hard is not None else ai_lambda),
            ai_lambda_soft=float(ai_lambda_soft if ai_lambda_soft is not None else ai_lambda),
            reasoning_passes=int(reasoning_passes),
            raw_delta_logit=float(guard["raw_delta_logit"]),
            effective_delta_logit=eff_delta,
            shadow_delta_logit=shadow_delta,
            calibration_mode_used="shadow" if float(ai_lambda) <= 1e-6 else "active",
            delta_hca_logit=d_hca,
            delta_rd=d_rd,
            home_absent_tags=list(guard["home_absent_tags"]),
            away_absent_tags=list(guard["away_absent_tags"]),
            context_delta_logit=ctx_delta,
            headline_pl=headline_pl,
            match_flow_pl=match_flow_pl,
            reasoning_pl=reasoning_pl,
            watch_before_whistle_pl=watch_pl,
            factors_accepted=list(guard["factors_accepted"]),
            factors_rejected=list(guard["factors_rejected"]),
            sources=[s.model_dump(exclude={"snippet"}) for s in ordered_sources[:5]],
            warnings=list(guard["warnings"]) + extra_warnings,
            raw_1c=raw_1c,
            ai_1c=ai_1c,
            shadow_ai_1c=shadow_ai_1c,
        )
