#!/usr/bin/env python3
"""Lightweight Zero-Key Web Search & URL Reader (`world/web_search.py`).

Provides open web search (DuckDuckGo HTML + Wikipedia API + Hacker News Algolia)
and clean HTML-to-text URL fetching using only Python stdlib + IPv4-preferred sockets.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import socket
import urllib.parse
import urllib.request
from contextlib import contextmanager
from html.parser import HTMLParser
from typing import Iterator

UA = "Mozilla/5.0 (X11; Linux x86_64; rv:132.0) Gecko/20100101 Firefox/132.0"


@contextmanager
def _ipv4_preferred() -> Iterator[None]:
    orig = socket.getaddrinfo

    def _v4(*a, **kw):
        res = orig(*a, **kw)
        v4 = [r for r in res if r[0] == socket.AF_INET]
        return v4 or res

    socket.getaddrinfo = _v4
    try:
        yield
    finally:
        socket.getaddrinfo = orig


def _http_get(url: str, timeout: int = 15) -> tuple[str, str]:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"})
    with _ipv4_preferred():
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            ctype = resp.headers.get("Content-Type", "")
            raw = resp.read(1_500_000)
            return raw.decode("utf-8", errors="replace"), ctype


class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "noscript", "svg", "head"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self.chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag.lower() in self._SKIP:
            self._skip_depth += 1
        elif tag.lower() in {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr", "pre"}:
            self.chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in self._SKIP and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            s = data.strip()
            if s:
                self.chunks.append(s + " ")


def html_to_text(body: str, max_chars: int = 8000) -> str:
    p = _TextExtractor()
    p.feed(body)
    text = html.unescape("".join(p.chunks))
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text[:max_chars]


def _unwrap_ddg_url(href: str) -> str:
    if "uddg=" in href:
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
        if qs.get("uddg"):
            return qs["uddg"][0]
    return href


def search_ddg(query: str, limit: int = 8) -> list[dict]:
    url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": query})
    body, _ = _http_get(url, timeout=15)
    # Match result links and snippets
    links = re.findall(
        r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
        body,
        flags=re.S | re.I,
    )
    snips = re.findall(
        r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>|<div[^>]+class="result__snippet"[^>]*>(.*?)</div>',
        body,
        flags=re.S | re.I,
    )
    results = []
    for idx, (href, raw_title) in enumerate(links[:limit]):
        title = html.unescape(re.sub(r"<[^>]+>", "", raw_title)).strip()
        snip_raw = ""
        if idx < len(snips):
            snip_raw = snips[idx][0] or snips[idx][1] or ""
        snippet = html.unescape(re.sub(r"<[^>]+>", "", snip_raw)).strip()
        results.append({
            "source": "ddg",
            "title": " ".join(title.split()),
            "url": _unwrap_ddg_url(html.unescape(href)),
            "snippet": " ".join(snippet.split())[:350],
        })
    return results


def search_wiki(query: str, limit: int = 6) -> list[dict]:
    url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srlimit": max(1, min(15, limit)),
        "format": "json",
    })
    body, _ = _http_get(url, timeout=15)
    data = json.loads(body)
    out = []
    for row in (data.get("query") or {}).get("search", [])[:limit]:
        title = str(row.get("title", ""))
        snippet = html.unescape(re.sub(r"<[^>]+>", "", str(row.get("snippet", ""))))
        out.append({
            "source": "wikipedia",
            "title": title,
            "url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
            "snippet": " ".join(snippet.split())[:350],
        })
    return out


def search_hn(query: str, limit: int = 6) -> list[dict]:
    url = "https://hn.algolia.com/api/v1/search?" + urllib.parse.urlencode({
        "query": query,
        "hitsPerPage": max(1, min(20, limit)),
    })
    body, _ = _http_get(url, timeout=15)
    data = json.loads(body)
    out = []
    for h in (data.get("hits") or [])[:limit]:
        title = str(h.get("title") or h.get("story_title") or "").strip()
        link = str(h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID', '')}")
        if not title:
            continue
        out.append({
            "source": "hn",
            "title": title,
            "url": link,
            "snippet": f"points={h.get('points', 0)} comments={h.get('num_comments', 0)} author={h.get('author', '')}",
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Web search and readable URL fetch for ICHOR.")
    ap.add_argument("query", nargs="*", help="Search query text.")
    ap.add_argument("--source", choices=["auto", "ddg", "wiki", "hn", "all"], default="auto")
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--fetch", default="", help="Fetch and extract readable text from a URL.")
    ap.add_argument("--max-chars", type=int, default=8000)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.fetch:
        body, ctype = _http_get(args.fetch, timeout=20)
        text = body[: args.max_chars] if "json" in ctype or "text/plain" in ctype else html_to_text(body, args.max_chars)
        if args.json:
            print(json.dumps({"url": args.fetch, "content_type": ctype, "text": text}, indent=2))
        else:
            print(f"# {args.fetch}\n\n{text}")
        return

    q = " ".join(args.query).strip()
    if not q:
        ap.error("Provide a search query or --fetch <url>.")

    results: list[dict] = []
    if args.source == "ddg":
        results = search_ddg(q, args.limit)
    elif args.source == "wiki":
        results = search_wiki(q, args.limit)
    elif args.source == "hn":
        results = search_hn(q, args.limit)
    elif args.source == "all":
        for fn in (search_ddg, search_wiki, search_hn):
            try:
                results.extend(fn(q, max(3, args.limit // 2)))
            except Exception:
                pass
    else:
        try:
            results = search_ddg(q, args.limit)
        except Exception:
            results = []
        if not results:
            for fn in (search_wiki, search_hn):
                try:
                    results.extend(fn(q, max(3, args.limit // 2)))
                except Exception:
                    pass

    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return
    if not results:
        print("No results returned.")
        return
    for i, r in enumerate(results, 1):
        print(f"[{i}] [{r['source']}] {r['title']}")
        print(f"    {r['url']}")
        if r.get("snippet"):
            print(f"    {r['snippet']}")
        print()


if __name__ == "__main__":
    main()
