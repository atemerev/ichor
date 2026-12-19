#!/usr/bin/env python3
"""External Scientific Entropy Feed (`world/arxiv_pulse.py`).

Zero-API-key lightweight arXiv Atom query tool so ICHOR can draw genuine fresh
scientific entropy from recent preprints across AI, neuroscience, complex systems,
nonlinear dynamics, and math.
"""
from __future__ import annotations

import argparse
import json
import socket
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET


def fetch_arxiv(query: str, limit: int = 8, sort_by: str = "submittedDate") -> list[dict]:
    # Force IPv4 if VPN IPv6 stalls (same pattern as polymarket/http4.py)
    orig_getaddrinfo = socket.getaddrinfo

    def _ipv4_only(*a, **kw):
        res = orig_getaddrinfo(*a, **kw)
        v4 = [r for r in res if r[0] == socket.AF_INET]
        return v4 or res

    params = urllib.parse.urlencode({
        "search_query": query,
        "start": 0,
        "max_results": max(1, min(25, int(limit))),
        "sortBy": sort_by,
        "sortOrder": "descending",
    })
    url = f"https://export.arxiv.org/api/query?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "ichor-research-pulse/1.0"})

    socket.getaddrinfo = _ipv4_only
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            xml_bytes = resp.read()
    finally:
        socket.getaddrinfo = orig_getaddrinfo

    ns = {"a": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(xml_bytes)
    papers = []
    for entry in root.findall("a:entry", ns):
        aid = (entry.findtext("a:id", "", ns) or "").strip()
        title = " ".join((entry.findtext("a:title", "", ns) or "").split())
        summary = " ".join((entry.findtext("a:summary", "", ns) or "").split())
        published = (entry.findtext("a:published", "", ns) or "").strip()[:10]
        authors = [a.findtext("a:name", "", ns) for a in entry.findall("a:author", ns)][:4]
        cats = [c.attrib.get("term", "") for c in entry.findall("a:category", ns)][:4]
        papers.append({
            "id": aid.rsplit("/", 1)[-1],
            "url": aid,
            "published": published,
            "categories": cats,
            "authors": [a for a in authors if a],
            "title": title,
            "summary": summary[:420],
        })
    return papers


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch fresh arXiv preprints for open-ended inquiry.")
    ap.add_argument(
        "--query",
        default="cat:cs.AI OR cat:cs.LG OR cat:cs.NE OR cat:nlin.AO OR cat:q-bio.NC",
        help="arXiv search query.",
    )
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--sort", choices=["submittedDate", "relevance"], default="submittedDate")
    ap.add_argument("--json", action="store_true", help="Emit raw JSON.")
    args = ap.parse_args()

    papers = fetch_arxiv(args.query, limit=args.limit, sort_by=args.sort)
    if args.json:
        print(json.dumps(papers, indent=2, ensure_ascii=False))
        return
    for i, p in enumerate(papers, 1):
        print(f"[{i}] ({p['published']}) [{', '.join(p['categories'])}] {p['title']}")
        print(f"    {p['url']} | {', '.join(p['authors'])}")
        print(f"    {p['summary']}\n")


if __name__ == "__main__":
    main()
