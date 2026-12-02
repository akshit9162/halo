"""Fetch the GST provisions the environments rely on from CBIC's consolidated repository into gst_law.jsonl.

Run once by hand (it needs FIRECRAWL_API_KEY); environments and evals read only the committed snapshot. Each page is
a public static HTML page of the current text, with amendment footnotes; Firecrawl fetches it plainly, without proxies.
"""

import argparse
import html
import json
import logging
import os
import re
import sys
import time
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

BASE = "https://taxinformation.cbic.gov.in/content/html/tax_repository/gst"
OUT = Path(__file__).with_name("gst_law.jsonl")
logger = logging.getLogger("gst.corpus")

# (citation id, path under BASE)
PROVISIONS = [
    *(
        (f"CGST Act s.{s}", f"acts/2017_CGST_act/active/chapter{c}/section{s}_v1.00.html")
        for c, sections in (
            (3, (7, 9)),
            (4, (12, 13, 15)),
            (5, (16, 17, 18)),
            (7, (31, 34)),
            (9, (37, 38, 39)),
            (10, (49, 50)),
        )
        for s in sections
    ),
    *(
        (f"IGST Act s.{s}", f"acts/2017_IGST_Act/active/chapter{c}/section{s}_v1.00.html")
        for c, sections in (("iv", (7, 8)), ("v", (10, 12)))
        for s in sections
    ),
    *(
        (f"CGST Rules r.{r.upper()}", f"rules/cgst_rules/active/chapter{c}/rule{r}_v1.00.html")
        for c, rules in ((5, ("36", "37", "37a")), (6, ("46", "53")), (8, ("59", "61")), (9, ("88a",)))
        for r in rules
    ),
]


class _Text(HTMLParser):
    """Visible text with paragraph breaks; the repository puts word spaces in &nbsp; spans."""

    BLOCKS = {"p", "br", "div", "li", "tr", "h1", "h2", "h3", "h4", "table"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1
        elif tag in self.BLOCKS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self._skip -= 1
        elif tag in self.BLOCKS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(re.sub(r"\s+", " ", data))  # source line wraps are not text breaks


def page_text(raw_html: str) -> str:
    p = _Text()
    p.feed(raw_html.replace("&nbsp;", " "))
    text = html.unescape("".join(p.parts)).replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _scrape(url: str, key: str, tries: int = 4) -> str:
    """Retries Firecrawl's per-minute rate limit (HTTP 429) after a minute, and a dropped connection after 10 s."""
    for attempt in range(tries):
        try:
            return _scrape_once(url, key)
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == tries - 1:
                raise
            time.sleep(60)
        except (urllib.error.URLError, ConnectionError):
            if attempt == tries - 1:
                raise
            time.sleep(10)
    raise AssertionError("unreachable")


def _scrape_once(url: str, key: str) -> str:
    body = json.dumps({"url": url, "formats": ["rawHtml"]}).encode()
    req = urllib.request.Request(
        "https://api.firecrawl.dev/v2/scrape",
        data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.load(r)
    status = (d.get("data") or {}).get("metadata", {}).get("statusCode")
    if not d.get("success") or status != 200:
        raise RuntimeError(f"{url}: success={d.get('success')} status={status} error={d.get('error')}")
    return d["data"]["rawHtml"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--cache", type=Path, help="keep each page's raw HTML here and reuse it on the next run")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    key = os.environ.get("FIRECRAWL_API_KEY")
    if not key:
        sys.exit("FIRECRAWL_API_KEY is not set")
    rows, failed = [], []
    for cid, path in PROVISIONS:
        url = f"{BASE}/{path}"
        cached = args.cache / f"{re.sub(r'[^A-Za-z0-9]+', '_', cid)}.html" if args.cache else None
        try:
            if cached and cached.exists():
                raw = cached.read_text()
            else:
                raw = _scrape(url, key)
                time.sleep(7)  # Firecrawl's free plan takes about ten scrapes a minute
                if cached:
                    cached.parent.mkdir(parents=True, exist_ok=True)
                    cached.write_text(raw)
            text = page_text(raw)
        except Exception as e:  # noqa: BLE001 - report every failed page, then stop
            failed.append(f"{cid}: {e}")
            continue
        rows.append({"id": cid, "url": url, "text": text})
        logger.info("%s: %d chars", cid, len(text))
    if failed:
        sys.exit("failed:\n" + "\n".join(failed))
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    logger.info("%d provisions -> %s", len(rows), args.out)


if __name__ == "__main__":
    main()
