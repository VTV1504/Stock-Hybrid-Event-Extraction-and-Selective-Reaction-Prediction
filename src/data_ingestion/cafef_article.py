from __future__ import annotations

import re
import logging
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Optional

import requests
from bs4 import BeautifulSoup


LOGGER = logging.getLogger(__name__)


@dataclass
class NewsArticle:
    source: str
    url: str
    title: str
    published_at: Optional[str]
    summary: str
    body: str
    crawled_at: str


class CafeFArticleCrawler:
    """Minimal CafeF article crawler for event-news pages.

    The crawler intentionally extracts only stable fields: title, date-like text,
    summary and article body. It avoids fragile CSS assumptions when possible.
    """

    def __init__(self, timeout: int = 30):
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
            )
        })

    def fetch(self, url: str) -> NewsArticle:
        resp = self.session.get(url, timeout=self.timeout)
        resp.raise_for_status()
        soup = BeautifulSoup(decode_response_text(resp), "lxml")

        title = self._first_text(soup, ["h1", "h1.title", ".title"])
        summary = self._first_text(soup, ["h2", ".sapo", ".knc-sapo"])
        published_at = self._extract_published_at(soup.get_text("\n", strip=True))
        body = self._extract_body(soup)

        return NewsArticle(
            source="cafef",
            url=url,
            title=title,
            published_at=published_at,
            summary=summary,
            body=body,
            crawled_at=datetime.utcnow().isoformat(timespec="seconds") + "Z",
        )

    @staticmethod
    def _first_text(soup: BeautifulSoup, selectors: list[str]) -> str:
        for selector in selectors:
            node = soup.select_one(selector)
            if node:
                text = node.get_text(" ", strip=True)
                if text:
                    return text
        return ""

    @staticmethod
    def _extract_published_at(text: str) -> Optional[str]:
        # Handles strings like: "08-03-2026 - 00:05 AM"
        m = re.search(r"\b(\d{2}-\d{2}-\d{4})\s*-\s*(\d{1,2}:\d{2})", text)
        if m:
            return f"{m.group(1)} {m.group(2)}"
        m = re.search(r"\b(\d{1,2}:\d{2})\s*,\s*(\d{2}/\d{2}/\d{4})", text)
        if m:
            return f"{m.group(2)} {m.group(1)}"
        return None

    @staticmethod
    def _extract_body(soup: BeautifulSoup) -> str:
        # Prefer likely article containers. Fallback to paragraphs near the whole page.
        selectors = [
            ".detail-content", ".contentdetail", "#mainContent", ".knc-content", "article"
        ]
        for selector in selectors:
            node = soup.select_one(selector)
            if node:
                paras = [p.get_text(" ", strip=True) for p in node.find_all(["p", "li"])]
                body = "\n".join(p for p in paras if p)
                if len(body) > 200:
                    return body

        paras = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        return "\n".join(p for p in paras if p)


def crawl_urls(urls: list[str]) -> list[dict]:
    crawler = CafeFArticleCrawler()
    return [asdict(crawler.fetch(url)) for url in urls]


def crawl_urls_safe(urls: list[str]) -> tuple[list[dict], list[dict[str, str]]]:
    """Crawl article URLs one by one and keep going when individual URLs fail."""

    crawler = CafeFArticleCrawler()
    articles: list[dict] = []
    errors: list[dict[str, str]] = []
    for url in urls:
        try:
            articles.append(asdict(crawler.fetch(url)))
        except Exception as exc:
            LOGGER.warning("Failed to crawl article %s: %s", url, exc)
            errors.append({"url": url, "error": str(exc)})
    return articles, errors


def decode_response_text(response: requests.Response) -> str:
    """Decode CafeF HTML as UTF-8, falling back to requests' detected encoding."""

    try:
        return response.content.decode("utf-8")
    except UnicodeDecodeError:
        encoding = response.apparent_encoding or response.encoding or "utf-8"
        return response.content.decode(encoding, errors="replace")
