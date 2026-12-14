from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass
from datetime import date, datetime
from typing import Iterable, Optional
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup, Tag

from src.price_collector import validate_date_range


LOGGER = logging.getLogger(__name__)

DEFAULT_LISTING_URLS = [
    "https://cafef.vn/co-tuc.html",
    "https://cafef.vn/thi-truong-chung-khoan.chn",
    "https://cafef.vn/doanh-nghiep.chn",
]

EVENT_KEYWORDS = [
    "lịch chốt quyền",
    "chốt quyền",
    "cổ tức",
    "trả cổ tức",
    "quyền mua",
    "phát hành thêm",
    "ngày giao dịch không hưởng quyền",
    "ngày đăng ký cuối cùng",
]


@dataclass(frozen=True)
class CafeFArticleLink:
    """Metadata for one candidate CafeF article discovered from listing pages."""

    title: str
    url: str
    published_date: Optional[str]
    source_listing_url: str


@dataclass
class ListingCrawlStats:
    """Counters collected while crawling CafeF listing pages."""

    pages_scanned: int = 0
    candidate_count: int = 0
    date_filtered_count: int = 0
    duplicate_count: int = 0
    error_count: int = 0


class CafeFListingCrawler:
    """Crawl CafeF listing pages and find event-related article links."""

    def __init__(
        self,
        listing_urls: Iterable[str] | None = None,
        keywords: Iterable[str] | None = None,
        timeout: int = 30,
    ) -> None:
        self.listing_urls = list(listing_urls or DEFAULT_LISTING_URLS)
        self.keywords = [keyword.casefold() for keyword in (keywords or EVENT_KEYWORDS)]
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
                )
            }
        )

    def crawl(
        self,
        start_date: str,
        end_date: str,
        max_pages: int = 50,
    ) -> tuple[list[CafeFArticleLink], ListingCrawlStats]:
        """Find candidate CafeF article links published inside the date range."""

        start, end = validate_date_range(start_date, end_date)
        stats = ListingCrawlStats()
        links_by_url: dict[str, CafeFArticleLink] = {}

        for listing_url in self.listing_urls:
            for page in range(1, max_pages + 1):
                page_url = build_listing_page_url(listing_url, page)
                try:
                    html = self._fetch_page(page_url)
                except requests.RequestException as exc:
                    stats.error_count += 1
                    LOGGER.warning("Failed to fetch listing page %s: %s", page_url, exc)
                    break

                stats.pages_scanned += 1
                candidates = self._parse_listing_page(html, page_url)
                dated_candidates = [
                    candidate for candidate in candidates if candidate.published_date
                ]

                for candidate in candidates:
                    stats.candidate_count += 1
                    if not candidate.published_date:
                        continue

                    published = parse_cafef_date(candidate.published_date)
                    if not published:
                        continue
                    if start <= published <= end:
                        if candidate.url in links_by_url:
                            stats.duplicate_count += 1
                            continue
                        links_by_url[candidate.url] = candidate
                        stats.date_filtered_count += 1

                if should_stop_pagination(dated_candidates, start):
                    break

        links = sorted(
            links_by_url.values(),
            key=lambda item: item.published_date or "",
            reverse=True,
        )
        LOGGER.info("CafeF listing pages scanned: %s", stats.pages_scanned)
        LOGGER.info("CafeF keyword candidates found: %s", stats.candidate_count)
        LOGGER.info("CafeF candidates after date filter: %s", stats.date_filtered_count)
        return links, stats

    def _fetch_page(self, url: str) -> str:
        response = self.session.get(url, timeout=self.timeout)
        response.raise_for_status()
        return decode_response_text(response)

    def _parse_listing_page(self, html: str, source_listing_url: str) -> list[CafeFArticleLink]:
        soup = BeautifulSoup(html, "lxml")
        candidates: list[CafeFArticleLink] = []
        seen_urls: set[str] = set()

        for anchor in soup.find_all("a", href=True):
            if not isinstance(anchor, Tag):
                continue

            title = clean_text(anchor.get("title") or anchor.get_text(" ", strip=True))
            if not title or not contains_event_keyword(title, self.keywords):
                continue

            url = normalize_cafef_url(str(anchor.get("href")), source_listing_url)
            if not is_cafef_article_url(url) or url in seen_urls:
                continue

            seen_urls.add(url)
            candidates.append(
                CafeFArticleLink(
                    title=title,
                    url=url,
                    published_date=extract_nearby_published_date(anchor),
                    source_listing_url=source_listing_url,
                )
            )

        return candidates


def build_listing_page_url(listing_url: str, page: int) -> str:
    """Build a CafeF listing pagination URL from a category/tag URL."""

    if page <= 1:
        return listing_url

    parsed = urlparse(listing_url)
    path = parsed.path.rstrip("/")
    match = re.match(r"^(?P<base>.*?)(?P<ext>\.(?:chn|html))$", path)
    if match:
        page_path = f"{match.group('base')}/trang-{page}{match.group('ext')}"
    else:
        page_path = f"{path}/trang-{page}.chn"
    return parsed._replace(path=page_path).geturl()


def contains_event_keyword(text: str, keywords: Iterable[str] = EVENT_KEYWORDS) -> bool:
    """Return True when the text contains a configured event keyword."""

    normalized = text.casefold()
    return any(keyword.casefold() in normalized for keyword in keywords)


def normalize_cafef_url(href: str, base_url: str) -> str:
    """Normalize a CafeF link to an absolute URL without fragments."""

    absolute_url = urljoin(base_url, href.strip())
    parsed = urlparse(absolute_url)
    return parsed._replace(fragment="").geturl()


def is_cafef_article_url(url: str) -> bool:
    """Check whether a URL looks like a CafeF article URL."""

    parsed = urlparse(url)
    return parsed.netloc.endswith("cafef.vn") and parsed.path.endswith(".chn")


def extract_nearby_published_date(anchor: Tag) -> Optional[str]:
    """Extract a date near an article link in a listing page."""

    text_parts = [anchor.get_text(" ", strip=True)]
    for parent in anchor.parents:
        if not isinstance(parent, Tag):
            continue
        text_parts.append(parent.get_text(" ", strip=True))
        if parent.name in {"li", "article"} or len(text_parts) >= 5:
            break
    return extract_published_date(" ".join(text_parts))


def extract_published_date(text: str) -> Optional[str]:
    """Extract and normalize a date-like value from CafeF listing text."""

    for pattern in [r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", r"\b(\d{1,2})-(\d{1,2})-(\d{4})\b"]:
        match = re.search(pattern, text)
        if match:
            day, month, year = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
            try:
                return date(year, month, day).isoformat()
            except ValueError:
                return None
    return None


def parse_cafef_date(value: str) -> Optional[date]:
    """Parse an ISO date emitted by the listing crawler."""

    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        return None


def should_stop_pagination(candidates: list[CafeFArticleLink], start_date: date) -> bool:
    """Stop pagination when every dated candidate on a page is older than start_date."""

    dated_values = [
        parse_cafef_date(candidate.published_date)
        for candidate in candidates
        if candidate.published_date
    ]
    dated_values = [value for value in dated_values if value is not None]
    return bool(dated_values) and max(dated_values) < start_date


def clean_text(value: str) -> str:
    """Normalize whitespace in listing text."""

    return re.sub(r"\s+", " ", value).strip()


def article_links_to_dicts(links: Iterable[CafeFArticleLink]) -> list[dict[str, str | None]]:
    """Convert article link dataclasses to dictionaries for persistence."""

    return [asdict(link) for link in links]


def decode_response_text(response: requests.Response) -> str:
    """Decode CafeF HTML as UTF-8, falling back to requests' detected encoding."""

    try:
        return response.content.decode("utf-8")
    except UnicodeDecodeError:
        encoding = response.apparent_encoding or response.encoding or "utf-8"
        return response.content.decode(encoding, errors="replace")
