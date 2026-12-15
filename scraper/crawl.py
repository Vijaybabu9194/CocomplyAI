"""Polite, robots.txt-compliant crawler for CoComply public websites.

Collects public HTML pages from cocomply.ai and support.cocomply.ai,
respecting robots.txt rules, crawl delays, and skipping auth/private paths.
Saves raw scraped pages with source URLs to data/raw/scraped_pages.json.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from typing import Iterable
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse
from urllib.robotparser import RobotFileParser
import xml.etree.ElementTree as ET

from bs4 import BeautifulSoup
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

LOGGER = logging.getLogger("scraper.crawl")

DEFAULT_SEEDS = [
    "https://cocomply.ai/",
    "https://support.cocomply.ai/",
]

DEFAULT_USER_AGENT = "CoComplySLMBot/1.0 (+public-docs-research)"

EXCLUDED_EXTENSIONS = {
    ".pdf", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".ico",
    ".css", ".js", ".mjs", ".json", ".xml", ".rss", ".atom",
    ".zip", ".tar", ".gz", ".mp4", ".mp3", ".wav", ".avi",
    ".woff", ".woff2", ".ttf", ".eot", ".otf",
}

AUTH_OR_PRIVATE_PATH_TOKENS = (
    "/login",
    "/log-in",
    "/signin",
    "/sign-in",
    "/signup",
    "/sign-up",
    "/register",
    "/auth",
    "/oauth",
    "/sso",
    "/account",
    "/admin",
    "/dashboard",
    "/reset-password",
    "/forgot-password",
    "/wp-admin",
    "/wp-login",
    "/cdn-cgi/",
)

TRACKING_QUERY_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "fbclid", "gclid", "mc_cid", "mc_eid", "ref",
}


@dataclass
class ScrapedPage:
    """Raw HTML page captured during crawling."""

    url: str
    requested_url: str
    domain: str
    status_code: int
    title: str
    content_type: str
    fetched_at: str
    html: str
    markdown_content: str = ""


def normalize_url(url: str) -> str:
    """Canonicalize a URL by stripping fragments, tracking params, and normalizing host/path."""
    parsed = urlparse(url.strip())
    scheme = (parsed.scheme or "https").lower()
    netloc = parsed.netloc.lower()
    if netloc.endswith(":80") and scheme == "http":
        netloc = netloc[:-3]
    elif netloc.endswith(":443") and scheme == "https":
        netloc = netloc[:-4]

    path = parsed.path or "/"
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")

    filtered_query = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in TRACKING_QUERY_PARAMS
    ]
    filtered_query.sort()
    query = urlencode(filtered_query)

    return urlunparse((scheme, netloc, path, "", query, ""))


def build_allowed_hosts(seed_urls: Iterable[str]) -> set[str]:
    """Expand seed hostnames to include apex and www variants."""
    hosts: set[str] = set()
    for seed in seed_urls:
        host = urlparse(seed).netloc.lower()
        if not host:
            continue
        hosts.add(host)
        if host.startswith("www."):
            hosts.add(host[4:])
        elif host.count(".") == 1:
            hosts.add(f"www.{host}")
    return hosts


def is_crawlable_url(url: str, allowed_hosts: set[str]) -> bool:
    """Return True if URL is HTTP(S), within allowed hosts, and not an asset or auth path."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return False
    host = parsed.netloc.lower()
    if host not in allowed_hosts:
        return False

    lower_path = parsed.path.lower()
    if any(lower_path.endswith(ext) for ext in EXCLUDED_EXTENSIONS):
        return False
    if any(token in lower_path for token in AUTH_OR_PRIVATE_PATH_TOKENS):
        return False
    return True


def create_http_session(user_agent: str) -> requests.Session:
    """Create a requests.Session with conservative retry/backoff handling."""
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": user_agent,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
    )
    retry = Retry(
        total=3,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET", "HEAD"}),
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


class DomainPolicyManager:
    """Caches robots.txt parsers and enforces per-domain rate limits."""

    def __init__(
        self,
        session: requests.Session,
        user_agent: str,
        min_delay_seconds: float = 1.0,
        timeout: int = 15,
    ) -> None:
        self.session = session
        self.user_agent = user_agent
        self.min_delay_seconds = min_delay_seconds
        self.timeout = timeout
        self._parsers: dict[str, RobotFileParser] = {}
        self._sitemaps: dict[str, list[str]] = {}
        self._last_request_at: dict[str, float] = {}

    def _origin(self, url: str) -> str:
        parsed = urlparse(url)
        return f"{parsed.scheme}://{parsed.netloc.lower()}"

    def _load_robots(self, origin: str) -> RobotFileParser:
        if origin in self._parsers:
            return self._parsers[origin]

        robots_url = f"{origin}/robots.txt"
        rp = RobotFileParser()
        rp.set_url(robots_url)
        sitemaps: list[str] = []

        try:
            resp = self.session.get(robots_url, timeout=self.timeout)
            if resp.status_code == 200:
                lines = resp.text.splitlines()
                rp.parse(lines)
                for line in lines:
                    stripped = line.strip()
                    if stripped.lower().startswith("sitemap:"):
                        sm_url = stripped.split(":", 1)[1].strip()
                        if sm_url:
                            sitemaps.append(sm_url)
                LOGGER.info("Loaded robots.txt from %s (%d lines)", robots_url, len(lines))
            elif resp.status_code in {401, 403}:
                rp.disallow_all = True
                LOGGER.warning("robots.txt returned %d for %s; disallowing crawl.", resp.status_code, origin)
            elif 400 <= resp.status_code < 500:
                rp.allow_all = True
                LOGGER.info("No robots.txt (%d) at %s; allowing public crawl.", resp.status_code, origin)
            else:
                rp.disallow_all = True
                LOGGER.warning("robots.txt server error %d at %s; disallowing.", resp.status_code, origin)
        except requests.RequestException as exc:
            rp.disallow_all = True
            LOGGER.warning("Failed to fetch %s (%s); disallowing origin conservatively.", robots_url, exc)

        self._parsers[origin] = rp
        self._sitemaps[origin] = sitemaps
        return rp

    def can_fetch(self, url: str) -> bool:
        origin = self._origin(url)
        rp = self._load_robots(origin)
        return rp.can_fetch(self.user_agent, url)

    def get_sitemaps(self, seed_url: str) -> list[str]:
        origin = self._origin(seed_url)
        self._load_robots(origin)
        candidates = list(self._sitemaps.get(origin, []))
        for default_path in ("/sitemap.xml", "/sitemap_index.xml"):
            default_sm = f"{origin}{default_path}"
            if default_sm not in candidates:
                candidates.append(default_sm)
        return candidates

    def wait_for_rate_limit(self, url: str) -> None:
        origin = self._origin(url)
        rp = self._load_robots(origin)
        try:
            robots_delay = rp.crawl_delay(self.user_agent)
        except Exception:
            robots_delay = None
        delay = max(self.min_delay_seconds, float(robots_delay or 0.0))

        last = self._last_request_at.get(origin)
        if last is not None:
            elapsed = time.monotonic() - last
            if elapsed < delay:
                time.sleep(delay - elapsed)
        self._last_request_at[origin] = time.monotonic()


def discover_sitemap_urls(
    sitemap_urls: Iterable[str],
    session: requests.Session,
    policy: DomainPolicyManager,
    allowed_hosts: set[str],
    max_sitemaps: int = 20,
) -> list[str]:
    """Recursively discover page URLs from XML sitemaps and sitemap indexes."""
    discovered: list[str] = []
    seen_sitemaps: set[str] = set()
    queue: deque[str] = deque(sitemap_urls)

    while queue and len(seen_sitemaps) < max_sitemaps:
        sm_url = queue.popleft()
        if sm_url in seen_sitemaps:
            continue
        seen_sitemaps.add(sm_url)

        if not policy.can_fetch(sm_url):
            continue

        try:
            policy.wait_for_rate_limit(sm_url)
            resp = session.get(sm_url, timeout=15)
            if resp.status_code != 200 or "<" not in resp.text:
                continue
            root = ET.fromstring(resp.content)
        except (requests.RequestException, ET.ParseError):
            continue

        root_tag = root.tag.lower()
        loc_elements = root.findall(".//{*}loc")
        for loc_el in loc_elements:
            if not loc_el.text:
                continue
            target = loc_el.text.strip()
            if "sitemapindex" in root_tag:
                if target not in seen_sitemaps:
                    queue.append(target)
            else:
                norm = normalize_url(target)
                if is_crawlable_url(norm, allowed_hosts):
                    discovered.append(norm)

    return list(dict.fromkeys(discovered))


def fetch_public_support_guide_modules(
    session: requests.Session,
    policy: DomainPolicyManager,
    origin: str = "https://support.cocomply.ai",
) -> dict[str, tuple[str, str]]:
    """Fetch public CoComply User Training Guide markdown if authMode == 'public'.

    Returns a mapping from module URL (e.g. https://support.cocomply.ai/documentation/module-1)
    to (title, markdown_section). Skips silently if auth-protected or disallowed.
    """
    api_url = f"{origin}/api/support/docs?module=module-1"
    if not policy.can_fetch(api_url):
        return {}
    try:
        policy.wait_for_rate_limit(api_url)
        resp = session.get(api_url, timeout=15)
        if resp.status_code != 200:
            return {}
        data = resp.json()
    except (requests.RequestException, ValueError):
        return {}

    if data.get("context", {}).get("authMode") != "public":
        return {}

    raw_md = data.get("document", {}).get("markdown", "")
    if not raw_md:
        return {}

    import re as _re

    parts = _re.split(r"(?=^#{1,2}\s+Module\s+\d+)", raw_md, flags=_re.M)
    overview = parts[0].strip() if parts else ""
    result: dict[str, tuple[str, str]] = {}

    for part in parts[1:]:
        header_line = part.splitlines()[0].strip()
        m = _re.match(r"^#{1,2}\s+Module\s+(\d+)\s*[-–—]+\s*(.+)$", header_line)
        if not m:
            continue
        mod_num = int(m.group(1))
        mod_title = m.group(2).strip()
        if "test note" in mod_title.lower():
            continue
        mod_url = f"{origin}/documentation/module-{mod_num}"
        section_md = part.strip()
        if mod_num == 1 and overview:
            section_md = f"{overview}\n\n{section_md}"
        result[mod_url] = (f"Module {mod_num} — {mod_title} (User Training Guide)", section_md)

    LOGGER.info("Loaded %d public training guide modules from %s", len(result), origin)
    return result


def decode_html_response(resp: requests.Response) -> str:
    """Decode HTTP response bytes cleanly, preferring UTF-8 when charset header is omitted."""
    content_type = resp.headers.get("Content-Type", "").lower()
    if "charset=" in content_type:
        return resp.text
    raw_bytes = getattr(resp, "content", None)
    if isinstance(raw_bytes, (bytes, bytearray)):
        try:
            return raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            encoding = resp.apparent_encoding or "utf-8"
            return raw_bytes.decode(encoding, errors="replace")
    return resp.text


def extract_title_and_links(html: str, base_url: str, allowed_hosts: set[str]) -> tuple[str, list[str]]:
    """Extract <title> and normalized same-scope hyperlinks from an HTML document."""
    soup = BeautifulSoup(html, "lxml")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""

    links: list[str] = []
    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        joined = urljoin(base_url, href)
        norm = normalize_url(joined)
        if is_crawlable_url(norm, allowed_hosts):
            links.append(norm)

    return title, list(dict.fromkeys(links))


def _enqueue_url(
    domain_queues: dict[str, deque[str]],
    queued_or_visited: set[str],
    url: str,
) -> None:
    if url in queued_or_visited:
        return
    host = urlparse(url).netloc.lower()
    canonical_host = host[4:] if host.startswith("www.") else host
    domain_queues.setdefault(canonical_host, deque()).append(url)
    queued_or_visited.add(url)


def _pop_round_robin(
    domain_queues: dict[str, deque[str]],
    domain_order: list[str],
    cursor: int,
) -> tuple[str | None, int]:
    """Pop one URL in round-robin order across domains so no site starves another."""
    if not domain_order:
        return None, cursor
    n = len(domain_order)
    for offset in range(n):
        idx = (cursor + offset) % n
        q = domain_queues[domain_order[idx]]
        if q:
            return q.popleft(), (idx + 1) % n
    return None, cursor


def crawl_sites(
    seeds: list[str],
    output_path: Path,
    max_pages: int = 500,
    min_delay: float = 1.0,
    user_agent: str = DEFAULT_USER_AGENT,
) -> dict:
    """Crawl public CoComply websites starting from seeds and write raw JSON output."""
    allowed_hosts = build_allowed_hosts(seeds)
    session = create_http_session(user_agent)
    policy = DomainPolicyManager(session=session, user_agent=user_agent, min_delay_seconds=min_delay)

    domain_queues: dict[str, deque[str]] = {}
    queued_or_visited: set[str] = set()

    for seed in seeds:
        norm_seed = normalize_url(seed)
        if is_crawlable_url(norm_seed, allowed_hosts):
            _enqueue_url(domain_queues, queued_or_visited, norm_seed)

    sitemap_candidates: list[str] = []
    for seed in seeds:
        sitemap_candidates.extend(policy.get_sitemaps(seed))
    sitemap_urls = discover_sitemap_urls(sitemap_candidates, session, policy, allowed_hosts)
    for sm_page in sitemap_urls:
        _enqueue_url(domain_queues, queued_or_visited, sm_page)

    public_guide_sections: dict[str, tuple[str, str]] = {}
    if "support.cocomply.ai" in allowed_hosts:
        public_guide_sections = fetch_public_support_guide_modules(session, policy)

    domain_order = list(domain_queues.keys())
    rr_cursor = 0
    initial_total = sum(len(q) for q in domain_queues.values())
    LOGGER.info("Initial queue size: %d URLs across %s (%d from sitemaps)", initial_total, domain_order, len(sitemap_urls))

    pages: list[ScrapedPage] = []
    visited_final_urls: set[str] = set()
    skipped_robots = 0
    skipped_non_html = 0
    skipped_redirect = 0
    failed = 0

    while len(pages) < max_pages:
        url, rr_cursor = _pop_round_robin(domain_queues, domain_order, rr_cursor)
        if url is None:
            break
        if not policy.can_fetch(url):
            skipped_robots += 1
            LOGGER.debug("Blocked by robots.txt: %s", url)
            continue

        try:
            policy.wait_for_rate_limit(url)
            resp = session.get(url, timeout=20, allow_redirects=True)
        except requests.RequestException as exc:
            failed += 1
            LOGGER.warning("Request failed for %s: %s", url, exc)
            continue

        final_url = normalize_url(resp.url)
        if not is_crawlable_url(final_url, allowed_hosts):
            skipped_redirect += 1
            LOGGER.info("Skipping out-of-scope or auth redirect: %s -> %s", url, final_url)
            continue
        if final_url != url and not policy.can_fetch(final_url):
            skipped_robots += 1
            continue
        if final_url in visited_final_urls:
            continue
        visited_final_urls.add(final_url)

        if resp.status_code != 200:
            failed += 1
            LOGGER.debug("HTTP %d for %s", resp.status_code, final_url)
            continue

        content_type = resp.headers.get("Content-Type", "").lower()
        if "text/html" not in content_type and "application/xhtml+xml" not in content_type:
            skipped_non_html += 1
            continue

        html = decode_html_response(resp)
        title, discovered_links = extract_title_and_links(html, final_url, allowed_hosts)
        for link in discovered_links:
            _enqueue_url(domain_queues, queued_or_visited, link)
            host = urlparse(link).netloc.lower()
            canonical_host = host[4:] if host.startswith("www.") else host
            if canonical_host not in domain_order:
                domain_order.append(canonical_host)

        guide_override = public_guide_sections.get(final_url)
        pages.append(
            ScrapedPage(
                url=final_url,
                requested_url=url,
                domain=urlparse(final_url).netloc.lower(),
                status_code=resp.status_code,
                title=guide_override[0] if guide_override else title,
                content_type=content_type.split(";")[0].strip(),
                fetched_at=datetime.now(timezone.utc).isoformat(),
                html=html,
                markdown_content=guide_override[1] if guide_override else "",
            )
        )
        LOGGER.info("[%d/%d] Crawled %s (%s)", len(pages), max_pages, final_url, title[:60])

    payload = {
        "metadata": {
            "crawled_at": datetime.now(timezone.utc).isoformat(),
            "seeds": seeds,
            "user_agent": user_agent,
            "min_delay_seconds": min_delay,
            "stats": {
                "pages_fetched": len(pages),
                "urls_discovered": len(queued_or_visited),
                "sitemap_urls_discovered": len(sitemap_urls),
                "skipped_robots": skipped_robots,
                "skipped_non_html": skipped_non_html,
                "skipped_redirect": skipped_redirect,
                "failed": failed,
            },
        },
        "pages": [asdict(page) for page in pages],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Saved %d raw pages to %s", len(pages), output_path)
    return payload["metadata"]["stats"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Crawl public pages from CoComply websites.")
    parser.add_argument(
        "--seeds",
        nargs="+",
        default=DEFAULT_SEEDS,
        help="Seed URLs to crawl (default: cocomply.ai and support.cocomply.ai).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/scraped_pages.json"),
        help="Output JSON path for raw scraped pages.",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=500,
        help="Maximum number of HTML pages to fetch.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Minimum delay in seconds between requests per host.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    stats = crawl_sites(
        seeds=args.seeds,
        output_path=args.output,
        max_pages=args.max_pages,
        min_delay=args.delay,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
