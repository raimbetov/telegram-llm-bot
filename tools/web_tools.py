"""
Web scraping and URL fetching tools.

This module provides functionality to:
- Fetch web page content
- Extract text and metadata from HTML
- Handle JavaScript-heavy sites with Playwright (optional)
"""

import ipaddress
import logging
import socket
import requests
from typing import Dict, Any, Optional, Tuple
from urllib.parse import urlparse, urljoin
import re

logger = logging.getLogger(__name__)

# Follow redirects manually so every hop can be re-checked; a public URL that
# 302s to 169.254.169.254 would otherwise sail straight past the guard.
MAX_REDIRECTS = 5

# Hard ceiling on how much we pull down. The 8000-char truncation happens after
# parsing, so without this a link to a multi-gigabyte file is read fully into
# memory first. The SSRF guard bounds *where* we connect; this bounds how much.
MAX_RESPONSE_BYTES = 2 * 1024 * 1024


def _check_public_url(url: str) -> Tuple[bool, str]:
    """
    Reject URLs that resolve to anything other than a public address.

    The fetch tool takes a URL chosen by whoever is talking to the bot, so
    without this it doubles as a probe for loopback services, private subnets,
    and cloud metadata endpoints.

    Note this is best-effort: a hostname re-resolved between the check and the
    request (DNS rebinding) can still slip through. Blocking that properly
    means pinning the connection to the validated IP.

    Returns:
        (allowed, reason) -- reason is empty when allowed
    """
    parsed = urlparse(url)

    if parsed.scheme not in ("http", "https"):
        return False, f"only http and https URLs can be fetched (got {parsed.scheme or 'no scheme'})"

    host = parsed.hostname
    if not host:
        return False, "URL has no host"

    try:
        addrinfo = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as e:
        return False, f"could not resolve host: {e}"

    for info in addrinfo:
        try:
            ip = ipaddress.ip_address(info[4][0])
        except ValueError:
            continue
        # is_global alone isn't enough (it accepts some multicast), and neither
        # are the others: only it rejects carrier-grade NAT, 100.64.0.0/10.
        if (
            not ip.is_global
            or ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            return False, f"host resolves to non-public address {ip}"

    return True, ""


def fetch_url(url: str, use_playwright: bool = False, timeout: int = 10) -> Dict[str, Any]:
    """
    Fetch content from a URL.

    Args:
        url: URL to fetch
        use_playwright: Whether to use Playwright for JavaScript-heavy sites
        timeout: Request timeout in seconds

    Returns:
        Dictionary with keys:
        - success: bool
        - url: str (original URL)
        - title: str (page title)
        - content: str (extracted text content)
        - error: str (error message if failed)
    """
    try:
        # Validate URL
        parsed = urlparse(url)
        if not parsed.scheme or not parsed.netloc:
            return {
                "success": False,
                "url": url,
                "error": "Invalid URL format"
            }

        allowed, reason = _check_public_url(url)
        if not allowed:
            logger.warning(f"Blocked fetch of {url}: {reason}")
            return {
                "success": False,
                "url": url,
                "error": f"Refusing to fetch this URL: {reason}"
            }

        if use_playwright:
            return _fetch_with_playwright(url, timeout)
        else:
            return _fetch_with_requests(url, timeout)

    except Exception as e:
        logger.error(f"Error fetching URL {url}: {e}")
        return {
            "success": False,
            "url": url,
            "error": str(e)
        }


def _read_capped(response, max_bytes: int) -> bytes:
    """
    Read at most `max_bytes` of a streamed response body.

    Args:
        response: A `requests` response opened with stream=True
        max_bytes: Ceiling on bytes read

    Returns:
        The body, truncated at the cap
    """
    chunks = []
    total = 0
    for chunk in response.iter_content(chunk_size=64 * 1024):
        chunks.append(chunk)
        total += len(chunk)
        if total >= max_bytes:
            logger.warning(
                f"Response from {response.url} exceeded {max_bytes} bytes; truncating"
            )
            break
    return b"".join(chunks)[:max_bytes]


def _fetch_with_requests(url: str, timeout: int) -> Dict[str, Any]:
    """Fetch URL using requests + BeautifulSoup."""
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        raise ImportError("Please install beautifulsoup4: pip install beautifulsoup4")

    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    }

    # Manual redirect handling: each hop is validated before it is requested.
    current = url
    for _ in range(MAX_REDIRECTS + 1):
        response = requests.get(
            url=current,
            headers=headers,
            timeout=timeout,
            allow_redirects=False,
            stream=True,  # so the body isn't buffered before the size check
        )

        if response.status_code not in (301, 302, 303, 307, 308):
            break

        response.close()
        location = response.headers.get("Location")
        if not location:
            break

        current = urljoin(current, location)
        allowed, reason = _check_public_url(current)
        if not allowed:
            raise ValueError(f"Refusing to follow redirect to {current}: {reason}")
    else:
        raise ValueError(f"Too many redirects (>{MAX_REDIRECTS}) starting from {url}")

    try:
        response.raise_for_status()
        body = _read_capped(response, MAX_RESPONSE_BYTES)
    finally:
        response.close()

    soup = BeautifulSoup(body, 'html.parser')

    # Remove script and style elements
    for script in soup(['script', 'style', 'nav', 'footer', 'header']):
        script.decompose()

    # `.string` is None for an empty <title></title>, so the truthiness check on
    # soup.title isn't enough -- .strip() on None aborted an otherwise fine fetch
    # and reported it to the model as a failure.
    title = (soup.title.get_text(strip=True) if soup.title else "") or "No title"

    # Extract main content
    # Try to find main content area
    main_content = (
        soup.find('main') or
        soup.find('article') or
        soup.find('div', {'class': re.compile(r'content|article|post', re.I)}) or
        soup.body
    )

    if main_content:
        text = main_content.get_text(separator='\n', strip=True)
    else:
        text = soup.get_text(separator='\n', strip=True)

    # Clean up excessive whitespace
    text = re.sub(r'\n\s*\n', '\n\n', text)
    text = '\n'.join(line.strip() for line in text.split('\n'))

    # Limit content length (approximately 8000 chars to avoid token limits)
    if len(text) > 8000:
        text = text[:8000] + "\n\n[Content truncated...]"

    return {
        "success": True,
        "url": current,  # final URL after any redirects
        "title": title,
        "content": text,
    }


def _fetch_with_playwright(url: str, timeout: int) -> Dict[str, Any]:
    """Fetch URL using Playwright for JavaScript-heavy sites."""
    try:
        from playwright.sync_api import sync_playwright
        from bs4 import BeautifulSoup
    except ImportError:
        raise ImportError(
            "Please install playwright: pip install playwright && playwright install"
        )

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        try:
            page.goto(url, timeout=timeout * 1000, wait_until='networkidle')

            # Get page content
            html = page.content()
            title = page.title()

            soup = BeautifulSoup(html, 'html.parser')

            # Remove script and style elements
            for script in soup(['script', 'style', 'nav', 'footer', 'header']):
                script.decompose()

            # Extract main content
            main_content = (
                soup.find('main') or
                soup.find('article') or
                soup.find('div', {'class': re.compile(r'content|article|post', re.I)}) or
                soup.body
            )

            if main_content:
                text = main_content.get_text(separator='\n', strip=True)
            else:
                text = soup.get_text(separator='\n', strip=True)

            # Clean up
            text = re.sub(r'\n\s*\n', '\n\n', text)
            text = '\n'.join(line.strip() for line in text.split('\n'))

            if len(text) > 8000:
                text = text[:8000] + "\n\n[Content truncated...]"

            return {
                "success": True,
                "url": url,
                "title": title,
                "content": text,
            }

        finally:
            browser.close()


def extract_urls(text: str) -> list:
    """
    Extract URLs from text.

    Args:
        text: Text to search for URLs

    Returns:
        List of URLs found in the text
    """
    url_pattern = re.compile(
        r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
    )
    return url_pattern.findall(text)
