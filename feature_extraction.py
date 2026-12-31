"""URL-only feature extraction shared by training and prediction."""

from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlsplit

FEATURE_NAMES = [
    "url_length",
    "dot_count",
    "special_char_count",
    "has_https",
    "has_ip_address",
    "subdomain_count",
    "suspicious_keyword_count",
    "uses_shortener",
    "has_at_symbol",
    "suspicious_pattern_count",
]

SUSPICIOUS_KEYWORDS = {
    "account", "authentication", "banking", "confirm", "login", "secure",
    "signin", "update", "verify", "wallet", "webscr",
}
SHORTENERS = {
    "bit.ly", "goo.gl", "tinyurl.com", "t.co", "ow.ly", "is.gd",
    "buff.ly", "cutt.ly", "rb.gy", "shorturl.at",
}
SPECIAL_CHARACTERS = set("@?=&_%~-+#")
SUSPICIOUS_PATTERNS = (
    re.compile(r"@"),
    re.compile(r"//.+//"),
    re.compile(r"(?:%[0-9a-fA-F]{2}){2,}"),
    re.compile(r"(?:https?[-.:]|www\d*\.)", re.IGNORECASE),
    re.compile(r"\.{2,}"),
    re.compile(r"-{2,}"),
)


def normalize_url(value: str) -> str:
    """Normalize a user-supplied URL without making a network request."""
    if not isinstance(value, str):
        raise ValueError("Enter a valid website URL.")
    value = value.strip()
    if not value or len(value) > 2048 or any(ord(char) < 32 for char in value):
        raise ValueError("Enter a URL between 1 and 2048 characters without control characters.")
    if re.match(r"^(?:javascript|data|file|ftp|mailto):", value, re.IGNORECASE):
        raise ValueError("Only valid HTTP or HTTPS website URLs can be analyzed.")
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", value):
        value = "https://" + value
    if len(value) > 2048:
        raise ValueError("Enter a URL between 1 and 2048 characters without control characters.")
    parsed = urlsplit(value)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Only valid HTTP or HTTPS website URLs can be analyzed.")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError("The URL contains an invalid port.") from exc
    return value


def extract_features(value: str) -> dict[str, int]:
    """Return ten numeric features derived from a URL; never resolve or visit it."""
    url = normalize_url(value)
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower().rstrip(".")
    try:
        ipaddress.ip_address(host)
        is_ip = 1
        subdomains = 0
    except ValueError:
        is_ip = 0
        labels = [part for part in host.split(".") if part]
        subdomains = max(0, len(labels) - 2)

    lowered = url.lower()
    return {
        "url_length": len(url),
        "dot_count": host.count("."),
        "special_char_count": sum(char in SPECIAL_CHARACTERS for char in url),
        "has_https": int(parsed.scheme.lower() == "https"),
        "has_ip_address": is_ip,
        "subdomain_count": subdomains,
        "suspicious_keyword_count": sum(keyword in lowered for keyword in SUSPICIOUS_KEYWORDS),
        "uses_shortener": int(host in SHORTENERS),
        "has_at_symbol": int("@" in url),
        "suspicious_pattern_count": sum(bool(pattern.search(url)) for pattern in SUSPICIOUS_PATTERNS),
    }
