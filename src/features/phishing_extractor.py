from __future__ import annotations

import ipaddress
import math
import re
import socket
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup


PAAS_HOST_SUFFIXES = (
    "pages.dev",
    "web.app",
    "firebaseapp.com",
    "vercel.app",
    "netlify.app",
    "weeblysite.com",
    "workers.dev",
    "herokuapp.com",
    "duckdns.org",
    "a2hosted.com",
    "xsph.ru",
    "lima-city.de",
    "blogspot.com",
    "glitch.me",
    "000webhostapp.com",
)

IMPERSONATED_BRAND_TOKENS = (
    "paypal",
    "apple",
    "icloud",
    "microsoft",
    "office365",
    "outlook",
    "google",
    "gmail",
    "facebook",
    "instagram",
    "whatsapp",
    "netflix",
    "amazon",
    "coinbase",
    "binance",
    "metamask",
    "ledger",
    "chase",
    "wellsfargo",
    "bankofamerica",
    "dhl",
    "fedex",
    "usps",
    "signin",
    "webmail",
    "verify",
    "wallet",
)

URL_DEALIASED_FEATURES = [
    "host_len_no_www",
    "tld_len",
    "n_subdomains",
    "is_ip",
    "is_paas_host",
    "host_hyphens",
    "host_dots",
    "host_entropy",
    "host_digit_ratio",
    "max_digit_run",
    "has_obfuscation",
    "obfuscation_count",
    "n_query_params",
    "brand_in_subdomain_or_path",
    "suspicious_tld_flag",
    "tld_legit_prior",
]

DOM_STRUCTURAL_FEATURES = [
    "LineOfCode",
    "LargestLineLength",
    "HasTitle",
    "DomainTitleMatchScore",
    "URLTitleMatchScore",
    "HasFavicon",
    "Robots",
    "IsResponsive",
    "NoOfURLRedirect",
    "NoOfSelfRedirect",
    "HasDescription",
    "NoOfPopup",
    "NoOfiFrame",
    "HasExternalFormSubmit",
    "HasSocialNet",
    "HasSubmitButton",
    "HasHiddenFields",
    "HasPasswordField",
    "Bank",
    "Pay",
    "Crypto",
    "HasCopyrightInfo",
    "NoOfImage",
    "NoOfCSS",
    "NoOfJS",
    "NoOfSelfRef",
    "NoOfEmptyRef",
    "NoOfExternalRef",
    "self_ref_ratio",
    "total_links",
    "js_per_loc",
    "rich_site_score",
]

PROD_URL_DOM_FEATURES = URL_DEALIASED_FEATURES + DOM_STRUCTURAL_FEATURES

SUSPICIOUS_TLDS = {
    "gq", "tk", "ml", "cf", "ga", "xyz", "top", "club", "icu", "buzz",
    "work", "click", "link", "pw", "cc", "ru", "su", "quest", "cam", "cfd",
}

MULTI_PART_TLDS = {"co.uk", "org.uk", "ac.uk", "co.id", "or.id", "ac.id", "com.au", "com.br", "co.jp"}


def _parse_url_parts(url: str) -> tuple[str, str, str, str]:
    raw = str(url).strip()
    if "://" not in raw:
        raw = "https://" + raw
    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower().strip(".")
    path_q = (parsed.path or "") + (("?" + parsed.query) if parsed.query else "")
    return raw, host, parsed.scheme.lower(), path_q


def extract_root_domain(url: str) -> str:
    """Return root domain for leakage-free GroupKFold splitting."""
    _, host, _, _ = _parse_url_parts(url)
    parts = [p for p in host.split(".") if p]
    if len(parts) >= 3 and ".".join(parts[-2:]) in MULTI_PART_TLDS:
        return ".".join(parts[-3:])
    if len(parts) >= 2:
        return ".".join(parts[-2:])
    return host or "unknown"


def extract_tld(host: str) -> str:
    parts = [p for p in host.split(".") if p]
    return parts[-1] if len(parts) >= 2 else ""


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    n = len(text)
    counts = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    return float(-sum((c / n) * math.log2(c / n) for c in counts.values()))


def extract_lexical_features_batch(
    urls: pd.Series,
    tld_prior_map: dict[str, float] | None = None,
    default_prior: float = 0.55,
) -> pd.DataFrame:
    """Extract protocol/www-invariant host & risk lexical features for DataFrame training or inference."""
    rows = []
    for u in urls:
        raw, host, _, path_q = _parse_url_parts(u)
        host_no_www = host[4:] if host.startswith("www.") else host
        parts = [p for p in host_no_www.split(".") if p]
        tld = parts[-1] if len(parts) >= 2 else ""
        # Subdomain count beyond root.tld
        root_parts = 3 if (len(parts) >= 3 and ".".join(parts[-2:]) in MULTI_PART_TLDS) else 2
        n_sub = max(0, len(parts) - root_parts)
        subdomain_str = ".".join(parts[:-root_parts]) if n_sub > 0 else ""
        root_label = parts[-root_parts] if len(parts) >= root_parts else host_no_www

        is_ip = int(bool(re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}", host)))
        is_paas = int(any(host == s or host.endswith("." + s) for s in PAAS_HOST_SUFFIXES))
        host_digits = sum(c.isdigit() for c in host_no_www)
        digit_runs = [len(m) for m in re.findall(r"\d+", host_no_www)]
        obf_count = raw.count("@") + len(re.findall(r"%[0-9a-fA-F]{2}", raw))

        # Brand impersonation: brand token appears in subdomain or path while NOT the registered root brand
        sub_and_path = (subdomain_str + " " + path_q).lower()
        brand_hit = int(any((tok in sub_and_path) and (tok not in root_label) for tok in IMPERSONATED_BRAND_TOKENS))

        tld_prior = float(tld_prior_map.get(tld, default_prior)) if tld_prior_map else default_prior
        rows.append({
            "host_len_no_www": len(host_no_www),
            "tld_len": len(tld),
            "n_subdomains": n_sub,
            "is_ip": is_ip,
            "is_paas_host": is_paas,
            "host_hyphens": host_no_www.count("-"),
            "host_dots": host_no_www.count("."),
            "host_entropy": round(_shannon_entropy(host_no_www), 5),
            "host_digit_ratio": round(host_digits / max(1, len(host_no_www)), 5),
            "max_digit_run": max(digit_runs, default=0),
            "has_obfuscation": int(obf_count > 0),
            "obfuscation_count": obf_count,
            "n_query_params": raw.count("=") + raw.count("&") + raw.count("?"),
            "brand_in_subdomain_or_path": brand_hit,
            "suspicious_tld_flag": int(tld in SUSPICIOUS_TLDS),
            "tld_legit_prior": round(tld_prior, 6),
        })
    return pd.DataFrame(rows, index=urls.index)


def compute_dom_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute scale-invariant DOM structural ratios from raw DOM counts."""
    out = df.copy()
    total_links = out["NoOfSelfRef"] + out["NoOfExternalRef"] + out["NoOfEmptyRef"]
    out["self_ref_ratio"] = out["NoOfSelfRef"] / (1.0 + out["NoOfSelfRef"] + out["NoOfExternalRef"])
    out["total_links"] = total_links
    out["js_per_loc"] = out["NoOfJS"] / np.maximum(1.0, out["LineOfCode"])
    out["rich_site_score"] = (
        out["HasFavicon"]
        + out["HasDescription"]
        + out["HasSocialNet"]
        + out["HasCopyrightInfo"]
        + out["IsResponsive"]
    )
    return out


def build_phiusiil_feature_frame(
    df: pd.DataFrame,
    tld_prior_map: dict[str, float] | None = None,
    default_prior: float = 0.55,
) -> pd.DataFrame:
    """Build exact production URL+DOM feature DataFrame from PhiUSIIL records."""
    lex = extract_lexical_features_batch(df["URL"], tld_prior_map=tld_prior_map, default_prior=default_prior)
    raw_dom_cols = [
        "LineOfCode", "LargestLineLength", "HasTitle", "DomainTitleMatchScore",
        "URLTitleMatchScore", "HasFavicon", "Robots", "IsResponsive",
        "NoOfURLRedirect", "NoOfSelfRedirect", "HasDescription", "NoOfPopup",
        "NoOfiFrame", "HasExternalFormSubmit", "HasSocialNet", "HasSubmitButton",
        "HasHiddenFields", "HasPasswordField", "Bank", "Pay", "Crypto",
        "HasCopyrightInfo", "NoOfImage", "NoOfCSS", "NoOfJS", "NoOfSelfRef",
        "NoOfEmptyRef", "NoOfExternalRef",
    ]
    dom = compute_dom_derived_features(df[raw_dom_cols].reset_index(drop=True))
    return pd.concat([lex.reset_index(drop=True), dom], axis=1)[PROD_URL_DOM_FEATURES]


def fit_tld_prior_map(urls: pd.Series, labels: pd.Series, smoothing: float = 25.0) -> tuple[dict[str, float], float]:
    """Fit Bayesian-smoothed P(legit | TLD) strictly on training fold to prevent leakage."""
    tlds = urls.map(lambda u: extract_tld(_parse_url_parts(u)[1]))
    prior = float(labels.mean())
    tmp = pd.DataFrame({"tld": tlds, "y": labels.values})
    grp = tmp.groupby("tld")["y"].agg(["count", "mean"])
    smoothed = (grp["count"] * grp["mean"] + smoothing * prior) / (grp["count"] + smoothing)
    return smoothed.to_dict(), prior


def validate_safe_public_url(url: str) -> str:
    """Validate URL scheme and block SSRF targets (loopback, private, link-local, metadata IPs)."""
    raw, host, scheme, _ = _parse_url_parts(url)
    if scheme not in ("http", "https"):
        raise ValueError("Only http and https URLs are allowed.")
    if not host or host in ("localhost",) or host.endswith(".local") or host.endswith(".internal"):
        raise ValueError("Local or internal hostnames are blocked for security.")
    try:
        ip_obj = ipaddress.ip_address(host)
        if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_multicast or ip_obj.is_reserved:
            raise ValueError("Private or reserved IP targets are blocked.")
    except ValueError as exc:
        if "blocked" in str(exc):
            raise
        # Resolve DNS to verify public IP
        try:
            infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
        except socket.gaierror:
            # Unreachable host handled cleanly in live scan fallback
            return raw
        for info in infos:
            addr = info[4][0]
            ip_obj = ipaddress.ip_address(addr)
            if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_multicast or ip_obj.is_reserved:
                raise ValueError(f"Resolved IP {addr} is non-public and blocked.")
    return raw


def _title_match_score(domain_no_www: str, title: str) -> float:
    if not title or not domain_no_www:
        return 0.0
    dom_compact = re.sub(r"[^a-z0-9]", "", domain_no_www.split(".")[0].lower())
    tokens = [t.lower() for t in re.findall(r"[a-zA-Z0-9]{2,}", title)]
    if not tokens or not dom_compact:
        return 0.0
    matched_chars = sum(len(t) for t in tokens if t in dom_compact)
    return round(min(100.0, (matched_chars / max(1, len(dom_compact))) * 100.0), 3)


@dataclass
class LiveScanExtraction:
    normalized_url: str
    reachable: bool
    http_status: int | None
    waf_phishing_flag: bool
    bot_blocked: bool
    page_title: str
    error: str | None
    features: dict[str, float]


def extract_live_url_and_dom(
    url: str,
    tld_prior_map: dict[str, float] | None = None,
    default_prior: float = 0.55,
    timeout_sec: float = 5.5,
    fetch_dom: bool = True,
) -> LiveScanExtraction:
    """Safely inspect a live URL + HTML DOM and return canonical production features."""
    norm_url = validate_safe_public_url(url)
    _, host, _, _ = _parse_url_parts(norm_url)
    host_no_www = host[4:] if host.startswith("www.") else host

    lex_df = extract_lexical_features_batch(
        pd.Series([norm_url]),
        tld_prior_map=tld_prior_map,
        default_prior=default_prior,
    )
    lex_dict = {k: float(v) for k, v in lex_df.iloc[0].to_dict().items()}

    dom_defaults: dict[str, float] = {k: 0.0 for k in DOM_STRUCTURAL_FEATURES}
    if not fetch_dom:
        return LiveScanExtraction(
            normalized_url=norm_url,
            reachable=False,
            http_status=None,
            waf_phishing_flag=False,
            bot_blocked=False,
            page_title="",
            error="DOM fetch disabled (URL-only mode)",
            features={**lex_dict, **dom_defaults},
        )

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }

    try:
        resp = requests.get(norm_url, headers=headers, timeout=timeout_sec, allow_redirects=True, stream=True)
        chunks = []
        total_bytes = 0
        for chunk in resp.iter_content(chunk_size=16384):
            if chunk:
                chunks.append(chunk)
                total_bytes += len(chunk)
                if total_bytes >= 450_000:
                    break
        raw_bytes = b"".join(chunks)
        encoding = resp.encoding or "utf-8"
        html = raw_bytes.decode(encoding, errors="replace")
        status_code = int(resp.status_code)
    except Exception as exc:
        return LiveScanExtraction(
            normalized_url=norm_url,
            reachable=False,
            http_status=None,
            waf_phishing_flag=False,
            bot_blocked=False,
            page_title="",
            error=str(exc)[:180],
            features={**lex_dict, **dom_defaults},
        )

    soup = BeautifulSoup(html, "html.parser")
    lines = html.splitlines()
    loc = len(lines)
    largest_line = max((len(ln) for ln in lines), default=0)
    title_str = (soup.title.string or "").strip() if soup.title and soup.title.string else ""
    lower_html = html.lower()
    lower_title = title_str.lower()

    waf_phishing_flag = (
        "suspected phishing" in lower_title
        or "deceptive site" in lower_title
        or "phishing warning" in lower_title
    )
    bot_blocked = (status_code in (403, 429, 503)) and not waf_phishing_flag and loc < 200

    final_host = (urlparse(resp.url).hostname or host).lower()
    n_redirects = len(resp.history)
    n_self_redir = sum(1 for h in resp.history if (urlparse(h.url).hostname or "").lower() == final_host)

    has_desc = int(bool(soup.find("meta", attrs={"name": re.compile(r"^description$", re.I)})))
    has_vp = int(bool(soup.find("meta", attrs={"name": re.compile(r"^viewport$", re.I)})))
    has_fav = int(bool(soup.find("link", rel=re.compile(r"icon", re.I))))
    has_robots = int(bool(soup.find("meta", attrs={"name": re.compile(r"^robots$", re.I)})))
    has_copy = int(("copyright" in lower_html) or ("\u00a9" in html) or ("&copy;" in lower_html))
    has_pw = int(bool(soup.find("input", attrs={"type": re.compile(r"password", re.I)})))
    has_hidden = int(bool(soup.find("input", attrs={"type": re.compile(r"hidden", re.I)})))
    has_submit = int(bool(soup.find("button") or soup.find("input", attrs={"type": re.compile(r"submit", re.I)})))

    forms = soup.find_all("form")
    ext_form = 0
    for frm in forms:
        act = (frm.get("action") or "").strip().lower()
        if act.startswith("http") and host_no_www not in act:
            ext_form = 1
            break

    links = [a.get("href", "").strip() for a in soup.find_all("a", href=True)]
    social_pat = re.compile(r"(facebook|twitter|x\.com|linkedin|instagram|youtube|github)\.com", re.I)
    has_social = int(any(social_pat.search(h) for h in links))
    n_empty_ref = sum(1 for h in links if h in ("", "#", "javascript:void(0)", "javascript:;"))
    n_ext_ref = sum(1 for h in links if h.startswith("http") and host_no_www not in h.lower())
    n_self_ref = max(0, len(links) - n_empty_ref - n_ext_ref)

    n_img = len(soup.find_all("img"))
    n_css = len(soup.find_all("link", rel=re.compile(r"stylesheet", re.I)))
    n_js = len(soup.find_all("script"))
    n_iframe = len(soup.find_all("iframe"))
    n_popup = lower_html.count("window.open")

    dom_match = _title_match_score(host_no_www, title_str)
    url_match = _title_match_score(host_no_www + " " + norm_url, title_str)

    dom_vals: dict[str, Any] = {
        "LineOfCode": float(loc),
        "LargestLineLength": float(largest_line),
        "HasTitle": float(int(bool(title_str))),
        "DomainTitleMatchScore": float(dom_match),
        "URLTitleMatchScore": float(url_match),
        "HasFavicon": float(has_fav),
        "Robots": float(has_robots),
        "IsResponsive": float(has_vp),
        "NoOfURLRedirect": float(min(1, n_redirects)),
        "NoOfSelfRedirect": float(min(1, n_self_redir)),
        "HasDescription": float(has_desc),
        "NoOfPopup": float(n_popup),
        "NoOfiFrame": float(n_iframe),
        "HasExternalFormSubmit": float(ext_form),
        "HasSocialNet": float(has_social),
        "HasSubmitButton": float(has_submit),
        "HasHiddenFields": float(has_hidden),
        "HasPasswordField": float(has_pw),
        "Bank": float(int("bank" in lower_html or "banking" in lower_html)),
        "Pay": float(int("payment" in lower_html or "checkout" in lower_html or "pay" in lower_title)),
        "Crypto": float(int("crypto" in lower_html or "wallet" in lower_html or "solana" in lower_html)),
        "HasCopyrightInfo": float(has_copy),
        "NoOfImage": float(n_img),
        "NoOfCSS": float(n_css),
        "NoOfJS": float(n_js),
        "NoOfSelfRef": float(n_self_ref),
        "NoOfEmptyRef": float(n_empty_ref),
        "NoOfExternalRef": float(n_ext_ref),
    }
    dom_df = compute_dom_derived_features(pd.DataFrame([dom_vals]))
    dom_vals_full = {k: float(v) for k, v in dom_df.iloc[0].to_dict().items()}

    return LiveScanExtraction(
        normalized_url=norm_url,
        reachable=True,
        http_status=status_code,
        waf_phishing_flag=waf_phishing_flag,
        bot_blocked=bot_blocked,
        page_title=title_str[:160],
        error=None,
        features={**lex_dict, **dom_vals_full},
    )
