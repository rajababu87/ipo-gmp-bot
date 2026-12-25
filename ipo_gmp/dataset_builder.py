"""Async builder that populates historical_ipos.csv with 200+ real Indian IPOs.

Scrapes settled/closed Mainboard and SME IPOs from IPO Master's paginated GMP
archive and individual IPO detail pages (financials, KPIs, peer P/E, Fresh/OFS,
final subscription, and final GMP %) to build a real local ML training dataset.
"""

from __future__ import annotations

import asyncio
import csv
import logging
import re
import statistics
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import httpx
from bs4 import BeautifulSoup

from .models import IpoCategory, IpoStatus
from .predictor import DEFAULT_DATASET_PATH
from .scraper import DEFAULT_HEADERS, IPOMASTER_URL, IST, parse_ipomaster_html

logger = logging.getLogger(__name__)

CSV_COLUMNS = [
    "name",
    "category",
    "issue_size_cr",
    "fresh_issue_ratio",
    "pe_ratio",
    "industry_pe",
    "revenue_growth_pct",
    "pat_growth_pct",
    "pat_margin_pct",
    "ronw_pct",
    "debt_to_equity",
    "subscription_x",
    "gmp_percent",
]

_NUM_RE = re.compile(r"([+\-−]?)\s*₹?\s*(\d{1,3}(?:,\d{2,3})*(?:\.\d+)?|\d+(?:\.\d+)?)")


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _parse_num(text: str) -> Optional[float]:
    s = _clean(text)
    if not s or s in {"-", "—", "–", "N/A", "NA"}:
        return None
    m = _NUM_RE.search(s)
    if not m:
        return None
    sign, raw = m.groups()
    val = float(raw.replace(",", ""))
    if sign in {"-", "−"}:
        val = -val
    return val


def _is_full_fy_header(header: str) -> bool:
    h = header.lower()
    return "mar" in h or bool(re.match(r"^fy\s*20\d{2}$", h))


def _slug_from_gmp_url(url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    m = re.search(r"/ipo/([^/]+)/gmp", url)
    return m.group(1) if m else None


def parse_ipomaster_detail_html(html: str) -> dict[str, Optional[float]]:
    """Extract fundamental & valuation metrics from https://ipomaster.net/ipos/<slug>."""
    soup = BeautifulSoup(html, "html.parser")
    full_text = _clean(soup.get_text(" "))

    result: dict[str, Optional[float]] = {
        "issue_size_cr": None,
        "fresh_issue_ratio": None,
        "pe_ratio": None,
        "industry_pe": None,
        "revenue_growth_pct": None,
        "pat_growth_pct": None,
        "pat_margin_pct": None,
        "ronw_pct": None,
        "debt_to_equity": None,
        "subscription_x": None,
    }

    # 1. Issue size + Fresh Issue / OFS breakdown
    fresh_cr: Optional[float] = None
    ofs_cr: Optional[float] = None
    total_cr: Optional[float] = None

    m_total = re.search(
        r"Total\s+issue\s+size\s+₹\s*(\d+(?:,\d+)*(?:\.\d+)?)\s*Cr",
        full_text,
        re.I,
    )
    if m_total:
        total_cr = float(m_total.group(1).replace(",", ""))
        result["issue_size_cr"] = round(total_cr, 2)

    m_fresh = re.search(
        r"Fresh\s+issue\s+₹\s*(\d+(?:,\d+)*(?:\.\d+)?)\s*Cr",
        full_text,
        re.I,
    )
    if m_fresh:
        fresh_cr = float(m_fresh.group(1).replace(",", ""))

    m_ofs = re.search(
        r"Offer\s+for\s+sale\s+₹\s*(\d+(?:,\d+)*(?:\.\d+)?)\s*Cr",
        full_text,
        re.I,
    )
    if m_ofs:
        ofs_cr = float(m_ofs.group(1).replace(",", ""))

    if re.search(r"100%\s*Offer\s+for\s+Sale|entirely\s+an\s+offer\s+for\s+sale", full_text, re.I):
        result["fresh_issue_ratio"] = 0.0
    elif re.search(r"entirely\s+a\s+fresh\s+issue|100%\s*fresh\s+issue", full_text, re.I):
        result["fresh_issue_ratio"] = 1.0
    elif fresh_cr is not None and total_cr and total_cr > 0:
        result["fresh_issue_ratio"] = round(min(1.0, max(0.0, fresh_cr / total_cr)), 3)
    elif ofs_cr is not None and total_cr and total_cr > 0:
        result["fresh_issue_ratio"] = round(min(1.0, max(0.0, 1.0 - ofs_cr / total_cr)), 3)

    # 2. Walk structured HTML tables on the detail page
    pre_pe: Optional[float] = None
    post_pe: Optional[float] = None

    for tbl in soup.find_all("table"):
        rows = [
            [_clean(cell.get_text(" ")) for cell in tr.find_all(["th", "td"])]
            for tr in tbl.find_all("tr")
        ]
        rows = [r for r in rows if r]
        if not rows:
            continue

        header_low = [h.lower() for h in rows[0]]

        # Subscription table
        if len(header_low) >= 2 and header_low[0] == "category" and "subscribed" in header_low[1]:
            for r in rows[1:]:
                if r[0].lower() == "total" and len(r) >= 2:
                    sub = _parse_num(r[1])
                    if sub is not None and 0 <= sub <= 5000:
                        result["subscription_x"] = round(sub, 2)

        # Valuation P/E key-value table
        for r in rows:
            if len(r) == 2:
                k = r[0].lower()
                if "p/e (post-issue)" in k:
                    val = _parse_num(r[1])
                    if val is not None and 1.0 <= val <= 500.0:
                        post_pe = round(val, 2)
                elif "p/e (pre-issue)" in k:
                    val = _parse_num(r[1])
                    if val is not None and 1.0 <= val <= 500.0:
                        pre_pe = round(val, 2)

        # Restated Financials table (Period ended | 30 Sep 2026 | 31 Mar 2026 | 31 Mar 2025 | ...)
        if header_low[0] == "period ended" and len(header_low) >= 3:
            fy_indices = [i for i in range(1, len(rows[0])) if _is_full_fy_header(rows[0][i])]
            if len(fy_indices) < 2:
                fy_indices = list(range(1, len(rows[0])))

            for r in rows[1:]:
                label = r[0].lower()
                if label in {"total income", "revenue from operations", "revenue"} and len(fy_indices) >= 2:
                    if fy_indices[1] < len(r):
                        v_new = _parse_num(r[fy_indices[0]])
                        v_old = _parse_num(r[fy_indices[1]])
                        if v_new is not None and v_old and v_old > 0:
                            g = ((v_new - v_old) / v_old) * 100.0
                            if -90.0 <= g <= 500.0:
                                result["revenue_growth_pct"] = round(g, 2)
                elif label in {"profit after tax", "pat"} and len(fy_indices) >= 2:
                    if fy_indices[1] < len(r):
                        v_new = _parse_num(r[fy_indices[0]])
                        v_old = _parse_num(r[fy_indices[1]])
                        if v_new is not None and v_old and v_old > 0:
                            g = ((v_new - v_old) / v_old) * 100.0
                            if -100.0 <= g <= 500.0:
                                result["pat_growth_pct"] = round(g, 2)

        # KPI table (KPI | 30 Sep 2026 | 31 Mar 2026 | 31 Mar 2025 | ...)
        if header_low[0] == "kpi" and len(header_low) >= 2:
            fy_indices = [i for i in range(1, len(rows[0])) if _is_full_fy_header(rows[0][i])]
            all_indices = list(range(1, len(rows[0])))
            pref_indices = fy_indices if fy_indices else all_indices

            def _pick(row_cells: list[str], idxs: list[int], lo: float, hi: float) -> Optional[float]:
                for idx in idxs:
                    if idx < len(row_cells):
                        val = _parse_num(row_cells[idx])
                        if val is not None and lo <= val <= hi:
                            return round(val, 2)
                return None

            for r in rows[1:]:
                label = r[0].lower()
                if "ronw" in label:
                    val = _pick(r, pref_indices, -100.0, 150.0)
                    if val is not None:
                        result["ronw_pct"] = val
                elif "roe" in label and result["ronw_pct"] is None:
                    val = _pick(r, pref_indices, -100.0, 150.0)
                    if val is not None:
                        result["ronw_pct"] = val
                elif "pat margin" in label:
                    val = _pick(r, pref_indices, -100.0, 95.0)
                    if val is not None:
                        result["pat_margin_pct"] = val
                elif "debt" in label and "equity" in label:
                    val = _pick(r, all_indices, 0.0, 20.0)
                    if val is not None:
                        result["debt_to_equity"] = val

        # Peer comparison table (Company | Face value | P/E | ...)
        if header_low[0] == "company" and "p/e" in header_low:
            pe_col = header_low.index("p/e")
            peer_pes: list[float] = []
            # Skip row 1 if it is the issuer itself (usually P/E is "—")
            for r in rows[2:]:
                if pe_col < len(r):
                    val = _parse_num(r[pe_col])
                    if val is not None and 1.0 <= val <= 300.0:
                        peer_pes.append(val)
            if peer_pes:
                result["industry_pe"] = round(float(statistics.median(peer_pes)), 2)

    result["pe_ratio"] = post_pe if post_pe is not None else pre_pe
    return result


async def fetch_historical_dataset(
    num_pages: int = 15,
    max_concurrency: int = 8,
    timeout_seconds: float = 20.0,
) -> list[dict[str, object]]:
    """Fetch closed/listed Indian IPOs with fundamentals and settled GMP %."""
    today = datetime.now(IST).date()
    semaphore = asyncio.Semaphore(max_concurrency)

    async with httpx.AsyncClient(
        headers=DEFAULT_HEADERS,
        timeout=timeout_seconds,
        follow_redirects=True,
    ) as client:
        # Step 1: Fetch paginated GMP index tables
        async def _get_page(page_num: int) -> list:
            url = f"{IPOMASTER_URL}?page={page_num}"
            async with semaphore:
                try:
                    resp = await client.get(url)
                    resp.raise_for_status()
                    return parse_ipomaster_html(resp.text, today=today)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed to fetch index page %d: %s", page_num, exc)
                    return []

        page_results = await asyncio.gather(*[_get_page(p) for p in range(1, num_pages + 1)])

        # Deduplicate and keep only closed/settled IPOs with numeric GMP %
        candidates = []
        seen_names: set[str] = set()
        for batch in page_results:
            for rec in batch:
                key = rec.name.lower().strip()
                if key in seen_names:
                    continue
                if rec.status != IpoStatus.CLOSED or rec.gmp_percent is None:
                    continue
                slug = _slug_from_gmp_url(rec.url)
                if not slug:
                    continue
                seen_names.add(key)
                candidates.append((rec, slug))

        logger.info("Found %d settled IPO candidates across %d pages.", len(candidates), num_pages)

        # Step 2: Fetch each IPO's detail page concurrently
        async def _enrich(rec, slug: str) -> Optional[dict[str, object]]:
            detail_url = f"https://ipomaster.net/ipos/{slug}"
            async with semaphore:
                try:
                    resp = await client.get(detail_url)
                    resp.raise_for_status()
                    details = parse_ipomaster_detail_html(resp.text)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Detail fetch failed for %s: %s", slug, exc)
                    return None

            # Parse fallback issue_size & subscription from the index row if detail missed them
            issue_size = details["issue_size_cr"]
            if issue_size is None and rec.issue_size:
                issue_size = _parse_num(rec.issue_size)

            sub_x = details["subscription_x"]
            if sub_x is None and rec.subscription:
                sub_x = _parse_num(rec.subscription)

            row = {
                "name": rec.name,
                "category": rec.category.value if rec.category != IpoCategory.UNKNOWN else "Mainboard",
                "issue_size_cr": issue_size,
                "fresh_issue_ratio": details["fresh_issue_ratio"],
                "pe_ratio": details["pe_ratio"],
                "industry_pe": details["industry_pe"],
                "revenue_growth_pct": details["revenue_growth_pct"],
                "pat_growth_pct": details["pat_growth_pct"],
                "pat_margin_pct": details["pat_margin_pct"],
                "ronw_pct": details["ronw_pct"],
                "debt_to_equity": details["debt_to_equity"],
                "subscription_x": sub_x,
                "gmp_percent": round(rec.gmp_percent, 2),
            }

            # Keep only rows with at least 4 populated fundamental fields
            populated = sum(
                1
                for k in (
                    "issue_size_cr",
                    "fresh_issue_ratio",
                    "pe_ratio",
                    "revenue_growth_pct",
                    "pat_growth_pct",
                    "pat_margin_pct",
                    "ronw_pct",
                    "debt_to_equity",
                )
                if row[k] is not None
            )
            return row if populated >= 4 else None

        enriched = await asyncio.gather(*[_enrich(rec, slug) for rec, slug in candidates])
        return [r for r in enriched if r is not None]


def merge_and_save_dataset(
    new_rows: list[dict[str, object]],
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
) -> int:
    """Merge freshly fetched IPO rows with existing CSV rows (deduped by name)."""
    path = Path(dataset_path)
    merged: dict[str, dict[str, object]] = {}

    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                name = (row.get("name") or "").strip()
                if name:
                    merged[name.lower()] = {col: row.get(col, "") for col in CSV_COLUMNS}

    for row in new_rows:
        name = str(row["name"]).strip()
        if not name:
            continue
        formatted = {
            col: ("" if row.get(col) is None else row.get(col))
            for col in CSV_COLUMNS
        }
        merged[name.lower()] = formatted

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for entry in merged.values():
            writer.writerow(entry)

    return len(merged)
