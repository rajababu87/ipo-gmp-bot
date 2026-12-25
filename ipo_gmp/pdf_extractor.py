"""Fast local extractor for Indian IPO documents (SEBI DRHP, RHP, Broker Notes).

Uses PyMuPDF (pymupdf) to scan key sections of even 500-page SEBI filings in
under a couple of seconds, supporting both compact single-line broker IPO notes
and standard multi-line SEBI ICDR RHP tables (Cover Offer Details, Basis for
Offer/Issue Price, and Details of KPIs) with zero external API calls.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pymupdf

from .models import IpoCategory

# Section keywords that indicate high-value pages in SEBI RHPs/DRHPs
_KEY_SECTION_HINTS = (
    "basis for offer price",
    "basis for issue price",
    "earnings per share",
    "industry peer group p/e",
    "details of kpis",
    "key performance indicator",
    "financial and operational kpi",
    "return on net worth",
    "summary of restated consolidated",
    "summary of financial information",
    "peer comparison",
    "price band",
    "issue details",
    "offer details",
    "details of the offer to the public",
)

# Real Indian SEBI RHP PDFs often encode the Rupee sign with custom fonts
# (e.g., Rupee Foradian) that extract as `, ?, ·, \ufffd, or private-use glyphs.
_CURRENCY = r"(?:₹|Rs\.?|INR|[`?\u00b7\u2022\ufffd\u20a8\ue000-\uf8ff])?\s*"
_NUM = r"(\d{1,3}(?:,\d{2,3})*(?:\.\d+)?|\d+(?:\.\d+)?)"


@dataclass
class ExtractedIpoFeatures:
    """Structured financial & offering features extracted from an IPO document."""

    company_name: str = "Unknown IPO"
    category: IpoCategory = IpoCategory.MAINBOARD
    price_band_low: Optional[float] = None
    price_band_high: Optional[float] = None
    issue_size_cr: Optional[float] = None
    fresh_issue_cr: Optional[float] = None
    ofs_cr: Optional[float] = None
    fresh_issue_ratio: Optional[float] = None
    pe_ratio: Optional[float] = None
    industry_pe: Optional[float] = None
    eps: Optional[float] = None
    ronw_pct: Optional[float] = None
    roce_pct: Optional[float] = None
    pat_margin_pct: Optional[float] = None
    ebitda_margin_pct: Optional[float] = None
    revenue_growth_pct: Optional[float] = None
    pat_growth_pct: Optional[float] = None
    debt_to_equity: Optional[float] = None
    lot_size: Optional[int] = None
    subscription_x: Optional[float] = None
    pages_scanned: int = 0
    total_pages: int = 0
    source_filename: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def extracted_signal_count(self) -> int:
        """Count how many core predictive signals were extracted."""
        core_fields = (
            self.issue_size_cr,
            self.fresh_issue_ratio,
            self.pe_ratio,
            self.industry_pe,
            self.revenue_growth_pct,
            self.pat_growth_pct,
            self.pat_margin_pct,
            self.ronw_pct,
            self.debt_to_equity,
        )
        return sum(1 for val in core_fields if val is not None)


def _to_float(raw: str) -> Optional[float]:
    try:
        cleaned = raw.replace(",", "").replace("−", "-").strip()
        return float(cleaned)
    except (ValueError, AttributeError):
        return None


def _convert_to_crores(value: float, unit: str) -> float:
    u = (unit or "").lower().strip()
    if u.startswith("m"):  # million -> 10 million = 1 crore
        return round(value / 10.0, 2)
    if u.startswith("l"):  # lakh -> 100 lakh = 1 crore
        return round(value / 100.0, 2)
    if u.startswith("b"):  # billion -> 100 crore
        return round(value * 100.0, 2)
    return round(value, 2)


def _format_company_title(raw: str) -> str:
    cleaned = re.sub(r"\s+", " ", raw).strip()
    cleaned = re.sub(r"\s+(?:Limited|Ltd\.?)$", "", cleaned, flags=re.I).strip()
    if cleaned.isupper():
        # Preserve short acronyms (<=3 letters) while title-casing normal words
        words = [w if (len(w) <= 3 and w.isalpha()) else w.title() for w in cleaned.split()]
        return " ".join(words)
    return cleaned


def _extract_company_name(text: str, filename: str = "") -> str:
    """Identify the issuer company name from cover page text or filename."""
    head = text[:4500]
    bad_entities = (
        "securities",
        "exchange",
        "registrar",
        "capital",
        "bank",
        "link intime",
        "mufg intime",
        "kfintech",
        "bigshare",
        "private limited",
        "prospectus",
    )

    # Match both Title Case and ALL CAPS issuer headings on SEBI cover pages
    for m in re.finditer(
        r"(?m)^\s*([A-Za-z][A-Za-z0-9&\.\-\(\) ]{2,70}?\b(?:Limited|LIMITED|Ltd\.?))\s*$",
        head,
    ):
        candidate = re.sub(r"\s+", " ", m.group(1)).strip()
        low = candidate.lower()
        if any(bad in low for bad in bad_entities):
            continue
        if len(candidate.split()) > 8:
            continue
        return _format_company_title(candidate)

    # Fallback: "<Name> IPO" headline (common in broker notes)
    ipo_match = re.search(
        r"\b([A-Z][A-Za-z0-9&\.\- ]{2,55}?)\s+(?:Limited\s+|Ltd\.?\s+)?IPO\b",
        head,
    )
    if ipo_match:
        candidate = re.sub(r"\s+", " ", ipo_match.group(1)).strip()
        candidate = re.sub(
            r"^(?:IPO\s+Note\s*[:\-]?\s*|Research\s+Note\s*[:\-]?\s*)",
            "",
            candidate,
            flags=re.I,
        )
        if len(candidate) >= 3:
            return _format_company_title(candidate)

    if filename:
        stem = Path(filename).stem
        stem = re.sub(r"[_\-]+", " ", stem)
        stem = re.sub(r"\b(drhp|rhp|ipo|prospectus|note|final|draft)\b", "", stem, flags=re.I)
        stem = re.sub(r"\s+", " ", stem).strip()
        if stem:
            return stem.title()

    return "Uploaded IPO"


def _detect_category(text: str) -> IpoCategory:
    sample = text[:25000].lower()
    sme_patterns = (
        r"\bnse\s+emerge\b",
        r"\bbse\s+sme\b",
        r"\bsme\s+platform\b",
        r"\bsme\s+ipo\b",
        r"\bsme\s+exchange\b",
        r"\bsme\s+segment\b",
        r"category\s*[:\-]\s*sme\b",
    )
    for pat in sme_patterns:
        if re.search(pat, sample):
            return IpoCategory.SME
    return IpoCategory.MAINBOARD


def _extract_price_band(text: str) -> tuple[Optional[float], Optional[float]]:
    """Extract (low, high) price band in INR."""
    band_patterns = [
        rf"(?:price\s*band|offer\s*price|issue\s*price)\s*[:\-]?\s*{_CURRENCY}{_NUM}\s*(?:to|[-–—])\s*{_CURRENCY}{_NUM}",
        rf"{_CURRENCY}{_NUM}\s*(?:to|[-–—])\s*{_CURRENCY}{_NUM}\s*(?:per\s+equity\s+share|per\s+share)",
    ]
    for pat in band_patterns:
        m = re.search(pat, text, flags=re.I)
        if m:
            low = _to_float(m.group(1))
            high = _to_float(m.group(2))
            if low and high and 1 <= low <= high <= 50000:
                return low, high

    single_patterns = [
        rf"(?:upper\s*(?:price\s*)?band|cap\s*price|fixed\s*price|issue\s*price|offer\s*price)\s*[:\-]?\s*{_CURRENCY}{_NUM}",
    ]
    for pat in single_patterns:
        m = re.search(pat, text, flags=re.I)
        if m:
            val = _to_float(m.group(1))
            if val and 1 <= val <= 50000:
                return val, val

    return None, None


def _extract_amount_cr(text: str, label_regex: str) -> Optional[float]:
    pat = (
        rf"(?:{label_regex})[^\n\r0-9]{{0,65}}"
        rf"(?:aggregating\s+(?:up\s+to\s+)?)?"
        rf"{_CURRENCY}{_NUM}\s*(crores?|cr\.?|millions?|mn\.?|lakhs?|billions?|bn\.?)"
    )
    m = re.search(pat, text, flags=re.I)
    if not m:
        return None
    val = _to_float(m.group(1))
    if val is None or val <= 0:
        return None
    cr = _convert_to_crores(val, m.group(2))
    if 0.5 <= cr <= 200000:
        return cr
    return None


def _extract_sebi_cover_offer_sizes(
    text: str,
) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """Parse SEBI cover page 'DETAILS OF THE OFFER TO THE PUBLIC' table.

    In SEBI RHPs, column headers ('Fresh Issue size', 'Offer for Sale size',
    'Total Offer size') appear above the three 'aggregating up to ₹ X million'
    cells, so line-by-line regexes miss them. Here we detect the three amounts
    and verify Fresh + OFS ≈ Total.
    """
    m = re.search(r"details\s+of\s+the\s+offer\s+to\s+the\s+public", text[:12000], re.I)
    if not m:
        return None, None, None

    block = text[m.start() : m.start() + 2500]
    amounts: list[float] = []
    for am in re.finditer(
        rf"aggregating\s+(?:up\s+to\s+)?{_CURRENCY}{_NUM}\s*(crores?|cr\.?|millions?|mn\.?|lakhs?|billions?|bn\.?)",
        block,
        flags=re.I | re.S,
    ):
        val = _to_float(am.group(1))
        if val and val > 0:
            cr = _convert_to_crores(val, am.group(2))
            if 0.5 <= cr <= 200000:
                amounts.append(cr)

    if len(amounts) >= 3:
        a, b, c = amounts[0], amounts[1], amounts[2]
        # Verify standard SEBI order: Fresh Issue + Offer for Sale == Total Offer
        if abs((a + b) - c) <= max(1.0, 0.02 * c):
            return c, a, b
        # Fallback if Total appears first or unordered
        largest = max(a, b, c)
        others = [x for x in (a, b, c) if x != largest]
        if len(others) == 2 and abs(sum(others) - largest) <= max(1.0, 0.02 * largest):
            return largest, others[0], others[1]

    if len(amounts) == 1:
        low_block = block.lower()
        if "offer for sale" in low_block and "fresh issue" not in low_block:
            return amounts[0], 0.0, amounts[0]
        if "fresh issue" in low_block and "offer for sale" not in low_block:
            return amounts[0], amounts[0], 0.0
        return amounts[0], None, None

    return None, None, None


def _extract_bounded_float(
    text: str,
    patterns: list[str],
    min_val: float,
    max_val: float,
) -> Optional[float]:
    for pat in patterns:
        for m in re.finditer(pat, text, flags=re.I):
            val = _to_float(m.group(1))
            if val is not None and min_val <= val <= max_val:
                return round(val, 2)
    return None


def _extract_sebi_basis_metrics(text: str) -> dict[str, Optional[float]]:
    """Extract EPS, Industry P/E, and RoNW from standard SEBI 'BASIS FOR OFFER/ISSUE PRICE' tables."""
    out: dict[str, Optional[float]] = {
        "eps": None,
        "industry_pe": None,
        "ronw_pct": None,
    }

    # Section I: Basic and diluted EPS table -> latest full fiscal year (March 31, 20XX)
    eps_sec = re.search(
        r"basic\s+and\s+diluted\s+earnings\s+per\s+share.{0,1200}",
        text,
        flags=re.I | re.S,
    )
    if eps_sec:
        chunk = eps_sec.group(0)
        fy_eps = re.search(
            r"March\s+31,\s+20\d{2}\s+([\-−]?\d+(?:,\d+)*(?:\.\d+)?)",
            chunk,
            flags=re.I,
        )
        if fy_eps:
            val = _to_float(fy_eps.group(1))
            if val is not None and -500.0 <= val <= 5000.0:
                out["eps"] = round(val, 2)

    # Section III: Industry peer group P/E ratio -> Average row
    pe_sec = re.search(
        r"industry\s+peer\s+group\s+p/e\s+ratio.{0,700}",
        text,
        flags=re.I | re.S,
    )
    if pe_sec:
        chunk = pe_sec.group(0)
        avg_m = re.search(r"Average\s+(\d+(?:\.\d+)?)", chunk, flags=re.I)
        if avg_m:
            val = _to_float(avg_m.group(1))
            if val is not None and 1.0 <= val <= 500.0:
                out["industry_pe"] = round(val, 2)

    # Section IV: Return on Net Worth ("RoNW") table -> latest full fiscal year
    ronw_sec = re.search(
        r"return\s+on\s+net\s+worth.{0,900}",
        text,
        flags=re.I | re.S,
    )
    if ronw_sec:
        chunk = ronw_sec.group(0)
        fy_ronw = re.search(
            r"March\s+31,\s+20\d{2}\s+([\-−]?\d+(?:\.\d+)?)\s*%?",
            chunk,
            flags=re.I,
        )
        if fy_ronw:
            val = _to_float(fy_ronw.group(1))
            if val is not None and -100.0 <= val <= 150.0:
                out["ronw_pct"] = round(val, 2)

    return out


def _extract_sebi_kpi_table(text: str) -> dict[str, Optional[float]]:
    """Parse SEBI 'Details of KPIs' multi-column vertical table.

    In SEBI RHPs, each KPI row looks like:
        Revenue Growth (2)
        %
        -
        30.27%
        111.71%
        46.01%
    where column 0 may be a non-annualised stub quarter (often marked with `*`
    or `-`), followed by latest full FY, previous FY, and FY-2.
    """
    out: dict[str, Optional[float]] = {
        "revenue_growth_pct": None,
        "pat_growth_pct": None,
        "pat_margin_pct": None,
        "ebitda_margin_pct": None,
        "ronw_pct": None,
        "roce_pct": None,
        "debt_to_equity": None,
    }

    kpi_anchor = re.search(
        r"(?:details\s+of\s+kpis|financial\s+and\s+operational\s+kpi)",
        text,
        flags=re.I,
    )
    if not kpi_anchor:
        return out

    block = text[kpi_anchor.start() : kpi_anchor.start() + 5000]
    has_stub_quarter = bool(
        re.search(r"three\s+months|six\s+months|nine\s+months|june\s+30|september\s+30|december\s+31", block[:500], re.I)
    )

    lines = [re.sub(r"\s+", " ", ln).strip() for ln in block.splitlines()]
    lines = [ln for ln in lines if ln]

    def _read_row_tokens(label_pat: str, max_vals: int = 5) -> list[str]:
        for idx, ln in enumerate(lines):
            if re.match(label_pat, ln, flags=re.I):
                vals: list[str] = []
                # Advance past unit line (e.g., "%", "X", "₹ (in million)", "Days")
                cursor = idx + 1
                if cursor < len(lines) and (
                    lines[cursor].lower() in {"%", "x", "days", "number", "times"}
                    or "million" in lines[cursor].lower()
                    or "crore" in lines[cursor].lower()
                    or "lakh" in lines[cursor].lower()
                    or lines[cursor].startswith("₹")
                ):
                    cursor += 1
                while cursor < len(lines) and len(vals) < max_vals:
                    tok = lines[cursor]
                    if re.match(r"^(?:[\-−–—]|N\.?A\.?|[\-−+]?\d[\d,]*(?:\.\d+)?%?\*?)$", tok, flags=re.I):
                        vals.append(tok)
                        cursor += 1
                    else:
                        break
                if vals:
                    return vals
        return []

    def _pick_full_fy(tokens: list[str], lo: float, hi: float) -> Optional[float]:
        # Prefer first non-stub numeric token (skip '*' non-annualised stub or stub column index 0)
        candidates = tokens[1:] if (has_stub_quarter and len(tokens) >= 2) else tokens
        for tok in candidates:
            if tok in {"-", "—", "–"} or "*" in tok:
                continue
            val = _to_float(tok.replace("%", "").replace("*", ""))
            if val is not None and lo <= val <= hi:
                return round(val, 2)
        # Fallback to any valid token
        for tok in tokens:
            val = _to_float(tok.replace("%", "").replace("*", ""))
            if val is not None and lo <= val <= hi:
                return round(val, 2)
        return None

    def _compute_fy_yoy(tokens: list[str]) -> Optional[float]:
        # Skip stub quarter column if present; next two columns are Latest FY and Prev FY
        fy_tokens = tokens[1:] if (has_stub_quarter and len(tokens) >= 3) else tokens
        nums = [
            _to_float(t.replace("%", "").replace("*", ""))
            for t in fy_tokens
            if t not in {"-", "—", "–"}
        ]
        nums = [n for n in nums if n is not None and n > 0]
        if len(nums) >= 2 and nums[1] > 0:
            growth = ((nums[0] - nums[1]) / nums[1]) * 100.0
            if -80.0 <= growth <= 500.0:
                return round(growth, 2)
        return None

    rev_g = _read_row_tokens(r"^revenue\s+growth\b")
    out["revenue_growth_pct"] = _pick_full_fy(rev_g, -90.0, 500.0)
    if out["revenue_growth_pct"] is None:
        rev_vals = _read_row_tokens(r"^revenue\s+from\s+operations\b")
        out["revenue_growth_pct"] = _compute_fy_yoy(rev_vals)

    pat_vals = _read_row_tokens(r"^profit\s+after\s+tax(?:\s*\(\d+\))?$")
    out["pat_growth_pct"] = _compute_fy_yoy(pat_vals)

    out["pat_margin_pct"] = _pick_full_fy(
        _read_row_tokens(r"^(?:profit\s+after\s+tax|pat)\s+margin\b"), -100.0, 95.0
    )
    out["ebitda_margin_pct"] = _pick_full_fy(
        _read_row_tokens(r"^ebitda\s+margin\b"), -100.0, 98.0
    )
    out["ronw_pct"] = _pick_full_fy(
        _read_row_tokens(r"^return\s+on\s+(?:equity|net\s+worth)\b"), -100.0, 150.0
    )
    out["roce_pct"] = _pick_full_fy(
        _read_row_tokens(r"^return\s+on\s+capital\s+employed\b"), -100.0, 150.0
    )
    # For balance sheet ratios like Debt/Equity, the latest stub column IS valid
    de_tokens = _read_row_tokens(r"^debt\s*(?:to|[\-/])\s*equity\b")
    for tok in de_tokens:
        val = _to_float(tok.replace("x", "").replace("X", "").replace("*", ""))
        if val is not None and 0.0 <= val <= 20.0:
            out["debt_to_equity"] = round(val, 2)
            break

    return out


def _extract_narrative_growth(text: str, metric_regex: str) -> Optional[float]:
    """Parse SEBI summary prose like 'increased from ₹4,725.00 million in Fiscal 2025 to ₹6,155.13 million in Fiscal 2026'."""
    pat = (
        rf"(?:{metric_regex})[^\n\r.]{{0,80}}?"
        rf"from\s+{_CURRENCY}{_NUM}\s*(?:million|crore|lakh)?[^\n\r.]{{0,45}}?"
        rf"to\s+{_CURRENCY}{_NUM}\s*(?:million|crore|lakh)?"
        rf"(?:[^\n\r.]{{0,65}}?to\s+{_CURRENCY}{_NUM}\s*(?:million|crore|lakh)?)?"
    )
    matches = list(re.finditer(pat, text, flags=re.I))
    if not matches:
        return None
    # Use the last match (usually the most recent year transition, e.g. FY25 -> FY26)
    m = matches[-1]
    nums = [_to_float(g) for g in m.groups() if g]
    nums = [n for n in nums if n is not None and n > 0]
    if len(nums) >= 2 and nums[-2] > 0:
        growth = ((nums[-1] - nums[-2]) / nums[-2]) * 100.0
        if -80.0 <= growth <= 500.0:
            return round(growth, 2)
    return None


def _extract_series_growth_pct(text: str, row_label: str) -> Optional[float]:
    """Infer YoY growth from a 2-3 year restated financial line item if explicit growth isn't stated."""
    pat = rf"(?:{row_label})[^\n\r]{{0,40}}?{_NUM}\s+{_NUM}(?:\s+{_NUM})?"
    m = re.search(pat, text, flags=re.I)
    if not m:
        return None
    vals = [_to_float(g) for g in m.groups() if g]
    vals = [v for v in vals if v is not None and v > 0]
    if len(vals) < 2:
        return None
    start_pos = max(0, m.start() - 400)
    header_slice = text[start_pos : m.start()]
    years = [int(y) for y in re.findall(r"\b20(2[0-9])\b", header_slice)]
    newest_first = len(years) >= 2 and years[0] > years[1]

    if newest_first:
        latest, prev = vals[0], vals[1]
    else:
        latest, prev = vals[-1], vals[-2]

    if prev <= 0:
        return None
    growth = ((latest - prev) / prev) * 100.0
    if -80.0 <= growth <= 500.0:
        return round(growth, 2)
    return None


def extract_ipo_features_from_text(
    text: str,
    filename: str = "",
    pages_scanned: int = 1,
    total_pages: int = 1,
) -> ExtractedIpoFeatures:
    """Parse structured IPO valuation and financial features from document text."""
    features = ExtractedIpoFeatures(
        company_name=_extract_company_name(text, filename=filename),
        category=_detect_category(text),
        pages_scanned=pages_scanned,
        total_pages=total_pages,
        source_filename=filename,
    )

    # Price band
    low, high = _extract_price_band(text)
    features.price_band_low = low
    features.price_band_high = high

    # Issue size, Fresh Issue, OFS (try SEBI cover table first, then inline labels)
    cover_total, cover_fresh, cover_ofs = _extract_sebi_cover_offer_sizes(text)
    features.issue_size_cr = cover_total or _extract_amount_cr(
        text, r"total\s+(?:issue|offer)\s+size|issue\s+size|offer\s+size|total\s+offer"
    )
    features.fresh_issue_cr = (
        cover_fresh
        if cover_fresh is not None
        else _extract_amount_cr(text, r"fresh\s+issue")
    )
    features.ofs_cr = (
        cover_ofs
        if cover_ofs is not None
        else _extract_amount_cr(text, r"offer\s+for\s+sale|\bofs\b")
    )

    if features.issue_size_cr is None and (features.fresh_issue_cr or features.ofs_cr):
        features.issue_size_cr = round(
            (features.fresh_issue_cr or 0.0) + (features.ofs_cr or 0.0), 2
        )

    # Fresh issue ratio
    if re.search(
        r"100\s*%\s*(?:offer\s+for\s+sale|ofs)\b|entirely\s+an\s+offer\s+for\s+sale",
        text,
        re.I,
    ):
        features.fresh_issue_ratio = 0.0
    elif re.search(
        r"100\s*%\s*fresh\s+issue\b|entirely\s+a\s+fresh\s+issue", text, re.I
    ):
        features.fresh_issue_ratio = 1.0
    elif (
        features.fresh_issue_cr is not None
        and features.issue_size_cr
        and features.issue_size_cr > 0
    ):
        ratio = features.fresh_issue_cr / features.issue_size_cr
        if 0.0 <= ratio <= 1.05:
            features.fresh_issue_ratio = round(min(1.0, ratio), 3)
    elif (
        features.ofs_cr is not None
        and features.issue_size_cr
        and features.issue_size_cr > 0
    ):
        ratio = 1.0 - (features.ofs_cr / features.issue_size_cr)
        if -0.05 <= ratio <= 1.0:
            features.fresh_issue_ratio = round(max(0.0, ratio), 3)

    # Parse structured SEBI RHP sections (Basis for Offer Price + Details of KPIs)
    basis_metrics = _extract_sebi_basis_metrics(text)
    kpi_metrics = _extract_sebi_kpi_table(text)

    # P/E Ratio & Industry P/E
    features.pe_ratio = _extract_bounded_float(
        text,
        [
            rf"(?:post[- ]?ipo\s+p/e|p/e\s*\(x\)|p/e\s+ratio|price[\s/]+earnings?(?:\s+ratio)?)\s*(?:at\s+upper\s+band)?\s*[:\-]?\s*{_NUM}\s*x?",
        ],
        min_val=1.0,
        max_val=500.0,
    )
    features.industry_pe = basis_metrics["industry_pe"] or _extract_bounded_float(
        text,
        [
            rf"(?:industry\s+(?:average\s+|composite\s+)?p/e|peer\s+(?:average\s+|median\s+)?p/e)\s*(?:\(x\))?\s*[:\-]?\s*{_NUM}\s*x?",
        ],
        min_val=1.0,
        max_val=500.0,
    )

    # EPS
    features.eps = basis_metrics["eps"] or _extract_bounded_float(
        text,
        [
            rf"(?:weighted\s+average\s+eps|diluted\s+eps|basic\s+eps|post[- ]?ipo\s+eps|\beps\b)(?:\s*\([^)]{{1,15}}\))?\s*[:\-]?\s*{_CURRENCY}([\-−]?\d+(?:,\d+)*(?:\.\d+)?)",
        ],
        min_val=-500.0,
        max_val=5000.0,
    )
    if features.pe_ratio is None and features.price_band_high and features.eps and features.eps > 0:
        computed_pe = features.price_band_high / features.eps
        if 1.0 <= computed_pe <= 500.0:
            features.pe_ratio = round(computed_pe, 2)

    # Return metrics & margins (prefer structured SEBI KPI/Basis tables, fallback to inline patterns)
    features.ronw_pct = (
        basis_metrics["ronw_pct"]
        if basis_metrics["ronw_pct"] is not None
        else kpi_metrics["ronw_pct"]
    )
    if features.ronw_pct is None:
        features.ronw_pct = _extract_bounded_float(
            text,
            [
                r"(?:return\s+on\s+net\s+worth|\bronw\b|return\s+on\s+equity|\broe\b)(?:\s*\([^)]{1,15}\))?\s*[:\-]?\s*([\-−]?\d+(?:\.\d+)?)\s*%?",
            ],
            min_val=-100.0,
            max_val=150.0,
        )

    features.roce_pct = kpi_metrics["roce_pct"]
    if features.roce_pct is None:
        features.roce_pct = _extract_bounded_float(
            text,
            [
                r"(?:return\s+on\s+capital\s+employed|\broce\b)(?:\s*\([^)]{1,15}\))?\s*[:\-]?\s*([\-−]?\d+(?:\.\d+)?)\s*%?",
            ],
            min_val=-100.0,
            max_val=150.0,
        )

    features.pat_margin_pct = kpi_metrics["pat_margin_pct"]
    if features.pat_margin_pct is None:
        features.pat_margin_pct = _extract_bounded_float(
            text,
            [
                r"(?:pat\s+margin|net\s+profit\s+margin|profit\s+after\s+tax\s+margin)(?:\s*\([^)]{1,15}\))?\s*[:\-]?\s*([\-−]?\d+(?:\.\d+)?)\s*%?",
            ],
            min_val=-100.0,
            max_val=95.0,
        )

    features.ebitda_margin_pct = kpi_metrics["ebitda_margin_pct"]
    if features.ebitda_margin_pct is None:
        features.ebitda_margin_pct = _extract_bounded_float(
            text,
            [
                r"(?:ebitda\s+margin)(?:\s*\([^)]{1,15}\))?\s*[:\-]?\s*([\-−]?\d+(?:\.\d+)?)\s*%?",
            ],
            min_val=-100.0,
            max_val=98.0,
        )

    # Growth rates: KPI table -> explicit inline % -> SEBI narrative prose -> restated table rows
    features.revenue_growth_pct = kpi_metrics["revenue_growth_pct"]
    if features.revenue_growth_pct is None:
        features.revenue_growth_pct = _extract_bounded_float(
            text,
            [
                r"(?:revenue\s+(?:growth|cagr)|total\s+income\s+(?:growth|cagr)|sales\s+(?:growth|cagr))\s*(?:\([^)]*\))?\s*[:\-]?\s*([+\-−]?\d+(?:\.\d+)?)\s*%",
            ],
            min_val=-90.0,
            max_val=500.0,
        )
    if features.revenue_growth_pct is None:
        features.revenue_growth_pct = _extract_narrative_growth(
            text, r"revenue\s+from\s+operations|total\s+income"
        )
    if features.revenue_growth_pct is None:
        features.revenue_growth_pct = _extract_series_growth_pct(
            text, r"revenue\s+from\s+operations|total\s+income"
        )

    features.pat_growth_pct = kpi_metrics["pat_growth_pct"]
    if features.pat_growth_pct is None:
        features.pat_growth_pct = _extract_bounded_float(
            text,
            [
                r"(?:pat\s+(?:growth|cagr)|net\s+profit\s+(?:growth|cagr)|profit\s+after\s+tax\s+(?:growth|cagr))\s*(?:\([^)]*\))?\s*[:\-]?\s*([+\-−]?\d+(?:\.\d+)?)\s*%",
            ],
            min_val=-90.0,
            max_val=500.0,
        )
    if features.pat_growth_pct is None:
        features.pat_growth_pct = _extract_narrative_growth(
            text, r"profit\s+after\s+tax|net\s+profit"
        )
    if features.pat_growth_pct is None:
        features.pat_growth_pct = _extract_series_growth_pct(
            text, r"profit\s+after\s+tax|restated\s+profit\s+for\s+the\s+year"
        )

    # Debt to Equity
    features.debt_to_equity = kpi_metrics["debt_to_equity"]
    if features.debt_to_equity is None:
        features.debt_to_equity = _extract_bounded_float(
            text,
            [
                rf"(?:debt[\s/\-]+(?:to[\s/\-]+)?equity(?:\s+ratio)?)\s*(?:\(x\))?\s*[:\-]?\s*{_NUM}\s*x?",
            ],
            min_val=0.0,
            max_val=20.0,
        )

    # Lot size
    lot_match = re.search(
        r"(?:lot\s+size|market\s+lot|minimum\s+bid\s+lot)\s*[:\-]?\s*(\d{1,3}(?:,\d{2,3})*|\d+)\s*(?:equity\s+)?shares?",
        text,
        flags=re.I,
    )
    if lot_match:
        lot_val = _to_float(lot_match.group(1))
        if lot_val and 1 <= lot_val <= 50000:
            features.lot_size = int(lot_val)

    # Optional subscription (if found in a broker update PDF)
    features.subscription_x = _extract_bounded_float(
        text,
        [
            rf"(?:overall\s+subscription|total\s+subscription|subscribed)\s*[:\-]?\s*{_NUM}\s*(?:x|×|times)",
        ],
        min_val=0.01,
        max_val=2000.0,
    )

    if features.price_band_high is None:
        features.warnings.append(
            "Price band not found (typical in RHP/DRHP before price band ad) — pass price=539 or /refine price=539 to compute P/E, ₹ GMP & Est. Listing."
        )
    if features.extracted_signal_count < 3:
        features.warnings.append(
            "Few financial metrics detected — if this is a scanned image PDF, upload a text-based RHP or broker IPO note for higher accuracy."
        )

    return features


def extract_ipo_features_from_pdf(
    pdf_path: str | Path,
    max_front_pages: int = 18,
    max_selected_pages: int = 55,
) -> ExtractedIpoFeatures:
    """Read an IPO PDF locally and extract valuation & financial features.

    For small PDFs (<= 55 pages), reads all pages. For large SEBI RHPs/DRHPs,
    reads the cover/summary pages plus every page matching valuation, peer P/E,
    and KPI section headings so even 500-page filings parse in ~1–2 seconds.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    with pymupdf.open(path) as doc:
        total_pages = len(doc)
        if total_pages == 0:
            raise ValueError("Uploaded PDF has 0 pages.")

        selected_texts: list[str] = []
        pages_scanned = 0

        if total_pages <= max_selected_pages:
            for page in doc:
                selected_texts.append(page.get_text("text"))
                pages_scanned += 1
        else:
            for idx in range(min(max_front_pages, total_pages)):
                selected_texts.append(doc[idx].get_text("text"))
                pages_scanned += 1

            extra_count = 0
            extra_limit = max(20, max_selected_pages - pages_scanned)
            for idx in range(max_front_pages, total_pages):
                if extra_count >= extra_limit:
                    break
                page_text = doc[idx].get_text("text")
                lowered = page_text.lower()
                if any(hint in lowered for hint in _KEY_SECTION_HINTS):
                    selected_texts.append(page_text)
                    pages_scanned += 1
                    extra_count += 1

    combined_text = "\n\n".join(selected_texts)
    return extract_ipo_features_from_text(
        combined_text,
        filename=path.name,
        pages_scanned=pages_scanned,
        total_pages=total_pages,
    )
