"""Unit tests for the historical IPO dataset builder and CSV merger."""

from __future__ import annotations

import csv
from pathlib import Path

from ipo_gmp.dataset_builder import (
    merge_and_save_dataset,
    parse_ipomaster_detail_html,
)

SAMPLE_DETAIL_HTML = """
<html><body>
  <p>Fresh issue ₹925 Cr Offer for sale ₹175 Cr Total issue size ₹1,100 Cr Listing at BSE &amp; NSE</p>
  <table>
    <tr><th>Category</th><th>Subscribed</th></tr>
    <tr><td>QIB</td><td>226.58x</td></tr>
    <tr><td>Total</td><td>108.72x</td></tr>
  </table>
  <table>
    <tr><td>P/E (pre-issue)</td><td>40.22x</td></tr>
    <tr><td>P/E (post-issue)</td><td>45.10x</td></tr>
  </table>
  <table>
    <tr><th>Period ended</th><th>30 Jun 2026</th><th>31 Mar 2026</th><th>31 Mar 2025</th><th>31 Mar 2024</th></tr>
    <tr><td>Total Income</td><td>239.06</td><td>615.51</td><td>472.50</td><td>223.19</td></tr>
    <tr><td>Profit After Tax</td><td>77.58</td><td>200.92</td><td>146.79</td><td>90.06</td></tr>
  </table>
  <table>
    <tr><th>KPI</th><th>30 Jun 2026</th><th>31 Mar 2026</th><th>31 Mar 2025</th></tr>
    <tr><td>ROE %</td><td>13.92</td><td>47.99</td><td>59.81</td></tr>
    <tr><td>Debt / Equity</td><td>0.25</td><td>0.27</td><td>0.35</td></tr>
    <tr><td>RoNW %</td><td>13.92</td><td>48.01</td><td>59.82</td></tr>
    <tr><td>Pat Margin %</td><td>31.59</td><td>32.18</td><td>30.68</td></tr>
  </table>
  <table>
    <tr><th>Company</th><th>Face value</th><th>P/E</th></tr>
    <tr><td>Issuer Ltd</td><td>5</td><td>—</td></tr>
    <tr><td>Peer One Ltd</td><td>10</td><td>24.50</td></tr>
    <tr><td>Peer Two Ltd</td><td>2</td><td>35.50</td></tr>
  </table>
</body></html>
"""


def test_parse_ipomaster_detail_html_extracts_all_metrics() -> None:
    d = parse_ipomaster_detail_html(SAMPLE_DETAIL_HTML)
    assert d["issue_size_cr"] == 1100.0
    assert d["fresh_issue_ratio"] == 0.841
    assert d["subscription_x"] == 108.72
    assert d["pe_ratio"] == 45.1
    assert d["industry_pe"] == 30.0  # median(24.50, 35.50)
    assert d["revenue_growth_pct"] == 30.27
    assert d["pat_growth_pct"] == 36.88
    assert d["ronw_pct"] == 48.01
    assert d["pat_margin_pct"] == 32.18
    assert d["debt_to_equity"] == 0.25


def test_merge_and_save_dataset_deduplicates_by_name(tmp_path: Path) -> None:
    csv_path = tmp_path / "historical.csv"
    count1 = merge_and_save_dataset(
        [
            {
                "name": "Alpha Corp",
                "category": "Mainboard",
                "issue_size_cr": 500.0,
                "fresh_issue_ratio": 1.0,
                "pe_ratio": 25.0,
                "industry_pe": 30.0,
                "revenue_growth_pct": 20.0,
                "pat_growth_pct": 30.0,
                "pat_margin_pct": 12.0,
                "ronw_pct": 18.0,
                "debt_to_equity": 0.3,
                "subscription_x": 15.0,
                "gmp_percent": 18.5,
            }
        ],
        dataset_path=csv_path,
    )
    assert count1 == 1

    count2 = merge_and_save_dataset(
        [
            {
                "name": "alpha corp",
                "category": "Mainboard",
                "issue_size_cr": 500.0,
                "fresh_issue_ratio": 1.0,
                "pe_ratio": 25.0,
                "industry_pe": 30.0,
                "revenue_growth_pct": 20.0,
                "pat_growth_pct": 30.0,
                "pat_margin_pct": 12.0,
                "ronw_pct": 18.0,
                "debt_to_equity": 0.3,
                "subscription_x": 15.0,
                "gmp_percent": 22.0,
            },
            {
                "name": "Beta SME",
                "category": "SME",
                "issue_size_cr": 30.0,
                "fresh_issue_ratio": 1.0,
                "pe_ratio": 15.0,
                "industry_pe": None,
                "revenue_growth_pct": 40.0,
                "pat_growth_pct": 55.0,
                "pat_margin_pct": 10.0,
                "ronw_pct": 25.0,
                "debt_to_equity": 0.5,
                "subscription_x": 80.0,
                "gmp_percent": 45.0,
            },
        ],
        dataset_path=csv_path,
    )
    assert count2 == 2

    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert float(rows[0]["gmp_percent"]) == 22.0
    assert rows[1]["industry_pe"] == ""
