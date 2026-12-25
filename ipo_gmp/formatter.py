"""Compact mobile-friendly table and detail formatters for IPO GMP data."""

from __future__ import annotations

import html
from typing import TYPE_CHECKING, Iterable, Optional

from .models import GmpSnapshot, IpoCategory, IpoGmpRecord, IpoStatus

if TYPE_CHECKING:
    from .predictor import GmpPrediction

TELEGRAM_MAX_LEN = 4096


def filter_records(
    records: Iterable[IpoGmpRecord],
    category: Optional[IpoCategory] = None,
    status_filter: str = "active",
    sort_by_gmp: bool = True,
) -> list[IpoGmpRecord]:
    """Filter and sort IPO GMP records.

    Args:
        records: All fetched records.
        category: Optional Mainboard or SME filter.
        status_filter:
            - "active": Open and Upcoming IPOs.
            - "open": Currently Open IPOs only.
            - "upcoming": Upcoming IPOs only.
            - "all": Open, Upcoming, and recently Closed IPOs.
        sort_by_gmp: Sort descending by GMP % (None values last).
    """
    filtered: list[IpoGmpRecord] = []
    for rec in records:
        if category is not None and rec.category != category:
            continue
        if status_filter == "active" and rec.status not in (IpoStatus.OPEN, IpoStatus.UPCOMING):
            continue
        elif status_filter == "open" and rec.status != IpoStatus.OPEN:
            continue
        elif status_filter == "upcoming" and rec.status != IpoStatus.UPCOMING:
            continue
        filtered.append(rec)

    if sort_by_gmp:
        status_rank = {
            IpoStatus.OPEN: 0,
            IpoStatus.UPCOMING: 1,
            IpoStatus.CLOSED: 2,
            IpoStatus.LISTED: 3,
            IpoStatus.UNKNOWN: 4,
        }
        filtered.sort(
            key=lambda r: (
                status_rank.get(r.status, 9) if status_filter == "all" else 0,
                -(r.gmp_percent if r.gmp_percent is not None else -9999.0),
                r.name.lower(),
            )
        )
    return filtered


def _fmt_rupee(value: Optional[float], compact: bool = True) -> str:
    if value is None:
        return "—"
    if value == int(value) or (compact and abs(value) >= 1000):
        return f"₹{round(value)}"
    if compact:
        return f"₹{value:.1f}".rstrip("0").rstrip(".")
    return f"₹{value:.2f}".rstrip("0").rstrip(".")


def _fmt_gmp_pct(value: Optional[float]) -> str:
    if value is None:
        return "N/A"
    decimals = 1 if abs(value) >= 100 else 2
    if value > 0:
        return f"+{value:.{decimals}f}%"
    if value < 0:
        return f"{value:.{decimals}f}%"
    return "0.00%"


def _truncate_name(name: str, max_len: int) -> str:
    if len(name) <= max_len:
        return name
    if max_len <= 1:
        return name[:max_len]
    return name[: max_len - 1].rstrip() + "…"


def build_compact_table(
    records: list[IpoGmpRecord],
    show_category_tag: bool = True,
    name_width: int = 18,
    max_rows: Optional[int] = None,
) -> str:
    """Render a compact monospace GMP table sized for mobile Telegram screens.

    Columns: IPO | GMP% | Price | Est.
    """
    rows = records[:max_rows] if max_rows is not None else records

    header = f"{'IPO':<{name_width}}|{'GMP%':>7}|{'Price':>6}|{'Est.':>6}"
    sep = f"{'-' * name_width}+{'-' * 7}+{'-' * 6}+{'-' * 6}"
    lines = [header, sep]

    for rec in rows:
        if show_category_tag:
            tag = f" [{rec.short_category}]"
            label = f"{_truncate_name(rec.name, name_width - len(tag))}{tag}"
        else:
            label = _truncate_name(rec.name, name_width)

        pct_str = _fmt_gmp_pct(rec.gmp_percent)
        price_str = _fmt_rupee(rec.issue_price)
        est_str = _fmt_rupee(rec.est_listing_price)

        lines.append(
            f"{label:<{name_width}}|{pct_str:>7}|{price_str:>6}|{est_str:>6}"
        )

    return "\n".join(lines)


def build_telegram_gmp_message(
    snapshot: GmpSnapshot,
    category: Optional[IpoCategory] = None,
    status_filter: str = "active",
    max_rows: int = 25,
) -> str:
    """Build an HTML-formatted Telegram message with a compact monospace GMP table."""
    records = filter_records(
        snapshot.records,
        category=category,
        status_filter=status_filter,
    )

    cat_label = f"{category.value} " if category else "Mainboard & SME "
    status_titles = {
        "active": "Open & Upcoming",
        "open": "Open Now",
        "upcoming": "Upcoming",
        "all": "All Recent & Active",
    }
    status_label = status_titles.get(status_filter, "Active")
    title = f"📈 <b>{html.escape(cat_label)}IPO GMP — {html.escape(status_label)}</b>"

    updated_str = snapshot.fetched_at.strftime("%d %b, %I:%M %p IST")
    footer = (
        f"\n<i>[M] Mainboard · [S] SME · Source: {html.escape(snapshot.source_name)} "
        f"({updated_str})\nGMP is unofficial &amp; indicative only.</i>"
    )

    if not records:
        empty_note = (
            f"{title}\n\n"
            f"No matching IPOs found for <b>{html.escape(status_label)}</b> right now.\n"
            f"Tap <b>All Recent</b> below to view recently closed IPOs awaiting listing."
            f"{footer}"
        )
        return empty_note

    show_tag = category is None
    display_rows = records[:max_rows]
    table_text = build_compact_table(display_rows, show_category_tag=show_tag)

    def _render(rows_list: list[IpoGmpRecord], tbl: str) -> str:
        extra_note = (
            f"\n<i>Showing top {len(rows_list)} of {len(records)} IPOs.</i>"
            if len(records) > len(rows_list)
            else ""
        )
        return f"{title}\n<pre>{html.escape(tbl)}</pre>{extra_note}{footer}"

    rendered = _render(display_rows, table_text)
    while len(rendered) > TELEGRAM_MAX_LEN and len(display_rows) > 1:
        display_rows = display_rows[:-1]
        table_text = build_compact_table(display_rows, show_category_tag=show_tag)
        rendered = _render(display_rows, table_text)

    return rendered


def build_ipo_detail_message(record: IpoGmpRecord) -> str:
    """Build a detailed HTML card for a single IPO (/search)."""
    name = html.escape(record.name)
    cat = html.escape(record.category.value)
    status = html.escape(record.status.value)
    exch = f" ({html.escape(record.exchange)})" if record.exchange else ""

    gmp_str = (
        f"{_fmt_rupee(record.gmp, compact=False)} ({_fmt_gmp_pct(record.gmp_percent)})"
        if record.gmp is not None
        else "No GMP reported"
    )
    price_str = record.price_band or _fmt_rupee(record.issue_price, compact=False)
    est_str = _fmt_rupee(record.est_listing_price, compact=False)

    lines = [
        f"🏷 <b>{name}</b>",
        f"Category: <b>{cat}</b>{exch} · Status: <b>{status}</b>",
        "",
        f"• <b>Price Band:</b> {html.escape(price_str)}",
        f"• <b>Latest GMP:</b> {html.escape(gmp_str)}",
        f"• <b>Est. Listing:</b> {html.escape(est_str)}",
    ]

    if record.gain_per_lot:
        lines.append(f"• <b>Est. Gain / Lot:</b> {html.escape(record.gain_per_lot)}")
    if record.subscription:
        lines.append(f"• <b>Subscription:</b> {html.escape(record.subscription)}")
    if record.issue_size:
        lines.append(f"• <b>Issue Size:</b> {html.escape(record.issue_size)}")
    if record.dates_text:
        lines.append(f"• <b>Dates:</b> {html.escape(record.dates_text)}")
    if record.url:
        lines.append(f'\n<a href="{html.escape(record.url, quote=True)}">View full details on {html.escape(record.source)}</a>')

    lines.append("\n<i>GMP is unofficial &amp; indicative only.</i>")
    return "\n".join(lines)


def build_cli_output(
    snapshot: GmpSnapshot,
    category: Optional[IpoCategory] = None,
    status_filter: str = "active",
) -> str:
    """Render a clean terminal table similar to the user's screenshot."""
    records = filter_records(
        snapshot.records,
        category=category,
        status_filter=status_filter,
    )
    if not records:
        return f"No IPOs found for filter '{status_filter}'."

    table = build_compact_table(
        records,
        show_category_tag=(category is None),
        name_width=28,
    )
    ts = snapshot.fetched_at.strftime("%Y-%m-%d %H:%M IST")
    return f"{table}\n\nSource: {snapshot.source_name} | Updated: {ts}"


def _build_extracted_metrics_lines(pred: GmpPrediction) -> list[str]:
    f = pred.features
    if f is None:
        return []
    items: list[str] = []
    if f.price_band_low and f.price_band_high and f.price_band_low != f.price_band_high:
        items.append(f"Price Band: ₹{f.price_band_low:g}–₹{f.price_band_high:g}")
    elif f.price_band_high:
        items.append(f"Upper Price: ₹{f.price_band_high:g}")
    if f.issue_size_cr is not None:
        items.append(f"Issue Size: ₹{f.issue_size_cr:,.1f} Cr")
    if f.fresh_issue_ratio is not None:
        fresh_pct = round(f.fresh_issue_ratio * 100)
        items.append(f"Fresh/OFS: {fresh_pct}% / {100 - fresh_pct}%")
    if f.pe_ratio is not None:
        peer = f" (Peers: {f.industry_pe:g}x)" if f.industry_pe is not None else ""
        items.append(f"P/E: {f.pe_ratio:g}x{peer}")
    elif f.industry_pe is not None:
        items.append(f"Peer P/E: {f.industry_pe:g}x")
    if f.revenue_growth_pct is not None:
        items.append(f"Rev Growth: {f.revenue_growth_pct:+.1f}%")
    if f.pat_growth_pct is not None:
        items.append(f"PAT Growth: {f.pat_growth_pct:+.1f}%")
    if f.pat_margin_pct is not None:
        items.append(f"PAT Margin: {f.pat_margin_pct:.1f}%")
    if f.ronw_pct is not None:
        items.append(f"RoNW: {f.ronw_pct:.1f}%")
    if f.debt_to_equity is not None:
        items.append(f"Debt/Equity: {f.debt_to_equity:g}x")
    if f.subscription_x is not None:
        items.append(f"Subscription: {f.subscription_x:g}x")
    return items


def build_prediction_telegram_message(pred: GmpPrediction) -> str:
    """Render an HTML Telegram report for a local IPO document GMP prediction."""
    dummy_rec = IpoGmpRecord(
        name=pred.company_name,
        category=pred.category,
        status=IpoStatus.UPCOMING,
        issue_price=pred.issue_price,
        gmp=pred.predicted_gmp_rupees,
        gmp_percent=pred.predicted_gmp_percent,
        est_listing_price=pred.est_listing_price,
    )
    table = build_compact_table([dummy_rec], show_category_tag=True, name_width=18)

    mode = "Fundamentals + Subscription" if pred.used_subscription else "Document Fundamentals"
    gmp_rs = (
        f" ({_fmt_rupee(pred.predicted_gmp_rupees, compact=False)})"
        if pred.predicted_gmp_rupees is not None
        else ""
    )

    lines = [
        f"🤖 <b>Local IPO GMP Prediction — {html.escape(pred.company_name)}</b>",
        f"<pre>{html.escape(table)}</pre>",
        f"<b>{html.escape(pred.signal_label)}</b>",
        f"• <b>Predicted GMP:</b> {_fmt_gmp_pct(pred.predicted_gmp_percent)}{html.escape(gmp_rs)}",
        f"• <b>Likely Range:</b> {pred.low_gmp_percent:+.1f}% to {pred.high_gmp_percent:+.1f}%",
        f"• <b>Confidence:</b> {html.escape(pred.confidence)} ({pred.extracted_signals} signals · {html.escape(mode)})",
    ]

    if pred.est_gain_per_lot is not None:
        sign = "+" if pred.est_gain_per_lot >= 0 else "-"
        lines.append(f"• <b>Est. Gain / Lot:</b> {sign}₹{abs(pred.est_gain_per_lot):,.0f}")

    metrics = _build_extracted_metrics_lines(pred)
    if metrics:
        lines.append("\n<b>Extracted from Document:</b>")
        lines.append(" · ".join(html.escape(m) for m in metrics))

    if pred.drivers:
        lines.append("\n<b>Key Drivers:</b>")
        for drv in pred.drivers:
            lines.append(f"• {html.escape(drv)}")

    if pred.warnings:
        lines.append("")
        for warn in pred.warnings:
            lines.append(f"⚠️ <i>{html.escape(warn)}</i>")

    lines.append(
        "\n<i>Refine anytime with <code>/refine price=265 sub=15</code>\n"
        "Local ML estimate from historical Indian IPOs — indicative only, not investment advice.</i>"
    )
    return "\n".join(lines)[:TELEGRAM_MAX_LEN]


def build_prediction_cli_output(pred: GmpPrediction) -> str:
    """Render a clean terminal report for --predict <pdf>."""
    dummy_rec = IpoGmpRecord(
        name=pred.company_name,
        category=pred.category,
        status=IpoStatus.UPCOMING,
        issue_price=pred.issue_price,
        gmp=pred.predicted_gmp_rupees,
        gmp_percent=pred.predicted_gmp_percent,
        est_listing_price=pred.est_listing_price,
    )
    table = build_compact_table([dummy_rec], show_category_tag=True, name_width=28)
    gmp_rs = (
        f" ({_fmt_rupee(pred.predicted_gmp_rupees, compact=False)})"
        if pred.predicted_gmp_rupees is not None
        else ""
    )
    mode = "Fundamentals + Subscription" if pred.used_subscription else "Document Fundamentals"

    lines = [
        table,
        "",
        f"Signal      : {pred.signal_label}",
        f"Predicted   : {_fmt_gmp_pct(pred.predicted_gmp_percent)}{gmp_rs} (Range: {pred.low_gmp_percent:+.1f}% to {pred.high_gmp_percent:+.1f}%)",
        f"Confidence  : {pred.confidence} ({pred.extracted_signals} signals | {mode})",
    ]
    if pred.est_gain_per_lot is not None:
        sign = "+" if pred.est_gain_per_lot >= 0 else "-"
        lines.append(f"Est. Gain/Lot: {sign}₹{abs(pred.est_gain_per_lot):,.0f}")

    metrics = _build_extracted_metrics_lines(pred)
    if metrics:
        lines.append("\nExtracted Metrics:")
        for m in metrics:
            lines.append(f"  - {m}")

    if pred.drivers:
        lines.append("\nKey Drivers:")
        for d in pred.drivers:
            lines.append(f"  - {d}")

    if pred.warnings:
        lines.append("\nNotes:")
        for w in pred.warnings:
            lines.append(f"  ! {w}")

    return "\n".join(lines)
