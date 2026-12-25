#!/usr/bin/env python3
"""Entry point for the Indian IPO GMP Telegram bot, CLI viewer, and local PDF predictor."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from ipo_gmp.dataset_builder import fetch_historical_dataset, merge_and_save_dataset
from ipo_gmp.formatter import build_cli_output, build_prediction_cli_output
from ipo_gmp.models import IpoCategory
from ipo_gmp.pdf_extractor import (
    extract_ipo_features_from_pdf,
    extract_ipo_features_from_text,
)
from ipo_gmp.predictor import LocalGmpPredictor
from ipo_gmp.scraper import GmpService
from ipo_gmp.telegram_bot import create_application


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        level=level,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Indian IPO GMP Telegram Bot, Live CLI, and Local PDF GMP Predictor"
    )
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Print live IPO GMP table to the terminal instead of starting the Telegram bot.",
    )
    parser.add_argument(
        "--predict",
        metavar="FILE",
        default=None,
        help="Predict IPO GMP locally from an uploaded DRHP/RHP/IPO Note PDF (or .txt file).",
    )
    parser.add_argument(
        "--price",
        type=float,
        default=None,
        help="Optional upper price band override in ₹ (for --predict).",
    )
    parser.add_argument(
        "--subscription",
        type=float,
        default=None,
        help="Optional live subscription multiple override, e.g. 45.2 (for --predict).",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train/evaluate the local GMP ML model on ipo_gmp/data/historical_ipos.csv and show CV stats.",
    )
    parser.add_argument(
        "--update-dataset",
        action="store_true",
        help="Fetch recent settled Indian IPOs from IPO Master archives, merge into historical_ipos.csv, and retrain.",
    )
    parser.add_argument(
        "--pages",
        type=int,
        default=15,
        help="Number of archive pages (20 IPOs/page) to fetch for --update-dataset (default: 15).",
    )
    parser.add_argument(
        "--category",
        choices=["all", "mainboard", "sme"],
        default="all",
        help="Category filter for --cli mode (default: all).",
    )
    parser.add_argument(
        "--status",
        choices=["active", "open", "upcoming", "all"],
        default="active",
        help="Status filter for --cli mode (default: active = open & upcoming).",
    )
    parser.add_argument(
        "--source",
        choices=["auto", "ipomaster", "theipolist"],
        default=None,
        help="Override GMP data source (default: GMP_SOURCE env var or auto).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args()


async def _run_cli(args: argparse.Namespace, service: GmpService) -> int:
    snapshot = await service.get_snapshot(force_refresh=True)
    category = None
    if args.category == "mainboard":
        category = IpoCategory.MAINBOARD
    elif args.category == "sme":
        category = IpoCategory.SME

    print(build_cli_output(snapshot, category=category, status_filter=args.status))
    return 0


def _run_predict(args: argparse.Namespace) -> int:
    file_path = Path(args.predict)
    if not file_path.exists():
        print(f"Error: file not found: {file_path}", file=sys.stderr)
        return 1

    if file_path.suffix.lower() == ".pdf":
        features = extract_ipo_features_from_pdf(file_path)
    else:
        raw_text = file_path.read_text(encoding="utf-8", errors="ignore")
        features = extract_ipo_features_from_text(raw_text, filename=file_path.name)

    predictor = LocalGmpPredictor()
    pred = predictor.predict(
        features,
        price_override=args.price,
        subscription_override=args.subscription,
    )
    print(build_prediction_cli_output(pred))
    return 0


def _run_train() -> int:
    predictor = LocalGmpPredictor()
    stats = predictor.train()
    print(
        f"Local GMP Predictor trained on {int(stats['samples'])} historical Indian IPOs.\n"
        f"  5-Fold CV MAE (Fundamentals only)          : ±{stats['cv_mae_fundamentals']:.2f}% GMP\n"
        f"  5-Fold CV MAE (Fundamentals + Subscription): ±{stats['cv_mae_with_subscription']:.2f}% GMP "
        f"(Mainboard: ±{stats['mainboard_sub_mae']:.2f}% | SME: ±{stats['sme_sub_mae']:.2f}%)\n"
        f"Dataset: {predictor.dataset_path}"
    )
    return 0


def _run_update_dataset(pages: int) -> int:
    print(f"Fetching settled Indian IPOs across {pages} archive pages (~{pages * 20} IPOs)...")
    rows = asyncio.run(fetch_historical_dataset(num_pages=pages))
    total = merge_and_save_dataset(rows)
    print(f"Fetched {len(rows)} enriched IPO records. Dataset now has {total} unique IPOs.\n")
    return _run_train()


def main() -> int:
    load_dotenv()
    args = _parse_args()
    _configure_logging(verbose=args.verbose)

    if args.update_dataset:
        return _run_update_dataset(args.pages)

    if args.train:
        return _run_train()

    if args.predict:
        return _run_predict(args)

    cache_ttl = int(os.getenv("CACHE_TTL_SECONDS", "300"))
    source = args.source or os.getenv("GMP_SOURCE", "auto")
    service = GmpService(cache_ttl_seconds=cache_ttl, preferred_source=source)

    if args.cli:
        return asyncio.run(_run_cli(args, service))

    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token or token == "your_telegram_bot_token_here":
        print(
            "Error: TELEGRAM_BOT_TOKEN is not set.\n"
            "1. Create a bot via @BotFather on Telegram to get your token.\n"
            "2. Copy .env.example to .env and set TELEGRAM_BOT_TOKEN=<your_token>.\n"
            "3. Or test locally right now:\n"
            "   python bot.py --cli\n"
            "   python bot.py --predict path/to/ipo_rhp.pdf",
            file=sys.stderr,
        )
        return 1

    logging.info("Starting IPO GMP Telegram bot (source=%s, cache_ttl=%ss)...", source, cache_ttl)
    app = create_application(token=token, service=service)
    app.run_polling(drop_pending_updates=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
