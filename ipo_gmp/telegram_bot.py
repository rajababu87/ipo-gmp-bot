"""Telegram bot handlers and application factory for Indian IPO GMP tracking & local prediction."""

from __future__ import annotations

import asyncio
import html
import logging
import re
import tempfile
from pathlib import Path
from typing import Optional

from telegram import BotCommand, InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ParseMode
from telegram.error import BadRequest
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from .formatter import (
    build_ipo_detail_message,
    build_prediction_telegram_message,
    build_telegram_gmp_message,
)
from .models import IpoCategory
from .pdf_extractor import (
    ExtractedIpoFeatures,
    extract_ipo_features_from_pdf,
    extract_ipo_features_from_text,
)
from .predictor import LocalGmpPredictor
from .scraper import GmpService

logger = logging.getLogger(__name__)

# Telegram Bot API standard download cap is 20 MB
MAX_TELEGRAM_FILE_BYTES = 20 * 1024 * 1024


def _category_from_key(key: str) -> Optional[IpoCategory]:
    if key == "mainboard":
        return IpoCategory.MAINBOARD
    if key == "sme":
        return IpoCategory.SME
    return None


def _key_from_category(category: Optional[IpoCategory]) -> str:
    if category == IpoCategory.MAINBOARD:
        return "mainboard"
    if category == IpoCategory.SME:
        return "sme"
    return "all"


def _parse_kv_overrides(text: str) -> tuple[Optional[float], Optional[float]]:
    """Parse optional price= and sub= overrides from captions or /refine args."""
    price: Optional[float] = None
    sub: Optional[float] = None
    if not text:
        return price, sub

    p_match = re.search(r"\bprice\s*[=:]\s*₹?(\d+(?:\.\d+)?)", text, flags=re.I)
    if p_match:
        price = float(p_match.group(1))

    s_match = re.search(r"\bsub(?:scription)?\s*[=:]\s*(\d+(?:\.\d+)?)x?", text, flags=re.I)
    if s_match:
        sub = float(s_match.group(1))

    return price, sub


def build_filter_keyboard(
    category: Optional[IpoCategory] = None,
    status_filter: str = "active",
) -> InlineKeyboardMarkup:
    """Build compact inline filter buttons displayed beneath the GMP table."""
    cat_key = _key_from_category(category)

    def _lbl(text: str, active: bool) -> str:
        return f"✓ {text}" if active else text

    row1 = [
        InlineKeyboardButton(
            _lbl("Both", cat_key == "all"),
            callback_data=f"gmp:all:{status_filter}:0",
        ),
        InlineKeyboardButton(
            _lbl("Mainboard", cat_key == "mainboard"),
            callback_data=f"gmp:mainboard:{status_filter}:0",
        ),
        InlineKeyboardButton(
            _lbl("SME", cat_key == "sme"),
            callback_data=f"gmp:sme:{status_filter}:0",
        ),
    ]
    row2 = [
        InlineKeyboardButton(
            _lbl("Open & Upcoming", status_filter == "active"),
            callback_data=f"gmp:{cat_key}:active:0",
        ),
        InlineKeyboardButton(
            _lbl("All Recent", status_filter == "all"),
            callback_data=f"gmp:{cat_key}:all:0",
        ),
        InlineKeyboardButton(
            "🔄 Refresh",
            callback_data=f"gmp:{cat_key}:{status_filter}:1",
        ),
    ]
    return InlineKeyboardMarkup([row1, row2])


class IpoGmpTelegramBot:
    """Encapsulates Telegram command, callback, and PDF prediction handlers."""

    def __init__(
        self,
        service: GmpService,
        predictor: Optional[LocalGmpPredictor] = None,
    ) -> None:
        self.service = service
        self.predictor = predictor or LocalGmpPredictor()

    async def start_cmd(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        if not update.effective_message:
            return
        text = (
            "👋 <b>Welcome to the Indian IPO GMP Bot!</b>\n\n"
            "Track live Grey Market Premium (GMP) for <b>Mainboard</b> and "
            "<b>SME</b> IPOs — or <b>upload any IPO PDF</b> (DRHP, RHP, Broker Note) "
            "to predict GMP locally!\n\n"
            "<b>Live GMP Commands:</b>\n"
            "• /gmp — Open &amp; upcoming IPOs (Mainboard + SME)\n"
            "• /mainboard — Mainboard IPOs only\n"
            "• /sme — SME IPOs only\n"
            "• /open — Currently open IPOs\n"
            "• /upcoming — Upcoming IPOs\n"
            "• /all — Active + recently closed IPOs\n"
            "• /search &lt;name&gt; — Detailed GMP card for an IPO\n\n"
            "<b>Local PDF Prediction (No External APIs):</b>\n"
            "• 📄 <b>Send any IPO PDF</b> directly to this chat\n"
            "• /predict — How PDF GMP prediction works\n"
            "• /refine <code>price=265 sub=15</code> — Recalculate with price band / live subscription\n\n"
            "Tap a button below to fetch live GMP now:"
        )
        keyboard = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("📈 Open & Upcoming", callback_data="gmp:all:active:0"),
                    InlineKeyboardButton("📋 All Recent", callback_data="gmp:all:all:0"),
                ],
                [
                    InlineKeyboardButton("🏢 Mainboard", callback_data="gmp:mainboard:active:0"),
                    InlineKeyboardButton("🚀 SME", callback_data="gmp:sme:active:0"),
                ],
            ]
        )
        await update.effective_message.reply_text(
            text,
            parse_mode=ParseMode.HTML,
            reply_markup=keyboard,
        )

    async def help_cmd(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        await self.start_cmd(update, context)

    async def predict_cmd(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        if not update.effective_message:
            return
        await update.effective_message.reply_text(
            "🤖 <b>Local IPO Document GMP Predictor</b>\n\n"
            "Just <b>attach &amp; send any IPO PDF</b> (RHP, DRHP, Price Band Ad, or Broker IPO Note) "
            "right in this chat.\n\n"
            "The bot extracts P/E, peer P/E, issue size, Fresh vs OFS %, revenue/PAT growth, "
            "RoNW, and margins <b>100% locally</b> and predicts expected GMP % + listing price.\n\n"
            "<b>Tips:</b>\n"
            "• Add a caption like <code>price=265 sub=12</code> when uploading a DRHP without a price band.\n"
            "• After uploading, run <code>/refine price=265 sub=25</code> anytime to update the estimate.\n"
            "• Telegram limits bot file downloads to 20 MB; for huge 400-page RHPs, upload a broker summary PDF or run <code>python bot.py --predict rhp.pdf</code> locally.",
            parse_mode=ParseMode.HTML,
        )

    async def refine_cmd(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        if not update.effective_message:
            return
        last_features: Optional[ExtractedIpoFeatures] = (
            context.user_data.get("last_ipo_features") if context.user_data is not None else None
        )
        if last_features is None:
            await update.effective_message.reply_text(
                "Upload an IPO PDF first, then use <code>/refine price=265 sub=15</code> to adjust the estimate.",
                parse_mode=ParseMode.HTML,
            )
            return

        raw_args = " ".join(context.args) if context.args else ""
        price_ov, sub_ov = _parse_kv_overrides(raw_args)
        if price_ov is None and sub_ov is None:
            await update.effective_message.reply_text(
                "Specify at least one value, e.g.:\n"
                "<code>/refine price=265</code>\n"
                "<code>/refine sub=42.5</code>\n"
                "<code>/refine price=265 sub=42.5</code>",
                parse_mode=ParseMode.HTML,
            )
            return

        pred = await asyncio.to_thread(
            self.predictor.predict,
            last_features,
            price_override=price_ov,
            subscription_override=sub_ov,
        )
        if pred.features is not None and context.user_data is not None:
            context.user_data["last_ipo_features"] = pred.features

        await update.effective_message.reply_text(
            build_prediction_telegram_message(pred),
            parse_mode=ParseMode.HTML,
            disable_web_page_preview=True,
        )

    async def document_handler(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """Download an uploaded IPO PDF/TXT and run local GMP prediction."""
        msg = update.effective_message
        if not msg or not msg.document:
            return

        doc = msg.document
        filename = doc.file_name or "ipo_document.pdf"
        is_pdf = filename.lower().endswith(".pdf") or doc.mime_type == "application/pdf"
        is_txt = filename.lower().endswith((".txt", ".md")) or (
            doc.mime_type is not None and doc.mime_type.startswith("text/")
        )

        if not (is_pdf or is_txt):
            await msg.reply_text(
                "Please upload a <b>PDF</b> (DRHP, RHP, or Broker IPO Note) or <b>.txt</b> IPO summary.",
                parse_mode=ParseMode.HTML,
            )
            return

        if doc.file_size and doc.file_size > MAX_TELEGRAM_FILE_BYTES:
            size_mb = doc.file_size / (1024 * 1024)
            await msg.reply_text(
                f"⚠️ <b>{html.escape(filename)}</b> is {size_mb:.1f} MB, which exceeds Telegram's 20 MB bot download limit.\n\n"
                "Upload a Broker IPO Note / summary PDF, or run locally without size limits:\n"
                f"<code>python bot.py --predict {html.escape(filename)}</code>",
                parse_mode=ParseMode.HTML,
            )
            return

        status_msg = await msg.reply_text(
            f"📄 Analyzing <b>{html.escape(filename)}</b> locally…",
            parse_mode=ParseMode.HTML,
        )

        price_ov, sub_ov = _parse_kv_overrides(msg.caption or "")

        try:
            tg_file = await doc.get_file()
            with tempfile.TemporaryDirectory(prefix="ipo_gmp_") as tmp_dir:
                local_path = Path(tmp_dir) / Path(filename).name
                await tg_file.download_to_drive(custom_path=str(local_path))

                if is_pdf:
                    features = await asyncio.to_thread(
                        extract_ipo_features_from_pdf, local_path
                    )
                else:
                    raw_text = local_path.read_text(encoding="utf-8", errors="ignore")
                    features = await asyncio.to_thread(
                        extract_ipo_features_from_text, raw_text, filename
                    )

                pred = await asyncio.to_thread(
                    self.predictor.predict,
                    features,
                    price_override=price_ov,
                    subscription_override=sub_ov,
                )

            if context.user_data is not None:
                context.user_data["last_ipo_features"] = pred.features or features

            await status_msg.edit_text(
                build_prediction_telegram_message(pred),
                parse_mode=ParseMode.HTML,
                disable_web_page_preview=True,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to analyze uploaded IPO document %s: %s", filename, exc)
            await status_msg.edit_text(
                f"⚠️ Could not extract IPO metrics from <b>{html.escape(filename)}</b>: {html.escape(str(exc))}",
                parse_mode=ParseMode.HTML,
            )

    async def _send_table(
        self,
        update: Update,
        category: Optional[IpoCategory] = None,
        status_filter: str = "active",
        force_refresh: bool = False,
    ) -> None:
        if not update.effective_message:
            return
        try:
            snapshot = await self.service.get_snapshot(force_refresh=force_refresh)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to fetch IPO GMP snapshot: %s", exc)
            await update.effective_message.reply_text(
                "⚠️ Couldn't fetch live IPO GMP data right now. Please try again in a moment."
            )
            return

        message = build_telegram_gmp_message(
            snapshot,
            category=category,
            status_filter=status_filter,
        )
        await update.effective_message.reply_text(
            message,
            parse_mode=ParseMode.HTML,
            reply_markup=build_filter_keyboard(category, status_filter),
            disable_web_page_preview=True,
        )

    async def gmp_cmd(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        arg = context.args[0].lower().strip() if context.args else ""
        if arg in {"all", "recent"}:
            await self._send_table(update, category=None, status_filter="all")
        elif arg == "mainboard":
            await self._send_table(update, category=IpoCategory.MAINBOARD, status_filter="active")
        elif arg == "sme":
            await self._send_table(update, category=IpoCategory.SME, status_filter="active")
        elif arg == "open":
            await self._send_table(update, category=None, status_filter="open")
        elif arg == "upcoming":
            await self._send_table(update, category=None, status_filter="upcoming")
        else:
            await self._send_table(update, category=None, status_filter="active")

    async def mainboard_cmd(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        await self._send_table(update, category=IpoCategory.MAINBOARD, status_filter="active")

    async def sme_cmd(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        await self._send_table(update, category=IpoCategory.SME, status_filter="active")

    async def open_cmd(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        await self._send_table(update, category=None, status_filter="open")

    async def upcoming_cmd(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        await self._send_table(update, category=None, status_filter="upcoming")

    async def all_cmd(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        await self._send_table(update, category=None, status_filter="all")

    async def search_cmd(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        if not update.effective_message:
            return
        query = " ".join(context.args).strip() if context.args else ""
        if not query:
            await update.effective_message.reply_text(
                "Usage: <code>/search &lt;ipo name&gt;</code>\nExample: <code>/search transline</code>",
                parse_mode=ParseMode.HTML,
            )
            return

        try:
            snapshot = await self.service.get_snapshot()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Search fetch failed: %s", exc)
            await update.effective_message.reply_text(
                "⚠️ Couldn't fetch IPO data right now. Please try again shortly."
            )
            return

        q_lower = query.lower()
        matches = [r for r in snapshot.records if q_lower in r.name.lower()]
        if not matches:
            await update.effective_message.reply_text(
                f"No IPO found matching <b>{html.escape(query)}</b> in the current GMP list.",
                parse_mode=ParseMode.HTML,
            )
            return

        cards = [build_ipo_detail_message(rec) for rec in matches[:3]]
        await update.effective_message.reply_text(
            "\n\n".join(cards),
            parse_mode=ParseMode.HTML,
            disable_web_page_preview=True,
        )

    async def callback_handler(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        query = update.callback_query
        if not query or not query.data:
            return

        parts = query.data.split(":")
        if len(parts) != 4 or parts[0] != "gmp":
            await query.answer()
            return

        _, cat_key, status_filter, refresh_flag = parts
        category = _category_from_key(cat_key)
        force_refresh = refresh_flag == "1"

        await query.answer("Refreshing GMP…" if force_refresh else None)

        try:
            snapshot = await self.service.get_snapshot(force_refresh=force_refresh)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Callback fetch failed: %s", exc)
            await query.answer("Failed to refresh GMP data.", show_alert=True)
            return

        message = build_telegram_gmp_message(
            snapshot,
            category=category,
            status_filter=status_filter,
        )
        keyboard = build_filter_keyboard(category, status_filter)

        try:
            await query.edit_message_text(
                text=message,
                parse_mode=ParseMode.HTML,
                reply_markup=keyboard,
                disable_web_page_preview=True,
            )
        except BadRequest as exc:
            if "message is not modified" not in str(exc).lower():
                raise


async def _post_init(application: Application) -> None:
    """Register bot commands so Telegram shows an interactive `/` command menu."""
    commands = [
        BotCommand("gmp", "Live IPO GMP table (Open & Upcoming)"),
        BotCommand("mainboard", "Mainboard IPO GMPs"),
        BotCommand("sme", "SME IPO GMPs"),
        BotCommand("open", "Currently open IPOs"),
        BotCommand("upcoming", "Upcoming IPOs"),
        BotCommand("all", "All recent & active IPOs"),
        BotCommand("search", "Search an IPO by name"),
        BotCommand("predict", "Predict GMP locally from an IPO PDF"),
        BotCommand("refine", "Refine last PDF prediction with price/sub"),
        BotCommand("help", "Show help and commands"),
    ]
    await application.bot.set_my_commands(commands)


def create_application(
    token: str,
    service: GmpService,
    predictor: Optional[LocalGmpPredictor] = None,
) -> Application:
    """Construct and wire the python-telegram-bot Application."""
    local_predictor = predictor or LocalGmpPredictor()
    local_predictor.train()
    bot_handlers = IpoGmpTelegramBot(service, predictor=local_predictor)

    app = Application.builder().token(token).post_init(_post_init).build()
    app.add_handler(CommandHandler("start", bot_handlers.start_cmd))
    app.add_handler(CommandHandler("help", bot_handlers.help_cmd))
    app.add_handler(CommandHandler("gmp", bot_handlers.gmp_cmd))
    app.add_handler(CommandHandler("mainboard", bot_handlers.mainboard_cmd))
    app.add_handler(CommandHandler("sme", bot_handlers.sme_cmd))
    app.add_handler(CommandHandler("open", bot_handlers.open_cmd))
    app.add_handler(CommandHandler("upcoming", bot_handlers.upcoming_cmd))
    app.add_handler(CommandHandler("all", bot_handlers.all_cmd))
    app.add_handler(CommandHandler("search", bot_handlers.search_cmd))
    app.add_handler(CommandHandler("predict", bot_handlers.predict_cmd))
    app.add_handler(CommandHandler("refine", bot_handlers.refine_cmd))
    app.add_handler(CallbackQueryHandler(bot_handlers.callback_handler, pattern=r"^gmp:"))
    app.add_handler(
        MessageHandler(
            filters.Document.PDF | filters.Document.FileExtension("txt") | filters.Document.FileExtension("md"),
            bot_handlers.document_handler,
        )
    )
    return app
