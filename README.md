# Indian IPO GMP Telegram Bot & Local PDF Predictor

A Python Telegram bot (with CLI mode) that:
1. **Tracks live Grey Market Premium (GMP)** for Indian **Mainboard** and **SME** IPOs in a compact mobile-friendly table.
2. **Predicts IPO GMP 100% locally** when you upload any **IPO PDF** (DRHP, RHP, Price Band Ad, or Broker IPO Note) — no external LLM or paid APIs needed.

## Features

### Live GMP Tracker
- **Mainboard & SME coverage** — open, upcoming, and recently closed IPOs awaiting listing.
- **Mobile-friendly monospace table** (`IPO | GMP% | Price | Est.`) sized to avoid wrapping on phones.
- **Interactive filter buttons** — tap `Both`, `Mainboard`, `SME`, `Open & Upcoming`, `All Recent`, or `🔄 Refresh` directly under the message.
- **Dual sources with automatic fallback** — fetches from **IPO Master** (`ipomaster.net/ipo-gmp`) and falls back to **The IPO List** (`theipolist.in/ipo-gmp`) with a 5-minute TTL cache.

### Local IPO Document GMP Predictor
- **Upload any IPO PDF directly in Telegram** (or pass `--predict file.pdf` in CLI for files > 20 MB).
- **Fast local PDF parsing (`PyMuPDF`)** — extracts company name, Mainboard/SME category, price band, issue size, Fresh Issue vs OFS %, P/E, Industry/Peer P/E, EPS, RoNW, PAT margin, revenue/PAT growth, debt/equity, and lot size (handles 400+ page RHPs in ~1–2 seconds).
- **Dedicated Mainboard & SME ML ensembles (`scikit-learn` Huber + Huber GradientBoosting + ExtraTrees)** trained on [`ipo_gmp/data/historical_ipos.csv`](ipo_gmp/data/historical_ipos.csv) (340 real Indian IPOs, updatable anytime via `--update-dataset`). Separating Mainboard and SME prevents zero-GMP SMEs from biasing Mainboard estimates.
- **Explainable output** — shows predicted GMP %, likely range, implied listing price, estimated gain/lot, extracted fundamentals, and positive/negative drivers.
- **Interactive refinement** — use `/refine price=265 sub=45` (or `--price` / `--subscription` in CLI) to recalculate with a price band or live subscription figure.

## Telegram Commands

| Command | Description |
|---|---|
| `/start` / `/help` | Welcome screen with quick action buttons |
| `/gmp` | Live GMP table for Open & Upcoming IPOs (Mainboard + SME) |
| `/mainboard` | Open & Upcoming Mainboard IPOs |
| `/sme` | Open & Upcoming SME IPOs |
| `/open` | Currently open IPOs only |
| `/upcoming` | Upcoming IPOs only |
| `/all` | All active and recently closed IPOs |
| `/search <name>` | Detailed GMP card for a specific IPO |
| **Send any PDF** | Locally extract IPO fundamentals & predict expected GMP % |
| `/predict` | Instructions & tips for PDF GMP prediction |
| `/refine price=X sub=Y` | Recalculate prediction for the last uploaded PDF |

## Quick Setup

1. **Create a Telegram bot token:**
   - Open `@BotFather` in Telegram, send `/newbot`, and copy the HTTP API token.

2. **Install dependencies:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Configure environment:**
   ```bash
   cp .env.example .env
   # Edit .env and set TELEGRAM_BOT_TOKEN=<your_token>
   ```

4. **Run the Telegram bot:**
   ```bash
   python bot.py
   ```

## CLI Usage (No Telegram Token Needed)

```bash
# 1. Print live IPO GMP table
python bot.py --cli
python bot.py --cli --status all

# 2. Predict GMP locally from any IPO PDF (DRHP / RHP / Broker Note)
python bot.py --predict path/to/ipo_rhp.pdf
python bot.py --predict path/to/ipo_drhp.pdf --price 265 --subscription 42.5

# 3. Expand & refresh the local training dataset from public IPO archives (200+ IPOs)
python bot.py --update-dataset --pages 15

# 4. View local model cross-validation stats
python bot.py --train
```

## Run the Web App Locally (PDF Upload UI + Live GMP)

```bash
uvicorn web_app:app --host 0.0.0.0 --port 7860
```

Then open `http://localhost:7860` to upload any IPO PDF (up to 80 MB) or browse live Mainboard & SME GMPs.

## 100% Free Hosting (No Credit Card Required)

### Option 1: Hugging Face Spaces (Recommended — 2 vCPU, 16 GB RAM Free)
Best for large 100–500 page SEBI RHP PDFs because of the generous **16 GB RAM** free tier.

1. Create a free account at [huggingface.co/spaces](https://huggingface.co/spaces) → **New Space** → SDK: **Docker** (Blank) → **Free CPU Basic (16 GB RAM)**.
2. Push this project (which already includes [`Dockerfile`](Dockerfile) configured for port `7860`) to the Space's Git repo (or upload files in the Space UI).
3. *(Optional — run your Telegram bot inside the same free Space!)* In Space **Settings → Variables & Secrets**, add:
   - `TELEGRAM_BOT_TOKEN` = your `@BotFather` token
   - `WEBHOOK_URL` = `https://<your-username>-<space-name>.hf.space`
   - `TELEGRAM_WEBHOOK_SECRET` = any random string

### Option 2: Render (Free Web Service — Auto-Deploy from GitHub)
1. Push this folder to a GitHub repository.
2. Go to [dashboard.render.com](https://dashboard.render.com) → **New → Blueprint** (uses [`render.yaml`](render.yaml)) or **New → Web Service** (Docker, Free plan).
3. *(Optional)* Add `TELEGRAM_BOT_TOKEN` and `WEBHOOK_URL` (`https://<your-app>.onrender.com`) in Render Environment Variables to enable the Telegram bot webhook too.
   *(Note: Render Free has 512 MB RAM and sleeps after 15 min idle; for 400-page RHP PDFs, Hugging Face Spaces' 16 GB RAM is much smoother.)*

## Running Tests

```bash
pytest -v
```

> **Disclaimer:** Grey Market Premium (GMP) is unofficial and unregulated. Local ML predictions are statistical estimates from historical Indian IPO fundamentals and are for informational use only — not investment advice.
