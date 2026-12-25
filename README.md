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

## Web Authentication (Username & Password)

To protect your deployed Web UI and API behind a login screen, set these two environment variables (in Render **Environment** or local `.env`):

```bash
APP_USERNAME=your_username
APP_PASSWORD=your_strong_password
```

- When both are set, `/` redirects to `/login`, and `/api/gmp`, `/api/predict`, and `/api/refine` require a valid signed `HttpOnly` session cookie (7-day expiry) or HTTP Basic Auth.
- `/health` and `/telegram/webhook` remain accessible for Render health checks and Telegram updates.
- Leave them blank in local development if you want auth disabled.

## 100% Free Hosting (No Credit Card Required)

### Option 1: Render (Recommended — Free Web Service, No Credit Card)
1. Go to [render.com](https://render.com) → sign in with GitHub.
2. Click **+ New → Web Service** (or **Blueprint** using [`render.yaml`](render.yaml)) and select this repo.
3. Choose **Runtime: Docker** and **Instance Type: Free (\$0/month)** — peak memory is ~210 MB, well within Render's 512 MB limit.
4. Under **Environment**, add `APP_USERNAME` and `APP_PASSWORD` to lock your web app behind login (and optionally `TELEGRAM_BOT_TOKEN` + `WEBHOOK_URL` to run the Telegram bot in the same free service).

### Option 2: Railway (Free Plan — \$5/month Free Usage, No Credit Card)
1. Go to [railway.com](https://railway.com) → **New Project → Deploy from GitHub repo**.
2. Railway auto-detects [`Dockerfile`](Dockerfile); add `APP_USERNAME` / `APP_PASSWORD` in **Variables**.

## Running Tests

```bash
pytest -v
```

> **Disclaimer:** Grey Market Premium (GMP) is unofficial and unregulated. Local ML predictions are statistical estimates from historical Indian IPO fundamentals and are for informational use only — not investment advice.
