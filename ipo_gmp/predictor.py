"""Local ML model for predicting Indian IPO GMP % from document fundamentals.

Trains dedicated Mainboard and SME scikit-learn ensembles
(HuberRegressor + Huber GradientBoosting + ExtraTrees) 100% locally on
ipo_gmp/data/historical_ipos.csv with zero external API calls.

Separating Mainboard and SME models prevents tiny illiquid SME issues (many of
which have no active grey market / 0% GMP) from biasing Mainboard predictions,
and incorporating total bid demand (issue_size_cr * subscription_x) captures
the scale of institutional capital chasing the issue.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .models import IpoCategory
from .pdf_extractor import ExtractedIpoFeatures

DEFAULT_DATASET_PATH = Path(__file__).parent / "data" / "historical_ipos.csv"

EnsembleTuple = tuple[Pipeline, Pipeline, Pipeline]


@dataclass(frozen=True)
class GmpPrediction:
    """Output of the local IPO GMP prediction model."""

    company_name: str
    category: IpoCategory
    predicted_gmp_percent: float
    low_gmp_percent: float
    high_gmp_percent: float
    issue_price: Optional[float]
    predicted_gmp_rupees: Optional[float]
    est_listing_price: Optional[float]
    est_gain_per_lot: Optional[float]
    signal_label: str
    confidence: str
    used_subscription: bool
    extracted_signals: int
    drivers: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    features: Optional[ExtractedIpoFeatures] = None


def _clip(value: Optional[float], lo: float, hi: float) -> float:
    if value is None or math.isnan(value):
        return float("nan")
    return float(max(lo, min(hi, value)))


def _build_feature_row(
    *,
    category: IpoCategory,
    issue_size_cr: Optional[float],
    fresh_issue_ratio: Optional[float],
    pe_ratio: Optional[float],
    industry_pe: Optional[float],
    revenue_growth_pct: Optional[float],
    pat_growth_pct: Optional[float],
    pat_margin_pct: Optional[float],
    ronw_pct: Optional[float],
    debt_to_equity: Optional[float],
    subscription_x: Optional[float] = None,
    include_subscription: bool = False,
) -> list[float]:
    is_sme = 1.0 if category == IpoCategory.SME else 0.0
    log_size = math.log1p(issue_size_cr) if issue_size_cr and issue_size_cr > 0 else float("nan")
    fresh_ratio = _clip(fresh_issue_ratio, 0.0, 1.0)

    if pe_ratio and pe_ratio > 0 and industry_pe and industry_pe > 0:
        pe_discount = ((industry_pe - pe_ratio) / industry_pe) * 100.0
        pe_discount = _clip(pe_discount, -150.0, 90.0)
    else:
        pe_discount = float("nan")

    log_pe = math.log1p(pe_ratio) if pe_ratio and pe_ratio > 0 else float("nan")

    row = [
        is_sme,
        log_size,
        fresh_ratio,
        pe_discount,
        log_pe,
        _clip(revenue_growth_pct, -60.0, 200.0),
        _clip(pat_growth_pct, -80.0, 250.0),
        _clip(pat_margin_pct, -50.0, 60.0),
        _clip(ronw_pct, -60.0, 80.0),
        _clip(debt_to_equity, 0.0, 10.0),
    ]
    if include_subscription:
        log_sub = (
            math.log1p(subscription_x)
            if subscription_x is not None and subscription_x >= 0
            else float("nan")
        )
        log_bid_cr = (
            math.log1p(subscription_x * issue_size_cr)
            if (
                subscription_x is not None
                and subscription_x >= 0
                and issue_size_cr
                and issue_size_cr > 0
            )
            else float("nan")
        )
        row.extend([log_sub, log_bid_cr])
    return row


def _make_ensemble() -> EnsembleTuple:
    huber = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", HuberRegressor(alpha=5.0, max_iter=500)),
        ]
    )
    gbr = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                GradientBoostingRegressor(
                    loss="huber",
                    n_estimators=90,
                    max_depth=3,
                    learning_rate=0.05,
                    subsample=0.85,
                    random_state=42,
                ),
            ),
        ]
    )
    et = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                ExtraTreesRegressor(
                    n_estimators=80,
                    max_depth=8,
                    min_samples_leaf=3,
                    random_state=42,
                ),
            ),
        ]
    )
    return huber, gbr, et


def _fit_and_cv(x: np.ndarray, y: np.ndarray) -> tuple[EnsembleTuple, float]:
    n_splits = min(5, max(2, len(y) // 4))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    m_huber, m_gbr, m_et = _make_ensemble()

    cv_pred = (
        0.20 * cross_val_predict(m_huber, x, y, cv=kf)
        + 0.40 * cross_val_predict(m_gbr, x, y, cv=kf)
        + 0.40 * cross_val_predict(m_et, x, y, cv=kf)
    )
    mae = float(np.mean(np.abs(y - cv_pred)))

    m_huber.fit(x, y)
    m_gbr.fit(x, y)
    m_et.fit(x, y)
    return (m_huber, m_gbr, m_et), mae


def _blend_predict(models: EnsembleTuple, x: np.ndarray) -> np.ndarray:
    m_huber, m_gbr, m_et = models
    return 0.20 * m_huber.predict(x) + 0.40 * m_gbr.predict(x) + 0.40 * m_et.predict(x)


def _explain_drivers(features: ExtractedIpoFeatures) -> list[str]:
    """Generate human-readable valuation and fundamental drivers for the prediction."""
    drivers: list[str] = []

    if features.pe_ratio is not None and features.industry_pe is not None and features.industry_pe > 0:
        disc = ((features.industry_pe - features.pe_ratio) / features.industry_pe) * 100.0
        if disc >= 15:
            drivers.append(
                f"✅ Attractive valuation: P/E {features.pe_ratio:g}x vs peer avg {features.industry_pe:g}x ({disc:.0f}% discount)"
            )
        elif disc <= -20:
            drivers.append(
                f"⚠️ Aggressive valuation: P/E {features.pe_ratio:g}x vs peer avg {features.industry_pe:g}x ({abs(disc):.0f}% premium)"
            )
        else:
            drivers.append(
                f"➖ Fairly priced: P/E {features.pe_ratio:g}x vs peer avg {features.industry_pe:g}x"
            )
    elif features.pe_ratio is not None:
        if features.pe_ratio <= 25:
            drivers.append(f"✅ Reasonable P/E multiple ({features.pe_ratio:g}x)")
        elif features.pe_ratio >= 70:
            drivers.append(f"⚠️ Rich P/E multiple ({features.pe_ratio:g}x)")

    if features.pat_growth_pct is not None:
        if features.pat_growth_pct >= 35:
            drivers.append(f"✅ Strong profit growth (+{features.pat_growth_pct:g}%)")
        elif features.pat_growth_pct < 0:
            drivers.append(f"⚠️ Declining profitability ({features.pat_growth_pct:g}% PAT growth)")

    if features.revenue_growth_pct is not None:
        if features.revenue_growth_pct >= 25:
            drivers.append(f"✅ Healthy revenue growth (+{features.revenue_growth_pct:g}%)")
        elif features.revenue_growth_pct < 5:
            drivers.append(f"⚠️ Slow revenue growth ({features.revenue_growth_pct:g}%)")

    if features.ronw_pct is not None:
        if features.ronw_pct >= 20:
            drivers.append(f"✅ High return efficiency (RoNW {features.ronw_pct:g}%)")
        elif features.ronw_pct < 8:
            drivers.append(f"⚠️ Low return on net worth (RoNW {features.ronw_pct:g}%)")

    if features.fresh_issue_ratio is not None:
        if features.fresh_issue_ratio >= 0.75:
            drivers.append(f"✅ Growth capital focus ({features.fresh_issue_ratio * 100:.0f}% Fresh Issue)")
        elif features.fresh_issue_ratio <= 0.10:
            drivers.append("⚠️ Mostly/100% Offer for Sale (OFS)")

    if features.issue_size_cr is not None:
        if features.issue_size_cr >= 8000:
            drivers.append(f"⚠️ Large issue size (₹{features.issue_size_cr:,.0f} Cr) can cap listing pop")
        elif features.category == IpoCategory.SME and features.issue_size_cr <= 50:
            drivers.append(f"ℹ️ Compact SME issue (₹{features.issue_size_cr:,.1f} Cr) — higher listing volatility")

    if features.debt_to_equity is not None and features.debt_to_equity >= 1.5:
        drivers.append(f"⚠️ Elevated leverage (Debt/Equity {features.debt_to_equity:g}x)")

    if features.subscription_x is not None:
        if features.subscription_x >= 50:
            drivers.append(f"🔥 Strong bidding demand ({features.subscription_x:g}x subscribed)")
        elif features.subscription_x < 2:
            drivers.append(f"⚠️ Tepid bidding demand ({features.subscription_x:g}x subscribed)")

    return drivers[:5]


def _signal_label(gmp_pct: float) -> str:
    if gmp_pct >= 35:
        return "🔥 Strong Listing Potential"
    if gmp_pct >= 15:
        return "🟢 Positive Sentiment"
    if gmp_pct >= 3:
        return "🟡 Moderate / Mild Gain"
    if gmp_pct >= -3:
        return "⚪ Flat / Neutral"
    return "🔴 Cautious / Discount Risk"


class LocalGmpPredictor:
    """Trains and serves dedicated local Mainboard & SME IPO GMP models."""

    def __init__(self, dataset_path: str | Path = DEFAULT_DATASET_PATH) -> None:
        self.dataset_path = Path(dataset_path)
        self._fund_models: dict[str, EnsembleTuple] = {}
        self._sub_models: dict[str, EnsembleTuple] = {}
        self._fund_mae: dict[str, float] = {}
        self._sub_mae: dict[str, float] = {}
        self.training_samples: int = 0
        self.cv_mae_fundamentals: float = 15.0
        self.cv_mae_with_subscription: float = 10.0

    def train(self) -> dict[str, float]:
        """Load historical IPO CSV and fit dedicated Mainboard & SME ensembles."""
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Training dataset not found: {self.dataset_path}")

        buckets: dict[str, tuple[list[list[float]], list[list[float]], list[float]]] = {
            "all": ([], [], []),
            "Mainboard": ([], [], []),
            "SME": ([], [], []),
        }

        with self.dataset_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    target = float(row["gmp_percent"])
                except (KeyError, ValueError):
                    continue

                def _opt(key: str) -> Optional[float]:
                    val = (row.get(key) or "").strip()
                    return float(val) if val else None

                cat = (
                    IpoCategory.SME
                    if (row.get("category") or "").strip().lower() == "sme"
                    else IpoCategory.MAINBOARD
                )

                common_kwargs = dict(
                    category=cat,
                    issue_size_cr=_opt("issue_size_cr"),
                    fresh_issue_ratio=_opt("fresh_issue_ratio"),
                    pe_ratio=_opt("pe_ratio"),
                    industry_pe=_opt("industry_pe"),
                    revenue_growth_pct=_opt("revenue_growth_pct"),
                    pat_growth_pct=_opt("pat_growth_pct"),
                    pat_margin_pct=_opt("pat_margin_pct"),
                    ronw_pct=_opt("ronw_pct"),
                    debt_to_equity=_opt("debt_to_equity"),
                )
                f_row = _build_feature_row(**common_kwargs, include_subscription=False)
                s_row = _build_feature_row(
                    **common_kwargs,
                    subscription_x=_opt("subscription_x"),
                    include_subscription=True,
                )

                for bucket_key in ("all", cat.value):
                    buckets[bucket_key][0].append(f_row)
                    buckets[bucket_key][1].append(s_row)
                    buckets[bucket_key][2].append(target)

        all_y = buckets["all"][2]
        if len(all_y) < 10:
            raise ValueError("Need at least 10 historical IPO samples to train local predictor.")

        self.training_samples = len(all_y)
        self._fund_models.clear()
        self._sub_models.clear()
        self._fund_mae.clear()
        self._sub_mae.clear()

        has_both_dedicated = (
            len(buckets["Mainboard"][2]) >= 15 and len(buckets["SME"][2]) >= 15
        )
        keys_to_train = ("Mainboard", "SME") if has_both_dedicated else ("all", "Mainboard", "SME")

        for key in keys_to_train:
            xf_list, xs_list, y_list = buckets[key]
            if len(y_list) < 15 and key != "all":
                continue
            xf = np.asarray(xf_list, dtype=float)
            xs = np.asarray(xs_list, dtype=float)
            y = np.asarray(y_list, dtype=float)

            f_mod, f_mae = _fit_and_cv(xf, y)
            s_mod, s_mae = _fit_and_cv(xs, y)
            self._fund_models[key] = f_mod
            self._sub_models[key] = s_mod
            self._fund_mae[key] = f_mae
            self._sub_mae[key] = s_mae

        if "all" not in self._fund_models:
            # Default fallback pointer for unknown categories -> Mainboard model
            self._fund_models["all"] = self._fund_models["Mainboard"]
            self._sub_models["all"] = self._sub_models["Mainboard"]
            self._fund_mae["all"] = self._fund_mae["Mainboard"]
            self._sub_mae["all"] = self._sub_mae["Mainboard"]

        # Compute weighted overall CV MAE across specialized Mainboard & SME models when available
        if "Mainboard" in self._fund_mae and "SME" in self._fund_mae:
            n_mb = len(buckets["Mainboard"][2])
            n_sme = len(buckets["SME"][2])
            total = n_mb + n_sme
            self.cv_mae_fundamentals = (
                n_mb * self._fund_mae["Mainboard"] + n_sme * self._fund_mae["SME"]
            ) / total
            self.cv_mae_with_subscription = (
                n_mb * self._sub_mae["Mainboard"] + n_sme * self._sub_mae["SME"]
            ) / total
        else:
            self.cv_mae_fundamentals = self._fund_mae["all"]
            self.cv_mae_with_subscription = self._sub_mae["all"]

        return {
            "samples": float(self.training_samples),
            "cv_mae_fundamentals": round(self.cv_mae_fundamentals, 2),
            "cv_mae_with_subscription": round(self.cv_mae_with_subscription, 2),
            "mainboard_sub_mae": round(self._sub_mae.get("Mainboard", self.cv_mae_with_subscription), 2),
            "sme_sub_mae": round(self._sub_mae.get("SME", self.cv_mae_with_subscription), 2),
        }

    def _ensure_trained(self) -> None:
        if "all" not in self._fund_models:
            self.train()

    def predict(
        self,
        features: ExtractedIpoFeatures,
        price_override: Optional[float] = None,
        subscription_override: Optional[float] = None,
    ) -> GmpPrediction:
        """Predict expected IPO GMP % and implied listing price locally."""
        self._ensure_trained()

        eff_price = price_override if price_override is not None else features.price_band_high
        eff_sub = (
            subscription_override
            if subscription_override is not None
            else features.subscription_x
        )

        # Recompute P/E on the fly if user supplied a price band for a DRHP that had EPS
        eff_pe = features.pe_ratio
        if eff_pe is None and eff_price and features.eps and features.eps > 0:
            computed = eff_price / features.eps
            if 1.0 <= computed <= 500.0:
                eff_pe = round(computed, 2)

        use_sub = eff_sub is not None and eff_sub >= 0
        row = _build_feature_row(
            category=features.category,
            issue_size_cr=features.issue_size_cr,
            fresh_issue_ratio=features.fresh_issue_ratio,
            pe_ratio=eff_pe,
            industry_pe=features.industry_pe,
            revenue_growth_pct=features.revenue_growth_pct,
            pat_growth_pct=features.pat_growth_pct,
            pat_margin_pct=features.pat_margin_pct,
            ronw_pct=features.ronw_pct,
            debt_to_equity=features.debt_to_equity,
            subscription_x=eff_sub,
            include_subscription=use_sub,
        )
        x_in = np.asarray([row], dtype=float)

        # Select dedicated Mainboard or SME model if trained, otherwise pooled fallback
        model_key = (
            features.category.value
            if features.category.value in self._fund_models
            else "all"
        )

        if use_sub:
            raw_pred = float(_blend_predict(self._sub_models[model_key], x_in)[0])
            base_band = self._sub_mae[model_key]
        else:
            raw_pred = float(_blend_predict(self._fund_models[model_key], x_in)[0])
            base_band = self._fund_mae[model_key]

        pred_pct = round(max(-25.0, min(120.0, raw_pred)), 2)

        signal_count = features.extracted_signal_count + (1 if use_sub else 0)
        if signal_count >= 6:
            confidence = "High"
            band_mult = 0.65
        elif signal_count >= 3:
            confidence = "Medium"
            band_mult = 0.85
        else:
            confidence = "Low"
            band_mult = 1.15

        half_width = max(5.0, round(base_band * band_mult, 1))
        low_pct = round(max(-35.0, pred_pct - half_width), 1)
        high_pct = round(min(150.0, pred_pct + half_width), 1)

        pred_rupees: Optional[float] = None
        est_listing: Optional[float] = None
        est_gain_lot: Optional[float] = None
        if eff_price is not None and eff_price > 0:
            pred_rupees = round(eff_price * (pred_pct / 100.0), 2)
            est_listing = round(eff_price + pred_rupees, 2)
            if features.lot_size:
                est_gain_lot = round(pred_rupees * features.lot_size, 2)

        explained_features = ExtractedIpoFeatures(
            company_name=features.company_name,
            category=features.category,
            price_band_low=features.price_band_low,
            price_band_high=eff_price,
            issue_size_cr=features.issue_size_cr,
            fresh_issue_cr=features.fresh_issue_cr,
            ofs_cr=features.ofs_cr,
            fresh_issue_ratio=features.fresh_issue_ratio,
            pe_ratio=eff_pe,
            industry_pe=features.industry_pe,
            eps=features.eps,
            ronw_pct=features.ronw_pct,
            roce_pct=features.roce_pct,
            pat_margin_pct=features.pat_margin_pct,
            ebitda_margin_pct=features.ebitda_margin_pct,
            revenue_growth_pct=features.revenue_growth_pct,
            pat_growth_pct=features.pat_growth_pct,
            debt_to_equity=features.debt_to_equity,
            lot_size=features.lot_size,
            subscription_x=eff_sub,
            pages_scanned=features.pages_scanned,
            total_pages=features.total_pages,
            source_filename=features.source_filename,
            warnings=list(features.warnings),
        )

        warnings = [
            w
            for w in features.warnings
            if not (eff_price is not None and "Price band not found" in w)
        ]

        return GmpPrediction(
            company_name=features.company_name,
            category=features.category,
            predicted_gmp_percent=pred_pct,
            low_gmp_percent=low_pct,
            high_gmp_percent=high_pct,
            issue_price=eff_price,
            predicted_gmp_rupees=pred_rupees,
            est_listing_price=est_listing,
            est_gain_per_lot=est_gain_lot,
            signal_label=_signal_label(pred_pct),
            confidence=confidence,
            used_subscription=use_sub,
            extracted_signals=signal_count,
            drivers=_explain_drivers(explained_features),
            warnings=warnings,
            features=explained_features,
        )
