"""Per-36 / rate features plus within-season era adjustment."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import FEATURE_COLUMNS

COUNTING_PER36 = {
    "PTS_per36": "PTS",
    "FGA_per36": "FGA",
    "FG3A_per36": "FG3A",
    "FTA_per36": "FTA",
    "AST_per36": "AST",
    "TOV_per36": "TOV",
    "OREB_per36": "OREB",
    "DREB_per36": "DREB",
    "STL_per36": "STL",
    "BLK_per36": "BLK",
    "PF_per36": "PF",
}


def _safe_divide(numer: pd.Series, denom: pd.Series, fill: float = 0.0) -> pd.Series:
    numer = pd.to_numeric(numer, errors="coerce")
    denom = pd.to_numeric(denom, errors="coerce")
    out = numer / denom.replace(0, np.nan)
    return out.replace([np.inf, -np.inf], np.nan).fillna(fill)


def engineer_features(players: pd.DataFrame) -> pd.DataFrame:
    """Add per-36 rates, shooting rates, true shooting, and assist-to-turnover."""
    frame = players.copy()
    minutes = pd.to_numeric(frame["MIN"], errors="coerce")
    if (minutes <= 0).any():
        raise ValueError("Cannot compute per-36 rates for players with zero minutes.")

    for feature, source in COUNTING_PER36.items():
        frame[feature] = pd.to_numeric(frame[source], errors="coerce") / minutes * 36.0

    frame["three_point_rate"] = _safe_divide(frame["FG3A"], frame["FGA"], fill=0.0)
    frame["FT_rate"] = _safe_divide(frame["FTA"], frame["FGA"], fill=0.0)

    ts_denom = 2.0 * (
        pd.to_numeric(frame["FGA"], errors="coerce")
        + 0.44 * pd.to_numeric(frame["FTA"], errors="coerce")
    )
    frame["TS_pct"] = _safe_divide(frame["PTS"], ts_denom, fill=0.0)

    tov = pd.to_numeric(frame["TOV"], errors="coerce")
    ast = pd.to_numeric(frame["AST"], errors="coerce")
    frame["AST_to_TOV"] = np.where(tov > 0, ast / tov, ast)

    frame["MPG"] = pd.to_numeric(frame["MIN"], errors="coerce") / pd.to_numeric(
        frame["GP"], errors="coerce"
    )
    frame["PPG"] = pd.to_numeric(frame["PTS"], errors="coerce") / pd.to_numeric(
        frame["GP"], errors="coerce"
    )
    frame["RPG"] = pd.to_numeric(frame["REB"], errors="coerce") / pd.to_numeric(
        frame["GP"], errors="coerce"
    )
    frame["APG"] = pd.to_numeric(frame["AST"], errors="coerce") / pd.to_numeric(
        frame["GP"], errors="coerce"
    )

    feature_block = frame[FEATURE_COLUMNS]
    if feature_block.isna().any().any():
        bad = feature_block.columns[feature_block.isna().any()].tolist()
        raise ValueError(f"Feature engineering produced NaN values in: {bad}")
    if np.isinf(feature_block.to_numpy(dtype=float)).any():
        raise ValueError("Feature engineering produced infinite values.")
    return frame


def era_adjust_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Z-score each feature within its season's qualifying-player distribution."""
    if "SEASON" not in frame.columns:
        raise ValueError("Era adjustment requires a SEASON column.")
    adjusted = frame.copy()
    z_cols = [f"Z_{col}" for col in FEATURE_COLUMNS]
    for col in FEATURE_COLUMNS:
        adjusted[f"Z_{col}"] = adjusted.groupby("SEASON")[col].transform(
            lambda s: (s - s.mean()) / (s.std(ddof=0) if s.std(ddof=0) > 0 else 1.0)
        )
    matrix = adjusted[z_cols].to_numpy(dtype=float)
    if not np.isfinite(matrix).all():
        raise ValueError("Era-adjusted features contain NaN or inf values.")
    return adjusted, matrix


def build_scaler_pipeline() -> Pipeline:
    """Standardize style features inside a scikit-learn pipeline."""
    return Pipeline([("scaler", StandardScaler())])


def standardize_features(frame: pd.DataFrame) -> tuple[np.ndarray, Pipeline]:
    pipeline = build_scaler_pipeline()
    matrix = pipeline.fit_transform(frame[FEATURE_COLUMNS].to_numpy(dtype=float))
    return matrix, pipeline
