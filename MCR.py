"""
K-ICS MCR Calculation Module

Computes Minimum Capital Requirement (MCR) for Korean insurance companies
under K-ICS regulation with hierarchical aggregation:
  Equity (DM/EM) -> Market (Equity vs FX) -> Total (Market vs Credit)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional

import pandas as pd


@dataclass(frozen=True)
class CorrConfig:
    """K-ICS correlation parameters for risk aggregation."""
    equity_dm_em: float = 0.75      # Correlation between DM and EM equity
    equity_fx: float = -0.25         # Correlation between equity and FX
    market_credit: float = 0.25      # Correlation between market and credit


@dataclass(frozen=True)
class Columns:
    """Column name mapping for input DataFrame."""
    name: str = "Unnamed: 0"
    equity_shock: str = "주식"
    fx_shock: str = "외환"
    credit_shock: str = "신용"
    weight: str = "비중"
    value: str = "V"


# ============================================================================
# Helper Functions
# ============================================================================

def _quad_agg(a: float, b: float, rho: float) -> float:
    """Quadratic aggregation with correlation: sqrt(a² + b² + 2ρab)."""
    return math.sqrt(max(a * a + b * b + 2.0 * rho * a * b, 0.0))


def infer_equity_bucket(name: str) -> Optional[str]:
    """Infer equity bucket (DM/EM) from asset name."""
    if not isinstance(name, str):
        return None
    n = name.lower()
    if "emerging" in n or "신흥" in n:
        return "EM"
    if "world" in n or "developed" in n or "선진" in n:
        return "DM"
    return None


# ============================================================================
# Core SCR Calculation
# ============================================================================

def compute_mcr(
    df: pd.DataFrame,
    corr: CorrConfig,
    cols: Columns = Columns(),
    equity_bucket_map: Optional[Dict[str, str]] = None,
    portfolio_weights: Optional[pd.Series] = None,
    total_value: float = 20e12,
) -> Dict[str, float]:
    """
    Compute K-ICS MCR with hierarchical risk aggregation.

    Args:
        df: DataFrame with columns [name, equity_shock, fx_shock, credit_shock, value OR weight]
        corr: Correlation configuration
        cols: Column name mapping
        equity_bucket_map: Optional mapping {asset_name: 'DM' or 'EM'}
        portfolio_weights: Optional pd.Series with weights (if provided, overrides df weights)
        total_value: Total portfolio value (default: 20e12 = 20조원)

    Returns:
        Dictionary containing:
            - L_equity_dm, L_equity_em: Equity losses by bucket
            - MCR_equity: Aggregated equity risk
            - L_fx: FX loss
            - MCR_market: Aggregated market risk (equity + FX)
            - L_credit: Credit loss
            - MCR_total: Total MCR
    """
    df = df.copy()

    # If portfolio_weights provided, use it to set values
    if portfolio_weights is not None:
        df[cols.value] = portfolio_weights.values * total_value
    # Otherwise, if 'V' column doesn't exist but '비중' exists, calculate V
    elif cols.value not in df.columns and cols.weight in df.columns:
        df[cols.value] = df[cols.weight].astype(float) * total_value

    exposure = df[cols.value].astype(float)

    # Losses by factor per asset
    df["_L_equity"] = exposure * df[cols.equity_shock].astype(float)
    df["_L_fx"] = exposure * df[cols.fx_shock].astype(float)
    df["_L_credit"] = exposure * df[cols.credit_shock].astype(float)

    # Equity buckets
    if equity_bucket_map is not None:
        bucket = df[cols.name].map(equity_bucket_map)
    else:
        bucket = df[cols.name].map(infer_equity_bucket)

    L_dm = df.loc[bucket == "DM", "_L_equity"].sum()
    L_em = df.loc[bucket == "EM", "_L_equity"].sum()

    equity_mcr = _quad_agg(L_dm, L_em, corr.equity_dm_em)

    # Market aggregation: equity vs FX
    L_fx = df["_L_fx"].sum()
    market_mcr = _quad_agg(equity_mcr, L_fx, corr.equity_fx)

    # Credit aggregation
    L_credit = df["_L_credit"].sum()
    total_mcr = _quad_agg(market_mcr, L_credit, corr.market_credit)

    return {
        "L_equity_dm": float(L_dm),
        "L_equity_em": float(L_em),
        "MCR_equity": float(equity_mcr),
        "L_fx": float(L_fx),
        "MCR_market": float(market_mcr),
        "L_credit": float(L_credit),
        "MCR_total": float(total_mcr),
    }


def compute_marginal_mcr(
    df: pd.DataFrame,
    corr: CorrConfig,
    cols: Columns = Columns(),
    equity_bucket_map: Optional[Dict[str, str]] = None,
    portfolio_weights: Optional[pd.Series] = None,
    total_value: float = 20e12,
    delta: float = 1.0,
) -> pd.DataFrame:
    """
    Compute marginal MCR for each asset (∂MCR/∂Value).

    Used in monthly rebalancing to calculate capital cost penalty:
        Penalty = marginal_MCR × target_KICS_ratio × CoE

    Args:
        df: Portfolio DataFrame
        corr: Correlation configuration
        cols: Column name mapping
        equity_bucket_map: Equity bucket mapping
        portfolio_weights: Optional pd.Series with weights
        total_value: Total portfolio value (default: 20e12 = 20조원)
        delta: Perturbation size for numerical differentiation

    Returns:
        DataFrame with columns [asset_name, marginal_mcr]
        where marginal_mcr = change in total MCR per 1 unit increase in asset value
    """
    base_mcr = compute_mcr(df, corr, cols, equity_bucket_map, portfolio_weights, total_value)["MCR_total"]
    marginal_mcrs = []

    # Prepare df with values
    df = df.copy()
    if portfolio_weights is not None:
        df[cols.value] = portfolio_weights.values * total_value
    elif cols.value not in df.columns and cols.weight in df.columns:
        df[cols.value] = df[cols.weight].astype(float) * total_value

    for idx in df.index:
        df_perturbed = df.copy()
        df_perturbed.loc[idx, cols.value] = df.loc[idx, cols.value] + delta
        perturbed_mcr = compute_mcr(df_perturbed, corr, cols, equity_bucket_map, None, total_value)["MCR_total"]

        marginal_mcrs.append({
            "asset_name": df.loc[idx, cols.name],
            "marginal_mcr": (perturbed_mcr - base_mcr) / delta,
        })

    return pd.DataFrame(marginal_mcrs)


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    # Load portfolio data
    df = pd.read_excel("MCR.xlsx")

    # K-ICS correlation parameters
    corr = CorrConfig(
        equity_dm_em=0.75,
        equity_fx=-0.25,
        market_credit=0.25
    )

    # Define equity buckets (DM: developed markets, EM: emerging markets)
    equity_bucket_map = {
        "MSCI World Index": "DM",
        "MSCI Emerging Markets Index": "EM",
        "MSCI Korea Index": "EM",
    }

    # Compute total MCR
    result = compute_mcr(df, corr, equity_bucket_map=equity_bucket_map)
    print("=== K-ICS MCR Results ===")
    for k, v in result.items():
        print(f"{k:20s}: {v:>20,.2f}")

    # Compute marginal MCR for capital cost penalty
    print("\n=== Marginal MCR (∂MCR/∂Value) ===")
    marginal_df = compute_marginal_mcr(df, corr, equity_bucket_map=equity_bucket_map)
    print(marginal_df.to_string(index=False))
