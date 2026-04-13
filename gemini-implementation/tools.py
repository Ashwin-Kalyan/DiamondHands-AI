"""
Financial data tools for DiamondHands AI.
All data sourced from free APIs (yfinance, etc.).
"""

import yfinance as yf
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# Stock & Market Data
# ─────────────────────────────────────────────────────────────────────────────

def get_stock_info(ticker: str) -> dict:
    """
    Fetch comprehensive stock information for a given ticker symbol.
    Returns price, valuation metrics, financials, and analyst data.
    """
    try:
        stock = yf.Ticker(ticker.upper().strip())
        info = stock.info

        if not info or info.get("regularMarketPrice") is None and info.get("currentPrice") is None:
            return {"error": f"Could not find data for ticker '{ticker}'. Please verify the symbol."}

        price = info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose")
        prev_close = info.get("previousClose") or price
        change = price - prev_close if price and prev_close else None
        change_pct = (change / prev_close * 100) if change and prev_close else None

        return {
            "ticker": ticker.upper(),
            "name": info.get("longName") or info.get("shortName", "N/A"),
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "price": round(price, 2) if price else None,
            "previous_close": round(prev_close, 2) if prev_close else None,
            "day_change": round(change, 2) if change else None,
            "day_change_pct": round(change_pct, 2) if change_pct else None,
            "52w_high": info.get("fiftyTwoWeekHigh"),
            "52w_low": info.get("fiftyTwoWeekLow"),
            "market_cap": info.get("marketCap"),
            "pe_ratio": info.get("trailingPE"),
            "forward_pe": info.get("forwardPE"),
            "peg_ratio": info.get("pegRatio"),
            "price_to_book": info.get("priceToBook"),
            "price_to_sales": info.get("priceToSalesTrailing12Months"),
            "ev_to_ebitda": info.get("enterpriseToEbitda"),
            "dividend_yield": round(info.get("dividendYield", 0) * 100, 2) if info.get("dividendYield") else None,
            "payout_ratio": info.get("payoutRatio"),
            "eps_ttm": info.get("trailingEps"),
            "eps_forward": info.get("forwardEps"),
            "revenue_ttm": info.get("totalRevenue"),
            "gross_margin": round(info.get("grossMargins", 0) * 100, 2) if info.get("grossMargins") else None,
            "operating_margin": round(info.get("operatingMargins", 0) * 100, 2) if info.get("operatingMargins") else None,
            "profit_margin": round(info.get("profitMargins", 0) * 100, 2) if info.get("profitMargins") else None,
            "roe": round(info.get("returnOnEquity", 0) * 100, 2) if info.get("returnOnEquity") else None,
            "roa": round(info.get("returnOnAssets", 0) * 100, 2) if info.get("returnOnAssets") else None,
            "debt_to_equity": info.get("debtToEquity"),
            "current_ratio": info.get("currentRatio"),
            "free_cash_flow": info.get("freeCashflow"),
            "beta": info.get("beta"),
            "analyst_target_price": info.get("targetMeanPrice"),
            "analyst_recommendation": info.get("recommendationKey"),
            "analyst_count": info.get("numberOfAnalystOpinions"),
            "short_float_pct": round(info.get("shortPercentOfFloat", 0) * 100, 2) if info.get("shortPercentOfFloat") else None,
            "description": (info.get("longBusinessSummary") or "")[:400] + "..." if info.get("longBusinessSummary") else "N/A",
        }
    except Exception as e:
        return {"error": f"Failed to fetch data for {ticker}: {str(e)}"}


def get_portfolio_analysis(tickers: list[str], weights: list[float], investment_amount: float = 10000.0) -> dict:
    """
    Analyze a portfolio of stocks. Calculates expected return, volatility,
    Sharpe ratio, maximum drawdown, and correlation matrix.
    tickers: list of ticker symbols
    weights: list of portfolio weights (must sum to 1.0)
    investment_amount: total capital in USD
    """
    try:
        if len(tickers) != len(weights):
            return {"error": "Number of tickers must match number of weights."}

        weights = np.array(weights, dtype=float)
        if abs(weights.sum() - 1.0) > 0.01:
            weights = weights / weights.sum()  # normalize

        end = datetime.today()
        start = end - timedelta(days=365 * 3)  # 3 years of data

        prices = {}
        failed = []
        for ticker in tickers:
            try:
                df = yf.download(ticker.upper(), start=start, end=end, progress=False, auto_adjust=True)
                if df.empty:
                    failed.append(ticker)
                else:
                    prices[ticker.upper()] = df["Close"].squeeze()
            except Exception:
                failed.append(ticker)

        if not prices:
            return {"error": "Could not download price data for any of the provided tickers."}

        valid_tickers = list(prices.keys())
        valid_weights = np.array([weights[i] for i, t in enumerate(tickers) if t.upper() in valid_tickers])
        valid_weights /= valid_weights.sum()

        price_df = pd.DataFrame(prices).dropna()
        returns = price_df.pct_change().dropna()

        # Annualized metrics
        ann_returns = returns.mean() * 252
        ann_cov = returns.cov() * 252
        ann_std = returns.std() * np.sqrt(252)

        port_return = float(np.dot(valid_weights, ann_returns[valid_tickers]))
        port_vol = float(np.sqrt(valid_weights @ ann_cov.loc[valid_tickers, valid_tickers].values @ valid_weights))
        sharpe = port_return / port_vol if port_vol > 0 else 0

        # Portfolio value time series
        port_values = (1 + returns[valid_tickers]).cumprod() @ valid_weights
        rolling_max = port_values.cummax()
        drawdown = (port_values - rolling_max) / rolling_max
        max_drawdown = float(drawdown.min())

        # Individual stock allocation
        allocations = {t: round(w * investment_amount, 2) for t, w in zip(valid_tickers, valid_weights)}

        # Correlation matrix (rounded)
        corr = returns[valid_tickers].corr().round(2).to_dict()

        return {
            "portfolio_tickers": valid_tickers,
            "weights": {t: round(float(w), 4) for t, w in zip(valid_tickers, valid_weights)},
            "dollar_allocations": allocations,
            "annualized_return_pct": round(port_return * 100, 2),
            "annualized_volatility_pct": round(port_vol * 100, 2),
            "sharpe_ratio": round(sharpe, 3),
            "max_drawdown_pct": round(max_drawdown * 100, 2),
            "individual_annual_returns_pct": {t: round(float(r) * 100, 2) for t, r in ann_returns[valid_tickers].items()},
            "individual_volatility_pct": {t: round(float(v) * 100, 2) for t, v in ann_std[valid_tickers].items()},
            "correlation_matrix": corr,
            "skipped_tickers": failed if failed else None,
            "data_period": "3 years (annualized)",
        }
    except Exception as e:
        return {"error": f"Portfolio analysis failed: {str(e)}"}


def get_market_overview() -> dict:
    """
    Fetch current levels and performance of major market indices and benchmarks.
    Includes US equities, bonds, commodities, and crypto proxies.
    """
    symbols = {
        "S&P 500": "^GSPC",
        "Nasdaq 100": "^NDX",
        "Dow Jones": "^DJI",
        "Russell 2000": "^RUT",
        "VIX (Fear Index)": "^VIX",
        "10-Year Treasury": "^TNX",
        "2-Year Treasury": "^IRX",
        "Gold": "GC=F",
        "Crude Oil (WTI)": "CL=F",
        "Bitcoin (BTC-USD)": "BTC-USD",
        "US Dollar Index": "DX-Y.NYB",
    }

    result = {}
    for name, sym in symbols.items():
        try:
            t = yf.Ticker(sym)
            info = t.fast_info
            price = getattr(info, "last_price", None)
            prev = getattr(info, "previous_close", None)
            if price and prev:
                chg = price - prev
                chg_pct = chg / prev * 100
                result[name] = {
                    "price": round(price, 2),
                    "change": round(chg, 2),
                    "change_pct": round(chg_pct, 2),
                }
        except Exception:
            continue

    return {"market_overview": result, "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M UTC")}


def get_sector_performance() -> dict:
    """
    Fetch performance of all 11 GICS sectors using SPDR sector ETFs.
    Shows 1-day, 1-month, and YTD performance.
    """
    sectors = {
        "Technology (XLK)": "XLK",
        "Healthcare (XLV)": "XLV",
        "Financials (XLF)": "XLF",
        "Consumer Discretionary (XLY)": "XLY",
        "Consumer Staples (XLP)": "XLP",
        "Industrials (XLI)": "XLI",
        "Energy (XLE)": "XLE",
        "Utilities (XLU)": "XLU",
        "Real Estate (XLRE)": "XLRE",
        "Materials (XLB)": "XLB",
        "Communication Services (XLC)": "XLC",
    }

    result = {}
    end = datetime.today()
    start_ytd = datetime(end.year, 1, 1)
    start_1m = end - timedelta(days=30)

    for name, sym in sectors.items():
        try:
            df = yf.download(sym, start=start_ytd, end=end, progress=False, auto_adjust=True)
            if df.empty:
                continue
            prices = df["Close"].squeeze()
            current = float(prices.iloc[-1])
            ytd_start = float(prices.iloc[0])
            one_month_ago = float(prices[prices.index >= pd.Timestamp(start_1m)].iloc[0]) if len(prices[prices.index >= pd.Timestamp(start_1m)]) > 0 else current
            prev = float(prices.iloc[-2]) if len(prices) > 1 else current

            result[name] = {
                "price": round(current, 2),
                "1d_pct": round((current - prev) / prev * 100, 2),
                "1m_pct": round((current - one_month_ago) / one_month_ago * 100, 2),
                "ytd_pct": round((current - ytd_start) / ytd_start * 100, 2),
            }
        except Exception:
            continue

    return {"sector_performance": result, "timestamp": datetime.now().strftime("%Y-%m-%d")}


def compare_stocks(tickers: list[str]) -> dict:
    """
    Side-by-side fundamental comparison of multiple stocks.
    Returns key valuation, profitability, and growth metrics for each.
    """
    if len(tickers) < 2:
        return {"error": "Please provide at least 2 tickers to compare."}
    if len(tickers) > 6:
        return {"error": "Maximum 6 tickers for comparison."}

    results = {}
    for ticker in tickers:
        data = get_stock_info(ticker)
        if "error" not in data:
            results[ticker.upper()] = {
                "name": data["name"],
                "price": data["price"],
                "market_cap": data["market_cap"],
                "pe_ratio": data["pe_ratio"],
                "forward_pe": data["forward_pe"],
                "peg_ratio": data["peg_ratio"],
                "price_to_book": data["price_to_book"],
                "ev_to_ebitda": data["ev_to_ebitda"],
                "gross_margin_pct": data["gross_margin"],
                "operating_margin_pct": data["operating_margin"],
                "profit_margin_pct": data["profit_margin"],
                "roe_pct": data["roe"],
                "roa_pct": data["roa"],
                "debt_to_equity": data["debt_to_equity"],
                "dividend_yield_pct": data["dividend_yield"],
                "beta": data["beta"],
                "analyst_target": data["analyst_target_price"],
                "analyst_recommendation": data["analyst_recommendation"],
            }
        else:
            results[ticker.upper()] = {"error": data["error"]}

    return {"comparison": results}


# ─────────────────────────────────────────────────────────────────────────────
# Calculators
# ─────────────────────────────────────────────────────────────────────────────

def calculate_investment_growth(
    principal: float,
    annual_rate_pct: float,
    years: int,
    monthly_contribution: float = 0.0,
    inflation_rate_pct: float = 3.0,
) -> dict:
    """
    Calculate compound investment growth with optional monthly contributions.
    Returns year-by-year breakdown, final nominal value, inflation-adjusted value,
    and total contributions vs. gains split.
    """
    rate = annual_rate_pct / 100
    monthly_rate = rate / 12
    inflation = inflation_rate_pct / 100

    schedule = []
    balance = principal
    total_contributions = principal

    for year in range(1, years + 1):
        for _ in range(12):
            balance *= (1 + monthly_rate)
            balance += monthly_contribution
            total_contributions += monthly_contribution

        real_value = balance / ((1 + inflation) ** year)
        schedule.append({
            "year": year,
            "balance": round(balance, 2),
            "inflation_adjusted": round(real_value, 2),
        })

    total_gain = balance - total_contributions

    return {
        "principal": principal,
        "monthly_contribution": monthly_contribution,
        "annual_return_pct": annual_rate_pct,
        "inflation_rate_pct": inflation_rate_pct,
        "years": years,
        "final_value": round(balance, 2),
        "inflation_adjusted_final": round(balance / ((1 + inflation) ** years), 2),
        "total_contributed": round(total_contributions, 2),
        "total_gain": round(total_gain, 2),
        "return_on_contributions_pct": round(total_gain / total_contributions * 100, 2),
        "year_by_year": schedule,
    }


def calculate_retirement_number(
    annual_expenses: float,
    withdrawal_rate_pct: float = 4.0,
    current_savings: float = 0.0,
    annual_savings: float = 0.0,
    expected_return_pct: float = 7.0,
    current_age: int = 30,
    retirement_age: int = 65,
) -> dict:
    """
    Calculate the retirement 'number' (nest egg needed) and years to reach it.
    Uses the classic 4% Safe Withdrawal Rate rule by default.
    Also projects portfolio value at retirement age based on current savings pace.
    """
    target = annual_expenses / (withdrawal_rate_pct / 100)
    years_to_retirement = retirement_age - current_age

    # Project current savings trajectory
    projected = calculate_investment_growth(
        principal=current_savings,
        annual_rate_pct=expected_return_pct,
        years=years_to_retirement,
        monthly_contribution=annual_savings / 12,
    )
    projected_at_retirement = projected["final_value"]
    gap = target - projected_at_retirement

    # How much more to save monthly to close the gap
    if gap > 0 and years_to_retirement > 0:
        r = (expected_return_pct / 100) / 12
        n = years_to_retirement * 12
        additional_monthly = gap * r / ((1 + r) ** n - 1) if r > 0 else gap / n
    else:
        additional_monthly = 0

    return {
        "annual_expenses_in_retirement": annual_expenses,
        "safe_withdrawal_rate_pct": withdrawal_rate_pct,
        "retirement_number": round(target, 2),
        "current_savings": current_savings,
        "annual_savings": annual_savings,
        "expected_return_pct": expected_return_pct,
        "years_to_retirement": years_to_retirement,
        "projected_at_retirement": round(projected_at_retirement, 2),
        "gap_to_target": round(max(gap, 0), 2),
        "on_track": projected_at_retirement >= target,
        "additional_monthly_savings_needed": round(additional_monthly, 2) if gap > 0 else 0,
    }


def calculate_dcf_valuation(
    current_fcf: float,
    growth_rate_pct: float,
    terminal_growth_pct: float = 3.0,
    discount_rate_pct: float = 10.0,
    projection_years: int = 10,
    shares_outstanding: float = 1.0,
    net_debt: float = 0.0,
) -> dict:
    """
    Perform a Discounted Cash Flow (DCF) intrinsic value calculation.
    current_fcf: Current free cash flow (in millions/billions, consistent with shares)
    growth_rate_pct: Expected FCF growth rate during projection period
    terminal_growth_pct: Long-term perpetual growth rate (Gordon Growth)
    discount_rate_pct: WACC / required rate of return
    shares_outstanding: Shares in millions for per-share calculation
    net_debt: Net debt (debt minus cash) for equity value bridge
    """
    wacc = discount_rate_pct / 100
    g = growth_rate_pct / 100
    tg = terminal_growth_pct / 100

    fcf_projections = []
    pv_sum = 0.0
    fcf = current_fcf

    for year in range(1, projection_years + 1):
        fcf *= (1 + g)
        pv = fcf / ((1 + wacc) ** year)
        pv_sum += pv
        fcf_projections.append({"year": year, "fcf": round(fcf, 2), "pv": round(pv, 2)})

    # Terminal value (Gordon Growth Model)
    terminal_fcf = fcf * (1 + tg)
    terminal_value = terminal_fcf / (wacc - tg) if wacc > tg else None
    pv_terminal = (terminal_value / ((1 + wacc) ** projection_years)) if terminal_value else None

    enterprise_value = pv_sum + (pv_terminal or 0)
    equity_value = enterprise_value - net_debt
    intrinsic_value_per_share = equity_value / shares_outstanding if shares_outstanding > 0 else None

    return {
        "current_fcf": current_fcf,
        "growth_rate_pct": growth_rate_pct,
        "terminal_growth_pct": terminal_growth_pct,
        "discount_rate_wacc_pct": discount_rate_pct,
        "projection_years": projection_years,
        "fcf_projections": fcf_projections,
        "pv_of_projection_period": round(pv_sum, 2),
        "terminal_value": round(terminal_value, 2) if terminal_value else "N/A (WACC <= terminal growth)",
        "pv_of_terminal_value": round(pv_terminal, 2) if pv_terminal else "N/A",
        "enterprise_value": round(enterprise_value, 2),
        "net_debt": net_debt,
        "equity_value": round(equity_value, 2),
        "intrinsic_value_per_share": round(intrinsic_value_per_share, 2) if intrinsic_value_per_share else "N/A",
        "terminal_value_pct_of_ev": round((pv_terminal / enterprise_value * 100), 1) if pv_terminal and enterprise_value else "N/A",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Tool registry for Gemini function calling
# ─────────────────────────────────────────────────────────────────────────────

TOOL_FUNCTIONS = {
    "get_stock_info": get_stock_info,
    "get_portfolio_analysis": get_portfolio_analysis,
    "get_market_overview": get_market_overview,
    "get_sector_performance": get_sector_performance,
    "compare_stocks": compare_stocks,
    "calculate_investment_growth": calculate_investment_growth,
    "calculate_retirement_number": calculate_retirement_number,
    "calculate_dcf_valuation": calculate_dcf_valuation,
}

GEMINI_TOOL_DECLARATIONS = [
    {
        "name": "get_stock_info",
        "description": (
            "Fetch comprehensive real-time stock data for a given ticker symbol. "
            "Returns price, valuation multiples (P/E, P/B, EV/EBITDA, PEG), profitability "
            "margins, balance sheet ratios, dividend info, analyst ratings, short interest, "
            "and a business description. Use this for single-stock analysis."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "ticker": {
                    "type": "string",
                    "description": "Stock ticker symbol (e.g. 'AAPL', 'MSFT', 'NVDA')",
                }
            },
            "required": ["ticker"],
        },
    },
    {
        "name": "get_portfolio_analysis",
        "description": (
            "Analyze a multi-stock portfolio. Computes annualized return, volatility, Sharpe ratio, "
            "maximum drawdown, and correlation matrix from 3 years of historical data. "
            "Also shows dollar allocations per position. Use when user wants portfolio-level risk/return analysis."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "tickers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of ticker symbols (e.g. ['AAPL','MSFT','GOOGL'])",
                },
                "weights": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Portfolio weights for each ticker (must sum to 1.0, e.g. [0.4, 0.35, 0.25])",
                },
                "investment_amount": {
                    "type": "number",
                    "description": "Total capital to invest in USD (default: 10000)",
                },
            },
            "required": ["tickers", "weights"],
        },
    },
    {
        "name": "get_market_overview",
        "description": (
            "Get current levels and daily performance of major global benchmarks: "
            "S&P 500, Nasdaq, Dow, Russell 2000, VIX, 10Y & 2Y Treasuries, Gold, Crude Oil, Bitcoin, USD Index. "
            "Use when user asks about 'the market', 'how markets are doing', or macro conditions."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "get_sector_performance",
        "description": (
            "Fetch 1-day, 1-month, and YTD performance for all 11 GICS sectors via SPDR ETFs "
            "(XLK, XLV, XLF, XLY, XLP, XLI, XLE, XLU, XLRE, XLB, XLC). "
            "Use for sector rotation analysis or identifying leading/lagging sectors."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "compare_stocks",
        "description": (
            "Side-by-side fundamental comparison of 2–6 stocks across valuation, profitability, "
            "leverage, and analyst sentiment metrics. Great for competitive analysis or selecting "
            "among similar companies."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "tickers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "2 to 6 ticker symbols to compare (e.g. ['AAPL','MSFT','GOOGL'])",
                }
            },
            "required": ["tickers"],
        },
    },
    {
        "name": "calculate_investment_growth",
        "description": (
            "Project compound investment growth with optional monthly contributions. "
            "Returns final nominal and inflation-adjusted values, year-by-year schedule, "
            "and total contributions vs. gains breakdown. Use for wealth-building projections."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "principal": {"type": "number", "description": "Initial lump-sum investment in USD"},
                "annual_rate_pct": {"type": "number", "description": "Expected annual return in % (e.g. 7.0 for 7%)"},
                "years": {"type": "integer", "description": "Investment horizon in years"},
                "monthly_contribution": {"type": "number", "description": "Monthly additional contribution in USD (default: 0)"},
                "inflation_rate_pct": {"type": "number", "description": "Annual inflation rate in % for real return calculation (default: 3.0)"},
            },
            "required": ["principal", "annual_rate_pct", "years"],
        },
    },
    {
        "name": "calculate_retirement_number",
        "description": (
            "Calculate the retirement 'number' — total nest egg needed based on desired annual spending "
            "and withdrawal rate. Projects whether current savings pace will hit the target by retirement age, "
            "and shows the monthly savings shortfall if not on track. Uses the 4% SWR rule by default."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "annual_expenses": {"type": "number", "description": "Estimated annual spending in retirement (USD)"},
                "withdrawal_rate_pct": {"type": "number", "description": "Safe withdrawal rate in % (default: 4.0)"},
                "current_savings": {"type": "number", "description": "Current investable net worth in USD"},
                "annual_savings": {"type": "number", "description": "Annual savings/contributions in USD"},
                "expected_return_pct": {"type": "number", "description": "Expected annual portfolio return in % (default: 7.0)"},
                "current_age": {"type": "integer", "description": "Current age"},
                "retirement_age": {"type": "integer", "description": "Target retirement age (default: 65)"},
            },
            "required": ["annual_expenses", "current_savings", "annual_savings", "current_age"],
        },
    },
    {
        "name": "calculate_dcf_valuation",
        "description": (
            "Perform a Discounted Cash Flow (DCF) intrinsic value analysis on a company. "
            "Projects FCF for N years, applies a terminal value via Gordon Growth Model, "
            "discounts at WACC, and outputs intrinsic value per share. "
            "Use for fundamental valuation of individual stocks."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "current_fcf": {"type": "number", "description": "Current annual free cash flow (in millions or billions, consistent with shares)"},
                "growth_rate_pct": {"type": "number", "description": "Expected FCF growth rate during projection period in % (e.g. 15.0)"},
                "terminal_growth_pct": {"type": "number", "description": "Long-term perpetual growth rate in % (default: 3.0)"},
                "discount_rate_pct": {"type": "number", "description": "WACC / required rate of return in % (default: 10.0)"},
                "projection_years": {"type": "integer", "description": "Number of years to project (default: 10)"},
                "shares_outstanding": {"type": "number", "description": "Shares outstanding (same unit as FCF — e.g. millions)"},
                "net_debt": {"type": "number", "description": "Net debt = total debt minus cash (default: 0)"},
            },
            "required": ["current_fcf", "growth_rate_pct", "shares_outstanding"],
        },
    },
]
