"""纯 Python 技术指标计算（不依赖 numpy / pandas）。"""

from __future__ import annotations

import math
from statistics import pstdev
from typing import Any


def sma(values: list[float], period: int) -> list[float | None]:
    out: list[float | None] = [None] * len(values)
    running = 0.0
    for i, v in enumerate(values):
        running += v
        if i >= period:
            running -= values[i - period]
        if i >= period - 1:
            out[i] = running / period
    return out


def ema(values: list[float], period: int) -> list[float]:
    if not values:
        return []
    k = 2.0 / (period + 1)
    out = [values[0]]
    for v in values[1:]:
        out.append(out[-1] + k * (v - out[-1]))
    return out


def rsi(closes: list[float], period: int = 14) -> float | None:
    if len(closes) < period + 2:
        return None
    changes = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    gains = [max(c, 0.0) for c in changes]
    losses = [max(-c, 0.0) for c in changes]
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    for i in range(period, len(changes)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def macd(closes: list[float]) -> dict[str, float | None]:
    if len(closes) < 30:
        return {"dif": None, "dea": None, "hist": None}
    ema12 = ema(closes, 12)
    ema26 = ema(closes, 26)
    dif = [a - b for a, b in zip(ema12, ema26)]
    dea = ema(dif, 9)
    return {
        "dif": round(dif[-1], 4),
        "dea": round(dea[-1], 4),
        "hist": round((dif[-1] - dea[-1]) * 2, 4),
    }


def add_moving_averages(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    closes = [float(x["close"]) for x in items if x.get("close") is not None]
    if len(closes) != len(items):
        # 有缺失值时不做均线，避免错位
        return items
    mas = {
        5: sma(closes, 5),
        10: sma(closes, 10),
        20: sma(closes, 20),
        60: sma(closes, 60),
    }
    out = []
    for i, it in enumerate(items):
        row = dict(it)
        for p, series in mas.items():
            v = series[i]
            row[f"ma{p}"] = round(v, 3) if v is not None else None
        out.append(row)
    return out


def compute_indicators(items: list[dict[str, Any]]) -> dict[str, Any]:
    if not items:
        return {"available": False}
    closes = [float(x["close"]) for x in items if x.get("close") is not None]
    highs = [float(x["high"]) for x in items if x.get("high") is not None]
    lows = [float(x["low"]) for x in items if x.get("low") is not None]
    last = closes[-1]
    ma5s, ma10s, ma20s, ma60s = sma(closes, 5), sma(closes, 10), sma(closes, 20), sma(closes, 60)
    ma5, ma10, ma20, ma60 = ma5s[-1], ma10s[-1], ma20s[-1], ma60s[-1]

    def _ret(n: int) -> float | None:
        if len(closes) > n:
            return round((last / closes[-1 - n] - 1.0) * 100, 2)
        return None

    rets: list[float] = []
    for i in range(max(1, len(closes) - 21), len(closes)):
        prev = closes[i - 1]
        if prev:
            rets.append(closes[i] / prev - 1.0)
    volatility = round(pstdev(rets) * math.sqrt(252) * 100, 2) if len(rets) >= 5 else None

    window = closes[-60:]
    peak = window[0]
    max_dd = 0.0
    for c in window:
        peak = max(peak, c)
        if peak:
            max_dd = min(max_dd, c / peak - 1.0)
    max_drawdown = round(max_dd * 100, 2)

    md = macd(closes)
    rsi14 = rsi(closes, 14)
    if ma20 is not None and math.isclose(last, ma20):
        trend, trend_label = "mixed", "与 MA20 持平"
    elif ma20 is not None and ma60 is not None and last > ma20 > ma60:
        trend, trend_label = "bull", "多头排列"
    elif ma20 is not None and ma60 is not None and last < ma20 < ma60:
        trend, trend_label = "bear", "空头排列"
    elif ma20 is not None:
        trend, trend_label = "mixed", "站上 MA20" if last > ma20 else "位于 MA20 下方"
    else:
        trend, trend_label = "mixed", "均线交织"

    recent_low = min(lows[-60:]) if len(lows) >= 1 else None
    recent_high = max(highs[-60:]) if len(highs) >= 1 else None
    high52 = max(highs[-260:]) if highs else None
    low52 = min(lows[-260:]) if lows else None
    vol_state = None
    if rsi14 is not None:
        if rsi14 >= 70:
            vol_state = "超买区"
        elif rsi14 <= 30:
            vol_state = "超卖区"
        elif rsi14 >= 55:
            vol_state = "偏强"
        elif rsi14 <= 45:
            vol_state = "偏弱"
        else:
            vol_state = "中性"

    return {
        "available": True,
        "last": last,
        "ma5": round(ma5, 2) if ma5 is not None else None,
        "ma10": round(ma10, 2) if ma10 is not None else None,
        "ma20": round(ma20, 2) if ma20 is not None else None,
        "ma60": round(ma60, 2) if ma60 is not None else None,
        "rsi14": round(rsi14, 1) if rsi14 is not None else None,
        "rsi_state": vol_state,
        "macd": md,
        "volatility": volatility,
        "max_drawdown": max_drawdown,
        "return20": _ret(20),
        "return60": _ret(60),
        "trend": trend,
        "trend_label": trend_label,
        "support": round(recent_low, 2) if recent_low is not None else None,
        "resistance": round(recent_high, 2) if recent_high is not None else None,
        "high_52w": round(high52, 2) if high52 is not None else None,
        "low_52w": round(low52, 2) if low52 is not None else None,
        "bars": len(closes),
        "last_date": items[-1].get("date"),
    }
