# -*- coding: utf-8 -*-
"""
K-line chart service: calibration, simulation, and prediction persistence.
Extracted from web_app.py for separation of concerns.
"""

import logging
from datetime import datetime, timedelta
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from services import core_logic
from database import db_manager

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Calibration
# ═══════════════════════════════════════════════════════════════════════════════

def calibrate_from_history(k_data: pd.DataFrame) -> dict:
    """
    Extract statistical features from recent K-line history for simulation.
    Uses up to 60 trading days. Returns a dict of calibration parameters.
    """
    df = k_data.copy()
    for col in ['open', 'high', 'low', 'close', 'vol']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.dropna(subset=['open', 'high', 'low', 'close'])
    if len(df) < 10:
        logger.warning("calibrate_from_history: insufficient data (<10 rows), using defaults")
        return {
            'hist_drift': 0.0, 'hist_vol': 0.02,
            'gap_mean': 0.0, 'gap_std': 0.005,
            'body_ratio_mean': 0.5,
            'upper_shadow_ratio': 0.25, 'lower_shadow_ratio': 0.25,
            'ret_autocorr': 0.0, 'vol_persistence': 0.3,
            'vol_mean': 10000, 'vol_std_ratio': 0.3,
            'data_days': 0,
        }

    closes = df['close'].values.astype(float)
    daily_returns = np.diff(closes) / closes[:-1]

    hist_drift = float(np.mean(daily_returns))
    hist_vol = float(np.std(daily_returns, ddof=1)) if len(daily_returns) > 1 else 0.02
    if hist_vol <= 0:
        hist_vol = 0.02

    opens = df['open'].values.astype(float)
    gaps = (opens[1:] - closes[:-1]) / closes[:-1]
    gap_mean = float(np.mean(gaps)) if len(gaps) > 0 else 0.0
    gap_std = float(np.std(gaps, ddof=1)) if len(gaps) > 1 else 0.005
    if gap_std <= 0:
        gap_std = 0.005

    highs = df['high'].values.astype(float)
    lows = df['low'].values.astype(float)
    full_range = highs - lows
    body = np.abs(closes - opens)

    valid_mask = full_range > 1e-8
    if valid_mask.sum() > 0:
        body_ratio_mean = float(np.mean(body[valid_mask] / full_range[valid_mask]))
        upper_shadow = highs - np.maximum(closes, opens)
        lower_shadow = np.minimum(closes, opens) - lows
        upper_shadow_ratio = float(np.mean(upper_shadow[valid_mask] / full_range[valid_mask]))
        lower_shadow_ratio = float(np.mean(lower_shadow[valid_mask] / full_range[valid_mask]))
    else:
        body_ratio_mean = 0.5
        upper_shadow_ratio = 0.25
        lower_shadow_ratio = 0.25

    if len(daily_returns) > 2:
        ret_autocorr = float(np.corrcoef(daily_returns[:-1], daily_returns[1:])[0, 1])
        if np.isnan(ret_autocorr):
            ret_autocorr = 0.0
    else:
        ret_autocorr = 0.0

    if len(daily_returns) > 3:
        centered = daily_returns - hist_drift
        sq = centered ** 2
        if np.std(sq[:-1]) > 1e-12 and np.std(sq[1:]) > 1e-12:
            vol_persistence = float(np.corrcoef(sq[:-1], sq[1:])[0, 1])
            vol_persistence = max(0.05, min(0.7, vol_persistence))
        else:
            vol_persistence = 0.3
    else:
        vol_persistence = 0.3

    vol_values = df['vol'].values.astype(float) if 'vol' in df.columns else np.array([10000])
    vol_mean = float(np.mean(vol_values[-20:])) if len(vol_values) >= 20 else float(np.mean(vol_values))
    vol_std_ratio = (
        float(np.std(vol_values[-20:]) / vol_mean)
        if vol_mean > 0 and len(vol_values) >= 20
        else 0.3
    )

    cal = {
        'hist_drift': hist_drift,
        'hist_vol': hist_vol,
        'gap_mean': gap_mean,
        'gap_std': gap_std,
        'body_ratio_mean': body_ratio_mean,
        'upper_shadow_ratio': upper_shadow_ratio,
        'lower_shadow_ratio': lower_shadow_ratio,
        'ret_autocorr': ret_autocorr,
        'vol_persistence': vol_persistence,
        'vol_mean': vol_mean,
        'vol_std_ratio': vol_std_ratio,
        'data_days': len(df),
    }

    logger.info(
        f"[calibrate] days={len(df)}, drift={hist_drift:.5f}, vol={hist_vol:.5f}, "
        f"gap_μ={gap_mean:.5f}, gap_σ={gap_std:.5f}, body_ratio={body_ratio_mean:.3f}, "
        f"autocorr={ret_autocorr:.3f}, garch_α={vol_persistence:.3f}"
    )
    return cal


def generate_calibration_summary(cal: dict, ai_applied: bool) -> str:
    """Generate a human-readable one-line summary of calibration characteristics."""
    vol = cal['hist_vol']
    autocorr = cal['ret_autocorr']
    gap_std = cal['gap_std']

    if vol < 0.015:
        vol_desc = "低波动"
    elif vol < 0.030:
        vol_desc = "中等波动"
    elif vol < 0.050:
        vol_desc = "较高波动"
    else:
        vol_desc = "高波动"

    if autocorr < -0.15:
        corr_desc = "明显均值回复"
    elif autocorr < -0.05:
        corr_desc = "轻微均值回复"
    elif autocorr < 0.05:
        corr_desc = "无明显趋势延续"
    elif autocorr < 0.15:
        corr_desc = "轻微动量延续"
    else:
        corr_desc = "明显动量延续"

    if gap_std < 0.005:
        gap_desc = "跳空较小"
    elif gap_std < 0.012:
        gap_desc = "跳空适中"
    else:
        gap_desc = "跳空较大"

    source = "历史校准 + AI 方向偏置" if ai_applied else "纯历史校准"
    return f"📊 基于最近 {cal['data_days']} 天{source}：{vol_desc}、{corr_desc}、{gap_desc}"


# ═══════════════════════════════════════════════════════════════════════════════
# K-line Chart Building (Simulation)
# ═══════════════════════════════════════════════════════════════════════════════

def build_kline_chart(
    stock_str: str,
    wr_df: pd.DataFrame,
    ai_factors: dict = None,
) -> Tuple[Optional[go.Figure], str, str, Optional[pd.DataFrame]]:
    """
    Build a K-line (candlestick) chart with 30-day simulated forecast.

    Returns: (fig, calibration_summary_str, calibration_detail_str, sim_df)
    sim_df is the simulated candle DataFrame (for saving predictions).
    """
    import re
    import hashlib

    if not stock_str or not isinstance(stock_str, str) or not stock_str.strip():
        logger.warning("build_kline_chart failed: no stock code provided")
        return None, "", "", None

    m = re.search(r'\((.*?)\)', stock_str)
    if m:
        ts_code = m.group(1).strip()
    else:
        ts_code = stock_str.strip()

    logger.info(f"========== Generating K-line chart (calibrated): {ts_code} ==========")

    k_data = core_logic.get_k_line_chart_data(ts_code)

    if k_data is None or k_data.empty:
        logger.warning(f"build_kline_chart failed: no historical data for {ts_code}")
        return None, "", "", None

    k_data['is_simulated'] = False

    # ── Step 1: Calibrate from historical data ─────────────────────────────
    cal = calibrate_from_history(k_data)

    # ── Step 2: Determine drift (blend history + AI) and volatility ────────
    hist_drift = cal['hist_drift']
    hist_vol = cal['hist_vol']
    ai_drift_applied = False

    if ai_factors and isinstance(ai_factors, dict) and "drift" in ai_factors:
        try:
            ai_drift_raw = float(ai_factors.get("drift", 0.0))
            clamp_range = 1.5 * hist_vol
            ai_drift_clamped = max(
                hist_drift - clamp_range,
                min(hist_drift + clamp_range, ai_drift_raw),
            )
            final_drift = 0.7 * hist_drift + 0.3 * ai_drift_clamped
            ai_drift_applied = True
            logger.info(
                f"[{ts_code}] AI drift blending: AI_raw={ai_drift_raw:.5f}, "
                f"AI_clamped={ai_drift_clamped:.5f}, hist={hist_drift:.5f}, "
                f"final={final_drift:.5f}"
            )
        except Exception:
            final_drift = hist_drift
    else:
        final_drift = hist_drift

    final_vol = hist_vol

    logger.info(
        f"[{ts_code}] Final params: drift={final_drift:.5f}, vol={final_vol:.5f}, "
        f"autocorr={cal['ret_autocorr']:.3f}, garch_α={cal['vol_persistence']:.3f}, "
        f"AI_applied={ai_drift_applied}"
    )

    # ── Step 3: Generate 30 simulated trading days ─────────────────────────
    last_date_str = str(k_data['trade_date'].iloc[-1])
    if len(last_date_str) == 8:
        last_date = datetime.strptime(last_date_str, '%Y%m%d')
    else:
        last_date = pd.to_datetime(last_date_str)

    last_close = float(k_data['close'].iloc[-1])

    # Price limit by board type
    limit_pct = 0.10
    pure_code = ts_code.split('.')[0]
    if pure_code.startswith('688') or pure_code.startswith('300'):
        limit_pct = 0.20
    elif 'BJ' in ts_code or pure_code.startswith(('8', '4', '9')):
        limit_pct = 0.30

    np.random.seed(int(hashlib.md5(ts_code.encode()).hexdigest(), 16) % (2 ** 32))

    alpha = cal['vol_persistence']
    rho = cal['ret_autocorr']
    gap_mean = cal['gap_mean']
    gap_std_val = cal['gap_std']
    body_ratio_mean = cal['body_ratio_mean']
    upper_shadow_ratio = cal['upper_shadow_ratio']
    lower_shadow_ratio = cal['lower_shadow_ratio']
    vol_mean = cal['vol_mean']
    vol_std_ratio = cal['vol_std_ratio']

    target_total_drift = final_drift * 30

    sim_dates = []
    sim_opens = []
    sim_highs = []
    sim_lows = []
    sim_closes = []
    sim_vols = []

    current_date = last_date
    current_price = last_close
    prev_ret = 0.0
    sigma_t = final_vol
    long_term_var = final_vol ** 2
    cumulative_drift = 0.0

    for d in range(30):
        current_date += timedelta(days=1)
        while current_date.weekday() >= 5:
            current_date += timedelta(days=1)
        sim_dates.append(current_date.strftime('%Y%m%d'))

        prev_innovation = prev_ret - final_drift
        sigma_t_sq = (1.0 - alpha) * long_term_var + alpha * (prev_innovation ** 2)
        sigma_t = np.sqrt(max(sigma_t_sq, (final_vol * 0.3) ** 2))
        sigma_t = min(sigma_t, limit_pct / 3.0)

        if d >= 15:
            remaining = 30 - d
            drift_gap = target_total_drift - cumulative_drift
            nudge = drift_gap / remaining * 0.3
        else:
            nudge = 0.0

        z_ret = np.random.normal(0, 1)
        daily_ret = final_drift + nudge + rho * prev_ret + sigma_t * z_ret
        prev_ret = daily_ret
        cumulative_drift += daily_ret

        max_px = current_price * (1 + limit_pct)
        min_px = current_price * (1 - limit_pct)

        gap = np.random.normal(gap_mean, gap_std_val)
        sim_open = current_price * (1 + gap)
        sim_open = max(min_px, min(max_px, sim_open))

        sim_close = current_price * (1 + daily_ret)
        sim_close = max(min_px, min(max_px, sim_close))

        body_size = abs(sim_close - sim_open)
        if body_size < 1e-6:
            body_size = current_price * sigma_t * 0.5

        ratio_noise = max(0.2, np.random.normal(body_ratio_mean, 0.1))
        total_range = body_size / ratio_noise if ratio_noise > 0.05 else body_size * 2

        candle_top = max(sim_open, sim_close)
        candle_bot = min(sim_open, sim_close)

        shadow_total = max(0, total_range - body_size)
        upper_frac = max(0.05, np.random.normal(upper_shadow_ratio, 0.08))
        lower_frac = max(0.05, np.random.normal(lower_shadow_ratio, 0.08))
        frac_sum = upper_frac + lower_frac
        upper_frac /= frac_sum
        lower_frac /= frac_sum

        sim_high = candle_top + shadow_total * upper_frac
        sim_low = candle_bot - shadow_total * lower_frac

        sim_high = min(max_px, sim_high)
        sim_low = max(min_px, sim_low)
        sim_high = max(sim_high, candle_top)
        sim_low = min(sim_low, candle_bot)

        sim_opens.append(round(sim_open, 2))
        sim_highs.append(round(sim_high, 2))
        sim_lows.append(round(sim_low, 2))
        sim_closes.append(round(sim_close, 2))

        sim_vol = max(0, vol_mean * np.random.normal(1.0, vol_std_ratio))
        sim_vols.append(sim_vol)

        current_price = sim_close

    sim_df = pd.DataFrame({
        'trade_date': sim_dates,
        'open': sim_opens,
        'high': sim_highs,
        'low': sim_lows,
        'close': sim_closes,
        'vol': sim_vols,
        'is_simulated': True,
    })

    combined = pd.concat([k_data, sim_df], ignore_index=True)

    # ── Step 4: Build Plotly figure ────────────────────────────────────────
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.7, 0.3],
        subplot_titles=[f'{ts_code} 日K线 (含30天历史校准预测)', '成交量'],
    )

    hist_data = combined[~combined['is_simulated']]
    fig.add_trace(go.Candlestick(
        x=hist_data['trade_date'],
        open=hist_data['open'], high=hist_data['high'],
        low=hist_data['low'], close=hist_data['close'],
        name='历史K线',
        increasing_line_color='#ef5350', decreasing_line_color='#26a69a',
        increasing_fillcolor='#ef5350', decreasing_fillcolor='#26a69a',
    ), row=1, col=1)

    sim_data = combined[combined['is_simulated']]
    fig.add_trace(go.Candlestick(
        x=sim_data['trade_date'],
        open=sim_data['open'], high=sim_data['high'],
        low=sim_data['low'], close=sim_data['close'],
        name='预测K线',
        increasing_line_color='#ffb74d', decreasing_line_color='#64b5f6',
        increasing_fillcolor='#ffb74d', decreasing_fillcolor='#64b5f6',
    ), row=1, col=1)

    if 'vol' in hist_data.columns:
        colors_hist = [
            '#ef5350' if row['close'] >= row['open'] else '#26a69a'
            for _, row in hist_data.iterrows()
        ]
        fig.add_trace(go.Bar(
            x=hist_data['trade_date'], y=hist_data['vol'],
            marker_color=colors_hist, name='历史成交量', showlegend=False,
        ), row=2, col=1)

    if 'vol' in sim_data.columns:
        colors_sim = [
            '#ffb74d' if row['close'] >= row['open'] else '#64b5f6'
            for _, row in sim_data.iterrows()
        ]
        fig.add_trace(go.Bar(
            x=sim_data['trade_date'], y=sim_data['vol'],
            marker_color=colors_sim, name='预测成交量', showlegend=False,
        ), row=2, col=1)

    fig.update_layout(
        height=600, autosize=True,
        template='plotly_dark',
        xaxis_rangeslider_visible=False,
        margin=dict(l=20, r=20, t=40, b=20),
        font=dict(family="Microsoft YaHei, sans-serif"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(type='category', row=1, col=1)
    fig.update_xaxes(type='category', row=2, col=1)

    fig.add_vline(
        x=len(hist_data) - 0.5, line_width=2,
        line_dash="dash", line_color="white", opacity=0.5,
    )

    # ── Step 5: Calibration text ──────────────────────────────────────────
    summary_text = generate_calibration_summary(cal, ai_drift_applied)

    detail_lines = [
        f"| 参数 | 值 |",
        f"|------|------|",
        f"| 校准天数 | {cal['data_days']} 天 |",
        f"| 历史日漂移 (drift) | {cal['hist_drift']:.5f} |",
        f"| 最终日漂移 (含AI) | {final_drift:.5f} |",
        f"| 历史日波动率 (vol) | {cal['hist_vol']:.5f} |",
        f"| 跳空均值 / 标准差 | {cal['gap_mean']:.5f} / {cal['gap_std']:.5f} |",
        f"| 实体占比均值 | {cal['body_ratio_mean']:.3f} |",
        f"| 上影线 / 下影线比例 | {cal['upper_shadow_ratio']:.3f} / {cal['lower_shadow_ratio']:.3f} |",
        f"| 收益率自相关 (AR1) | {cal['ret_autocorr']:.3f} |",
        f"| 波动率聚类 (GARCH α) | {cal['vol_persistence']:.3f} |",
        f"| AI 方向偏置 | {'已启用' if ai_drift_applied else '未启用'} |",
    ]
    detail_text = "\n".join(detail_lines)

    # Return sim_df for potential saving
    # Also attach calibration params and ai_factors as metadata
    sim_df.attrs['ts_code'] = ts_code
    sim_df.attrs['calibration_params'] = cal
    sim_df.attrs['ai_factors'] = ai_factors if ai_factors else {}
    sim_df.attrs['stock_name'] = stock_str

    return fig, summary_text, detail_text, sim_df


# ═══════════════════════════════════════════════════════════════════════════════
# Prediction Persistence
# ═══════════════════════════════════════════════════════════════════════════════

def save_prediction(sim_df: pd.DataFrame) -> Tuple[bool, str]:
    """
    Save a simulated K-line prediction to database.

    Args:
        sim_df: DataFrame from build_kline_chart with attrs containing metadata.

    Returns:
        (success, message)
    """
    import json

    if sim_df is None or sim_df.empty:
        return False, "无预测数据可保存"

    ts_code = sim_df.attrs.get('ts_code', '')
    stock_name = sim_df.attrs.get('stock_name', ts_code)
    cal_params = sim_df.attrs.get('calibration_params', {})
    ai_factors = sim_df.attrs.get('ai_factors', {})

    if not ts_code:
        return False, "无法确定股票代码"

    prediction_date = datetime.now().strftime('%Y%m%d')

    return db_manager.save_kline_prediction(
        ts_code=ts_code,
        stock_name=stock_name,
        prediction_date=prediction_date,
        calibration_params=json.dumps(cal_params),
        ai_factors=json.dumps(ai_factors) if ai_factors else None,
        candles_df=sim_df[['trade_date', 'open', 'high', 'low', 'close', 'vol']],
    )


def get_prediction_choices(ts_code: str = None) -> list[str]:
    """
    Get list of saved predictions for UI dropdown.
    Returns list of formatted strings like "000529.SZ | 2026-04-04 v1"
    """
    predictions = db_manager.get_kline_predictions(ts_code)
    choices = []
    for p in predictions:
        label = (
            f"{p['stock_name']} ({p['ts_code']}) | "
            f"{p['prediction_date']} v{p['version']}"
        )
        choices.append(label)
    return choices
