# -*- coding: utf-8 -*-
"""
Backtesting service: compare saved K-line predictions against actual market data.
Computes deviation metrics and provides data for AI optimization analysis.
"""

import json
import logging
from datetime import datetime, timedelta
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from database import db_manager
from services import tushare_service

logger = logging.getLogger(__name__)


def run_backtest(prediction_id: int) -> Tuple[bool, str, Optional[dict]]:
    """
    Run backtest for a saved prediction: compare predicted candles with actual data.

    Args:
        prediction_id: ID of the prediction record.

    Returns:
        (success, message, result_dict)
        result_dict contains: metrics, daily_comparison, fig, calibration_params
    """
    # Load prediction metadata
    prediction = db_manager.get_kline_prediction_by_id(prediction_id)
    if prediction is None:
        return False, "找不到该预测记录", None

    # Load predicted candles
    pred_candles = db_manager.get_kline_prediction_candles(prediction_id)
    if pred_candles is None or pred_candles.empty:
        return False, "预测K线数据为空", None

    ts_code = prediction['ts_code']
    stock_name = prediction.get('stock_name', ts_code)

    pred_dates = pred_candles['trade_date'].tolist()
    pred_start = min(pred_dates)
    end_date = max(pred_dates)

    # Fetch actual data including some history context (e.g. 60 calendar days before prediction)
    start_date_dt = datetime.strptime(pred_start, '%Y%m%d')
    hist_start_date = (start_date_dt - timedelta(days=60)).strftime('%Y%m%d')

    logger.info(
        f"Backtest for {ts_code}: prediction_id={prediction_id}, "
        f"date range {hist_start_date} ~ {end_date}"
    )

    # Fetch actual K-line data from tushare
    try:
        actual_df = tushare_service.pro.daily(
            ts_code=ts_code,
            start_date=hist_start_date,
            end_date=end_date,
        )
    except Exception as e:
        logger.error(f"Failed to fetch actual data for {ts_code}: {e}")
        return False, f"拉取实际K线数据失败: {str(e)}", None

    if actual_df is None or actual_df.empty:
        return False, (
            f"该时间段 ({hist_start_date} ~ {end_date}) 尚无实际K线数据。\n"
            "可能预测日期还未到达，请等待交易日过后再回测。"
        ), None

    # Ensure numeric types
    for col in ['open', 'high', 'low', 'close', 'vol']:
        if col in actual_df.columns:
            actual_df[col] = pd.to_numeric(actual_df[col], errors='coerce')
        if col in pred_candles.columns:
            pred_candles[col] = pd.to_numeric(pred_candles[col], errors='coerce')

    # Merge on trade_date (outer join to keep all prediction dates and history)
    merged = pd.merge(
        pred_candles[['trade_date', 'open', 'high', 'low', 'close', 'vol']],
        actual_df[['trade_date', 'open', 'high', 'low', 'close', 'vol']],
        on='trade_date',
        how='outer',
        suffixes=('_pred', '_actual'),
    )
    
    merged = merged.sort_values('trade_date').reset_index(drop=True)

    valid_merged = merged.dropna(subset=['close_pred', 'close_actual'])
    days_compared = len(valid_merged)

    if days_compared == 0:
        return False, (
            "预测日期与实际交易日无重叠。\n"
            "可能是节假日或预测日期尚未到达。"
        ), None

    logger.info(f"Backtest: {days_compared} days compared for {ts_code}")

    # ── Compute deviation metrics ──
    daily_comparison = []
    direction_matches = 0

    for _, row in merged.iterrows():
        pred_close = row['close_pred']
        actual_close = row['close_actual']

        if pd.isna(pred_close) or pd.isna(actual_close):
            continue

        if actual_close > 0:
            deviation_pct = (pred_close - actual_close) / actual_close * 100
        else:
            deviation_pct = 0.0

        # Direction: compare to previous day (or first day baseline)
        pred_change = row['close_pred'] - row['open_pred']
        actual_change = row['close_actual'] - row['open_actual']
        direction_match = (pred_change >= 0) == (actual_change >= 0)
        if direction_match:
            direction_matches += 1

        daily_comparison.append({
            'date': row['trade_date'],
            'pred_open': round(row['open_pred'], 2),
            'pred_close': round(pred_close, 2),
            'pred_high': round(row['high_pred'], 2),
            'pred_low': round(row['low_pred'], 2),
            'actual_open': round(row['open_actual'], 2),
            'actual_close': round(actual_close, 2),
            'actual_high': round(row['high_actual'], 2),
            'actual_low': round(row['low_actual'], 2),
            'deviation_pct': round(deviation_pct, 2),
            'direction_match': direction_match,
        })

    # Aggregate metrics
    direction_accuracy = direction_matches / days_compared if days_compared > 0 else 0.0

    pred_closes = valid_merged['close_pred'].values
    actual_closes = valid_merged['close_actual'].values

    price_deviations = np.abs(pred_closes - actual_closes) / actual_closes
    avg_price_deviation = float(np.mean(price_deviations))
    max_price_deviation = float(np.max(price_deviations))

    close_rmse = float(np.sqrt(np.mean((pred_closes - actual_closes) ** 2)))

    if len(pred_closes) > 1:
        trend_correlation = float(np.corrcoef(pred_closes, actual_closes)[0, 1])
        if np.isnan(trend_correlation):
            trend_correlation = 0.0
    else:
        trend_correlation = 0.0

    metrics = {
        'days_compared': days_compared,
        'direction_accuracy': direction_accuracy,
        'avg_price_deviation': avg_price_deviation,
        'max_price_deviation': max_price_deviation,
        'close_rmse': close_rmse,
        'trend_correlation': trend_correlation,
    }

    # Parse calibration params
    cal_params = {}
    if prediction.get('calibration_params'):
        try:
            cal_params = json.loads(prediction['calibration_params'])
        except Exception:
            pass

    # Save backtest result to DB
    db_manager.save_backtest_result(
        prediction_id=prediction_id,
        backtest_date=datetime.now().strftime('%Y%m%d'),
        days_compared=days_compared,
        direction_accuracy=direction_accuracy,
        avg_price_deviation=avg_price_deviation,
        max_price_deviation=max_price_deviation,
        close_rmse=close_rmse,
        trend_correlation=trend_correlation,
        detail_json=json.dumps(daily_comparison),
    )

    # Build comparison chart
    fig = build_backtest_chart(
        ts_code, stock_name, merged, daily_comparison, metrics
    )

    result = {
        'metrics': metrics,
        'daily_comparison': daily_comparison,
        'fig': fig,
        'calibration_params': cal_params,
        'ts_code': ts_code,
        'stock_name': stock_name,
    }

    status_msg = (
        f"✅ 回测完成: {stock_name}({ts_code})\n"
        f"对比天数: {days_compared} | 方向准确率: {direction_accuracy:.1%}\n"
        f"平均价格偏差: {avg_price_deviation:.2%} | RMSE: {close_rmse:.2f}\n"
        f"趋势相关系数: {trend_correlation:.4f}"
    )

    return True, status_msg, result


def build_backtest_chart(
    ts_code: str,
    stock_name: str,
    merged: pd.DataFrame,
    daily_comparison: list[dict],
    metrics: dict,
) -> go.Figure:
    """Build a Plotly chart comparing predicted vs actual K-lines."""

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.7, 0.3],
        subplot_titles=[
            f'{stock_name}({ts_code}) 回测对比: 预测 vs 实际',
            '逐日收盘价偏差 (%)',
        ],
    )

    # Actual K-lines
    fig.add_trace(go.Candlestick(
        x=merged['trade_date'],
        open=merged['open_actual'], high=merged['high_actual'],
        low=merged['low_actual'], close=merged['close_actual'],
        name='实际K线',
        increasing_line_color='#ef5350', decreasing_line_color='#26a69a',
        increasing_fillcolor='#ef5350', decreasing_fillcolor='#26a69a',
    ), row=1, col=1)

    # Predicted K-lines (semi-transparent)
    fig.add_trace(go.Candlestick(
        x=merged['trade_date'],
        open=merged['open_pred'], high=merged['high_pred'],
        low=merged['low_pred'], close=merged['close_pred'],
        name='预测K线',
        increasing_line_color='rgba(255, 183, 77, 0.6)',
        decreasing_line_color='rgba(100, 181, 246, 0.6)',
        increasing_fillcolor='rgba(255, 183, 77, 0.3)',
        decreasing_fillcolor='rgba(100, 181, 246, 0.3)',
    ), row=1, col=1)

    # Deviation bar chart
    deviations = [d['deviation_pct'] for d in daily_comparison]
    colors = ['#ef5350' if d > 0 else '#26a69a' for d in deviations]
    fig.add_trace(go.Bar(
        x=[d['date'] for d in daily_comparison],
        y=deviations,
        marker_color=colors,
        name='偏差%',
        showlegend=False,
    ), row=2, col=1)

    fig.update_layout(
        height=650, autosize=True,
        template='plotly_dark',
        xaxis_rangeslider_visible=False,
        margin=dict(l=20, r=20, t=40, b=20),
        font=dict(family="Microsoft YaHei, sans-serif"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        annotations=[
            dict(
                text=(
                    f"方向准确率: {metrics['direction_accuracy']:.1%} | "
                    f"RMSE: {metrics['close_rmse']:.2f} | "
                    f"ρ: {metrics['trend_correlation']:.3f}"
                ),
                xref="paper", yref="paper",
                x=0.5, y=1.08, showarrow=False,
                font=dict(size=12, color="white"),
            ),
        ],
    )
    fig.update_xaxes(type='category')

    return fig


def format_metrics_summary(metrics: dict) -> str:
    """Format backtest metrics as a markdown table."""
    return (
        "| 指标 | 值 |\n"
        "|------|------|\n"
        f"| 对比天数 | {metrics['days_compared']} 天 |\n"
        f"| 方向准确率 | {metrics['direction_accuracy']:.1%} |\n"
        f"| 平均价格偏差 | {metrics['avg_price_deviation']:.2%} |\n"
        f"| 最大价格偏差 | {metrics['max_price_deviation']:.2%} |\n"
        f"| 收盘价 RMSE | {metrics['close_rmse']:.2f} |\n"
        f"| 趋势相关系数 (ρ) | {metrics['trend_correlation']:.4f} |"
    )
