# -*- coding: utf-8 -*-
"""
Win-rate analysis service.
Extracted from web_app.py for separation of concerns.

Uses win_rate.py core functions (fetch_qfq_daily, prep_asc, calc_winrate_10d, etc.)
"""

import logging
import time
from datetime import datetime, timedelta
from typing import Callable, Optional, Tuple

import numpy as np
import pandas as pd

from database import db_manager
from win_rate import (
    fetch_qfq_daily,
    prep_asc,
    calc_winrate_10d,
    enrich_risk_features,
    compute_analysis_scores,
)

logger = logging.getLogger(__name__)


def run_winrate_analysis(
    candidates_df: pd.DataFrame,
    years: int = 3,
    horizon: int = 10,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Tuple[str, Optional[pd.DataFrame]]:
    """
    Execute 10-day win-rate analysis on candidate stocks.

    Args:
        candidates_df: DataFrame with 'ts_code' column (from screening step).
        years: Number of years to look back.
        horizon: Win-rate window in trading days.
        progress_callback: Optional callback(progress_float, description_str).

    Returns:
        (status_msg, result_df)
    """
    import tushare as ts
    import os
    from dotenv import load_dotenv

    load_dotenv()
    token = os.getenv("TUSHARE_TOKEN", "").strip()
    if not token:
        return "错误：未设置 TUSHARE_TOKEN 环境变量", None
    ts.set_token(token)

    def _progress(value: float, desc: str):
        if progress_callback:
            progress_callback(value, desc)

    # Parse candidate list
    if candidates_df is None or candidates_df.empty:
        return "错误：没有候选股票，请先在「股票筛选」中执行筛选", None

    logger.info(f"Candidate DataFrame columns: {list(candidates_df.columns)}")
    candidates = []
    for _, row in candidates_df.iterrows():
        ts_code = row.get('ts_code')

        if pd.isna(ts_code) or not ts_code:
            if '代码' in row and '市场代码' in row:
                ts_code = f"{row['代码']}.{row['市场代码']}"
            else:
                ts_code = row.get('市场代码')
        elif isinstance(ts_code, str) and '.' not in ts_code and '市场代码' in row:
            ts_code = f"{ts_code}.{row['市场代码']}"

        name = row.get('股票中文名') or row.get('名称') or ts_code
        if ts_code and len(str(ts_code)) >= 6:
            candidates.append((str(ts_code), name))

    if not candidates:
        return (
            f"错误：候选股票列表中未找到有效的 ts_code"
            f"（列名={list(candidates_df.columns)}）"
        ), None

    MIN_ROWS = horizon + 20
    SLEEP_SEC = 0.35

    end = datetime.today()
    start = end - timedelta(days=365 * years)
    start_date = start.strftime("%Y%m%d")
    end_date = end.strftime("%Y%m%d")

    logger.info(f"Win-rate analysis: {len(candidates)} stocks, range {start_date} ~ {end_date}")

    # Fetch historical data for each stock
    cache = {}
    min_dates = []
    meta = []
    fail_reasons = []

    _progress(0, "正在拉取股票历史数据...")
    total = len(candidates)

    for i, (ts_code, name) in enumerate(candidates):
        _progress((i + 1) / total, f"拉取 {name}({ts_code}) [{i + 1}/{total}]")
        time.sleep(SLEEP_SEC)
        try:
            raw = fetch_qfq_daily(ts_code, start_date, end_date)
            if raw is None or raw.empty:
                logger.warning(f"{ts_code}({name}): empty data returned")
                fail_reasons.append(f"{name}({ts_code}): API返回空")
            asc = prep_asc(raw)
        except Exception as e:
            logger.warning(f"Failed to fetch {ts_code}: {e}", exc_info=True)
            fail_reasons.append(f"{name}({ts_code}): {str(e)[:50]}")
            asc = pd.DataFrame()

        cache[ts_code] = (name, asc)

        if asc.empty:
            min_td, max_td, rows = None, None, 0
        else:
            min_td = asc["trade_date"].iloc[0]
            max_td = asc["trade_date"].iloc[-1]
            rows = len(asc)
            logger.info(f"{ts_code}({name}): {rows} rows, {min_td} ~ {max_td}")

        meta.append({
            "ts_code": ts_code, "name": name,
            "rows": rows, "min_date": min_td, "max_date": max_td,
        })
        if min_td is not None:
            min_dates.append(min_td)

    if not min_dates:
        fail_summary = "; ".join(fail_reasons[:5])
        if len(fail_reasons) > 5:
            fail_summary += f" ...等共 {len(fail_reasons)} 只"
        return (
            f"错误：所有 {len(candidates)} 只股票均未获取到有效数据。\n"
            f"详情：{fail_summary}"
        ), None

    # Calculate win rates
    rows_out = []
    logger.info("============== Win-rate calculation start ==============")
    for ts_code, (name, asc) in cache.items():
        if asc.empty:
            logger.info(f"{ts_code}({name}): no valid backtest data, skipped")
            continue

        cut = asc[
            (asc["trade_date"] >= start_date) & (asc["trade_date"] <= end_date)
        ].reset_index(drop=True)
        if len(cut) < MIN_ROWS:
            logger.info(f"{ts_code}({name}): rows insufficient ({len(cut)} < {MIN_ROWS}), skipped")
            continue

        win_rate, samples, avg_fwd_ret, std_fwd_ret, ind_samples, ci_low, ci_high = (
            calc_winrate_10d(cut, horizon=horizon)
        )
        feat = enrich_risk_features(cut)

        # Persist win rate to day cache
        db_manager.update_win_rate_to_db(ts_code, win_rate, samples)

        logger.info(
            f"{ts_code}({name}): independent samples {ind_samples}, "
            f"10d win rate: {win_rate:.2%}"
        )

        industry_val = "未知"
        if (
            candidates_df is not None
            and 'Industry' in candidates_df.columns
            and '代码' in candidates_df.columns
        ):
            stock_code = ts_code.split('.')[0]
            matches = candidates_df[candidates_df['代码'].astype(str) == stock_code]
            if not matches.empty:
                industry_val = matches.iloc[0]['Industry']

        rows_out.append({
            "股票代码": ts_code,
            "股票名称": name,
            "Industry": industry_val,
            "10日胜率": win_rate,
            "独立样本数": ind_samples,
            "95% CI": f"[{ci_low:.4f}, {ci_high:.4f}]",
            "样本数": samples,
            "平均收益": avg_fwd_ret,
            "收益标准差": std_fwd_ret,
            "最新收盘价": feat.get("last_close"),
            "距250日高点": feat.get("pos_to_high250"),
            "MA20": feat.get("ma20"),
            "MA60": feat.get("ma60"),
            "MA20>MA60": feat.get("ma20_gt_ma60"),
            "收盘>MA60": feat.get("close_gt_ma60"),
            "60日最大回撤": feat.get("max_dd_60"),
        })

    if not rows_out:
        return "计算完成，但无符合条件的股票（数据行数不足）", None

    out = pd.DataFrame(rows_out)
    out = out.sort_values(
        ["10日胜率", "样本数"], ascending=[False, False]
    ).reset_index(drop=True)

    # Format percentages
    for col in ["10日胜率", "平均收益", "收益标准差", "距250日高点", "60日最大回撤"]:
        if col in out.columns:
            out[col] = out[col].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "")

    top3_info = ", ".join(
        f"{r['股票名称']}({r['股票代码']})" for _, r in out.head(3).iterrows()
    )

    warning_low_power = ""
    if (out['独立样本数'] < 30).any():
        warning_low_power = " | ⚠️ Low statistical power — interpret with caution"

    status = f"✅ 分析完成！共 {len(out)} 只股票 | Top3: {top3_info}{warning_low_power}"
    return status, out
