# -*- coding: utf-8 -*-
"""
计算候选股票：10个交易日胜率（未来10日收益>0的比例）
数据源：TuShare Pro pro_bar，前复权 adj='qfq'
输出：top3_10d_winrate.csv + 控制台Top3
"""

import os
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import tushare as ts

from dotenv import load_dotenv
# 加载环境变量
load_dotenv()

import warnings

warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=r".*fillna with 'method' is deprecated.*",
)


# ----------------------------
# 1) 配置区
# ----------------------------
TOKEN = os.getenv("TUSHARE_TOKEN", "").strip()
if not TOKEN:
    # 也可以直接在这里写死 token（不建议）
    raise RuntimeError("请先设置环境变量 TUSHARE_TOKEN=你的token 后再运行")

# 近几年数据（自然日回溯，交易日由行情数据自动对齐）
YEARS = 3

# 胜率窗口：未来10个交易日
HORIZON = 10

# 请求间隔（避免触发限频；可按你账号权限调整）
SLEEP_SEC = 0.35

MIN_ROWS = HORIZON + 20  # 共同区间内至少需要的行数（可调整）

# 你的19只候选（按你日志里的市场代码补齐 ts_code 后缀）
CANDIDATES = [
    ("000529.SZ", "广弘控股"),
    ("603201.SH", "常润股份"),
    ("603339.SH", "四方科技"),
    ("603237.SH", "五芳斋"),
    ("300915.SZ", "海融科技"),
    ("301276.SZ", "嘉曼服饰"),
    ("002986.SZ", "宇新股份"),
    ("300636.SZ", "同和药业"),
    ("605259.SH", "绿田机械"),
    ("300218.SZ", "安利股份"),
    ("301296.SZ", "新巨丰"),
    ("300610.SZ", "晨化股份"),
    ("920866.BJ", "绿亨科技"),
    ("603102.SH", "百合股份"),
    ("603285.SH", "键邦股份"),
    ("605500.SH", "森林包装"),
    ("603518.SH", "锦泓集团"),
    ("920429.BJ", "康比特"),
    ("603136.SH", "天目湖"),
]

def enrich_risk_features(cut: pd.DataFrame):
    # cut: 已经是升序、且截取到共同区间的数据，包含 close/date/trade_date
    x = cut.copy()

    x["ma20"] = x["close"].rolling(20).mean()
    x["ma60"] = x["close"].rolling(60).mean()

    x["high250"] = x["close"].rolling(250, min_periods=20).max()
    x["pos_to_high250"] = x["close"] / x["high250"]  # 越接近1越“高位”

    # 60日最大回撤（rolling）
    roll_max = x["close"].rolling(60, min_periods=20).max()
    dd = x["close"] / roll_max - 1.0
    x["max_dd_60"] = dd.rolling(60, min_periods=20).min()  # 最小值为负，越小回撤越大

    last = x.iloc[-1]
    return {
        "last_close": float(last["close"]),
        "pos_to_high250": float(last["pos_to_high250"]) if pd.notna(last["pos_to_high250"]) else np.nan,
        "ma20": float(last["ma20"]) if pd.notna(last["ma20"]) else np.nan,
        "ma60": float(last["ma60"]) if pd.notna(last["ma60"]) else np.nan,
        "ma20_gt_ma60": bool(last["ma20"] > last["ma60"]) if pd.notna(last["ma20"]) and pd.notna(last["ma60"]) else None,
        "close_gt_ma60": bool(last["close"] > last["ma60"]) if pd.notna(last["ma60"]) else None,
        "max_dd_60": float(last["max_dd_60"]) if pd.notna(last["max_dd_60"]) else np.nan,
    }


def yyyymmdd(dt: datetime) -> str:
    return dt.strftime("%Y%m%d")


def fetch_qfq_daily(ts_code: str, start_date: str, end_date: str, max_retry: int = 3) -> pd.DataFrame:
    """
    前复权日线行情：改用腾讯财经原生 API 获取前复权数据。
    这完全规避了东财 (akshare) 对 IP 频次或特征的拦截 (Connection aborted) 
    且极为快速、稳定。
    """
    import requests
    import pandas as pd
    
    # date shape 转换 YYYYMMDD -> YYYY-MM-DD
    start_t = f"{start_date[:4]}-{start_date[4:6]}-{start_date[6:]}"
    end_t = f"{end_date[:4]}-{end_date[4:6]}-{end_date[6:]}"

    pure_code = ts_code.split('.')[0]
    market = ts_code.split('.')[1].lower() if '.' in ts_code else 'sz'
    if market not in ['sh', 'sz', 'bj']:
        if pure_code.startswith('6'): market = 'sh'
        elif pure_code.startswith('8') or pure_code.startswith('4') or pure_code.startswith('9'): market = 'bj'
        else: market = 'sz'
        
    symbol = market + pure_code
    
    url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={symbol},day,{start_t},{end_t},1000,qfq"
    
    for k in range(max_retry):
        try:
            r = requests.get(url, timeout=5)
            data_json = r.json()
            if data_json.get("code") == 0 and "data" in data_json and symbol in data_json["data"]:
                data_dict = data_json["data"][symbol]
                # 腾讯 API 如果该区间无除权除息，大概率会返回 'day' 而不生成 'qfqday' 节点，均兼容读取
                kline_list = data_dict.get("qfqday", data_dict.get("day", []))
                
                if not kline_list:
                    return pd.DataFrame()
                    
                df = pd.DataFrame(kline_list)
                if len(df.columns) > 6:
                    df = df.iloc[:, :6]  # 确保只取主要的6列
                df.columns = ['trade_date', 'open', 'close', 'high', 'low', 'vol']
                
                # 兼容原有代码：trade_date需要YYYYMMDD，且浮点处理
                df['trade_date'] = df['trade_date'].astype(str).str.replace('-', '')
                df['close'] = df['close'].astype(float)
                
                return df
                
            if k < max_retry - 1:
                time.sleep(1)
                continue
            return pd.DataFrame()
        except Exception:
            if k == max_retry - 1:
                import logging
                logging.getLogger(__name__).warning("Tencent API 遇错连败", exc_info=True)
                raise
            time.sleep(1)
            
    return pd.DataFrame()


def prep_asc(df: pd.DataFrame) -> pd.DataFrame:
    """
    统一字段并转为时间升序，方便 shift(-HORIZON)
    """
    if df is None or df.empty:
        return pd.DataFrame()

    work = df.copy()
    work = work.dropna(subset=["trade_date", "close"])
    work["trade_date"] = work["trade_date"].astype(str)
    work["date"] = pd.to_datetime(work["trade_date"], format="%Y%m%d", errors="coerce")
    work = work.dropna(subset=["date"])
    work = work.sort_values("date").reset_index(drop=True)
    return work
  

import math

def calc_winrate_10d(work_asc: pd.DataFrame, horizon: int = 10):
    if work_asc is None or work_asc.empty or len(work_asc) <= horizon:
        return np.nan, 0, np.nan, np.nan, 0, np.nan, np.nan

    fwd_ret = work_asc["close"].shift(-horizon) / work_asc["close"] - 1.0
    valid = fwd_ret.dropna()
    if valid.empty:
        return np.nan, 0, np.nan, np.nan, 0, np.nan, np.nan

    win_rate = float((valid > 0).mean())
    samples = int(valid.shape[0])
    avg_fwd_ret = float(valid.mean())
    std_fwd_ret = float(valid.std(ddof=0))
    
    independent_samples = math.floor(samples / 10)
    
    # 95% CI
    z = 1.96
    n = max(1, independent_samples)
    p = win_rate
    center = (p + (z**2)/(2*n)) / (1 + (z**2)/n)
    margin = (z * np.sqrt(p*(1-p)/n + (z**2)/(4*n**2))) / (1 + (z**2)/n)
    ci_low = center - margin
    ci_high = center + margin
    
    return win_rate, samples, avg_fwd_ret, std_fwd_ret, independent_samples, ci_low, ci_high

def compute_analysis_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pre-compute all scoring fields required for AI analysis.
    All calculations happen here. LLM receives only final values.
    """
    result = df.copy()

    # Create safe columns to avoid division by zero or errors
    std_dev_safe = result['std_dev'].replace(0, np.nan)
    max_dd_safe = result['max_drawdown_60d'].abs().replace(0, np.nan)

    # --- Composite score components ---
    result['risk_adj_return'] = result['avg_return'] / std_dev_safe
    result['drawdown_score'] = 1.0 / max_dd_safe
    result['win_adj'] = result['win_rate'] / std_dev_safe

    WEIGHT_WIN_ADJ = 0.5
    WEIGHT_DRAWDOWN = 0.3
    WEIGHT_RISK_ADJ = 0.2

    result['composite_score'] = (
        result['win_adj'] * WEIGHT_WIN_ADJ +
        result['drawdown_score'] * WEIGHT_DRAWDOWN +
        result['risk_adj_return'] * WEIGHT_RISK_ADJ
    )

    # --- Wilson Score 95% CI using independent samples ---
    z = 1.96
    # Avoid division by zero when sample_count < 10
    result['independent_samples'] = (result['sample_count'] // 10).clip(lower=1)
    n = result['independent_samples']
    p = result['win_rate']
    
    center = (p + z**2 / (2*n)) / (1 + z**2 / n)
    margin = (z * np.sqrt(p*(1-p)/n + z**2/(4*n**2))) / (1 + z**2 / n)
    result['ci_low'] = (center - margin).round(4)
    result['ci_high'] = (center + margin).round(4)
    result['low_stat_power'] = result['independent_samples'] < 30

    # --- Pre-screening flags (computed in Python, not by LLM) ---
    result['excluded_negative_return'] = result['avg_return'] <= 0
    result['excluded_low_winrate'] = result['win_rate'] < 0.50
    
    # Safely calculate boolean flags using fillna(False) if some fields are missing
    if 'turnover_30d' in result.columns:
        result['flag_high_speculation'] = (result['turnover_30d'] > 150.0).fillna(False)
    else:
        result['flag_high_speculation'] = False
        
    if 'netprofit_yoy_t0' in result.columns and 'netprofit_yoy_t1' in result.columns:
        result['flag_value_trap'] = ((result['netprofit_yoy_t0'] < 0) & (result['netprofit_yoy_t1'] < 0)).fillna(False)
    else:
        result['flag_value_trap'] = False

    # --- Missing data sentinel: never let LLM fill in missing values ---
    required_fields = ['avg_return', 'std_dev', 'win_rate', 'max_drawdown_60d']
    existing_required = [f for f in required_fields if f in result.columns]
    
    if existing_required:
        mask_missing = result[existing_required].isna().any(axis=1)
    else:
        mask_missing = pd.Series(False, index=result.index)
        
    result.loc[mask_missing, 'composite_score'] = np.nan
    result['data_complete'] = ~mask_missing

    # Sort descending by composite score
    return result.sort_values('composite_score', ascending=False)
def main():
    ts.set_token(TOKEN)
    pro = ts.pro_api()  # noqa: F841

    end = datetime.today()
    start = end - timedelta(days=365 * YEARS)
    start_date = yyyymmdd(start)
    end_date = yyyymmdd(end)

    # 1) 先把每只股票在 [start_date, end_date] 的数据都拉下来并缓存
    cache = {}  # ts_code -> asc_df
    min_dates = []  # (ts_code, name, min_trade_date)
    meta = []  # 基础信息

    for ts_code, name in CANDIDATES:
        time.sleep(SLEEP_SEC)
        raw = fetch_qfq_daily(ts_code, start_date, end_date)
        asc = prep_asc(raw)

        cache[ts_code] = (name, asc)

        if asc.empty:
            min_td = None
            max_td = None
            rows = 0
        else:
            min_td = asc["trade_date"].iloc[0]
            max_td = asc["trade_date"].iloc[-1]
            rows = len(asc)

        meta.append({
            "ts_code": ts_code,
            "name": name,
            "rows_in_3y": rows,
            "min_trade_date_in_3y": min_td,
            "max_trade_date_in_3y": max_td,
        })
        if min_td is not None:
            min_dates.append(min_td)

    meta_df = pd.DataFrame(meta)

    # 若存在空数据，直接报出，避免 silent failure
    missing = meta_df[meta_df["rows_in_3y"] == 0]
    if not missing.empty:
        print("以下股票在近3年窗口内未拉到数据，请检查 ts_code / 权限：")
        print(missing[["ts_code", "name"]].to_string(index=False))
        raise RuntimeError("存在空数据，已中止")

    # 2) 共同起点：所有股票在近3年窗口内的最早交易日取 max
    common_start_date = max(min_dates)
    print(f"\ncommon_start_date（口径A统一起点）= {common_start_date}, end_date = {end_date}")

    # 3) 用共同区间截取，再算10交易日胜率
    rows = []
    for ts_code, (name, asc) in cache.items():
        # 截取共同区间
        cut = asc[(asc["trade_date"] >= common_start_date) & (asc["trade_date"] <= end_date)].reset_index(drop=True)

        win_rate, samples, avg_fwd_ret, std_fwd_ret, ind_samples, ci_low, ci_high = calc_winrate_10d(cut, horizon=HORIZON)
        
        feat = enrich_risk_features(cut)

        rows.append({
            "ts_code": ts_code,
            "name": name,
            "common_start_date": common_start_date,
            "end_date": end_date,
            "rows_in_common": int(len(cut)),
            "horizon_td": HORIZON,
            "win_rate_10d": win_rate,
            "samples": samples,
            "ind_samples": ind_samples,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "avg_fwd_ret": avg_fwd_ret,
            "std_fwd_ret": std_fwd_ret,
            "first_trade_date_common": (cut["trade_date"].iloc[0] if not cut.empty else None),
            "last_trade_date_common": (cut["trade_date"].iloc[-1] if not cut.empty else None),
            **feat
        })

    out = pd.DataFrame(rows)

    # 4) 可选：共同区间数据太短的剔除（比如刚好只有几十行）
    out_ok = out[out["rows_in_common"] >= MIN_ROWS].copy()
    out_ok = out_ok.sort_values(["win_rate_10d", "samples"], ascending=[False, False]).reset_index(drop=True)

    print("\n=== Top3（口径A：共同区间，按10交易日胜率降序） ===")
    print(out_ok.head(3)[["ts_code", "name", "win_rate_10d", "samples", "rows_in_common",
                          "avg_fwd_ret", "std_fwd_ret", "first_trade_date_common", "last_trade_date_common"]]
          .to_string(index=False))

    # 落盘：两个表都保存，便于审计
    meta_df.to_csv("debug_meta_3y_range.csv", index=False, encoding="utf-8-sig")
    out.to_csv("winrate_10d_common_interval_all.csv", index=False, encoding="utf-8-sig")
    out_ok.to_csv("winrate_10d_common_interval_filtered.csv", index=False, encoding="utf-8-sig")

    print("\n已保存：debug_meta_3y_range.csv / winrate_10d_common_interval_all.csv / winrate_10d_common_interval_filtered.csv")


if __name__ == "__main__":
    main()