import gradio as gr
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import time
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from services import core_logic
from database import db_manager
import json
import os

SCREEN_CACHE_FILE = "screen_cache.json"

def load_screen_cache():
    if os.path.exists(SCREEN_CACHE_FILE):
        try:
            with open(SCREEN_CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except:
            pass
    return {}

def save_screen_cache(data):
    try:
        with open(SCREEN_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f)
    except:
        pass

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ==============================================================================
# 动态初始化 UI 缺省值
# ==============================================================================
from services import tushare_service
csi_change = tushare_service.get_index_20d_change('399300.SZ')
if csi_change is None:
    default_ma20_multiplier = core_logic.MA20_MULTIPLIER_NEUTRAL
elif csi_change < -0.05:
    default_ma20_multiplier = core_logic.MA20_MULTIPLIER_BEAR
elif csi_change < 0.0:
    default_ma20_multiplier = core_logic.MA20_MULTIPLIER_NEUTRAL
else:
    default_ma20_multiplier = core_logic.MA20_MULTIPLIER_BULL

logger.info(f"UI 初始化：CSI300 20d={csi_change}, 默认MA20乘数={default_ma20_multiplier}")


# ════════════════════════════════════════════════════════════════════════════
# 实时行情：使用 akshare（东方财富数据源，免费）
# ════════════════════════════════════════════════════════════════════════════

def get_realtime_quotes_ak(ts_codes: list[str]) -> pd.DataFrame:
    """
    通过新浪财经接口获取 A 股实时行情，替代 akshare 全量拉取（防封 IP/高延时）。
    ts_codes 格式为 ['000529.SZ', '603201.SH', ...]
    """
    try:
        import requests
        import pandas as pd
        
        if not ts_codes:
            return pd.DataFrame()
            
        code_map = {}  # sina_code -> ts_code
        sina_codes = []
        
        for ts in ts_codes:
            parts = ts.split('.')
            pure_code = parts[0]
            if len(parts) == 2:
                market = parts[1].lower()
                sina_code = market + pure_code
            else:
                if pure_code.startswith('6'): sina_code = 'sh' + pure_code
                elif pure_code.startswith('8') or pure_code.startswith('4') or pure_code.startswith('9'): sina_code = 'bj' + pure_code
                else: sina_code = 'sz' + pure_code
                
            sina_codes.append(sina_code)
            code_map[sina_code] = ts

        rows = []
        headers = {
            "Referer": "http://finance.sina.com.cn",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
        
        # 分批请求，以免单次 URL 过长
        for i in range(0, len(sina_codes), 100):
            batch = sina_codes[i:i+100]
            url = f"http://hq.sinajs.cn/list={','.join(batch)}"
            res = requests.get(url, headers=headers, timeout=5)
            # 解决中文乱码
            res.encoding = 'gbk'
            text = res.text
            
            for line in text.split('\n'):
                if '="' not in line:
                    continue
                # var hq_str_sz000529="广弘控股,5.800,5.830,5.740,..."
                key, val = line.split('="')
                sina_code = key.split('_')[-1]
                val = val.rstrip('";\r')
                if not val:
                    continue
                
                data = val.split(',')
                if len(data) < 32:
                    continue
                    
                name = data[0]
                open_p = float(data[1])
                pre_close = float(data[2])
                price = float(data[3])
                high = float(data[4])
                low = float(data[5])
                vol = float(data[8])
                amount = float(data[9])
                
                if pre_close == 0:
                    continue
                    
                change = price - pre_close
                pct_chg = change / pre_close * 100
                amplitude = (high - low) / pre_close * 100 if pre_close > 0 else 0
                
                rows.append({
                    'ts_code': code_map.get(sina_code, sina_code),
                    '代码': sina_code[-6:],
                    '股票名称': name,
                    '当前价格': price,
                    '开盘价': open_p,
                    '昨收价': pre_close,
                    '涨跌额': change,
                    '涨跌幅%': round(pct_chg, 2),
                    '成交量': vol,
                    '成交额': amount,
                    '最高价': high,
                    '最低价': low,
                    '换手率%': None,  # Sina 免费接口无换手率字段，这里置空或使用 None
                    '振幅%': round(amplitude, 2)
                })

        if not rows:
            return pd.DataFrame()
            
        df = pd.DataFrame(rows)
        # 选取需要的列（仅保留存在的列）
        wanted = ['ts_code', '代码', '股票名称', '当前价格', '开盘价', '昨收价',
                  '涨跌额', '涨跌幅%', '成交量', '成交额', '最高价', '最低价',
                  '换手率%', '振幅%']
        existing = [c for c in wanted if c in df.columns]
        return df[existing].reset_index(drop=True)

    except Exception as e:
        logger.error(f"Sina 获取实时行情失败: {e}", exc_info=True)
        return pd.DataFrame()


# ════════════════════════════════════════════════════════════════════════════
# 胜率分析：复用 win_rate.py 中的核心函数
# ════════════════════════════════════════════════════════════════════════════

from win_rate import fetch_qfq_daily, prep_asc, calc_winrate_10d, enrich_risk_features, compute_analysis_scores


def run_winrate_analysis(candidates_df: pd.DataFrame, years: int = 3, horizon: int = 10,
                         progress=gr.Progress(track_tqdm=True)):
    """
    对候选股票执行 10 日胜率分析。
    candidates_df 需包含 'ts_code' 列（如从 Tab1 筛选结果得到）。
    返回 (status_msg, result_df)
    """
    import tushare as ts
    import os
    from dotenv import load_dotenv
    load_dotenv()
    token = os.getenv("TUSHARE_TOKEN", "").strip()
    if not token:
        return "错误：未设置 TUSHARE_TOKEN 环境变量", None
    ts.set_token(token)

    # 解析候选列表
    if candidates_df is None or candidates_df.empty:
        return "错误：没有候选股票，请先在「股票筛选」Tab 执行筛选", None

    # 从 candidates_df 提取 ts_code 和名称
    logger.info(f"候选 DataFrame 列名: {list(candidates_df.columns)}")
    candidates = []
    for _, row in candidates_df.iterrows():
        ts_code = row.get('ts_code')
        
        # 很多时候从数据库或上游过来的 `ts_code` 只是纯数字如 '000529'
        if pd.isna(ts_code) or not ts_code:
            if '代码' in row and '市场代码' in row:
                ts_code = f"{row['代码']}.{row['市场代码']}"
            else:
                ts_code = row.get('市场代码')
        elif isinstance(ts_code, str) and '.' not in ts_code and '市场代码' in row:
            ts_code = f"{ts_code}.{row['市场代码']}"
        
        name = row.get('股票中文名') or row.get('名称') or ts_code
        if ts_code and len(str(ts_code)) >= 6:  # 确保是有效的代码，不只是 'SZ'
            candidates.append((str(ts_code), name))

    if not candidates:
        return f"错误：候选股票列表中未找到有效的 ts_code（列名={list(candidates_df.columns)}）", None

    MIN_ROWS = horizon + 20
    SLEEP_SEC = 0.35

    end = datetime.today()
    start = end - timedelta(days=365 * years)
    start_date = start.strftime("%Y%m%d")
    end_date = end.strftime("%Y%m%d")

    logger.info(f"胜率分析: {len(candidates)} 只股票, 区间 {start_date} ~ {end_date}")

    # 拉取每只股票数据
    cache = {}
    min_dates = []
    meta = []
    fail_reasons = []  # 记录失败原因

    progress(0, desc="正在拉取股票历史数据...")
    total = len(candidates)

    for i, (ts_code, name) in enumerate(candidates):
        progress((i + 1) / total, desc=f"拉取 {name}({ts_code}) [{i+1}/{total}]")
        time.sleep(SLEEP_SEC)
        try:
            raw = fetch_qfq_daily(ts_code, start_date, end_date)
            if raw is None or raw.empty:
                logger.warning(f"{ts_code}({name}): 获取到空数据（可能是该股票在此期间无数据）")
                fail_reasons.append(f"{name}({ts_code}): API返回空")
            asc = prep_asc(raw)
        except Exception as e:
            logger.warning(f"获取 {ts_code} 数据失败: {e}", exc_info=True)
            fail_reasons.append(f"{name}({ts_code}): {str(e)[:50]}")
            asc = pd.DataFrame()

        cache[ts_code] = (name, asc)

        if asc.empty:
            min_td, max_td, rows = None, None, 0
        else:
            min_td = asc["trade_date"].iloc[0]
            max_td = asc["trade_date"].iloc[-1]
            rows = len(asc)
            logger.info(f"{ts_code}({name}): 获取 {rows} 行数据, {min_td} ~ {max_td}")

        meta.append({
            "ts_code": ts_code, "name": name,
            "rows": rows, "min_date": min_td, "max_date": max_td,
        })
        if min_td is not None:
            min_dates.append(min_td)

    if not min_dates:
        # 提供更具诊断价值的错误信息
        fail_summary = "; ".join(fail_reasons[:5])  # 只展示前5个
        if len(fail_reasons) > 5:
            fail_summary += f" ...等共 {len(fail_reasons)} 只"
        return (
            f"错误：所有 {len(candidates)} 只股票均未获取到有效数据。\n"
            f"详情：{fail_summary}"
        ), None

    # 计算胜率
    rows_out = []
    logger.info("============== 胜率分析计算开始 ==============")
    for ts_code, (name, asc) in cache.items():
        if asc.empty:
            logger.info(f"{ts_code}({name}): 无有效回测数据，跳过")
            continue
            
        # 不再通过 common_start_date 强制截断，而是使用每只股票各自从 start_date 开始的实际数据
        # 即使股票在 start_date 之后发行，也照常使用它上市后的数据。
        cut = asc[(asc["trade_date"] >= start_date) & (asc["trade_date"] <= end_date)].reset_index(drop=True)
        if len(cut) < MIN_ROWS:
            logger.info(f"{ts_code}({name}): 行数不足 ({len(cut)} < {MIN_ROWS})，跳过")
            continue

        win_rate, samples, avg_fwd_ret, std_fwd_ret, ind_samples, ci_low, ci_high = calc_winrate_10d(cut, horizon=horizon)
        feat = enrich_risk_features(cut)
        
        # 将胜率结果更新到当日缓存
        db_manager.update_win_rate_to_db(ts_code, win_rate, samples)
        
        logger.info(f"{ts_code}({name}): 独立样本 {ind_samples} 个, 10日胜率: {win_rate:.2%}")

        industry_val = "未知"
        if candidates_df is not None and 'Industry' in candidates_df.columns and '代码' in candidates_df.columns:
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
    out = out.sort_values(["10日胜率", "样本数"], ascending=[False, False]).reset_index(drop=True)

    # 格式化百分比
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


# ════════════════════════════════════════════════════════════════════════════
# K 线图 —— 历史校准 + AR(1) + 简化 GARCH 模拟
# ════════════════════════════════════════════════════════════════════════════

def calibrate_from_history(k_data: pd.DataFrame) -> dict:
    """
    Extract statistical features from recent K-line history for simulation calibration.
    Uses up to 60 trading days of data. Returns a dict of calibration parameters.
    """
    df = k_data.copy()
    # Ensure numeric types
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

    # Daily close-to-close returns
    closes = df['close'].values.astype(float)
    daily_returns = np.diff(closes) / closes[:-1]

    hist_drift = float(np.mean(daily_returns))
    hist_vol = float(np.std(daily_returns, ddof=1)) if len(daily_returns) > 1 else 0.02
    if hist_vol <= 0:
        hist_vol = 0.02

    # Overnight gap: (open_t - close_{t-1}) / close_{t-1}
    opens = df['open'].values.astype(float)
    gaps = (opens[1:] - closes[:-1]) / closes[:-1]
    gap_mean = float(np.mean(gaps)) if len(gaps) > 0 else 0.0
    gap_std = float(np.std(gaps, ddof=1)) if len(gaps) > 1 else 0.005
    if gap_std <= 0:
        gap_std = 0.005

    # Intraday shape ratios: body vs full range, upper/lower shadow
    highs = df['high'].values.astype(float)
    lows = df['low'].values.astype(float)
    full_range = highs - lows
    body = np.abs(closes - opens)

    # Avoid division by zero for flat candles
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

    # Return autocorrelation (lag-1): negative = mean-reverting, positive = trending
    if len(daily_returns) > 2:
        ret_autocorr = float(np.corrcoef(daily_returns[:-1], daily_returns[1:])[0, 1])
        if np.isnan(ret_autocorr):
            ret_autocorr = 0.0
    else:
        ret_autocorr = 0.0

    # Simplified GARCH persistence: how much yesterday's squared residual
    # carries into today's variance.  α = corr(ε²_t, ε²_{t-1}), clamped to [0.05, 0.7]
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

    # Volume statistics
    vol_values = df['vol'].values.astype(float) if 'vol' in df.columns else np.array([10000])
    vol_mean = float(np.mean(vol_values[-20:])) if len(vol_values) >= 20 else float(np.mean(vol_values))
    vol_std_ratio = float(np.std(vol_values[-20:]) / vol_mean) if vol_mean > 0 and len(vol_values) >= 20 else 0.3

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


def _generate_calibration_summary(cal: dict, ai_applied: bool) -> str:
    """
    Generate a human-readable one-line summary of calibration characteristics.
    """
    vol = cal['hist_vol']
    autocorr = cal['ret_autocorr']
    gap_std = cal['gap_std']

    # Volatility level
    if vol < 0.015:
        vol_desc = "低波动"
    elif vol < 0.030:
        vol_desc = "中等波动"
    elif vol < 0.050:
        vol_desc = "较高波动"
    else:
        vol_desc = "高波动"

    # Mean-reversion vs momentum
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

    # Gap size
    if gap_std < 0.005:
        gap_desc = "跳空较小"
    elif gap_std < 0.012:
        gap_desc = "跳空适中"
    else:
        gap_desc = "跳空较大"

    source = "历史校准 + AI 方向偏置" if ai_applied else "纯历史校准"
    return f"📊 基于最近 {cal['data_days']} 天{source}：{vol_desc}、{corr_desc}、{gap_desc}"


def build_kline_chart(stock_str: str, wr_df: pd.DataFrame, ai_factors: dict = None):
    """
    Build a K-line (candlestick) chart with 30-day simulated forecast.
    
    The simulation uses history-calibrated parameters:
    - AR(1) for return autocorrelation (mean-reversion / momentum)
    - Simplified GARCH(1,1) for volatility clustering
    - Empirical gap, body/shadow ratio distributions
    - AI drift blending: final_drift = 0.7 × hist_drift + 0.3 × AI_drift (clamped)
    - AI volatility is always ignored; volatility comes from history only
    
    Returns: (fig, calibration_summary_str, calibration_detail_str)
    """
    if not stock_str or not isinstance(stock_str, str) or not stock_str.strip():
        logger.warning("构建 K 线图失败: 未提供股票代码")
        return None, "", ""

    import re
    import hashlib
    m = re.search(r'\((.*?)\)', stock_str)
    if m:
        ts_code = m.group(1).strip()
    else:
        ts_code = stock_str.strip()

    logger.info(f"========== 开始生成 K 线图及预测 (历史校准版): {ts_code} ==========")

    k_data = core_logic.get_k_line_chart_data(ts_code)

    if k_data is None or k_data.empty:
        logger.warning(f"构建 K 线图失败: 无法获取 {ts_code} 的历史 K 线数据")
        return None, "", ""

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
            # Clamp AI drift to within ±1.5σ of historical drift
            clamp_range = 1.5 * hist_vol
            ai_drift_clamped = max(hist_drift - clamp_range,
                                   min(hist_drift + clamp_range, ai_drift_raw))
            # Blend: 70% history + 30% AI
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

    # Volatility ALWAYS from history (AI volatility is ignored)
    final_vol = hist_vol

    logger.info(
        f"[{ts_code}] 最终参数: drift={final_drift:.5f}, vol={final_vol:.5f}, "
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
    elif 'BJ' in ts_code or ts_code.startswith('8') or ts_code.startswith('4') or ts_code.startswith('9'):
        limit_pct = 0.30

    np.random.seed(int(hashlib.md5(ts_code.encode()).hexdigest(), 16) % (2**32))

    # Simulation parameters from calibration
    alpha = cal['vol_persistence']          # GARCH persistence
    rho = cal['ret_autocorr']               # AR(1) coefficient
    gap_mean = cal['gap_mean']
    gap_std = cal['gap_std']
    body_ratio_mean = cal['body_ratio_mean']
    upper_shadow_ratio = cal['upper_shadow_ratio']
    lower_shadow_ratio = cal['lower_shadow_ratio']
    vol_mean = cal['vol_mean']
    vol_std_ratio = cal['vol_std_ratio']

    # Target cumulative drift with soft guidance (not hard shift)
    target_total_drift = final_drift * 30

    sim_dates = []
    sim_opens = []
    sim_highs = []
    sim_lows = []
    sim_closes = []
    sim_vols = []

    current_date = last_date
    current_price = last_close
    prev_ret = 0.0                           # for AR(1)
    sigma_t = final_vol                      # current conditional volatility
    long_term_var = final_vol ** 2           # long-run variance for GARCH
    cumulative_drift = 0.0                   # track accumulated drift for soft guidance

    for d in range(30):
        current_date += timedelta(days=1)
        while current_date.weekday() >= 5:
            current_date += timedelta(days=1)
        sim_dates.append(current_date.strftime('%Y%m%d'))

        # -- GARCH(1,1) simplified: update conditional volatility --
        # σ²_t = (1-α)·σ²_long + α·(prev_innovation)²
        prev_innovation = prev_ret - final_drift
        sigma_t_sq = (1.0 - alpha) * long_term_var + alpha * (prev_innovation ** 2)
        sigma_t = np.sqrt(max(sigma_t_sq, (final_vol * 0.3) ** 2))  # floor at 30% of long-run vol
        # Cap at price-limit / 3 to avoid degenerate spikes
        sigma_t = min(sigma_t, limit_pct / 3.0)

        # -- Soft drift guidance --
        # In the second half, gently nudge drift toward target
        if d >= 15:
            remaining = 30 - d
            drift_gap = target_total_drift - cumulative_drift
            nudge = drift_gap / remaining * 0.3  # gentle 30% correction per step
        else:
            nudge = 0.0

        # -- AR(1) + noise: r_t = drift + nudge + ρ·r_{t-1} + σ_t·Z --
        z_ret = np.random.normal(0, 1)
        daily_ret = final_drift + nudge + rho * prev_ret + sigma_t * z_ret
        prev_ret = daily_ret
        cumulative_drift += daily_ret

        # Price limits
        max_px = current_price * (1 + limit_pct)
        min_px = current_price * (1 - limit_pct)

        # -- Open price from gap distribution --
        gap = np.random.normal(gap_mean, gap_std)
        sim_open = current_price * (1 + gap)
        sim_open = max(min_px, min(max_px, sim_open))

        # -- Close price --
        sim_close = current_price * (1 + daily_ret)
        sim_close = max(min_px, min(max_px, sim_close))

        # -- High/Low from empirical shadow ratios --
        body_size = abs(sim_close - sim_open)
        if body_size < 1e-6:
            body_size = current_price * sigma_t * 0.5  # fallback for doji

        # Total candle range ~ body / body_ratio_mean (with noise)
        ratio_noise = max(0.2, np.random.normal(body_ratio_mean, 0.1))
        total_range = body_size / ratio_noise if ratio_noise > 0.05 else body_size * 2

        candle_top = max(sim_open, sim_close)
        candle_bot = min(sim_open, sim_close)

        # Distribute remaining range into upper and lower shadows
        shadow_total = max(0, total_range - body_size)
        upper_frac = max(0.05, np.random.normal(upper_shadow_ratio, 0.08))
        lower_frac = max(0.05, np.random.normal(lower_shadow_ratio, 0.08))
        frac_sum = upper_frac + lower_frac
        upper_frac /= frac_sum
        lower_frac /= frac_sum

        sim_high = candle_top + shadow_total * upper_frac
        sim_low = candle_bot - shadow_total * lower_frac

        # Enforce price limits on high/low
        sim_high = min(max_px, sim_high)
        sim_low = max(min_px, sim_low)

        # Ensure high >= max(open, close) and low <= min(open, close)
        sim_high = max(sim_high, candle_top)
        sim_low = min(sim_low, candle_bot)

        sim_opens.append(round(sim_open, 2))
        sim_highs.append(round(sim_high, 2))
        sim_lows.append(round(sim_low, 2))
        sim_closes.append(round(sim_close, 2))

        # Volume with historical variance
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
        subplot_titles=[f'{ts_code} 日K线 (含30天历史校准预测)', '成交量']
    )

    # Historical candles
    hist_data = combined[~combined['is_simulated']]
    fig.add_trace(go.Candlestick(
        x=hist_data['trade_date'],
        open=hist_data['open'],
        high=hist_data['high'],
        low=hist_data['low'],
        close=hist_data['close'],
        name='历史K线',
        increasing_line_color='#ef5350',
        decreasing_line_color='#26a69a',
        increasing_fillcolor='#ef5350',
        decreasing_fillcolor='#26a69a',
    ), row=1, col=1)

    # Simulated candles
    sim_data = combined[combined['is_simulated']]
    fig.add_trace(go.Candlestick(
        x=sim_data['trade_date'],
        open=sim_data['open'],
        high=sim_data['high'],
        low=sim_data['low'],
        close=sim_data['close'],
        name='预测K线',
        increasing_line_color='#ffb74d',
        decreasing_line_color='#64b5f6',
        increasing_fillcolor='#ffb74d',
        decreasing_fillcolor='#64b5f6',
    ), row=1, col=1)

    # Volume - historical
    if 'vol' in hist_data.columns:
        colors_hist = ['#ef5350' if row['close'] >= row['open'] else '#26a69a'
                       for _, row in hist_data.iterrows()]
        fig.add_trace(go.Bar(
            x=hist_data['trade_date'],
            y=hist_data['vol'],
            marker_color=colors_hist,
            name='历史成交量',
            showlegend=False,
        ), row=2, col=1)

    # Volume - simulated
    if 'vol' in sim_data.columns:
        colors_sim = ['#ffb74d' if row['close'] >= row['open'] else '#64b5f6'
                      for _, row in sim_data.iterrows()]
        fig.add_trace(go.Bar(
            x=sim_data['trade_date'],
            y=sim_data['vol'],
            marker_color=colors_sim,
            name='预测成交量',
            showlegend=False,
        ), row=2, col=1)

    fig.update_layout(
        height=600,
        autosize=True,
        template='plotly_dark',
        xaxis_rangeslider_visible=False,
        margin=dict(l=20, r=20, t=40, b=20),
        font=dict(family="Microsoft YaHei, sans-serif"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    fig.update_xaxes(type='category', row=1, col=1)
    fig.update_xaxes(type='category', row=2, col=1)

    # Divider between historical and simulated
    fig.add_vline(x=len(hist_data)-0.5, line_width=2, line_dash="dash", line_color="white", opacity=0.5)

    # ── Step 5: Generate calibration text for UI ──────────────────────────
    summary_text = _generate_calibration_summary(cal, ai_drift_applied)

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

    return fig, summary_text, detail_text


# ════════════════════════════════════════════════════════════════════════════
# Gradio UI
# ════════════════════════════════════════════════════════════════════════════

custom_css = """
.gradio-container {
    max-width: 1200px !important;
    margin: auto;
}
.status-box {
    padding: 12px 16px;
    border-radius: 8px;
    font-weight: 500;
}
"""

with gr.Blocks(
    title="📊 股票分析平台",
) as demo:

    # ── 共享状态 ──────────────────────────────────────────────────────────
    monitoring_stocks = gr.State(value=None)     # 筛选结果 DataFrame（含 ts_code 列）
    screening_result = gr.State(value=None)       # 原始筛选结果（含全部列）

    gr.Markdown("# 📊 股票分析平台\n选股 → 实时行情 → 胜率分析 → K线图，一站式完成。")

    # ════════════════════════════════════════════════════════════════════
    # Tab 1: 股票筛选
    # ════════════════════════════════════════════════════════════════════
    with gr.Tab("📊 股票筛选"):
        screen_cache = load_screen_cache()
        gr.Markdown("### 参数设置\n调整分位数阈值与换手率门槛，点击「开始筛选」。")
        with gr.Row():
            with gr.Column(scale=1):
                mv_slider = gr.Slider(5, 80, value=screen_cache.get("mv", 20), step=1, label="市值分位数 (%)")
                pe_slider = gr.Slider(5, 80, value=screen_cache.get("pe", 25), step=1, label="估值分位数 (PE*PB) (%)")
            with gr.Column(scale=1):
                pb_slider = gr.Slider(5, 80, value=screen_cache.get("pb", 25), step=1, label="质量分位数 (ROE) (%)")
                pct_slider = gr.Slider(5, 80, value=screen_cache.get("pct", 20), step=1, label="90日动量分位数 (%)")
                ma20_override_slider = gr.Slider(0.85, 1.00, value=screen_cache.get("ma20", default_ma20_multiplier), step=0.01, label="MA20入场阈值系数 (0.85=宽松/1.00=严格右侧)")
            with gr.Column(scale=1):
                btn_screen = gr.Button("🚀 开始筛选", variant="primary", size="lg")
                btn_clear_cache = gr.Button("🧹 清除当日结果", variant="secondary")
                gr.Markdown("💡 *换手率筛选：自动取前50%（按中位数过滤）*")

        screen_status = gr.Textbox(label="状态", interactive=False, elem_classes="status-box")
        screen_warning = gr.Markdown(visible=False)
        screen_table = gr.Dataframe(label="筛选结果", interactive=False, wrap=True)
        btn_monitor = gr.Button("📡 加入监控列表（供实时行情 / 胜率分析使用）", variant="secondary")
        monitor_msg = gr.Textbox(label="", interactive=False, visible=False)

        def do_screen(mv, pe, pb, pct, ma20_override):
            save_screen_cache({
                "mv": mv,
                "pe": pe,
                "pb": pb,
                "pct": pct,
                "ma20": ma20_override
            })
            status, df = core_logic.run_stock_selection(mv, pe, pb, pct, ma20_override)
            if isinstance(status, dict) and status.get("type") == "bottleneck_warning":
                warning_msg = status.get("warning_msg", "")
                if not warning_msg:
                    warning_msg = (
                        f"⚠️ 筛选结果不足 {core_logic.MIN_OUTPUT_CANDIDATES} 只（当前: {status['final_count']} 只）。\n\n"
                        f"最大收缩发生在阶段：{status['bottleneck_stage_name']}（排除了 {status['bottleneck_excluded']} 只）。\n\n"
                        f"建议：{status['suggested_relaxation_action']}"
                    )
                
                # Removing gr.Warning() to prevent Unhandled Promise Rejections halting the outputs delivery
                return "⚠️ 筛选结果极少，触发预警机制", gr.update(value=warning_msg, visible=True), df if df is not None else pd.DataFrame(), df
            else:
                return status, gr.update(visible=False), df if df is not None else pd.DataFrame(), df

        btn_screen.click(
            fn=do_screen,
            inputs=[mv_slider, pe_slider, pb_slider, pct_slider, ma20_override_slider],
            outputs=[screen_status, screen_warning, screen_table, screening_result],
        )

        def do_clear_cache():
            ok, msg = db_manager.clear_filtered_cache()
            return msg, gr.update(visible=False), pd.DataFrame(), None

        btn_clear_cache.click(
            fn=do_clear_cache,
            inputs=[],
            outputs=[screen_status, screen_warning, screen_table, screening_result],
        )

        def add_to_monitor(result_df):
            if result_df is None or (isinstance(result_df, pd.DataFrame) and result_df.empty):
                return None, gr.update(value="⚠️ 没有可加入的数据，请先筛选", visible=True)
            count = len(result_df)
            return result_df, gr.update(value=f"✅ 已将 {count} 只股票加入监控列表", visible=True)

        btn_monitor.click(
            fn=add_to_monitor,
            inputs=[screening_result],
            outputs=[monitoring_stocks, monitor_msg],
        )

    # ════════════════════════════════════════════════════════════════════
    # Tab 2: 实时行情（akshare 免费接口）
    # ════════════════════════════════════════════════════════════════════
    with gr.Tab("📡 实时行情"):
        gr.Markdown("### 监控股票实时行情\n数据来源：东方财富（akshare），点击「刷新行情」获取最新数据。")

        with gr.Row():
            btn_refresh = gr.Button("🔄 刷新行情", variant="primary", size="lg")
            manual_code_input = gr.Textbox(
                label="手动查询（可选，逗号分隔）",
                placeholder="如: 000529.SZ, 603201.SH",
                scale=2,
            )

        rt_status = gr.Textbox(label="状态", interactive=False, elem_classes="status-box")
        rt_table = gr.Dataframe(label="实时行情", interactive=False, wrap=True)

        def do_refresh(monitor_df, manual_codes):
            ts_codes = []

            # 优先使用监控列表
            if monitor_df is not None and isinstance(monitor_df, pd.DataFrame) and not monitor_df.empty:
                if 'ts_code' in monitor_df.columns:
                    ts_codes.extend(monitor_df['ts_code'].tolist())
                elif '市场代码' in monitor_df.columns:
                    ts_codes.extend(monitor_df['市场代码'].tolist())

            # 补充手动输入
            if manual_codes and manual_codes.strip():
                extras = [c.strip() for c in manual_codes.split(',') if c.strip()]
                ts_codes.extend(extras)

            # 去重
            ts_codes = list(dict.fromkeys(ts_codes))

            if not ts_codes:
                return "⚠️ 无监控股票，请先在「股票筛选」Tab 加入监控列表，或在上方手动输入代码", pd.DataFrame()

            df = get_realtime_quotes_ak(ts_codes)
            if df.empty:
                return "⚠️ 未获取到实时数据，请检查网络或股票代码", pd.DataFrame()

            # 涨跌摘要
            if '涨跌幅%' in df.columns:
                numeric_pct = pd.to_numeric(df['涨跌幅%'], errors='coerce')
                max_idx = numeric_pct.idxmax()
                min_idx = numeric_pct.idxmin()
                summary = (
                    f"✅ 获取 {len(df)} 只股票实时数据 | "
                    f"🔴 涨幅最大: {df.loc[max_idx, '股票名称']} ({numeric_pct.loc[max_idx]:+.2f}%) | "
                    f"🟢 跌幅最大: {df.loc[min_idx, '股票名称']} ({numeric_pct.loc[min_idx]:+.2f}%)"
                )
            else:
                summary = f"✅ 获取 {len(df)} 只股票实时数据"

            return summary, df

        btn_refresh.click(
            fn=do_refresh,
            inputs=[monitoring_stocks, manual_code_input],
            outputs=[rt_status, rt_table],
        )

    # ════════════════════════════════════════════════════════════════════
    # Tab 3: 10 日胜率分析
    # ════════════════════════════════════════════════════════════════════
    with gr.Tab("📈 胜率分析"):
        gr.Markdown(
            "### 10 交易日胜率分析\n"
            "基于监控列表中的候选股票，拉取近 N 年前复权日线数据，\n"
            "计算每只股票在共同区间内「未来 10 个交易日收益 > 0」的概率。\n\n"
            "⚠️ **Survivorship Bias Notice**: Win rates are calculated on currently active stocks that pass today's filters. Companies that were delisted, ST-flagged, or suffered fundamental deterioration during the backtest period are excluded. Reported win rates are likely overstated. Use for relative comparison only, not as absolute probability estimates."
        )
        with gr.Row():
            wr_years = gr.Slider(1, 5, value=3, step=1, label="回溯年数")
            wr_horizon = gr.Slider(5, 30, value=10, step=1, label="胜率窗口（交易日）")
            btn_winrate = gr.Button("🧮 开始计算胜率", variant="primary", size="lg")

        wr_status = gr.Textbox(label="状态", interactive=False, elem_classes="status-box")
        wr_table = gr.Dataframe(label="胜率分析结果（按胜率降序）", interactive=False, wrap=True)
        wr_sector_warning = gr.Markdown(visible=False)

        def do_winrate(monitor_df, years, horizon, progress=gr.Progress(track_tqdm=True)):
            if monitor_df is None or (isinstance(monitor_df, pd.DataFrame) and monitor_df.empty):
                return "⚠️ 没有候选股票，请先在「股票筛选」Tab 执行筛选并加入监控列表", pd.DataFrame(), gr.update(choices=[]), gr.update(visible=False)
            status, df = run_winrate_analysis(monitor_df, int(years), int(horizon), progress=progress)
            
            choices = []
            sector_warning_text = ""
            visible = False
            
            if df is not None and not df.empty:
                for _, r in df.iterrows():
                    choices.append(f"{r['股票名称']} ({r['股票代码']})")
                    
                if 'Industry' in df.columns:
                    counts = df['Industry'].astype(str).value_counts()
                    pcts = counts / len(df) * 100
                    if not pcts.empty:
                        top_sector = pcts.idxmax()
                        top_pct = pcts.max()
                        sector_warning_text = f"**行业集中度概览：**\n" + ", ".join([f"{k}({v})" for k,v in counts.items()])
                        if top_pct > 30:
                            sector_warning_text += f"\n\n**⚠️ 行业集中度警告：** {top_sector} 占候选股票 {top_pct:.1f}%，建议人工核查是否接受该集中度风险。"
                        visible = True
                    
            return status, df if df is not None else pd.DataFrame(), gr.update(choices=choices), gr.update(value=sector_warning_text, visible=visible)

        # The click event binding is moved to the end of the script to avoid NameError on kline_input

        with gr.Accordion("🤖 AI 深度分析 (调用本地 LM Studio)", open=False):
            btn_ai_analysis = gr.Button("🧠 开始 AI 分析", variant="primary")
            ai_prompt_text = gr.Textbox(label="发送给 AI 的 Prompt (英文)", lines=6, interactive=False, visible=False)
            ai_response_stage1_md = gr.Markdown(label="🔍 阶段一：基本面独立评估")
            ai_response_stage2_md = gr.Markdown(label="📊 阶段二：统计验证与综合排名")
            btn_copy_ai = gr.Button("📋 一键复制", size="sm")
            
            # 使用浏览器原生剪贴板 API 复制内容
            btn_copy_ai.click(
                fn=None,
                inputs=[ai_response_stage1_md, ai_response_stage2_md],
                js="(text1, text2) => { navigator.clipboard.writeText((text1 || '') + '\\n\\n---\\n\\n' + (text2 || '')); }"
            )

        def do_ai_analysis(df, monitor_df, progress=gr.Progress()):
            progress(0, desc="准备分析数据...")
            if df is None or (isinstance(df, pd.DataFrame) and df.empty):
                yield "⚠️ No data to analyze.", "⚠️ 没有数据可分析，请先计算胜率。", ""
                return
                
            import os
            import json
            import requests
            from dotenv import load_dotenv
            
            load_dotenv()
            lm_studio_url = os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234").rstrip('/')
            model_name = os.getenv("LM_STUDIO_MODEL", "")
                
            # Combine data from wr_table and monitoring_stocks
            tech_data = {}
            if monitor_df is not None and not monitor_df.empty:
                for _, row in monitor_df.iterrows():
                    ts_code = row.get('ts_code')
                    if pd.isna(ts_code) or not ts_code:
                        if '代码' in row and '市场代码' in row:
                            ts_code = f"{row['代码']}.{row['市场代码']}"
                        else:
                            ts_code = row.get('市场代码')
                    elif isinstance(ts_code, str) and '.' not in ts_code and '市场代码' in row:
                        ts_code = f"{ts_code}.{row['市场代码']}"
                        
                    if ts_code:
                        tech_data[ts_code] = row

            records = []
            for i, row in df.iterrows():
                code = row.get('股票代码')
                name = row.get('股票名称')
                
                win_rate_val = pd.to_numeric(str(row.get('10日胜率')).replace('%', '').replace('N/A', 'NaN'), errors='coerce')
                avg_ret_val = pd.to_numeric(str(row.get('平均收益')).replace('%', '').replace('N/A', 'NaN'), errors='coerce')
                std_dev_val = pd.to_numeric(str(row.get('收益标准差')).replace('%', '').replace('N/A', 'NaN'), errors='coerce')
                max_dd_val = pd.to_numeric(str(row.get('60日最大回撤')).replace('%', '').replace('N/A', 'NaN'), errors='coerce')
                sample_count_val = pd.to_numeric(str(row.get('样本数')).replace(',', ''), errors='coerce')
                
                rec = {
                    'ts_code': code,
                    'name': name,
                    'win_rate': win_rate_val,
                    'avg_return': avg_ret_val,
                    'std_dev': std_dev_val,
                    'max_drawdown_60d': max_dd_val,
                    'sample_count': sample_count_val,
                }
                
                if code in tech_data:
                    m_row = tech_data[code]
                    rec['pe'] = m_row.get('市盈率', 'N/A')
                    rec['pb'] = m_row.get('市净率', 'N/A')
                    
                    mv = m_row.get('总市值', 'N/A')
                    if mv != 'N/A' and pd.notna(mv):
                        try:
                            rec['total_mv'] = f"{float(mv)/10000:.2f}亿" 
                        except:
                            rec['total_mv'] = mv
                    else:
                        rec['total_mv'] = 'N/A'
                        
                    rec['pct_chg_30d'] = m_row.get('30日涨跌幅', 'N/A')
                    rec['avg_roe'] = m_row.get('平均ROE', 'N/A')
                    rec['turnover_30d'] = pd.to_numeric(m_row.get('30日换手率', 'NaN'), errors='coerce')
                    rec['positive_cash_flow'] = m_row.get('正现金流', 'N/A')
                    rec['debt_ratio'] = m_row.get('负债比率', 'N/A')
                    rec['industry'] = m_row.get('Industry', 'Unknown')
                    
                    def _parse_pct(val):
                        if pd.isna(val): return float('nan')
                        if isinstance(val, str):
                            val = val.replace('%', '').strip()
                        return pd.to_numeric(val, errors='coerce')
                        
                    t0_val = m_row.get('净利润增速(近期)') if '净利润增速(近期)' in m_row else m_row.get('netprofit_yoy_t0')
                    t1_val = m_row.get('净利润增速(上期)') if '净利润增速(上期)' in m_row else m_row.get('netprofit_yoy_t1')
                    
                    rec['netprofit_yoy_t0'] = _parse_pct(t0_val)
                    rec['netprofit_yoy_t1'] = _parse_pct(t1_val)
                    
                    rec['ma20'] = row.get('MA20', 'N/A')
                    rec['ma60'] = row.get('MA60', 'N/A')
                    rec['ma20_above_ma60'] = row.get('MA20>MA60', 'N/A')
                    rec['close_above_ma60'] = row.get('收盘>MA60', 'N/A')
                    rec['dist_to_250d_high'] = row.get('距250日高点', 'N/A')
                    
                records.append(rec)
                
            candidates_df = pd.DataFrame(records)
            
            # 1. pre-compute scores
            scored_df = compute_analysis_scores(candidates_df)
            
            # Print composite scores to console for verification
            logger.info("============== Stage 1 & 2 Python Pre-Calculation ==============")
            for idx, r in scored_df.iterrows():
                logger.info(f"[{r['name']}] Composite: {r['composite_score']} | Win Rate: {r['win_rate']}")

            # 2. split to ranked and excluded
            mask_excluded = (
                scored_df['excluded_negative_return'] |
                scored_df['excluded_low_winrate'] |
                (scored_df['data_complete'] == False)
            )
            
            excluded_df = scored_df[mask_excluded].copy()
            ranked_df = scored_df[~mask_excluded].copy()
            
            if ranked_df.empty:
                logger.info("Pre-filter cleared all stocks. Bypassing filter to provide AI with context.")
                ranked_df = scored_df.copy()
                excluded_df = pd.DataFrame()
            
            def get_reason(r):
                if not r['data_complete']: return "Missing Data"
                if r['excluded_negative_return']: return "Negative Avg Return"
                if r['excluded_low_winrate']: return "Low Win Rate (< 50%)"
                return "Unknown"
            
            if not excluded_df.empty:
                excluded_df['exclusion_reason'] = excluded_df.apply(get_reason, axis=1)
                
            ranked_df['final_rank'] = range(1, len(ranked_df) + 1)
            
            progress(0.1, desc="生成阶段一分析提示词 (Prompt)...")
            
            stage1_prompt = (
                "请使用中文输出所有分析内容、排名解释、风险提示和结论。\n"
                "所有章节标题、表格内容、解释性文字均须为中文。\n"
                "数字、股票代码、指标名称（如PE、PB、ROE、MA20、CI）保持原格式不翻译。\n\n"
                "You are an expert quantitative stock analyst performing a blind fundamental\n"
                "and technical review. You have NOT been given any historical win rate,\n"
                "return statistics, or composite scores. Do not estimate or invent any\n"
                "numerical values that are not explicitly provided in the data below.\n"
                "If a data field is missing for a stock, state \"data unavailable\" — do not estimate.\n\n"
                "Pre-screening has already been applied in Python. The excluded stocks list\n"
                "is provided for reference only — do not re-evaluate them.\n\n"
                "--- SCORING CRITERIA (qualitative assessment only, no arithmetic) ---\n"
                "- Earnings quality (30%): ROE trend, profit growth direction (yoy signs),\n"
                "  cash flow. If netprofit_yoy is N/A, state \"growth data unavailable\" and\n"
                "  reduce confidence for this dimension.\n"
                "- Valuation (25%): PE, PB relative to typical ranges for the industry.\n"
                "- Technical positioning (25%): MA trend direction (MA20 vs MA60),\n"
                "  distance to 250d high, recent drawdown severity.\n"
                "- Financial safety (20%): Debt ratio, cash flow sustainability.\n\n"
                "--- OUTPUT FORMAT ---\n"
                "For each ranked stock output exactly:\n"
                "- Stage 1 Rank: [number]\n"
                "- Qualitative Score: [High / Medium-High / Medium / Medium-Low / Low]\n"
                "- Earnings Quality: [assessment, 1 sentence]\n"
                "- Valuation: [assessment, 1 sentence]\n"
                "- Technical: [assessment, 1 sentence]\n"
                "- Financial Safety: [assessment, 1 sentence]\n"
                "- Key Risks: [bullet list, max 2 items]\n"
                "- Data Gaps: [list any fields marked unavailable]\n\n"
                "Do not use absolute language such as '必然', '一定', '保证'.\n"
                "Do not perform arithmetic. Do not estimate missing values.\n"
                "This is Stage 1 of 2.\n\n"
                "Ranked Candidates Data:\n"
            )
            
            STAGE1_EXCLUDED_FIELDS = ['win_rate', 'independent_samples', 'ci_low', 'ci_high', 'avg_return', 'std_dev']
            first_stock = True
            
            for i, row in ranked_df.iterrows():
                stage1_data_block = {k: v for k, v in row.to_dict().items() if k not in STAGE1_EXCLUDED_FIELDS}
                if first_stock:
                    logger.info(f"Stage 1 data block sample (first stock): {stage1_data_block}")
                    first_stock = False
                    
                stage1_prompt += f"- Stock: {row.get('name')} ({row.get('ts_code')})\n"
                stage1_prompt += f"  Industry: {row.get('industry', 'N/A')}\n"
                stage1_prompt += f"  PE: {row.get('pe', 'N/A')}, PB: {row.get('pb', 'N/A')}, Market Cap: {row.get('total_mv', 'N/A')}\n"
                stage1_prompt += f"  Avg ROE: {row.get('avg_roe', 'N/A')}%\n"
                stage1_prompt += f"  netprofit_yoy_t0: {row.get('netprofit_yoy_t0', 'N/A')}, netprofit_yoy_t1: {row.get('netprofit_yoy_t1', 'N/A')}\n"
                stage1_prompt += f"  Debt Ratio: {row.get('debt_ratio', 'N/A')}%, Positive Cash Flow: {row.get('positive_cash_flow', 'N/A')}\n"
                stage1_prompt += f"  MA20: {row.get('ma20', 'N/A')}, MA60: {row.get('ma60', 'N/A')} (MA20>MA60: {row.get('ma20_above_ma60', 'N/A')})\n"
                stage1_prompt += f"  Close>MA60: {row.get('close_above_ma60', 'N/A')}\n"
                stage1_prompt += f"  Dist to 250d High: {row.get('dist_to_250d_high', 'N/A')}\n"
                stage1_prompt += f"  60d Max Drawdown: {row.get('max_drawdown_60d', 'N/A')}\n"
                stage1_prompt += f"  30d Pct Change: {row.get('pct_chg_30d', 'N/A')}%\n"
                stage1_prompt += f"  30d Turnover Rate: {row.get('turnover_30d', 'N/A')}%\n"
                stage1_prompt += f"  High Speculation Flag: {row.get('flag_high_speculation', False)}\n"
                stage1_prompt += f"  Value Trap Flag: {row.get('flag_value_trap', False)}\n\n"
                
            if not excluded_df.empty:
                stage1_prompt += "Excluded Stocks (For Reference Only):\n"
                for i, row in excluded_df.iterrows():
                    stage1_prompt += f"- {row.get('name')}: {row.get('exclusion_reason', 'Unknown')}\n"
            
            stage1_prompt += "\n"
                
            progress(0.2, desc="连接本地 LM Studio 模型 (阶段一)...")
            yield stage1_prompt, "⏳ 正在唤起大模型，进行基本面独立评估...", ""
            
            stage1_analysis = ""
            display_text1 = ""
            try:
                progress(0.3, desc="等待模型推理响应 (阶段一)...")
                with requests.post(
                    f"{lm_studio_url}/v1/chat/completions",
                    json={
                        "model": model_name,
                        "messages": [{"role": "user", "content": stage1_prompt}],
                        "stream": True,
                        "temperature": 0.3
                    },
                    stream=True,
                    timeout=120
                ) as r:
                    if not r.ok:
                        error_text = r.text
                        logger.error(f"LM Studio returns error (Stage 1): {r.status_code} - {error_text}")
                        yield stage1_prompt, f"❌ LM Studio 报错 (状态码 {r.status_code}): {error_text}", ""
                        return
                        
                    for line in r.iter_lines():
                        if line:
                            line_str = line.decode('utf-8') if isinstance(line, bytes) else line
                            if line_str.startswith('data: '):
                                line_str = line_str[6:]
                            if line_str.strip() == '[DONE]':
                                break
                            try:
                                data = json.loads(line_str)
                                delta = data.get('choices', [{}])[0].get('delta', {})
                                content = delta.get('content', '')
                                if content:
                                    stage1_analysis += content
                            except json.JSONDecodeError:
                                continue
                            display_text1 = stage1_analysis
                            if "<think>" in display_text1:
                                display_text1 = display_text1.replace("<think>", "```text\n💭 思考过程:\n")
                                if "</think>" in display_text1:
                                    display_text1 = display_text1.replace("</think>", "\n```\n\n---\n\n**🤖 阶段一基本面分析:**\n")
                                else:
                                    display_text1 += "\n```"
                            yield stage1_prompt, display_text1, ""
            except Exception as e:
                logger.error(f"LM Studio API Error (Stage 1): {e}", exc_info=True)
                yield stage1_prompt, f"❌ Error connecting to LM Studio: {str(e)}", ""
                return
                
            # --- STAGE 2 ---
            progress(0.6, desc="生成阶段二分析提示词 (Prompt)...")
            stage2_prompt = (
                "请使用中文输出所有分析内容、排名解释、风险提示和结论。\n"
                "所有章节标题、表格内容、解释性文字均须为中文。\n"
                "数字、股票代码、指标名称（如PE、PB、ROE、MA20、CI）保持原格式不翻译。\n\n"
                "You are an expert quantitative stock analyst performing a statistical\n"
                "reconciliation. All composite scores and confidence intervals below have\n"
                "been pre-computed in Python. Do not recalculate them. Do not modify the\n"
                "ranking order — it is fixed by the composite score.\n\n"
                "⚠️ Survivorship Bias Notice: Win rates are calculated on currently active\n"
                "stocks that pass today's filters. Companies that were delisted, ST-flagged,\n"
                "or suffered fundamental deterioration during the backtest period are excluded.\n"
                "Reported win rates are likely overstated. Use for relative comparison only.\n\n"
                "Your tasks:\n"
                "1. For each ranked stock, provide a 2-sentence interpretation of WHY it\n"
                "   scored as it did, referencing the specific component values.\n"
                "2. Identify conflicts: where Stage 1 fundamental rank differs from the\n"
                "   Python composite rank by 2 or more positions.\n"
                "   For each conflict:\n"
                "   - State the direction of the discrepancy\n"
                "   - Provide one hypothesis for the divergence\n"
                "   - State which signal (fundamental or statistical) you consider more\n"
                "     reliable for a 10-day holding period, and why\n"
                "3. If low_stat_power = True for any stock, explicitly state the CI width\n"
                "   and note that the win rate estimate is unreliable.\n"
                "4. Do not re-rank. Do not recalculate. Do not estimate missing values.\n\n"
                "--- OUTPUT FORMAT ---\n"
                "Section 1: Final Ranked Candidates\n"
                "  [For each stock: final rank (from Python), composite score (from Python),\n"
                "   2-sentence interpretation, CI statement]\n\n"
                "Section 2: Excluded Stocks\n"
                "  [Name | Reason (from Python exclusion flags)]\n\n"
                "Section 3: Fundamental vs Statistical Conflicts\n"
                "  [Only stocks with rank divergence >= 2 positions]\n\n"
                "Section 4: Statistical Limitations & CONFIDENCE REPORTING\n"
                "  [Survivorship bias, CI reliability, any data gaps from Stage 1]\n"
                "  When interpreting 95% Wilson CI bounds, follow these rules strictly:\n"
                "  - CI width < 0.10: state \"统计置信度高，胜率估计较为可靠\"\n"
                "  - CI width 0.10–0.15: state \"统计置信度中等，胜率估计具参考价值\"\n"
                "  - CI width > 0.15: state \"统计置信度低，真实胜率范围较宽，\n"
                "    最低可能低至 [ci_low]，不宜作为高置信度依据\"\n"
                "  - Never use the words \"stable\", \"reliable\", \"confirms\" when CI width > 0.15\n"
                "  - Always include the phrase \"真实胜率最低可能为 [ci_low]\" in the CI statement.\n\n"
                "Do not use absolute language such as '必然', '一定', '保证'.\n"
                "Express probability tendencies as ranges, not point estimates.\n\n"
                "Stage 1 Analysis Response:\n"
                f"{stage1_analysis}\n\n"
                "Statistical Candidates Data:\n"
            )

            for i, row in ranked_df.iterrows():
                stage2_prompt += f"Stock: {row.get('name')}\n"
                
                comp_score = row.get('composite_score', np.nan)
                if pd.notna(comp_score):
                    stage2_prompt += f"  Python-computed composite score: {comp_score:.4f}\n"
                else:
                    stage2_prompt += "  Python-computed composite score: N/A\n"
                    
                win_adj = row.get('win_adj', np.nan)
                dd_score = row.get('drawdown_score', np.nan)
                risk_adj = row.get('risk_adj_return', np.nan)
                stage2_prompt += f"  Components: win_adj={win_adj if pd.isna(win_adj) else f'{win_adj:.4f}'}×0.5, drawdown_score={dd_score if pd.isna(dd_score) else f'{dd_score:.4f}'}×0.3, risk_adj_return={risk_adj if pd.isna(risk_adj) else f'{risk_adj:.4f}'}×0.2\n"
                
                stage2_prompt += f"  Win Rate: {row.get('win_rate', 'N/A')} | Avg Return: {row.get('avg_return', 'N/A')} | Std Dev: {row.get('std_dev', 'N/A')}\n"
                stage2_prompt += f"  Independent Samples: {row.get('independent_samples', 'N/A')} (raw: {row.get('sample_count', 'N/A')})\n"
                stage2_prompt += f"  95% Wilson CI: [{row.get('ci_low', 'N/A')}, {row.get('ci_high', 'N/A')}]\n"
                stage2_prompt += f"  ⚠️ Low statistical power: {'Yes' if row.get('low_stat_power', False) else 'No'}\n"
                stage2_prompt += f"  High speculation flag: {'Yes' if row.get('flag_high_speculation', False) else 'No'}\n\n"

            stage2_prompt += "Excluded Stocks:\n"
            if not excluded_df.empty:
                for i, row in excluded_df.iterrows():
                    stage2_prompt += f"- {row.get('name')} | Reason: {row.get('exclusion_reason', 'Unknown')}\n"
            else:
                stage2_prompt += "- None\n"

            progress(0.7, desc="连接本地 LM Studio 模型 (阶段二)...")
            yield stage1_prompt, display_text1, "⏳ 正在唤起大模型，进行阶段二统计验证与综合排名..."
            
            stage2_analysis = ""
            display_text2 = ""
            try:
                progress(0.8, desc="等待模型推理响应 (阶段二)...")
                with requests.post(
                    f"{lm_studio_url}/v1/chat/completions",
                    json={
                        "model": model_name,
                        "messages": [{"role": "user", "content": stage2_prompt}],
                        "stream": True,
                        "temperature": 0.3
                    },
                    stream=True,
                    timeout=120
                ) as r:
                    if not r.ok:
                        error_text = r.text
                        logger.error(f"LM Studio returns error (Stage 2): {r.status_code} - {error_text}")
                        yield stage1_prompt, display_text1, f"❌ LM Studio 报错 (状态码 {r.status_code}): {error_text}"
                        return
                        
                    for line in r.iter_lines():
                        if line:
                            line_str = line.decode('utf-8') if isinstance(line, bytes) else line
                            if line_str.startswith('data: '):
                                line_str = line_str[6:]
                            if line_str.strip() == '[DONE]':
                                break
                            try:
                                data = json.loads(line_str)
                                delta = data.get('choices', [{}])[0].get('delta', {})
                                content = delta.get('content', '')
                                if content:
                                    stage2_analysis += content
                            except json.JSONDecodeError:
                                continue
                            display_text2 = stage2_analysis
                            if "<think>" in display_text2:
                                display_text2 = display_text2.replace("<think>", "```text\n💭 思考过程:\n")
                                if "</think>" in display_text2:
                                    display_text2 = display_text2.replace("</think>", "\n```\n\n---\n\n**🤖 阶段二统计验证与排名:**\n")
                                else:
                                    display_text2 += "\n```"
                            yield stage1_prompt, display_text1, display_text2
                            
                progress(1.0, desc="✅ AI 深度分析完成！")
            except Exception as e:
                logger.error(f"LM Studio API Error (Stage 2): {e}", exc_info=True)
                yield stage1_prompt, display_text1, f"❌ Error connecting to LM Studio: {str(e)}"
                return

        btn_ai_analysis.click(
            fn=do_ai_analysis,
            inputs=[wr_table, monitoring_stocks],
            outputs=[ai_prompt_text, ai_response_stage1_md, ai_response_stage2_md]
        )

    # ════════════════════════════════════════════════════════════════════
    # Tab 4: K 线图
    # ════════════════════════════════════════════════════════════════════
    with gr.Tab("📉 K线图"):
        gr.Markdown(
            "### 股票 K 线图与历史校准模拟预测\n"
            "选择候选股票，可选通过 AI 获取方向偏置因子，再绘制基于历史统计校准的模拟趋势 K 线图。\n\n"
            "💡 *K 线形态由最近 60 天历史统计特征生成，方向偏置可叠加 AI 判断。这不是确定性预测，而是统计风格更贴近该股票历史行为的模拟结果。*"
        )
        with gr.Row():
            kline_input = gr.Dropdown(label="选择候选股票 (需先执行胜率分析)", choices=[], scale=2)
            btn_extract_factors = gr.Button("🧠 1. AI 提取方向因子 (可选)", variant="secondary", size="lg")
            btn_kline = gr.Button("📉 2. 绘制历史校准预测K线图", variant="primary", size="lg")

        ai_factor_md = gr.Markdown("等待 AI 提取...", label="AI 因子分析结果", elem_classes="status-box")
        ai_factors_state = gr.State(value={})
        kline_plot = gr.Plot(label="K 线图与预测", container=False)
        kline_calibration_summary = gr.Markdown("", visible=True)
        with gr.Accordion("🔬 模型校准详情 (进阶)", open=False):
            kline_calibration_detail = gr.Markdown("")

        def extract_ai_factors(stock_str, wr_df, monitor_df, progress=gr.Progress()):
            if not stock_str or not isinstance(stock_str, str) or not stock_str.strip():
                logger.warning("AI 提取因子失败: 未提供股票代码")
                yield "⚠️ 请先选择股票。", {}
                return
                
            import re
            import os
            import json
            import requests
            from dotenv import load_dotenv
            
            m = re.search(r'\((.*?)\)', stock_str)
            if m:
                ts_code = m.group(1).strip()
            else:
                ts_code = stock_str.strip()
                
            logger.info(f"========== 开始 AI 提取趋势因子: {ts_code} ==========")
                
            load_dotenv()
            lm_studio_url = os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234").rstrip('/')
            model_name = os.getenv("LM_STUDIO_MODEL", "")

            prompt = (
                f"You are a quantitative stock analyst. Analyze the following data for {ts_code} "
                "and extract two numerical factors for a Monte Carlo simulation: 'drift' (the expected daily return, typically between -0.015 and 0.015) "
                "and 'volatility' (the daily standard deviation, typically between 0.015 and 0.050).\n"
            )
            
            if wr_df is not None and not wr_df.empty:
                row = wr_df[wr_df['股票代码'] == ts_code]
                if not row.empty:
                    prompt += f"10-day Win Rate Statistics: \n"
                    for col in row.columns:
                        prompt += f"- {col}: {row.iloc[0][col]}\n"
                        
            prompt += (
                "\nProvide a brief reasoning in Chinese, and conclude your response exclusively with a JSON block in the "
                "following format:\n```json\n{\n  \"drift\": 0.005,\n  \"volatility\": 0.025\n}\n```\n"
            )
            
            progress(0.1, desc="正在组装提词，准备唤起本地大模型...")
            yield "⏳ 正在唤起大模型分析走势并提取因子...", {}

            try:
                with requests.post(
                    f"{lm_studio_url}/v1/chat/completions",
                    json={
                        "model": model_name,
                        "messages": [{"role": "user", "content": prompt}],
                        "stream": True,
                        "temperature": 0.2
                    },
                    stream=True,
                    timeout=90
                ) as r:
                    if not r.ok:
                        yield f"❌ LM Studio 报错 (状态码 {r.status_code}): {r.text}", {}
                        return
                        
                    full_response = ""
                    for line in r.iter_lines():
                        if line:
                            line_str = line.decode('utf-8') if isinstance(line, bytes) else line
                            if line_str.startswith('data: '):
                                line_str = line_str[6:]
                            if line_str.strip() == '[DONE]':
                                break
                            try:
                                data = json.loads(line_str)
                                delta = data.get('choices', [{}])[0].get('delta', {})
                                content = delta.get('content', '')
                                if content:
                                    full_response += content
                            except json.JSONDecodeError:
                                continue
                            
                            display_text = full_response
                            if "<think>" in display_text:
                                display_text = display_text.replace("<think>", "```text\n💭 思考与分析:\n")
                                if "</think>" in display_text:
                                    display_text = display_text.replace("</think>", "\n```\n\n---\n\n")
                                else:
                                    display_text += "\n```"
                            progress(0.6, desc="模型正在吐出 Token 中...")
                            yield display_text, {}
                            
                    # 尝试正则提取 JSON
                    progress(0.9, desc="匹配 JSON 输出...")
                    import re
                    json_match = re.search(r'```json\s*(\{.*?\})\s*```', full_response, re.DOTALL)
                    if json_match:
                        try:
                            factors = json.loads(json_match.group(1))
                            progress(1.0, desc="✅ 因子分析与提取成功")
                            logger.info(f"[{ts_code}] AI 因子提取成功: {factors}")
                            yield full_response + f"\n\n✅ 因子提取成功: Drift={factors.get('drift')}, Volatility={factors.get('volatility')}", factors
                            return
                        except Exception as e:
                            logger.warning(f"[{ts_code}] AI JSON 提取异常: {e}")
                            pass
                            
                    logger.warning(f"[{ts_code}] 无法从模型回复中提取标准 JSON。模型回复:\n{full_response[:200]}...")
                    yield full_response + "\n\n⚠️ 无法解析标准格式的 JSON 参数，将回退到默认的统计参数进行绘制。", {}

            except Exception as e:
                logger.error(f"提取因子时异常: {e}", exc_info=True)
                yield f"❌ Error: {str(e)}", {}

        with gr.Accordion("💡 关于预测 K 线的生成逻辑", open=False):
            gr.Markdown("""
            ### 历史校准模拟引擎
            
            预测 K 线的生成**不是**简单的随机游走，而是基于该股票最近 60 个交易日的真实 K 线数据  
            提取 **7 项统计特征** 后进行参数化模拟：
            
            | 特征 | 说明 |
            |------|------|
            | **日漂移 (drift)** | 近期日均收益率趋势 |
            | **日波动率 (vol)** | 近期日收益率标准差 |
            | **跳空分布** | 隔夜开盘跳空的均值与标准差 |
            | **实体/影线比例** | K 线实体占全幅比例、上下影线分布 |
            | **收益率自相关 (AR1)** | 均值回复或动量延续倾向 |
            | **波动率聚类 (GARCH α)** | 大波动后续跟随大波动的程度 |
            
            **AI 方向偏置（可选）：**  
            如果用户点击了「AI 提取方向因子」，AI 给出的 drift 会以 30% 权重混入历史 drift（截断至 ±1.5σ 范围内），  
            但 **波动率始终由历史数据决定**，确保 K 线形态不失真。
            
            **A 股交易规则约束：**
            - **涨跌停板限制**：主板 ±10%，创业板/科创板 ±20%，北交所 ±30%
            - 每根模拟 K 线的 open/high/low/close 均严格受限于当日涨跌停板
            
            ⚠️ **重要提示**：这是基于历史统计特征的蒙特卡洛模拟，不是价格预测。  
            过往统计模式不保证未来重现。模拟目的是让预测 K 线在视觉与统计风格上更贴近  
            该股票的真实日 K 形态，仅供参考。
            """)

    # ════════════════════════════════════════════════════════════════════
    # 事件绑定 (Event Bindings placed here to resolve forward references)
    # ════════════════════════════════════════════════════════════════════
    btn_winrate.click(
        fn=do_winrate,
        inputs=[monitoring_stocks, wr_years, wr_horizon],
        outputs=[wr_status, wr_table, kline_input, wr_sector_warning],
    )
    btn_kline.click(
        fn=build_kline_chart,
        inputs=[kline_input, wr_table, ai_factors_state],
        outputs=[kline_plot, kline_calibration_summary, kline_calibration_detail],
    )
    btn_extract_factors.click(
        fn=extract_ai_factors,
        inputs=[kline_input, wr_table, monitoring_stocks],
        outputs=[ai_factor_md, ai_factors_state]
    )


# ════════════════════════════════════════════════════════════════════════════
# 启动与初始化
# ════════════════════════════════════════════════════════════════════════════

    def load_today_cache():
        """页面加载时自动获取当天的缓存数据并加载到监控列表"""
        from services import tushare_service
        import os
        from dotenv import load_dotenv
        import tushare as ts
        
        load_dotenv()
        token = os.getenv("TUSHARE_TOKEN", "").strip()
        if token:
            ts.set_token(token)
            
        latest_trade_date = tushare_service.get_latest_trade_date()
        if latest_trade_date is None:
            latest_trade_date = datetime.now().strftime('%Y%m%d')
            
        df = db_manager.get_filtered_stocks_from_db(latest_trade_date)
        
        if df is not None and not df.empty:
            # 重命名列以与界面保持一致
            rename_map = {
                'close': '收盘价',
                'pe': '市盈率',
                'pb': '市净率',
                'total_mv': '总市值',
                'pct_chg_30d': '30日涨跌幅',
                'avg_roe': '平均ROE',
                'positive_cash_flow': '正现金流',
                'debt_ratio': '负债比率',
                'win_rate_10d': '10日胜率',
                'win_rate_samples': '样本数',
                'netprofit_yoy_t0': '净利润增速(近期)',
                'netprofit_yoy_t1': '净利润增速(上期)'
            }
            df = df.rename(columns=rename_map)
            # 格式化百分比显示
            if '10日胜率' in df.columns:
                df['10日胜率'] = df['10日胜率'].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "")
            
            # 因为数据只存了基本面（以及可能错失的换手率），所以直接使用这些字段
            msg = f"✅ 已自动加载 {latest_trade_date} 的 {len(df)} 只候选股票"
            return df, df, df, msg, gr.update(value=msg, visible=True)
            
        return None, None, None, "", gr.update(visible=False)

    demo.load(
        fn=load_today_cache,
        inputs=[],
        outputs=[screening_result, monitoring_stocks, screen_table, screen_status, monitor_msg]
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        css=custom_css,
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="slate",
        )
    )
