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

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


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

from win_rate import fetch_qfq_daily, prep_asc, calc_winrate_10d, enrich_risk_features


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

        win_rate, samples, avg_fwd_ret, std_fwd_ret = calc_winrate_10d(cut, horizon=horizon)
        feat = enrich_risk_features(cut)
        
        # 将胜率结果更新到当日缓存
        db_manager.update_win_rate_to_db(ts_code, win_rate, samples)
        
        logger.info(f"{ts_code}({name}): 有效样本 {samples} 个, 10日胜率: {win_rate:.2%}")

        rows_out.append({
            "股票代码": ts_code,
            "股票名称": name,
            "10日胜率": win_rate,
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
    status = f"✅ 分析完成！共 {len(out)} 只股票 | Top3: {top3_info}"
    return status, out


# ════════════════════════════════════════════════════════════════════════════
# K 线图
# ════════════════════════════════════════════════════════════════════════════

def build_kline_chart(stock_str: str, wr_df: pd.DataFrame, ai_factors: dict = None):
    """获取 K 线数据并用 Plotly 绘制蜡烛图，包含未来 30 天的模拟预测 K 线"""
    if not stock_str or not isinstance(stock_str, str) or not stock_str.strip():
        logger.warning("构建 K 线图失败: 未提供股票代码")
        return None

    import re
    import hashlib
    m = re.search(r'\((.*?)\)', stock_str)
    if m:
        ts_code = m.group(1).strip()
    else:
        ts_code = stock_str.strip()

    logger.info(f"========== 开始生成 K 线图及预测: {ts_code} ==========")

    k_data = core_logic.get_k_line_chart_data(ts_code)

    if k_data is None or k_data.empty:
        logger.warning(f"构建 K 线图失败: 无法获取 {ts_code} 的历史 K 线数据")
        return None

    k_data['is_simulated'] = False

    # 优先使用 AI 提取的因子，如果不存在，则回退到胜率分析结果
    drift = 0.0
    volatility = 0.02
    
    if ai_factors and isinstance(ai_factors, dict) and "drift" in ai_factors and "volatility" in ai_factors:
        try:
            drift = float(ai_factors.get("drift", 0.0))
            volatility = float(ai_factors.get("volatility", 0.02))
            logger.info(f"[{ts_code}] 成功应用 AI 提取因子: drift={drift}, volatility={volatility}")
        except:
            pass
    elif wr_df is not None and not wr_df.empty:
        row = wr_df[wr_df['股票代码'] == ts_code]
        if not row.empty:
            avg_ret = row.iloc[0].get('平均收益', 0)
            std_ret = row.iloc[0].get('收益标准差', 0)
            try:
                if pd.notna(avg_ret) and avg_ret != "":
                    drift = float(avg_ret) / 10.0
                if pd.notna(std_ret) and std_ret != "":
                    volatility = float(std_ret) / np.sqrt(10.0)
                logger.info(f"[{ts_code}] 成功应用统计胜率因子: drift={drift}, volatility={volatility}")
            except Exception as e:
                logger.warning(f"解析胜率参数失败: {e}")

    if volatility <= 0 or pd.isna(volatility):
        volatility = 0.02
    if pd.isna(drift):
        drift = 0.0

    logger.info(f"[{ts_code}] 最终用于生成的参数: drift={drift:.4f}, volatility={volatility:.4f}")

    # 生成后 30 个交易日的模拟数据
    last_date_str = str(k_data['trade_date'].iloc[-1])
    if len(last_date_str) == 8:
        last_date = datetime.strptime(last_date_str, '%Y%m%d')
    else:
        last_date = pd.to_datetime(last_date_str)
        
    last_close = k_data['close'].iloc[-1]
    
    sim_dates = []
    sim_opens = []
    sim_highs = []
    sim_lows = []
    sim_closes = []
    sim_vols = []
    
    current_price = last_close
    current_date = last_date
    avg_volume = k_data['vol'].mean() if 'vol' in k_data.columns else 10000

    np.random.seed(int(hashlib.md5(ts_code.encode()).hexdigest(), 16) % (2**32))

    # 根据股票代码判断涨跌停幅度限制
    limit_pct = 0.10
    pure_code = ts_code.split('.')[0]
    if pure_code.startswith('688') or pure_code.startswith('300'):
        limit_pct = 0.20
    elif 'BJ' in ts_code or ts_code.startswith('8') or ts_code.startswith('4') or ts_code.startswith('9'):
        limit_pct = 0.30

    # 为了让最终 30 天累计收益正好等于预期 (drift * 30)，并保持每天的连续性
    # 我们可以先生成 30 天的随机收益率，然后将它们的和强制平移到目标收益。
    target_cumulative_return = drift * 30
    
    # 因为有这套强行平移机制，原始输入的 volatility 如果过大，平移后极易碰到涨跌停导致失真。
    # 这里将输入的标准差作适当衰减，避免日内波动过于夸张 (真实市场大部分时间波动较小)
    adjusted_volatility = min(volatility, limit_pct * 0.5)
    
    raw_returns = np.random.normal(0, adjusted_volatility, 30)
    # 对原始收益进行平移修正，使得其累加和恰好等于期望总收益
    daily_returns = raw_returns - (np.sum(raw_returns) / 30.0) + drift

    for i in range(30):
        current_date += timedelta(days=1)
        while current_date.weekday() >= 5:
            current_date += timedelta(days=1)
            
        sim_dates.append(current_date.strftime('%Y%m%d'))
        
        # 严格控制每日涨跌幅不超过限制
        daily_ret = np.clip(daily_returns[i], -limit_pct, limit_pct)
        sim_close = current_price * (1 + daily_ret)
        
        # 定义当天的极限价格区间
        max_px_limit = current_price * (1 + limit_pct)
        min_px_limit = current_price * (1 - limit_pct)
        
        # 开盘价随机跳空，紧贴昨收，跳空幅度被严格限制在 ±涨跌停 内的极小概率
        gap_noise = np.clip(np.random.normal(0, adjusted_volatility * 0.2), -limit_pct, limit_pct)
        sim_open = np.clip(current_price * (1 + gap_noise), min_px_limit, max_px_limit)
        
        # 确保基础逻辑
        base_high = max(sim_open, sim_close)
        base_low = min(sim_open, sim_close)
        
        # 最高最低价在实体基础上加入影线扰动，且不得超过当天的涨跌停板
        intra_vol = adjusted_volatility * 0.5
        high_bump = abs(np.random.normal(0, intra_vol)) * current_price
        low_bump = abs(np.random.normal(0, intra_vol)) * current_price
        
        sim_high = min(max_px_limit, base_high + high_bump)
        sim_low = max(min_px_limit, base_low - low_bump)
        
        sim_opens.append(sim_open)
        sim_highs.append(sim_high)
        sim_lows.append(sim_low)
        sim_closes.append(sim_close)
        
        sim_vols.append(max(0, avg_volume * np.random.normal(1, 0.3)))
        current_price = sim_close  # 真实世界中次盘的基准始终是昨收价

    sim_df = pd.DataFrame({
        'trade_date': sim_dates,
        'open': sim_opens,
        'high': sim_highs,
        'low': sim_lows,
        'close': sim_closes,
        'vol': sim_vols,
        'is_simulated': True
    })
    
    combined = pd.concat([k_data, sim_df], ignore_index=True)

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.7, 0.3],
        subplot_titles=[f'{ts_code} 日K线 (含30天趋势预测)', '成交量']
    )

    # 历史蜡烛图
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

    # 模拟预测蜡烛图
    sim_data = combined[combined['is_simulated']]
    fig.add_trace(go.Candlestick(
        x=sim_data['trade_date'],
        open=sim_data['open'],
        high=sim_data['high'],
        low=sim_data['low'],
        close=sim_data['close'],
        name='预测K线',
        increasing_line_color='#ffb74d',  # orange
        decreasing_line_color='#64b5f6',  # light blue
        increasing_fillcolor='#ffb74d',
        decreasing_fillcolor='#64b5f6',
    ), row=1, col=1)

    # 成交量 - 历史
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

    # 成交量 - 模拟预测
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
    
    # 历史与预测的分割线
    fig.add_vline(x=len(hist_data)-0.5, line_width=2, line_dash="dash", line_color="white", opacity=0.5)

    return fig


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
        gr.Markdown("### 参数设置\n调整分位数阈值与换手率门槛，点击「开始筛选」。")
        with gr.Row():
            with gr.Column(scale=1):
                mv_slider = gr.Slider(5, 80, value=20, step=1, label="市值分位数 (%)")
                pe_slider = gr.Slider(5, 80, value=25, step=1, label="PE 分位数 (%)")
            with gr.Column(scale=1):
                pb_slider = gr.Slider(5, 80, value=25, step=1, label="PB 分位数 (%)")
                pct_slider = gr.Slider(5, 80, value=20, step=1, label="30日涨跌幅分位数 (%)")
            with gr.Column(scale=1):
                btn_screen = gr.Button("🚀 开始筛选", variant="primary", size="lg")
                btn_clear_cache = gr.Button("🧹 清除当日结果", variant="secondary")
                gr.Markdown("💡 *换手率筛选：自动取前50%（按中位数过滤）*")

        screen_status = gr.Textbox(label="状态", interactive=False, elem_classes="status-box")
        screen_table = gr.Dataframe(label="筛选结果", interactive=False, wrap=True)
        btn_monitor = gr.Button("📡 加入监控列表（供实时行情 / 胜率分析使用）", variant="secondary")
        monitor_msg = gr.Textbox(label="", interactive=False, visible=False)

        def do_screen(mv, pe, pb, pct):
            status, df = core_logic.run_stock_selection(mv, pe, pb, pct)
            return status, df if df is not None else pd.DataFrame(), df

        btn_screen.click(
            fn=do_screen,
            inputs=[mv_slider, pe_slider, pb_slider, pct_slider],
            outputs=[screen_status, screen_table, screening_result],
        )

        def do_clear_cache():
            ok, msg = db_manager.clear_filtered_cache()
            return msg, pd.DataFrame(), None

        btn_clear_cache.click(
            fn=do_clear_cache,
            inputs=[],
            outputs=[screen_status, screen_table, screening_result],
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
            "计算每只股票在共同区间内「未来 10 个交易日收益 > 0」的概率。"
        )
        with gr.Row():
            wr_years = gr.Slider(1, 5, value=3, step=1, label="回溯年数")
            wr_horizon = gr.Slider(5, 30, value=10, step=1, label="胜率窗口（交易日）")
            btn_winrate = gr.Button("🧮 开始计算胜率", variant="primary", size="lg")

        wr_status = gr.Textbox(label="状态", interactive=False, elem_classes="status-box")
        wr_table = gr.Dataframe(label="胜率分析结果（按胜率降序）", interactive=False, wrap=True)

        def do_winrate(monitor_df, years, horizon, progress=gr.Progress(track_tqdm=True)):
            if monitor_df is None or (isinstance(monitor_df, pd.DataFrame) and monitor_df.empty):
                return "⚠️ 没有候选股票，请先在「股票筛选」Tab 执行筛选并加入监控列表", pd.DataFrame(), gr.update(choices=[])
            status, df = run_winrate_analysis(monitor_df, int(years), int(horizon), progress=progress)
            
            choices = []
            if df is not None and not df.empty:
                for _, r in df.iterrows():
                    choices.append(f"{r['股票名称']} ({r['股票代码']})")
                    
            return status, df if df is not None else pd.DataFrame(), gr.update(choices=choices)

        # The click event binding is moved to the end of the script to avoid NameError on kline_input

        with gr.Accordion("🤖 AI 深度分析 (调用本地 Ollama)", open=False):
            btn_ai_analysis = gr.Button("🧠 开始 AI 分析", variant="primary")
            ai_prompt_text = gr.Textbox(label="发送给 AI 的 Prompt (英文)", lines=6, interactive=False)
            ai_response_md = gr.Markdown(label="AI 分析结果")
            btn_copy_ai = gr.Button("📋 复制全文", size="sm")
            
            # 使用浏览器原生剪贴板 API 复制内容
            btn_copy_ai.click(
                fn=None,
                inputs=[ai_response_md],
                js="(text) => { navigator.clipboard.writeText(text); }"
            )

        def do_ai_analysis(df, monitor_df, progress=gr.Progress()):
            progress(0, desc="准备分析数据...")
            if df is None or (isinstance(df, pd.DataFrame) and df.empty):
                yield "⚠️ No data to analyze. Please run win rate analysis first.", "⚠️ 没有数据可分析，请先计算胜率。"
                return
            
            import os
            import json
            import requests
            from dotenv import load_dotenv
            
            load_dotenv()
            ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip('/')
            model_name = os.getenv("OLLAMA_MODEL", "huihui_ai/qwen3-abliterated:30b-a3b-thinking-2507-q4_K_M")
            
            progress(0.2, desc="生成分析提示词 (Prompt)...")
            prompt = (
                "You are an expert quantitative stock analyst. "
                "Review the following candidates based on their 10-day win rate analysis metrics as well as their technical/fundamental data, "
                "and provide a detailed analysis and ranking for the best buy opportunities.\n\n"
                "Candidates Data:\n"
            )
            
            # Map monitor_df technicals by ts_code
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
            
            total_stocks = len(df)
            for i, row in df.iterrows():
                code = row.get('股票代码')
                prompt += f"- Stock: {row.get('股票名称')} ({code})\n"
                prompt += f"  10-day Win Rate: {row.get('10日胜率')}\n"
                prompt += f"  Samples: {row.get('样本数')}\n"
                prompt += f"  Avg Return: {row.get('平均收益')}\n"
                prompt += f"  Return StdDev: {row.get('收益标准差')}\n"
                prompt += f"  Last Close: {row.get('最新收盘价')}\n"
                prompt += f"  Dist to 250d High: {row.get('距250日高点')}\n"
                prompt += f"  MA20/MA60: {row.get('MA20')}/{row.get('MA60')} (MA20>MA60: {row.get('MA20>MA60')})\n"
                prompt += f"  Close>MA60: {row.get('收盘>MA60')}\n"
                prompt += f"  60d Max Drawdown: {row.get('60日最大回撤')}\n"
                
                # Append technical and fundamental data if exists
                if code in tech_data:
                    m_row = tech_data[code]
                    pe = m_row.get('市盈率', 'N/A')
                    pb = m_row.get('市净率', 'N/A')
                    mv = m_row.get('总市值', 'N/A')
                    if mv != 'N/A' and pd.notna(mv):
                        try:
                            # 转换为亿
                            mv = f"{float(mv)/10000:.2f}亿" 
                        except:
                            pass
                    pct_30d = m_row.get('30日涨跌幅', 'N/A')
                    roe = m_row.get('平均ROE', 'N/A')
                    turnover = m_row.get('30日换手率', 'N/A')
                    # Include missing financial data
                    cash_flow = m_row.get('正现金流', 'N/A')
                    debt = m_row.get('负债比率', 'N/A')
                    
                    prompt += f"  PE: {pe}, PB: {pb}, Market Cap: {mv}\n"
                    prompt += f"  30d Pct Change: {pct_30d}%, Avg ROE: {roe}%\n"
                    prompt += f"  Positive Cash Flow: {cash_flow}, Debt Ratio: {debt}%\n"
                    prompt += f"  30d Turnover Rate: {turnover}%\n"
                    
                prompt += "\n"
                
            prompt += "Please provide a comprehensive synthesis, identifying the top candidates based on favorable win rates, lower drawdowns, and good trends. Please use Chinese format for the response."
            
            progress(0.4, desc="连接本地 Ollama 模型...")
            yield prompt, "⏳ 正在唤起大模型，准备分析 (如果模型较大，此步可能需要较长时间)..."
            
            try:
                progress(0.5, desc="等待模型推理响应...")
                with requests.post(
                    f"{ollama_url}/api/generate",
                    json={
                        "model": model_name,
                        "prompt": prompt,
                        "stream": True,
                        "options": {"temperature": 0.3}
                    },
                    stream=True,
                    timeout=120
                ) as r:
                    if not r.ok:
                        error_text = r.text
                        logger.error(f"Ollama returns error: {r.status_code} - {error_text}")
                        yield prompt, f"❌ Ollama 报错 (状态码 {r.status_code}): {error_text}"
                        return
                        
                    full_response = ""
                    for line in r.iter_lines():
                        if line:
                            data = json.loads(line)
                            chunk = data.get("response", "")
                            full_response += chunk
                            
                            # 建立流式获取时的进度说明
                            progress(0.8, desc="解析模型输出结果中...")
                            
                            # 将 <think> 标签替换为 Markdown 组件可见的格式
                            display_text = full_response
                            if "<think>" in display_text:
                                display_text = display_text.replace("<think>", "```text\n💭 思考过程:\n")
                                if "</think>" in display_text:
                                    display_text = display_text.replace("</think>", "\n```\n\n---\n\n**🤖 分析结果:**\n")
                                else:
                                    display_text += "\n```"
                            
                            yield prompt, display_text
                            
                progress(1.0, desc="✅ AI 分析完成！")
            except Exception as e:
                logger.error(f"Ollama API Error: {e}", exc_info=True)
                yield prompt, f"❌ Error connecting to Ollama: {str(e)}\n\nMake sure Ollama is running at `{ollama_url}` and the model `{model_name}` is pulled."

        btn_ai_analysis.click(
            fn=do_ai_analysis,
            inputs=[wr_table, monitoring_stocks],
            outputs=[ai_prompt_text, ai_response_md]
        )

    # ════════════════════════════════════════════════════════════════════
    # Tab 4: K 线图
    # ════════════════════════════════════════════════════════════════════
    with gr.Tab("📉 K线图"):
        gr.Markdown("### 股票 K 线图与 AI 模拟预测\n选择候选股票，先通过 AI 获取预测因子，再绘制包含模拟趋势的 K 线图。")
        with gr.Row():
            kline_input = gr.Dropdown(label="选择候选股票 (需先执行胜率分析)", choices=[], scale=2)
            btn_extract_factors = gr.Button("🧠 1. AI 提取波动因子", variant="primary", size="lg")
            btn_kline = gr.Button("📉 2. 绘制包含模拟预测的K线图", size="lg")

        ai_factor_md = gr.Markdown("等待 AI 提取...", label="AI 因子分析结果", elem_classes="status-box")
        ai_factors_state = gr.State(value={})
        kline_plot = gr.Plot(label="K 线图与预测", container=False)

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
            ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip('/')
            model_name = os.getenv("OLLAMA_MODEL", "huihui_ai/qwen3-abliterated:30b-a3b-thinking-2507-q4_K_M")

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
                    f"{ollama_url}/api/generate",
                    json={
                        "model": model_name,
                        "prompt": prompt,
                        "stream": True,  
                        "options": {"temperature": 0.2}
                    },
                    stream=True,
                    timeout=90
                ) as r:
                    if not r.ok:
                        yield f"❌ Ollama 报错 (状态码 {r.status_code}): {r.text}", {}
                        return
                        
                    full_response = ""
                    for line in r.iter_lines():
                        if line:
                            data = json.loads(line)
                            full_response += data.get("response", "")
                            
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

        btn_kline.click(
            fn=build_kline_chart,
            inputs=[kline_input, wr_table],
            outputs=[kline_plot],
        )

        with gr.Accordion("💡 关于模拟预测 K 线图的生成逻辑", open=False):
            gr.Markdown("""
            ### 模拟 K 线图的生成严格参照了“AI 深度分析”或“10日胜率分析”的因子，确保其视觉呈现与大数据复盘及AI视角的“期望中枢”保持一致。

            **真实市场的涨跌停与连续性限制：**
            为了杜绝此前模拟中出现的“断崖式跳空”与“过大振幅失真”，全新升级的算法严格引入了A股的真实交易规则：
            - **涨跌停板限制**：主板股票上限 ±10%，创业板/科创板上限 ±20%，北交所上限 ±30%。开盘、收盘、最高、最低均被严格裁剪在此区间。
            - **价格连续性**：每日计算不再锚定于虚拟中枢，而是以前一交易日的**真实收盘价**作为次日的唯一基准点繁衍。

            **模拟生成的具体步骤：**
            1. **获取参数**：从 AI 提取或 10日胜率分析结果中读取日均期望收益 (Drift) 和日均波动率 (Volatility)。
            2. **生成受控连续噪音**：预先生成 30 个满足波动率的正态分布随机收益，然后对其整体求和作“强制平缓”修正，以确保 30 天的累积总收益**丝毫不差地正好等于 `Drift × 30`**。
            3. **日线生成 (逐日演绎)**：
               - **收盘价**：`昨收价 × (1 + 修正后的当日随机收益)`，并被当日的 ±限制百分比 强行截断。
               - **开盘价**：以只有极小波动的噪音在昨收价附近产生跳空。
               - **最高/最低价**：在当日实体 K 线基础上生成合理比例的随机上下影线，且上限/下限绝不可突破当日涨跌停板价。
            4. **固定随机种子**：引擎默认运用股票代码的 MD5 散列作为随机生成的恒定种子，确保基准数据不变时预测的视觉轨道是唯一的参考物。

            *注意：由于经过了一定的人工修正与极值裁剪以求视觉真实，它主要用于辅助形态参考，不能代替实际交易决策。*
            """)

    # ════════════════════════════════════════════════════════════════════
    # 事件绑定 (Event Bindings placed here to resolve forward references)
    # ════════════════════════════════════════════════════════════════════
    btn_winrate.click(
        fn=do_winrate,
        inputs=[monitoring_stocks, wr_years, wr_horizon],
        outputs=[wr_status, wr_table, kline_input],
    )
    btn_kline.click(
        fn=build_kline_chart,
        inputs=[kline_input, wr_table, ai_factors_state],
        outputs=[kline_plot],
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
                'win_rate_samples': '样本数'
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
