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

def build_kline_chart(ts_code: str):
    """获取 K 线数据并用 Plotly 绘制蜡烛图"""
    if not ts_code or not ts_code.strip():
        return None

    ts_code = ts_code.strip()
    k_data = core_logic.get_k_line_chart_data(ts_code)

    if k_data is None or k_data.empty:
        return None

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.7, 0.3],
        subplot_titles=[f'{ts_code} 日K线', '成交量']
    )

    # 蜡烛图
    fig.add_trace(go.Candlestick(
        x=k_data['trade_date'],
        open=k_data['open'],
        high=k_data['high'],
        low=k_data['low'],
        close=k_data['close'],
        name='K线',
        increasing_line_color='#ef5350',
        decreasing_line_color='#26a69a',
        increasing_fillcolor='#ef5350',
        decreasing_fillcolor='#26a69a',
    ), row=1, col=1)

    # 成交量柱状图
    if 'vol' in k_data.columns:
        colors = ['#ef5350' if row['close'] >= row['open'] else '#26a69a'
                  for _, row in k_data.iterrows()]
        fig.add_trace(go.Bar(
            x=k_data['trade_date'],
            y=k_data['vol'],
            marker_color=colors,
            name='成交量',
            showlegend=False,
        ), row=2, col=1)

    fig.update_layout(
        height=600,
        template='plotly_dark',
        xaxis_rangeslider_visible=False,
        margin=dict(l=50, r=30, t=40, b=30),
        font=dict(family="Microsoft YaHei, sans-serif"),
    )
    fig.update_xaxes(type='category')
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
    css=custom_css,
    theme=gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="slate",
    ),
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
                return "⚠️ 没有候选股票，请先在「股票筛选」Tab 执行筛选并加入监控列表", pd.DataFrame()
            status, df = run_winrate_analysis(monitor_df, int(years), int(horizon), progress=progress)
            return status, df if df is not None else pd.DataFrame()

        btn_winrate.click(
            fn=do_winrate,
            inputs=[monitoring_stocks, wr_years, wr_horizon],
            outputs=[wr_status, wr_table],
        )

    # ════════════════════════════════════════════════════════════════════
    # Tab 4: K 线图
    # ════════════════════════════════════════════════════════════════════
    with gr.Tab("📉 K线图"):
        gr.Markdown("### 股票 K 线图\n输入股票代码查看近 20 个交易日日K线图。")
        with gr.Row():
            kline_input = gr.Textbox(label="股票代码", placeholder="如: 000529.SZ", scale=2)
            btn_kline = gr.Button("📉 查看K线", variant="primary", size="lg")

        kline_plot = gr.Plot(label="K 线图")

        btn_kline.click(
            fn=build_kline_chart,
            inputs=[kline_input],
            outputs=[kline_plot],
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
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
