# -*- coding: utf-8 -*-
"""
Stock Analysis Platform — Gradio UI Layer
==========================================
This file contains ONLY Gradio UI definitions and event bindings.
All business logic lives in the services/ layer.

Layout: 5-tab workflow
    Step 1: 股票筛选 (Screening)
    Step 2: 胜率分析 (Win-rate Analysis + AI Deep Analysis)
    Step 3: K线预测 (K-line Prediction + Save)
    Step 4: 回测 (Backtesting + AI Optimization)
    Branch: 实时分析 (Real-time Quotes)
"""

import gradio as gr
import pandas as pd
import numpy as np
from datetime import datetime
import logging
import json
import os

from services import core_logic
from services import realtime_service
from services import winrate_service
from services import kline_service
from services import ai_service
from services import backtest_service
from database import db_manager

# ═══════════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════════

SCREEN_CACHE_FILE = "screen_cache.json"

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_screen_cache():
    if os.path.exists(SCREEN_CACHE_FILE):
        try:
            with open(SCREEN_CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_screen_cache(data):
    try:
        with open(SCREEN_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f)
    except Exception:
        pass


# Dynamic default for MA20 multiplier based on market regime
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

logger.info(f"UI init: CSI300 20d={csi_change}, default MA20 multiplier={default_ma20_multiplier}")


# ═══════════════════════════════════════════════════════════════════════════════
# Helper: Pipeline breadcrumb
# ═══════════════════════════════════════════════════════════════════════════════

def make_breadcrumb(
    screen_count=None,
    winrate_top3=None,
    kline_stock=None,
    current_step=1,
):
    """Generate a pipeline progress breadcrumb string."""
    steps = []

    # Step 1
    if screen_count is not None and current_step > 1:
        steps.append(f"✅ 筛选: {screen_count}只")
    elif current_step == 1:
        steps.append("🔵 **筛选**")
    else:
        steps.append("⬜ 筛选")

    # Step 2
    if winrate_top3 and current_step > 2:
        steps.append(f"✅ 胜率: {winrate_top3}")
    elif current_step == 2:
        steps.append("🔵 **胜率分析**")
    else:
        steps.append("⬜ 胜率分析")

    # Step 3
    if kline_stock and current_step > 3:
        steps.append(f"✅ 预测: {kline_stock}")
    elif current_step == 3:
        steps.append("🔵 **K线预测**")
    else:
        steps.append("⬜ K线预测")

    # Step 4
    if current_step == 4:
        steps.append("🔵 **回测**")
    else:
        steps.append("⬜ 回测")

    return " → ".join(steps)


# ═══════════════════════════════════════════════════════════════════════════════
# Gradio UI
# ═══════════════════════════════════════════════════════════════════════════════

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
.breadcrumb {
    padding: 8px 16px;
    background: rgba(59, 130, 246, 0.1);
    border-radius: 8px;
    border-left: 4px solid #3b82f6;
    margin-bottom: 16px;
    font-size: 14px;
}
"""

with gr.Blocks(title="📊 股票分析平台") as demo:

    # ── Shared State ────────────────────────────────────────────────────────
    monitoring_stocks = gr.State(value=None)      # Screening result DataFrame
    screening_result = gr.State(value=None)        # Raw screening result
    latest_sim_df = gr.State(value=None)           # Latest simulated K-line data

    gr.Markdown(
        "# 📊 股票分析平台\n"
        "**Pipeline**: 筛选 → 胜率分析 → K线预测 → 回测 &nbsp;&nbsp;|&nbsp;&nbsp; "
        "📡 实时分析（独立分支）"
    )

    # ════════════════════════════════════════════════════════════════════════
    # Tab 1: 股票筛选 (Step 1)
    # ════════════════════════════════════════════════════════════════════════
    with gr.Tab("① 📊 股票筛选"):
        gr.Markdown(
            f"<div class='breadcrumb'>{make_breadcrumb(current_step=1)}</div>",
            elem_classes="breadcrumb",
        )
        screen_cache = load_screen_cache()
        gr.Markdown("### 参数设置\n调整分位数阈值与换手率门槛，点击「开始筛选」。")
        with gr.Row():
            with gr.Column(scale=1):
                mv_slider = gr.Slider(
                    5, 80, value=screen_cache.get("mv", 20),
                    step=1, label="市值分位数 (%)",
                )
                pe_slider = gr.Slider(
                    5, 80, value=screen_cache.get("pe", 25),
                    step=1, label="估值分位数 (PE*PB) (%)",
                )
            with gr.Column(scale=1):
                pb_slider = gr.Slider(
                    5, 80, value=screen_cache.get("pb", 25),
                    step=1, label="质量分位数 (ROE) (%)",
                )
                pct_slider = gr.Slider(
                    5, 80, value=screen_cache.get("pct", 20),
                    step=1, label="90日动量分位数 (%)",
                )
                ma20_override_slider = gr.Slider(
                    0.85, 1.00,
                    value=screen_cache.get("ma20", default_ma20_multiplier),
                    step=0.01,
                    label="MA20入场阈值系数 (0.85=宽松/1.00=严格右侧)",
                )
            with gr.Column(scale=1):
                btn_screen = gr.Button("🚀 开始筛选", variant="primary", size="lg")
                btn_clear_cache = gr.Button("🧹 清除当日结果", variant="secondary")
                gr.Markdown("💡 *换手率筛选：自动取前50%（按中位数过滤）*")

        screen_status = gr.Textbox(label="状态", interactive=False, elem_classes="status-box")
        screen_warning = gr.Markdown(visible=False)
        screen_table = gr.Dataframe(label="筛选结果", interactive=False, wrap=True)
        btn_monitor = gr.Button(
            "📡 加入监控列表（供后续步骤使用）", variant="secondary"
        )
        monitor_msg = gr.Textbox(label="", interactive=False, visible=False)

        def do_screen(mv, pe, pb, pct, ma20_override):
            save_screen_cache({
                "mv": mv, "pe": pe, "pb": pb, "pct": pct, "ma20": ma20_override,
            })
            status, df = core_logic.run_stock_selection(mv, pe, pb, pct, ma20_override)
            if isinstance(status, dict) and status.get("type") == "bottleneck_warning":
                warning_msg = status.get("warning_msg", "")
                if not warning_msg:
                    warning_msg = (
                        f"⚠️ 筛选结果不足 {core_logic.MIN_OUTPUT_CANDIDATES} 只"
                        f"（当前: {status['final_count']} 只）。\n\n"
                        f"最大收缩发生在阶段：{status['bottleneck_stage_name']}"
                        f"（排除了 {status['bottleneck_excluded']} 只）。\n\n"
                        f"建议：{status['suggested_relaxation_action']}"
                    )
                return (
                    "⚠️ 筛选结果极少，触发预警机制",
                    gr.update(value=warning_msg, visible=True),
                    df if df is not None else pd.DataFrame(),
                    df,
                )
            else:
                return (
                    status,
                    gr.update(visible=False),
                    df if df is not None else pd.DataFrame(),
                    df,
                )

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
            return result_df, gr.update(
                value=f"✅ 已将 {count} 只股票加入监控列表", visible=True
            )

        btn_monitor.click(
            fn=add_to_monitor,
            inputs=[screening_result],
            outputs=[monitoring_stocks, monitor_msg],
        )

    # ════════════════════════════════════════════════════════════════════════
    # Tab 2: 胜率分析 (Step 2)
    # ════════════════════════════════════════════════════════════════════════
    with gr.Tab("② 📈 胜率分析"):
        gr.Markdown(
            "### 10 交易日胜率分析\n"
            "基于监控列表中的候选股票，拉取近 N 年前复权日线数据，\n"
            "计算每只股票「未来 10 个交易日收益 > 0」的概率。\n\n"
            "⚠️ **Survivorship Bias Notice**: Win rates are calculated on currently "
            "active stocks that pass today's filters. Reported win rates are likely "
            "overstated. Use for relative comparison only."
        )
        with gr.Row():
            wr_years = gr.Slider(1, 5, value=3, step=1, label="回溯年数")
            wr_horizon = gr.Slider(5, 30, value=10, step=1, label="胜率窗口（交易日）")
            btn_winrate = gr.Button("🧮 开始计算胜率", variant="primary", size="lg")

        wr_status = gr.Textbox(label="状态", interactive=False, elem_classes="status-box")
        wr_table = gr.Dataframe(
            label="胜率分析结果（按胜率降序）", interactive=False, wrap=True
        )
        wr_sector_warning = gr.Markdown(visible=False)

        def do_winrate(monitor_df, years, horizon, progress=gr.Progress(track_tqdm=True)):
            if monitor_df is None or (isinstance(monitor_df, pd.DataFrame) and monitor_df.empty):
                return (
                    "⚠️ 没有候选股票，请先在 Step 1 执行筛选并加入监控列表",
                    pd.DataFrame(),
                    gr.update(choices=[]),
                    gr.update(visible=False),
                )

            def progress_cb(value, desc):
                progress(value, desc=desc)

            status, df = winrate_service.run_winrate_analysis(
                monitor_df, int(years), int(horizon), progress_callback=progress_cb
            )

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
                        sector_warning_text = (
                            f"**行业集中度概览：**\n"
                            + ", ".join([f"{k}({v})" for k, v in counts.items()])
                        )
                        if top_pct > 30:
                            sector_warning_text += (
                                f"\n\n**⚠️ 行业集中度警告：** {top_sector} "
                                f"占候选股票 {top_pct:.1f}%，建议人工核查。"
                            )
                        visible = True

            return (
                status,
                df if df is not None else pd.DataFrame(),
                gr.update(choices=choices),
                gr.update(value=sector_warning_text, visible=visible),
            )

        # AI Deep Analysis — nested inside Step 2
        with gr.Accordion("🤖 AI 深度分析 (LM Studio / OpenRouter)", open=False):
            btn_ai_analysis = gr.Button("🧠 开始 AI 分析", variant="primary")
            ai_prompt_text = gr.Textbox(
                label="发送给 AI 的 Prompt (英文)", lines=6,
                interactive=False, visible=False,
            )
            ai_response_stage1_md = gr.Markdown(label="🔍 阶段一：基本面独立评估")
            ai_response_stage2_md = gr.Markdown(label="📊 阶段二：统计验证与综合排名")
            btn_copy_ai = gr.Button("📋 一键复制", size="sm")

            btn_copy_ai.click(
                fn=None,
                inputs=[ai_response_stage1_md, ai_response_stage2_md],
                js="(text1, text2) => { navigator.clipboard.writeText((text1 || '') + '\\n\\n---\\n\\n' + (text2 || '')); }",
            )

        def do_ai_analysis_wrapper(df, monitor_df, progress=gr.Progress()):
            def progress_cb(value, desc):
                progress(value, desc=desc)

            gen = ai_service.do_ai_analysis(df, monitor_df, progress_callback=progress_cb)
            for prompt_text, stage1, stage2 in gen:
                yield prompt_text, stage1, stage2

        btn_ai_analysis.click(
            fn=do_ai_analysis_wrapper,
            inputs=[wr_table, monitoring_stocks],
            outputs=[ai_prompt_text, ai_response_stage1_md, ai_response_stage2_md],
        )

    # ════════════════════════════════════════════════════════════════════════
    # Tab 3: K线预测 (Step 3)
    # ════════════════════════════════════════════════════════════════════════
    with gr.Tab("③ 📉 K线预测"):
        gr.Markdown(
            "### 股票 K 线图与历史校准模拟预测\n"
            "选择候选股票，可选通过 AI 获取方向偏置因子，再绘制基于历史统计校准的模拟趋势 K 线图。\n\n"
            "💡 *K 线形态由最近 60 天历史统计特征生成，方向偏置可叠加 AI 判断。"
            "这不是确定性预测，而是统计风格更贴近该股票历史行为的模拟结果。*"
        )
        with gr.Row():
            kline_input = gr.Dropdown(
                label="选择候选股票 (需先执行胜率分析)", choices=[], scale=2
            )
            btn_extract_factors = gr.Button(
                "🧠 1. AI 提取方向因子 (可选)", variant="secondary", size="lg"
            )
            btn_kline = gr.Button(
                "📉 2. 绘制历史校准预测K线图", variant="primary", size="lg"
            )

        ai_factor_md = gr.Markdown(
            "等待 AI 提取...", label="AI 因子分析结果", elem_classes="status-box"
        )
        ai_factors_state = gr.State(value={})
        kline_plot = gr.Plot(label="K 线图与预测", container=False)
        kline_calibration_summary = gr.Markdown("", visible=True)
        with gr.Accordion("🔬 模型校准详情 (进阶)", open=False):
            kline_calibration_detail = gr.Markdown("")

        # Save prediction section
        with gr.Row():
            btn_save_prediction = gr.Button(
                "💾 保存当前预测结果", variant="secondary", size="lg"
            )
            save_prediction_msg = gr.Textbox(
                label="保存状态", interactive=False, elem_classes="status-box"
            )

        def do_build_kline(stock_str, wr_df, ai_factors):
            fig, summary, detail, sim_df = kline_service.build_kline_chart(
                stock_str, wr_df, ai_factors
            )
            return fig, summary, detail, sim_df

        def do_save_prediction(sim_df):
            if sim_df is None:
                return "⚠️ 没有预测数据可保存，请先生成K线预测"
            success, msg = kline_service.save_prediction(sim_df)
            return msg

        def do_extract_factors_wrapper(stock_str, wr_df, monitor_df, progress=gr.Progress()):
            def progress_cb(value, desc):
                progress(value, desc=desc)

            gen = ai_service.extract_ai_factors(
                stock_str, wr_df, monitor_df, progress_callback=progress_cb
            )
            for display_text, factors in gen:
                yield display_text, factors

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
            如果用户点击了「AI 提取方向因子」，AI 给出的 drift 会以 30% 权重混入历史 drift
            （截断至 ±1.5σ 范围内），但 **波动率始终由历史数据决定**，确保 K 线形态不失真。

            **A 股交易规则约束：**
            - **涨跌停板限制**：主板 ±10%，创业板/科创板 ±20%，北交所 ±30%
            - 每根模拟 K 线的 open/high/low/close 均严格受限于当日涨跌停板

            ⚠️ **重要提示**：这是基于历史统计特征的蒙特卡洛模拟，不是价格预测。
            过往统计模式不保证未来重现。模拟目的是让预测 K 线在视觉与统计风格上更贴近
            该股票的真实日 K 形态，仅供参考。
            """)

    # ════════════════════════════════════════════════════════════════════════
    # Tab 4: 回测 (Step 4)
    # ════════════════════════════════════════════════════════════════════════
    with gr.Tab("④ 🔄 回测"):
        gr.Markdown(
            "### K线预测回测\n"
            "选择已保存的预测结果，与实际K线走势对比，计算偏差指标。\n"
            "AI 将分析偏差来源并给出算法参数优化建议。"
        )

        with gr.Row():
            btn_refresh_predictions = gr.Button(
                "🔄 刷新预测列表", variant="secondary"
            )
            backtest_prediction_select = gr.Dropdown(
                label="选择预测记录", choices=[], scale=3
            )
            btn_run_backtest = gr.Button(
                "📊 执行回测", variant="primary", size="lg"
            )

        backtest_status = gr.Textbox(
            label="回测状态", interactive=False, elem_classes="status-box"
        )
        backtest_plot = gr.Plot(label="回测对比图", container=False)
        backtest_metrics_md = gr.Markdown("")

        # AI optimization analysis
        with gr.Accordion("🧠 AI 偏差分析与优化建议", open=True):
            btn_ai_backtest = gr.Button(
                "🧠 AI 分析偏差并给出优化建议", variant="primary"
            )
            ai_backtest_md = gr.Markdown("")

            gr.Markdown("### 基于偏差自动修正预测")
            with gr.Row():
                btn_ai_correct = gr.Button("🎯 AI 动态修正预测 (生成新图表)", variant="secondary")
                btn_save_corrected = gr.Button("💾 保存修正预测", variant="secondary")

            ai_correct_md = gr.Markdown("")
            save_corrected_msg = gr.Textbox(label="保存状态", interactive=False, visible=False)
            corrected_plot = gr.Plot(label="自动修正后的新预测线路图", visible=False)

        # State to hold backtest result for AI analysis
        backtest_result_state = gr.State(value=None)
        corrected_sim_df_state = gr.State(value=None)

        def do_refresh_predictions():
            predictions = db_manager.get_kline_predictions()
            choices = []
            for p in predictions:
                label = (
                    f"{p['stock_name']} ({p['ts_code']}) | "
                    f"{p['prediction_date']} v{p['version']}"
                )
                choices.append(label)
            return gr.update(choices=choices)

        def do_run_backtest(prediction_label):
            if not prediction_label:
                return (
                    "⚠️ 请先选择一条预测记录",
                    None, "", None,
                )

            # Parse prediction_id from label
            # Label format: "name (ts_code) | date vN"
            import re
            predictions = db_manager.get_kline_predictions()
            prediction_id = None
            for p in predictions:
                label = (
                    f"{p['stock_name']} ({p['ts_code']}) | "
                    f"{p['prediction_date']} v{p['version']}"
                )
                if label == prediction_label:
                    prediction_id = p['id']
                    break

            if prediction_id is None:
                return "⚠️ 无法匹配预测记录", None, "", None

            success, status_msg, result = backtest_service.run_backtest(prediction_id)

            if not success:
                return status_msg, None, "", None

            metrics_md = backtest_service.format_metrics_summary(result['metrics'])

            return (
                status_msg,
                result['fig'],
                metrics_md,
                result,
            )

        def do_ai_backtest_analysis(result, progress=gr.Progress()):
            if result is None:
                yield "⚠️ 请先执行回测"
                return

            def progress_cb(value, desc):
                progress(value, desc=desc)

            gen = ai_service.analyze_backtest_deviations(
                ts_code=result['ts_code'],
                stock_name=result['stock_name'],
                calibration_params=result['calibration_params'],
                deviation_metrics=result['metrics'],
                daily_comparison=result['daily_comparison'],
                progress_callback=progress_cb,
            )
            for display_text in gen:
                yield display_text

        def do_ai_correct_prediction(result, progress=gr.Progress()):
            if result is None:
                yield "⚠️ 请先执行回测", gr.update(visible=False), None
                return

            def progress_cb(value, desc):
                progress(value, desc=desc)

            ts_code = result['ts_code']
            stock_name = result['stock_name']

            gen = ai_service.extract_corrected_ai_factors(
                ts_code=ts_code,
                stock_name=stock_name,
                calibration_params=result['calibration_params'],
                deviation_metrics=result['metrics'],
                daily_comparison=result['daily_comparison'],
                progress_callback=progress_cb,
            )

            factors = {}
            for display_text, f in gen:
                factors = f
                yield display_text, gr.update(visible=False), None

            if not factors:
                yield display_text + "\n\n⚠️ 未能成功提取修正因子，使用历史统计模型绘制。", gr.update(visible=False), None

            fig, _, _, sim_df = kline_service.build_kline_chart(
                ts_code, pd.DataFrame(), ai_factors=factors
            )

            if fig:
                yield display_text + "\n\n✅ 修正图表已生成完毕！你可以点击保存到回测记录。", gr.update(value=fig, visible=True), sim_df
            else:
                yield display_text + "\n\n❌ 图表生成失败。", gr.update(visible=False), None

        def do_save_corrected_prediction(sim_df):
            if sim_df is None:
                return gr.update(value="⚠️ 没有可保存的修正预测数据，请先生成图表。", visible=True)
            success, msg = kline_service.save_prediction(sim_df)
            return gr.update(value=msg, visible=True)

        btn_refresh_predictions.click(
            fn=do_refresh_predictions,
            inputs=[],
            outputs=[backtest_prediction_select],
        )

        btn_run_backtest.click(
            fn=do_run_backtest,
            inputs=[backtest_prediction_select],
            outputs=[
                backtest_status, backtest_plot,
                backtest_metrics_md, backtest_result_state,
            ],
        )

        btn_ai_backtest.click(
            fn=do_ai_backtest_analysis,
            inputs=[backtest_result_state],
            outputs=[ai_backtest_md],
        )

        btn_ai_correct.click(
            fn=do_ai_correct_prediction,
            inputs=[backtest_result_state],
            outputs=[ai_correct_md, corrected_plot, corrected_sim_df_state],
        )

        btn_save_corrected.click(
            fn=do_save_corrected_prediction,
            inputs=[corrected_sim_df_state],
            outputs=[save_corrected_msg],
        )

    # ════════════════════════════════════════════════════════════════════════
    # Tab 5: 实时分析 (Branch)
    # ════════════════════════════════════════════════════════════════════════
    with gr.Tab("📡 实时分析"):
        gr.Markdown(
            "### 监控股票实时行情\n"
            "数据来源：新浪财经，点击「刷新行情」获取最新数据。\n\n"
            "💡 此功能独立于主分析流程，可随时使用。"
        )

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

            if (
                monitor_df is not None
                and isinstance(monitor_df, pd.DataFrame)
                and not monitor_df.empty
            ):
                if 'ts_code' in monitor_df.columns:
                    ts_codes.extend(monitor_df['ts_code'].tolist())
                elif '市场代码' in monitor_df.columns:
                    ts_codes.extend(monitor_df['市场代码'].tolist())

            if manual_codes and manual_codes.strip():
                extras = [c.strip() for c in manual_codes.split(',') if c.strip()]
                ts_codes.extend(extras)

            ts_codes = list(dict.fromkeys(ts_codes))

            if not ts_codes:
                return (
                    "⚠️ 无监控股票，请先在 Step 1 加入监控列表，或手动输入代码",
                    pd.DataFrame(),
                )

            df = realtime_service.get_realtime_quotes(ts_codes)
            if df.empty:
                return "⚠️ 未获取到实时数据，请检查网络或股票代码", pd.DataFrame()

            if '涨跌幅%' in df.columns:
                numeric_pct = pd.to_numeric(df['涨跌幅%'], errors='coerce')
                max_idx = numeric_pct.idxmax()
                min_idx = numeric_pct.idxmin()
                summary = (
                    f"✅ 获取 {len(df)} 只股票实时数据 | "
                    f"🔴 涨幅最大: {df.loc[max_idx, '股票名称']} "
                    f"({numeric_pct.loc[max_idx]:+.2f}%) | "
                    f"🟢 跌幅最大: {df.loc[min_idx, '股票名称']} "
                    f"({numeric_pct.loc[min_idx]:+.2f}%)"
                )
            else:
                summary = f"✅ 获取 {len(df)} 只股票实时数据"

            return summary, df

        btn_refresh.click(
            fn=do_refresh,
            inputs=[monitoring_stocks, manual_code_input],
            outputs=[rt_status, rt_table],
        )

    # ════════════════════════════════════════════════════════════════════════
    # Event Bindings (cross-tab, placed here to resolve forward references)
    # ════════════════════════════════════════════════════════════════════════
    btn_winrate.click(
        fn=do_winrate,
        inputs=[monitoring_stocks, wr_years, wr_horizon],
        outputs=[wr_status, wr_table, kline_input, wr_sector_warning],
    )
    btn_kline.click(
        fn=do_build_kline,
        inputs=[kline_input, wr_table, ai_factors_state],
        outputs=[kline_plot, kline_calibration_summary, kline_calibration_detail, latest_sim_df],
    )
    btn_extract_factors.click(
        fn=do_extract_factors_wrapper,
        inputs=[kline_input, wr_table, monitoring_stocks],
        outputs=[ai_factor_md, ai_factors_state],
    )
    btn_save_prediction.click(
        fn=do_save_prediction,
        inputs=[latest_sim_df],
        outputs=[save_prediction_msg],
    )

    # ════════════════════════════════════════════════════════════════════════
    # Startup: Load today's cache
    # ════════════════════════════════════════════════════════════════════════

    def load_today_cache():
        """Auto-load today's cached screening results on page load."""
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
                'netprofit_yoy_t1': '净利润增速(上期)',
            }
            df = df.rename(columns=rename_map)
            if '10日胜率' in df.columns:
                df['10日胜率'] = df['10日胜率'].apply(
                    lambda x: f"{x:.4f}" if pd.notna(x) else ""
                )

            msg = f"✅ 已自动加载 {latest_trade_date} 的 {len(df)} 只候选股票"
            return df, df, df, msg, gr.update(value=msg, visible=True)

        return None, None, None, "", gr.update(visible=False)

    demo.load(
        fn=load_today_cache,
        inputs=[],
        outputs=[screening_result, monitoring_stocks, screen_table, screen_status, monitor_msg],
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
        ),
    )
