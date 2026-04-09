# -*- coding: utf-8 -*-
"""
AI service: dual-backend support for LM Studio and OpenRouter.
Extracted from web_app.py for separation of concerns.

Provides:
- Streaming chat completions (unified interface)
- Stage 1 & 2 AI analysis (stock fundamentals + statistical reconciliation)
- AI factor extraction for K-line prediction
- AI backtest deviation analysis with optimization suggestions
"""

import json
import logging
import os
from typing import Generator, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from win_rate import compute_analysis_scores

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Unified AI Backend
# ═══════════════════════════════════════════════════════════════════════════════

def _get_ai_config() -> dict:
    """
    Load AI backend configuration from environment variables.

    Env vars:
        AI_BACKEND: 'lmstudio' or 'openrouter' (default: 'lmstudio')
        LM_STUDIO_BASE_URL: Base URL for LM Studio (default: 'http://localhost:1234')
        LM_STUDIO_MODEL: Model name for LM Studio
        OPENROUTER_API_KEY: API key for OpenRouter
        OPENROUTER_MODEL: Model name for OpenRouter (e.g., 'anthropic/claude-3.5-sonnet')
        OPENROUTER_BASE_URL: Base URL for OpenRouter (default: 'https://openrouter.ai/api')
    """
    load_dotenv()
    backend = os.getenv("AI_BACKEND", "lmstudio").strip().lower()

    if backend == "openrouter":
        return {
            'backend': 'openrouter',
            'base_url': os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api").rstrip('/'),
            'model': os.getenv("OPENROUTER_MODEL", ""),
            'api_key': os.getenv("OPENROUTER_API_KEY", ""),
        }
    else:
        return {
            'backend': 'lmstudio',
            'base_url': os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234").rstrip('/'),
            'model': os.getenv("LM_STUDIO_MODEL", ""),
            'api_key': None,
        }


def stream_chat_completion(
    messages: list[dict],
    temperature: float = 0.3,
    timeout: int = 120,
) -> Generator[str, None, str]:
    """
    Stream chat completion from configured AI backend.
    Yields content chunks as they arrive.
    Returns the full accumulated response text.

    Usage:
        gen = stream_chat_completion(messages)
        full_text = ""
        for chunk in gen:
            full_text += chunk
            # update UI with full_text
    """
    config = _get_ai_config()

    headers = {"Content-Type": "application/json"}
    if config['api_key']:
        headers["Authorization"] = f"Bearer {config['api_key']}"

    payload = {
        "model": config['model'],
        "messages": messages,
        "stream": True,
        "temperature": temperature,
    }

    url = f"{config['base_url']}/v1/chat/completions"
    full_response = ""

    try:
        with requests.post(url, json=payload, headers=headers, stream=True, timeout=timeout) as r:
            if not r.ok:
                error_text = r.text
                logger.error(f"AI backend error ({config['backend']}): {r.status_code} - {error_text}")
                raise RuntimeError(f"AI 报错 (状态码 {r.status_code}): {error_text}")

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
                            yield content
                    except json.JSONDecodeError:
                        continue

    except requests.exceptions.RequestException as e:
        logger.error(f"AI connection error ({config['backend']}): {e}", exc_info=True)
        raise RuntimeError(f"连接 AI 失败 ({config['backend']}): {str(e)}")

    return full_response


def _format_thinking_blocks(text: str) -> str:
    """Format <think>...</think> blocks for display."""
    display = text
    if "<think>" in display:
        display = display.replace("<think>", "```text\n💭 思考过程:\n")
        if "</think>" in display:
            display = display.replace("</think>", "\n```\n\n---\n\n")
        else:
            display += "\n```"
    return display


# ═══════════════════════════════════════════════════════════════════════════════
# AI Deep Analysis (Stage 1 & 2)
# ═══════════════════════════════════════════════════════════════════════════════

def do_ai_analysis(
    wr_df: pd.DataFrame,
    monitor_df: pd.DataFrame,
    progress_callback=None,
) -> Generator[Tuple[str, str, str], None, None]:
    """
    Two-stage AI analysis: fundamental review → statistical reconciliation.

    Yields: (prompt_text, stage1_display, stage2_display)
    """
    def _progress(value, desc):
        if progress_callback:
            progress_callback(value, desc)

    _progress(0, "准备分析数据...")
    if wr_df is None or (isinstance(wr_df, pd.DataFrame) and wr_df.empty):
        yield "⚠️ No data to analyze.", "⚠️ 没有数据可分析，请先计算胜率。", ""
        return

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
    for i, row in wr_df.iterrows():
        code = row.get('股票代码')
        name = row.get('股票名称')

        win_rate_val = pd.to_numeric(
            str(row.get('10日胜率')).replace('%', '').replace('N/A', 'NaN'),
            errors='coerce',
        )
        avg_ret_val = pd.to_numeric(
            str(row.get('平均收益')).replace('%', '').replace('N/A', 'NaN'),
            errors='coerce',
        )
        std_dev_val = pd.to_numeric(
            str(row.get('收益标准差')).replace('%', '').replace('N/A', 'NaN'),
            errors='coerce',
        )
        max_dd_val = pd.to_numeric(
            str(row.get('60日最大回撤')).replace('%', '').replace('N/A', 'NaN'),
            errors='coerce',
        )
        sample_count_val = pd.to_numeric(
            str(row.get('样本数')).replace(',', ''),
            errors='coerce',
        )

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
                except Exception:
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
                if pd.isna(val):
                    return float('nan')
                if isinstance(val, str):
                    val = val.replace('%', '').strip()
                return pd.to_numeric(val, errors='coerce')

            t0_val = (
                m_row.get('净利润增速(近期)')
                if '净利润增速(近期)' in m_row
                else m_row.get('netprofit_yoy_t0')
            )
            t1_val = (
                m_row.get('净利润增速(上期)')
                if '净利润增速(上期)' in m_row
                else m_row.get('netprofit_yoy_t1')
            )

            rec['netprofit_yoy_t0'] = _parse_pct(t0_val)
            rec['netprofit_yoy_t1'] = _parse_pct(t1_val)

            rec['ma20'] = row.get('MA20', 'N/A')
            rec['ma60'] = row.get('MA60', 'N/A')
            rec['ma20_above_ma60'] = row.get('MA20>MA60', 'N/A')
            rec['close_above_ma60'] = row.get('收盘>MA60', 'N/A')
            rec['dist_to_250d_high'] = row.get('距250日高点', 'N/A')

        records.append(rec)

    candidates_df = pd.DataFrame(records)

    # Pre-compute scores
    scored_df = compute_analysis_scores(candidates_df)

    logger.info("============== Stage 1 & 2 Python Pre-Calculation ==============")
    for idx, r in scored_df.iterrows():
        logger.info(f"[{r['name']}] Composite: {r['composite_score']} | Win Rate: {r['win_rate']}")

    # Split ranked vs excluded
    mask_excluded = (
        scored_df['excluded_negative_return']
        | scored_df['excluded_low_winrate']
        | (scored_df['data_complete'] == False)
    )

    excluded_df = scored_df[mask_excluded].copy()
    ranked_df = scored_df[~mask_excluded].copy()

    if ranked_df.empty:
        logger.info("Pre-filter cleared all stocks. Bypassing filter.")
        ranked_df = scored_df.copy()
        excluded_df = pd.DataFrame()

    def get_reason(r):
        if not r['data_complete']:
            return "Missing Data"
        if r['excluded_negative_return']:
            return "Negative Avg Return"
        if r['excluded_low_winrate']:
            return "Low Win Rate (< 50%)"
        return "Unknown"

    if not excluded_df.empty:
        excluded_df['exclusion_reason'] = excluded_df.apply(get_reason, axis=1)

    ranked_df['final_rank'] = range(1, len(ranked_df) + 1)

    # ── Stage 1 prompt ──
    _progress(0.1, "生成阶段一分析提示词 (Prompt)...")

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

    STAGE1_EXCLUDED_FIELDS = [
        'win_rate', 'independent_samples', 'ci_low', 'ci_high', 'avg_return', 'std_dev',
    ]
    first_stock = True

    for i, row in ranked_df.iterrows():
        if first_stock:
            stage1_data_block = {k: v for k, v in row.to_dict().items() if k not in STAGE1_EXCLUDED_FIELDS}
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

    # ── Stage 1 streaming ──
    _progress(0.2, "连接 AI 模型 (阶段一)...")
    yield stage1_prompt, "⏳ 正在唤起大模型，进行基本面独立评估...", ""

    stage1_analysis = ""
    display_text1 = ""
    try:
        _progress(0.3, "等待模型推理响应 (阶段一)...")
        for chunk in stream_chat_completion(
            [{"role": "user", "content": stage1_prompt}],
            temperature=0.3,
            timeout=120,
        ):
            stage1_analysis += chunk
            display_text1 = _format_thinking_blocks(stage1_analysis)
            yield stage1_prompt, display_text1, ""
    except RuntimeError as e:
        yield stage1_prompt, f"❌ {str(e)}", ""
        return

    # ── Stage 2 prompt ──
    _progress(0.6, "生成阶段二分析提示词 (Prompt)...")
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
        stage2_prompt += (
            f"  Components: win_adj={win_adj if pd.isna(win_adj) else f'{win_adj:.4f}'}×0.5, "
            f"drawdown_score={dd_score if pd.isna(dd_score) else f'{dd_score:.4f}'}×0.3, "
            f"risk_adj_return={risk_adj if pd.isna(risk_adj) else f'{risk_adj:.4f}'}×0.2\n"
        )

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

    # ── Stage 2 streaming ──
    _progress(0.7, "连接 AI 模型 (阶段二)...")
    yield stage1_prompt, display_text1, "⏳ 正在唤起大模型，进行阶段二统计验证与综合排名..."

    display_text2 = ""
    try:
        _progress(0.8, "等待模型推理响应 (阶段二)...")
        stage2_analysis = ""
        for chunk in stream_chat_completion(
            [{"role": "user", "content": stage2_prompt}],
            temperature=0.3,
            timeout=120,
        ):
            stage2_analysis += chunk
            display_text2 = _format_thinking_blocks(stage2_analysis)
            yield stage1_prompt, display_text1, display_text2

        _progress(1.0, "✅ AI 深度分析完成！")
    except RuntimeError as e:
        yield stage1_prompt, display_text1, f"❌ {str(e)}"
        return


# ═══════════════════════════════════════════════════════════════════════════════
# AI Factor Extraction (for K-line prediction)
# ═══════════════════════════════════════════════════════════════════════════════

def extract_ai_factors(
    stock_str: str,
    wr_df: pd.DataFrame,
    monitor_df: pd.DataFrame,
    progress_callback=None,
) -> Generator[Tuple[str, dict], None, None]:
    """
    Extract drift and volatility factors via AI for K-line prediction.
    Yields: (display_text, factors_dict)
    """
    import re

    def _progress(value, desc):
        if progress_callback:
            progress_callback(value, desc)

    if not stock_str or not isinstance(stock_str, str) or not stock_str.strip():
        logger.warning("AI factor extraction failed: no stock code")
        yield "⚠️ 请先选择股票。", {}
        return

    m = re.search(r'\((.*?)\)', stock_str)
    if m:
        ts_code = m.group(1).strip()
    else:
        ts_code = stock_str.strip()

    logger.info(f"========== AI trend factor extraction: {ts_code} ==========")

    prompt = (
        f"You are a quantitative stock analyst. Analyze the following data for {ts_code} "
        "and extract two numerical factors for a Monte Carlo simulation: "
        "'drift' (the expected daily return, typically between -0.015 and 0.015) "
        "and 'volatility' (the daily standard deviation, typically between 0.015 and 0.050).\n"
    )

    if wr_df is not None and not wr_df.empty:
        row = wr_df[wr_df['股票代码'] == ts_code]
        if not row.empty:
            prompt += "10-day Win Rate Statistics: \n"
            for col in row.columns:
                prompt += f"- {col}: {row.iloc[0][col]}\n"

    prompt += (
        "\nProvide a brief reasoning in Chinese, and conclude your response "
        "exclusively with a JSON block in the following format:\n"
        '```json\n{\n  "drift": 0.005,\n  "volatility": 0.025\n}\n```\n'
    )

    _progress(0.1, "正在组装提词，准备唤起 AI 模型...")
    yield "⏳ 正在唤起大模型分析走势并提取因子...", {}

    try:
        full_response = ""
        for chunk in stream_chat_completion(
            [{"role": "user", "content": prompt}],
            temperature=0.2,
            timeout=90,
        ):
            full_response += chunk
            display_text = _format_thinking_blocks(full_response)
            _progress(0.6, "模型正在吐出 Token 中...")
            yield display_text, {}

        # Extract JSON from response
        _progress(0.9, "匹配 JSON 输出...")
        json_match = re.search(r'```json\s*(\{.*?\})\s*```', full_response, re.DOTALL)
        if json_match:
            try:
                factors = json.loads(json_match.group(1))
                _progress(1.0, "✅ 因子分析与提取成功")
                logger.info(f"[{ts_code}] AI factor extraction success: {factors}")
                yield (
                    full_response
                    + f"\n\n✅ 因子提取成功: Drift={factors.get('drift')}, "
                    f"Volatility={factors.get('volatility')}"
                ), factors
                return
            except Exception as e:
                logger.warning(f"[{ts_code}] AI JSON parse error: {e}")

        logger.warning(f"[{ts_code}] Could not extract JSON from model response")
        yield (
            full_response
            + "\n\n⚠️ 无法解析标准格式的 JSON 参数，将回退到默认的统计参数进行绘制。"
        ), {}

    except RuntimeError as e:
        yield f"❌ {str(e)}", {}


# ═══════════════════════════════════════════════════════════════════════════════
# AI Backtest Analysis — Deviation Analysis & Optimization Suggestions
# ═══════════════════════════════════════════════════════════════════════════════

def analyze_backtest_deviations(
    ts_code: str,
    stock_name: str,
    calibration_params: dict,
    deviation_metrics: dict,
    daily_comparison: list[dict],
    progress_callback=None,
) -> Generator[str, None, None]:
    """
    Call AI to analyze backtest deviations and suggest parameter optimizations.

    Args:
        ts_code: Stock code
        stock_name: Stock name
        calibration_params: The calibration parameters used at prediction time
        deviation_metrics: Dict with direction_accuracy, avg_price_deviation, etc.
        daily_comparison: List of dicts with per-day predicted vs actual data

    Yields: display text chunks
    """
    def _progress(value, desc):
        if progress_callback:
            progress_callback(value, desc)

    prompt = (
        "请使用中文输出所有分析内容和建议。\n\n"
        "你是一名量化分析师，正在审查股票K线预测模型的回测结果。\n"
        "以下是预测时使用的模型参数和回测偏差指标。\n"
        "请分析偏差来源，并给出具体的参数调整建议，以改善未来预测准确性。\n\n"
        f"## 股票信息\n"
        f"- 代码: {ts_code}\n"
        f"- 名称: {stock_name}\n\n"
        "## 模型参数 (预测时使用)\n"
    )

    for key, val in calibration_params.items():
        if isinstance(val, float):
            prompt += f"- {key}: {val:.5f}\n"
        else:
            prompt += f"- {key}: {val}\n"

    prompt += "\n## 回测偏差指标\n"
    for key, val in deviation_metrics.items():
        if isinstance(val, float):
            prompt += f"- {key}: {val:.4f}\n"
        else:
            prompt += f"- {key}: {val}\n"

    prompt += "\n## 逐日对比 (前10天)\n"
    prompt += "| 日期 | 预测收盘 | 实际收盘 | 偏差% | 方向一致 |\n"
    prompt += "|------|----------|----------|-------|----------|\n"
    for d in daily_comparison[:10]:
        prompt += (
            f"| {d.get('date', '')} | {d.get('pred_close', 0):.2f} | "
            f"{d.get('actual_close', 0):.2f} | {d.get('deviation_pct', 0):.2f}% | "
            f"{'✅' if d.get('direction_match', False) else '❌'} |\n"
        )

    prompt += (
        "\n## 请输出\n"
        "1. **偏差来源分析**：分析主要偏差来自哪些方面（如drift估计偏差、波动率低估/高估、"
        "AR1系数不匹配、GARCH持久性过高/过低、跳空分布偏差等）\n"
        "2. **具体参数调整建议**：基于回测结果，建议如何调整以下参数：\n"
        "   - hist_drift (日漂移)\n"
        "   - hist_vol (日波动率)\n"
        "   - ret_autocorr (AR1 系数)\n"
        "   - vol_persistence (GARCH α)\n"
        "   - AI drift blend 比例 (当前 70% history + 30% AI)\n"
        "   - gap_mean / gap_std (跳空参数)\n"
        "3. **置信度评估**：当前回测天数是否足够做出可靠调整？\n"
        "4. **改进优先级**：按影响大小排序，哪个参数调整对改善预测最关键？\n\n"
        "请用结构化格式输出，包含可直接应用的数值建议。\n"
    )

    _progress(0.2, "正在发送回测数据给 AI 分析...")
    yield "⏳ 正在唤起 AI 分析回测偏差并生成优化建议..."

    try:
        full_response = ""
        for chunk in stream_chat_completion(
            [{"role": "user", "content": prompt}],
            temperature=0.3,
            timeout=120,
        ):
            full_response += chunk
            display_text = _format_thinking_blocks(full_response)
            _progress(0.7, "AI 正在分析偏差并生成建议...")
            yield display_text

        _progress(1.0, "✅ AI 回测分析完成")
    except RuntimeError as e:
        yield f"❌ AI 分析失败: {str(e)}"


def extract_corrected_ai_factors(
    ts_code: str,
    stock_name: str,
    calibration_params: dict,
    deviation_metrics: dict,
    daily_comparison: list[dict],
    progress_callback=None,
) -> Generator[Tuple[str, dict], None, None]:
    """
    Call AI to extract corrected (adjusted) drift and volatility based on backtest deviation.
    Used for creating a newly superimposed corrected K-line.
    Yields: (display_text, factors_dict)
    """
    import re

    def _progress(value, desc):
        if progress_callback:
            progress_callback(value, desc)

    logger.info(f"========== AI trend factor correction: {ts_code} ==========")

    prompt = (
        f"You are a quantitative stock analyst. We previously simulated {stock_name} ({ts_code})\n"
        "using historical parameters, but backtesting showed deviations from the actual market.\n"
        "Please provide the newly 'corrected' parameters to run a fresh simulation.\n\n"
        "## Old Calibration Parameters (for reference):\n"
    )

    for key, val in calibration_params.items():
        if isinstance(val, (int, float)):
            prompt += f"- {key}: {val:.5f}\n"
        else:
            prompt += f"- {key}: {val}\n"

    prompt += "\n## Deviation Metrics & Errors (Target to fix):\n"
    for key, val in deviation_metrics.items():
        if isinstance(val, float):
            prompt += f"- {key}: {val:.4f}\n"
        else:
            prompt += f"- {key}: {val}\n"

    prompt += (
        "\nProvide a brief reasoning in Chinese, analyzing the required correction.\n"
        "Conclude exclusively with a JSON block to set the 'drift' and 'volatility' for the next simulation.\n"
        '```json\n{\n  "drift": 0.005,\n  "volatility": 0.025\n}\n```\n'
    )

    _progress(0.1, "正在组装偏差数据，准备唤起 AI 模型...")
    yield "⏳ 正在唤起大模型分析偏差并提取修正因子...", {}

    try:
        full_response = ""
        for chunk in stream_chat_completion(
            [{"role": "user", "content": prompt}],
            temperature=0.2,
            timeout=120,
        ):
            full_response += chunk
            display_text = _format_thinking_blocks(full_response)
            _progress(0.6, "模型正在输出修正理由与因子...")
            yield display_text, {}

        # Extract JSON from response
        _progress(0.9, "提取核心 JSON 参数...")
        json_match = re.search(r'```json\s*(\{.*?\})\s*```', full_response, re.DOTALL)
        if json_match:
            try:
                factors = json.loads(json_match.group(1))
                _progress(1.0, "✅ 修正因子提取成功")
                logger.info(f"[{ts_code}] AI parameter correction success: {factors}")
                yield (
                    full_response
                    + f"\n\n✅ 修正参数提取成功: Drift={factors.get('drift')}, "
                    f"Volatility={factors.get('volatility')}"
                ), factors
                return
            except Exception as e:
                logger.warning(f"[{ts_code}] AI JSON parse error: {e}")

        logger.warning(f"[{ts_code}] Could not extract JSON from model correction response")
        yield (
            full_response
            + "\n\n⚠️ 无法解析标准格式的 JSON 参数，保留原有的模拟参数。"
        ), {}

    except RuntimeError as e:
        yield f"❌ {str(e)}", {}
