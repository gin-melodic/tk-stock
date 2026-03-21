import pandas as pd
import hashlib
import json
import logging
from datetime import datetime
from database import db_manager
from services import tushare_service
from utils import stock_analyzer

logger = logging.getLogger(__name__)


def _build_cache_key(mv_percentile, pe_percentile, pb_percentile, pct_chg_percentile):
    """
    根据筛选参数生成唯一缓存 key（md5 哈希）。
    确保相同交易日但不同参数的查询不会互相污染缓存。
    """
    params = {
        "mv": mv_percentile,
        "pe": pe_percentile,
        "pb": pb_percentile,
        "pct": pct_chg_percentile,
    }
    raw = json.dumps(params, sort_keys=True)
    return hashlib.md5(raw.encode()).hexdigest()[:8]


def get_history_data_combined(ts_code, end_date, limit=31):
    """
    结合本地缓存与 Tushare API 获取历史日K数据。
    - 若当前处于未闭市时段（交易时间内），则拉取实时日K并替换缓存中当天的旧数据。
    - 否则优先使用缓存，缓存缺失时才调用 API，并将 API 结果写入缓存。
    """
    cached_data = db_manager.get_history_data_from_cache(ts_code, end_date, limit)

    today = datetime.now().strftime('%Y%m%d')
    # 判断当前是否处于未闭市时段：请求日期为今日 且 市场正在交易中
    is_unclosed_session = (end_date == today and tushare_service.is_market_open())

    if is_unclosed_session:
        logger.debug(f"未闭市时段 {end_date}，拉取实时日K数据合并")
        realtime_data = tushare_service.get_realtime_daily_data(ts_code)

        if not realtime_data.empty:
            if cached_data is not None and not cached_data.empty:
                # 移除缓存中当天可能存在的旧快照，避免数据重复
                cached_data = cached_data[cached_data['trade_date'] != today]
                combined_data = pd.concat([cached_data, realtime_data], ignore_index=True)
            else:
                combined_data = realtime_data

            combined_data = combined_data.sort_values('trade_date', ascending=False)

            # 按照 limit 截取所需条数
            if limit and len(combined_data) > limit:
                combined_data = combined_data.head(limit)

            return combined_data

    # 非交易时段：优先返回缓存
    if cached_data is not None:
        return cached_data

    # 缓存不存在时从 API 拉取，并写入缓存以供下次复用
    api_data = tushare_service.get_history_data_from_api(ts_code, end_date, limit)
    if not api_data.empty:
        db_manager.save_history_data_to_cache(ts_code, api_data)

    return api_data


def run_stock_selection(mv_percentile, pe_percentile, pb_percentile, pct_chg_percentile):
    """
    主选股入口。筛选逻辑分为三层：
      1. 估值初筛：市值分位、PE（仅正值）、PB、30日涨跌幅分位
      2. 质量二筛：ROE 均值、现金流、负债率（委托 stock_analyzer 实现）
      3. 流动性三筛：按中位数取前50%换手率

    同时内置以下安全规则（非参数化，代码层强制）：
      - PE 必须为正（排除亏损股）
      - 市值下限 20 亿元（排除流动性极差的微盘股）
      - 排除 ST / *ST 股票（排除退市风险标的）
    """
    try:
        db_manager.init_db()

        # 验证 Tushare token 可用性，失败则提前返回
        if not tushare_service.test_token_validity():
            return "错误: Tushare token 无效，请检查 token 设置", None

        latest_trade_date = tushare_service.get_latest_trade_date()
        if latest_trade_date is None:
            latest_trade_date = datetime.now().strftime('%Y%m%d')
            logger.warning(f"无法获取最近交易日，使用当天日期作为兜底: {latest_trade_date}")

        end_date = latest_trade_date

        # ── 缓存查询 ──────────────────────────────────────────────────────────
        # 缓存 key 包含参数指纹，确保同一交易日不同参数组合互不干扰
        cache_key = _build_cache_key(mv_percentile, pe_percentile, pb_percentile, pct_chg_percentile)
        logger.info(f"查询缓存: 交易日={latest_trade_date}, 参数指纹={cache_key}")

        cached_results = db_manager.get_filtered_stocks_from_db(latest_trade_date, cache_key)
        if cached_results is not None and not cached_results.empty:
            logger.info(f"命中缓存，返回 {len(cached_results)} 条结果")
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
            cached_results = cached_results.rename(columns=rename_map)
            return f"从缓存获取 {latest_trade_date} 筛选结果（参数指纹={cache_key}）", cached_results

        # ── 拉取基本面日数据 ──────────────────────────────────────────────────
        df = tushare_service.get_daily_basic_data(latest_trade_date)

        if len(df) == 0:
            # daily_basic 接口无数据时，用 daily 接口验证当日是否为交易日
            logger.warning("daily_basic 接口无数据，尝试 daily 接口验证")
            df_check = tushare_service.pro.daily(trade_date=latest_trade_date)
            logger.info(f"daily 接口返回 {len(df_check)} 条数据")
            if len(df_check) > 0:
                logger.info(df_check.head())
            else:
                return "错误: 最近无交易日，或数据源异常", None

        # ── 安全规则一：排除 ST / *ST 股票 ────────────────────────────────────
        # ST 股票财务数据失真，且估值指标偏低会导致误入筛选结果
        if 'name' in df.columns:
            before_st = len(df)
            df = df[~df['name'].str.contains('ST', na=False)]
            logger.info(f"ST 过滤：排除 {before_st - len(df)} 只，剩余 {len(df)} 只")

        # ── 安全规则二：排除 PE ≤ 0（亏损股）────────────────────────────────
        # 负 PE 天然小于任何正阈值，不过滤会导致亏损股大量混入
        before_pe = len(df)
        df = df[df['pe'] > 0]
        logger.info(f"PE 正值过滤：排除 {before_pe - len(df)} 只，剩余 {len(df)} 只")

        # ── 安全规则三：市值下限 20 亿元（单位：万元）───────────────────────
        # 低于 20 亿的标的流动性极差，买卖价差大，不适合本策略
        MIN_MV = 20 * 10000  # 20亿，tushare total_mv 单位为万元
        before_mv = len(df)
        df = df[df['total_mv'] >= MIN_MV]
        logger.info(f"市值下限过滤（≥20亿）：排除 {before_mv - len(df)} 只，剩余 {len(df)} 只")

        # ── 计算 30 日涨跌幅 ──────────────────────────────────────────────────
        logger.info("开始批量计算 30 日涨跌幅")
        pct_chg_30d_list = []
        success_count = 0
        for idx, code in enumerate(df['ts_code'] if len(df) > 0 else []):
            pct_chg = stock_analyzer.calculate_30d_change(code, latest_trade_date, get_history_data_combined)
            pct_chg_30d_list.append(pct_chg)
            if pct_chg is not None:
                success_count += 1
            if (idx + 1) % 100 == 0:
                logger.info(f"进度: {idx + 1} / {len(df)}，已成功计算 {success_count} 只")

        if len(df) > 0:
            df['pct_chg_30d'] = pct_chg_30d_list
            logger.info(f"30 日涨跌幅计算完成，有效数量: {success_count}")

        # ── 估值初筛：按排位打分法替代一刀切 ─────────────────────────────────
        df['pe_pct'] = df['pe'].rank(pct=True) * 100
        df['pb_pct'] = df['pb'].rank(pct=True) * 100
        df['mv_pct'] = df['total_mv'].rank(pct=True) * 100
        df['pct_pct'] = df['pct_chg_30d'].rank(pct=True) * 100

        df['val_score'] = df['pe_pct'] + df['pb_pct'] + df['mv_pct'] + df['pct_pct']
        threshold_sum = mv_percentile + pe_percentile + pb_percentile + pct_chg_percentile
        
        logger.info(
            f"使用打分制初筛，各项得分权重基准={threshold_sum:.2f}。 "
            f"如果四项排名百分位数总和 <= 该基准，则入围初筛。"
        )

        filtered = df[(df['val_score'] <= threshold_sum) & (df['pe'] > 0)].copy()

        # 为了避免数量过于庞大导致二筛极度缓慢，最多截取按总分最优的前 300 只
        if len(filtered) > 300:
            filtered = filtered.sort_values('val_score').head(300)

        logger.info(f"估值初筛（打分制）完成，候选数量: {len(filtered)}")

        if len(filtered) == 0:
            return "综合打分后未找到首轮候选股票，建议前端放宽滑块要求", None

        # ── 质量二筛：ROE / 现金流 / 负债率 ──────────────────────────────────
        logger.info("开始质量二筛（ROE / 现金流 / 负债率、以及短期动量）")
        quality_filtered, roe_data, median_debt_ratio = stock_analyzer.filter_stocks_by_quality(
            filtered,
            get_stock_basic_info_func=tushare_service.get_stock_basic_info,
            get_fina_indicator_func=tushare_service.get_fina_indicator,
            get_history_data_func=get_history_data_combined,
            get_cashflow_func=tushare_service.get_cashflow
        )

        if roe_data is not None and len(roe_data) > 0 and 'avg_roe' in quality_filtered.columns:
            logger.info("适度收紧 ROE 限制，要求 ROE >= 5%")
            before_roe = len(quality_filtered)
            quality_filtered = quality_filtered[quality_filtered['avg_roe'] >= 5.0]
            logger.info(f"ROE 大于 5% 基础过滤：排除 {before_roe - len(quality_filtered)} 只，剩余 {len(quality_filtered)} 只")

        if median_debt_ratio is not None and 'debt_ratio' in quality_filtered.columns:
            # 同样收紧要求，控制负债率
            max_debt = max(70.0, median_debt_ratio * 1.5)
            logger.info(f"收紧负债率绝对限制，上限为 {max_debt:.2f}%")
            before_debt = len(quality_filtered)
            quality_filtered = quality_filtered[quality_filtered['debt_ratio'] <= max_debt]
            logger.info(f"负债率收紧过滤 (<{max_debt:.2f}%)：排除 {before_debt - len(quality_filtered)} 只，剩余 {len(quality_filtered)} 只")

        if 'positive_cash_flow' in quality_filtered.columns:
            before_cf = len(quality_filtered)
            quality_filtered = quality_filtered[quality_filtered['positive_cash_flow'] == True]
            logger.info(f"强制正现金流过滤：排除 {before_cf - len(quality_filtered)} 只，剩余 {len(quality_filtered)} 只")

        if len(quality_filtered) == 0:
            return "经质量二筛后无符合条件的股票", None

        # ── 流动性三筛：30 日换手率（相对过滤，取前 50%）─────────────────────
        if 'turnover_rate_30d' in quality_filtered.columns:
            valid_turnover = quality_filtered['turnover_rate_30d'].dropna()
            if len(valid_turnover) > 0:
                avg_turnover = valid_turnover.mean()
                median_turnover = valid_turnover.median()
                logger.info(
                    f"流动性三筛：当前 {len(valid_turnover)} 只候选股票，"
                    f"平均30日换手率={avg_turnover:.2f}%，中位数={median_turnover:.2f}%"
                )

                # 保留换手率 ≥ 中位数的股票（即前 50%）
                before_turnover = len(quality_filtered)
                turnover_filtered = quality_filtered[
                    (quality_filtered['turnover_rate_30d'] >= median_turnover) &
                    (quality_filtered['turnover_rate_30d'].notna())
                ]
                logger.info(f"换手率过滤（≥中位数 {median_turnover:.2f}%）：{before_turnover} → {len(turnover_filtered)}")
                quality_filtered = turnover_filtered
            else:
                logger.warning("所有候选股票的 turnover_rate_30d 均为空，跳过换手率过滤")
        else:
            logger.warning("数据中缺少 turnover_rate_30d 字段，跳过换手率过滤")

        # ── 丰富个股信息（板块、近5日涨跌幅等）─────────────────────────────
        quality_filtered = stock_analyzer.enrich_stock_info(
            quality_filtered,
            get_stock_basic_info_func=tushare_service.get_stock_basic_info,
            get_history_data_func=get_history_data_combined
        )

        # ── 整理输出列 ────────────────────────────────────────────────────────
        base_columns = [
            '代码', '市场代码', '股票中文名', '所属板块',
            'close', 'pe', 'pb', 'total_mv',
            'pct_chg_30d', 'avg_roe', 'positive_cash_flow',
            'debt_ratio', 'turnover_rate_30d'
        ]
        # 动态加入近5日涨跌幅列（若存在）
        recent_change_columns = [
            f'近{i}日涨跌幅' for i in range(1, 6)
            if f'近{i}日涨跌幅' in quality_filtered.columns
        ]
        all_columns = base_columns + recent_change_columns

        result_df = quality_filtered[all_columns].rename(columns={
            'close':            '收盘价',
            'pe':               '市盈率',
            'pb':               '市净率',
            'total_mv':         '总市值',
            'pct_chg_30d':      '30日涨跌幅',
            'avg_roe':          '平均ROE',
            'positive_cash_flow': '正现金流',
            'debt_ratio':       '负债比率',
            'turnover_rate_30d': '30日换手率',
        })

        # 将结果持久化到数据库（带参数指纹，避免覆盖其他参数组合的结果）
        db_manager.save_filtered_stocks_to_db(result_df, end_date, cache_key)

        return f"筛选完成，共 {len(result_df)} 只股票（交易日={end_date}，参数指纹={cache_key}）", result_df

    except Exception as e:
        logger.error(f"run_stock_selection 异常: {e}", exc_info=True)
        return f"执行过程中出现错误: {str(e)}", None


def get_realtime_data(monitoring_stocks):
    """
    获取已加入监控列表的股票实时行情。
    仅在交易时间内有效；非交易时段或周末直接返回提示信息。
    """
    try:
        if monitoring_stocks is None or monitoring_stocks.empty:
            return "无监控股票数据", None

        if tushare_service.is_weekend():
            return "当前是周末，暂无交易数据", None

        if not tushare_service.is_market_open():
            return "当前不在交易时间，暂无实时数据", None

        ts_codes = monitoring_stocks['ts_code'].tolist()

        # 批量拉取监控列表的实时日K数据
        realtime_data = tushare_service.get_realtime_daily_data_batch(ts_codes)

        if not realtime_data.empty:
            # 将数值列统一转换为 float，避免字符串类型导致排序/计算异常
            numeric_columns = ['close', 'open', 'high', 'low', 'pre_close', 'change', 'pct_chg', 'vol', 'amount']
            for col in numeric_columns:
                if col in realtime_data.columns:
                    realtime_data[col] = pd.to_numeric(realtime_data[col], errors='coerce')

            # 关联监控列表中的股票名称和板块信息
            if monitoring_stocks is not None:
                realtime_data = pd.merge(
                    realtime_data,
                    monitoring_stocks[['ts_code', '股票中文名', '所属板块']],
                    on='ts_code',
                    how='left'
                )

            display_data = realtime_data[
                ['ts_code', '股票中文名', '所属板块', 'close', 'open', 'pre_close', 'change', 'pct_chg', 'vol']
            ].rename(columns={
                'ts_code':   '股票代码',
                'close':     '当前价格',
                'open':      '开盘价',
                'pre_close': '昨收价',
                'change':    '涨跌额',
                'pct_chg':   '涨跌幅%',
                'vol':       '成交量',
            })

            return f"获取到 {len(display_data)} 条实时数据", display_data
        else:
            return "暂无实时数据", None

    except Exception as e:
        logger.error(f"get_realtime_data 异常: {e}", exc_info=True)
        return f"获取实时数据时出错: {str(e)}", None


def get_k_line_chart_data(ts_code):
    """
    获取指定股票近 20 个交易日的日K线数据。
    若当前处于交易时间内，则将实时日K合并进去，替换当天的旧快照。
    返回值为按交易日期升序排列的 DataFrame，供前端绘制 K 线图使用。
    """
    if not ts_code:
        return None

    try:
        today = datetime.now().strftime('%Y%m%d')

        # 获取近 60 个交易日的历史 K 线
        k_data = tushare_service.pro.daily(ts_code=ts_code, limit=60)

        # 未闭市时段：拉取实时日K替换当天旧数据
        if tushare_service.is_market_open() and not tushare_service.is_weekend():
            logger.debug(f"未闭市时段，合并实时日K: {ts_code}")
            realtime_data = tushare_service.get_realtime_daily_data(ts_code)

            if not realtime_data.empty:
                if not k_data.empty:
                    # 移除历史数据中当天的旧快照
                    k_data = k_data[k_data['trade_date'] != today]
                k_data = pd.concat([k_data, realtime_data], ignore_index=True)

        if k_data.empty:
            return None

        # 按交易日期升序排列，供前端从左到右绘制时间轴
        k_data = k_data.sort_values('trade_date')
        return k_data

    except Exception as e:
        logger.error(f"get_k_line_chart_data 异常: {e}", exc_info=True)
        return None
