import pandas as pd
import logging
from datetime import datetime
from database import db_manager
from services import tushare_service
from utils import stock_analyzer

logger = logging.getLogger(__name__)

def get_history_data_combined(ts_code, end_date, limit=31):
    """
    结合缓存和API获取历史数据
    对于未闭市时段，会获取当日的实时数据并合并
    """
    # 首先尝试从缓存获取
    cached_data = db_manager.get_history_data_from_cache(ts_code, end_date, limit)
    
    # 检查当前是否在交易时间内（未闭市时段）
    today = datetime.now().strftime('%Y%m%d')
    is_unclosed_session = (end_date == today and tushare_service.is_market_open())
    
    if is_unclosed_session:
        logger.debug(f"当前为未闭市时段 {end_date}，将获取实时数据合并")
        
        # 获取实时日K数据
        realtime_data = tushare_service.get_realtime_daily_data(ts_code)
        
        if not realtime_data.empty:
            # 如果有缓存数据，排除今天的数据，用实时数据替换
            if cached_data is not None and not cached_data.empty:
                # 移除缓存中当天的旧数据
                cached_data = cached_data[cached_data['trade_date'] != today]
                logger.debug(f"移除缓存中当天的旧数据")
            
            # 合并实时数据
            if cached_data is not None and not cached_data.empty:
                combined_data = pd.concat([cached_data, realtime_data], ignore_index=True)
            else:
                combined_data = realtime_data
            
            # 按日期排序
            combined_data = combined_data.sort_values('trade_date', ascending=False)
            
            # 如果需要limit限制数量
            if limit and len(combined_data) > limit:
                combined_data = combined_data.head(limit)
            
            return combined_data
    
    if cached_data is not None:
        return cached_data
    
    # 缓存中没有则从API获取
    api_data = tushare_service.get_history_data_from_api(ts_code, end_date, limit)
    if not api_data.empty:
        # 保存到缓存
        db_manager.save_history_data_to_cache(ts_code, api_data)
    
    return api_data

def run_stock_selection(mv_percentile, pe_percentile, pb_percentile, pct_chg_percentile, min_turnover_30d=10.0):
    """
    执行股票筛选
    """
    try:
        # 初始化数据库
        db_manager.init_db()

        # 在开始执行主逻辑前先测试 token 是否有效
        if not tushare_service.test_token_validity():
            return "错误: Tushare token 无效，请检查你的 token 设置", None

        # 获取最近的交易日期
        latest_trade_date = tushare_service.get_latest_trade_date()
        
        # 如果获取不到最近交易日（比如接口异常），则默认使用当天，确保流程继续尝试拉取
        if latest_trade_date is None:
            latest_trade_date = datetime.now().strftime('%Y%m%d')
            logger.warning(f"无法从接口获取最近交易日，将尝试使用当天日期: {latest_trade_date}")
            
        # 统一使用交易日期作为 end_date
        end_date = latest_trade_date
        
        # 尝试从数据库获取该交易日的筛选结果
        logger.info(f"检查数据库中是否有交易日{latest_trade_date}的筛选结果")
        cached_results = db_manager.get_filtered_stocks_from_db(latest_trade_date)
        if cached_results is not None and not cached_results.empty:
            logger.info(f"从数据库获取到{len(cached_results)}条交易日{latest_trade_date}的筛选结果")
            return f"成功从数据库获取{latest_trade_date}的筛选结果", cached_results

        # 获取基本面数据
        df = tushare_service.get_daily_basic_data(latest_trade_date)

        # 如果仍然没有数据，尝试使用daily接口检查是否有数据
        if len(df) == 0:
            logger.warning("daily_basic接口未获取到数据，尝试使用daily接口")
            df_check = tushare_service.pro.daily(trade_date=latest_trade_date)
            logger.info(f"daily接口获取到{len(df_check)}条数据")
            if len(df_check) > 0:
                logger.info("daily接口可以获取数据，显示前5条:")
                logger.info(df_check.head())
            else:
                return "错误: 最近无交易日，请检查数据源", None

        # 计算30日涨跌幅(需要循环获取)
        logger.info("开始计算30日涨跌幅")
        pct_chg_30d_list = []
        success_count = 0
        for idx, code in enumerate(df['ts_code'] if len(df) > 0 else []):
            pct_chg = stock_analyzer.calculate_30d_change(code, latest_trade_date, get_history_data_combined)
            pct_chg_30d_list.append(pct_chg)
            if pct_chg is not None:
                success_count += 1
            
            # 每处理100只股票打印一次进度
            if (idx + 1) % 100 == 0:
                logger.info(f"已处理{idx + 1}只股票，成功计算涨跌幅{success_count}只")

        if len(df) > 0:
            df['pct_chg_30d'] = pct_chg_30d_list
            logger.info(f"30日涨跌幅计算完成，成功计算{success_count}只股票")

            # 根据用户输入的分位数进行筛选
            mv_threshold = df['total_mv'].quantile(mv_percentile / 100)
            pe_threshold = df['pe'].quantile(pe_percentile / 100)
            pb_threshold = df['pb'].quantile(pb_percentile / 100)
            pct_threshold = df['pct_chg_30d'].quantile(pct_chg_percentile / 100)
            
            logger.info(f"用户自定义筛选条件: 市值<{mv_threshold/10000:.2f}亿, PE<{pe_threshold:.2f}, PB<{pb_threshold:.2f}, 30日跌幅<{pct_threshold:.2f}%")
            
            # 应用筛选条件
            filtered = df[(df['total_mv'] < mv_threshold) & 
                          (df['pe'] < pe_threshold) & 
                          (df['pb'] < pb_threshold) & 
                          (df['pct_chg_30d'] < pct_threshold)].copy()
            
            logger.info(f"初步筛选完成，符合条件的股票数量: {len(filtered)}")
            
            if len(filtered) > 0:
                # 添加质量/安全二次过滤条件
                logger.info("开始进行质量/安全二次过滤")
                quality_filtered, roe_data, median_debt_ratio = stock_analyzer.filter_stocks_by_quality(
                    filtered, 
                    get_stock_basic_info_func=tushare_service.get_stock_basic_info,
                    get_fina_indicator_func=tushare_service.get_fina_indicator,
                    get_history_data_func=get_history_data_combined,
                    get_cashflow_func=tushare_service.get_cashflow)
                
                if len(quality_filtered) > 0:
                    # 应用30日换手率筛选
                    logger.info(f"开始应用30日换手率筛选，阈值: {min_turnover_30d}%")
                    if 'turnover_rate_30d' in quality_filtered.columns:
                        turnover_filtered = quality_filtered[
                            (quality_filtered['turnover_rate_30d'] >= min_turnover_30d) & 
                            (quality_filtered['turnover_rate_30d'].notna())
                        ]
                        logger.info(f"换手率筛选前: {len(quality_filtered)}, 筛选后: {len(turnover_filtered)}")
                        quality_filtered = turnover_filtered
                    else:
                        logger.warning("数据中不包含30日换手率，跳过换手率筛选")
                    
                    # 丰富股票信息
                    quality_filtered = stock_analyzer.enrich_stock_info(
                        quality_filtered,
                        get_stock_basic_info_func=tushare_service.get_stock_basic_info,
                        get_history_data_func=get_history_data_combined)
                    
                    # 定义基础列
                    base_columns = ['代码', '市场代码', '股票中文名', '所属板块', 'close', 'pe', 'pb', 'total_mv', 'pct_chg_30d', 'avg_roe', 'positive_cash_flow', 'debt_ratio', 'turnover_rate_30d']
                    
                    # 添加近5日涨跌幅列（如果存在）
                    recent_change_columns = [f'近{i}日涨跌幅' for i in range(1, 6) if f'近{i}日涨跌幅' in quality_filtered.columns]
                    
                    # 合并所有需要的列
                    all_columns = base_columns + recent_change_columns
                    
                    result_df = quality_filtered[all_columns]
                    # 重命名列名为中文
                    result_df = result_df.rename(columns={
                        'close': '收盘价',
                        'pe': '市盈率',
                        'pb': '市净率',
                        'total_mv': '总市值',
                        'pct_chg_30d': '30日跌幅',
                        'avg_roe': '平均ROE',
                        'positive_cash_flow': '正现金流',
                        'debt_ratio': '负债比率',
                        'turnover_rate_30d': '30日换手率'
                    })
                    
                    # 保存结果到数据库
                    db_manager.save_filtered_stocks_to_db(result_df, end_date)
                    
                    return f"成功筛选出{len(result_df)}只股票", result_df
                else:
                    return "经过质量/安全二次过滤后未找到符合条件的股票", None
            else:
                return "筛选条件过严，未找到符合条件的股票", None
        else:
            return "未能获取到有效的股票数据，无法进行后续分析", None
    except Exception as e:
        logger.error(f"执行股票筛选时出错: {e}")
        return f"执行过程中出现错误: {str(e)}", None

def get_realtime_data(monitoring_stocks):
    """
    获取实时股票数据（仅获取已选择监控的股票数据）
    对于未闭市时段，会实时获取当日的交易数据
    """
    try:
        # 检查是否有需要监控的股票
        if monitoring_stocks is None or monitoring_stocks.empty:
            return "无监控股票数据", None
        
        # 检查是否在交易时间内
        if tushare_service.is_weekend():
            return "当前是周末，暂无交易数据", None
        
        if not tushare_service.is_market_open():
            return "当前不在交易时间，暂无实时数据", None
        
        # 获取监控股票的实时行情数据
        ts_codes = monitoring_stocks['ts_code'].tolist()
        
        # 使用批量获取实时日K数据函数
        realtime_data = tushare_service.get_realtime_daily_data_batch(ts_codes)
        
        if not realtime_data.empty:
            # 确保数值列是数值类型
            numeric_columns = ['close', 'open', 'high', 'low', 'pre_close', 'change', 'pct_chg', 'vol', 'amount']
            for col in numeric_columns:
                if col in realtime_data.columns:
                    realtime_data[col] = pd.to_numeric(realtime_data[col], errors='coerce')
            
            # 合并监控股票信息，获取股票名称和所属板块
            if monitoring_stocks is not None:
                realtime_data = pd.merge(
                    realtime_data, 
                    monitoring_stocks[['ts_code', '股票中文名', '所属板块']], 
                    on='ts_code', 
                    how='left'
                )
            
            display_data = realtime_data[['ts_code', '股票中文名', '所属板块', 'close', 'open', 'pre_close', 'change', 'pct_chg', 'vol']]
            # 重命名列名为中文
            display_data = display_data.rename(columns={
                'ts_code': '股票代码',
                'close': '当前价格',
                'open': '开盘价',
                'pre_close': '昨收价',
                'change': '涨跌额',
                'pct_chg': '涨跌幅%',
                'vol': '成交量'
            })
            return f"获取到{len(display_data)}条实时数据", display_data
        else:
            return "暂无实时数据", None
    except Exception as e:
        logger.error(f"获取实时数据时出错: {e}")
        return f"获取实时数据时出错: {str(e)}", None

def get_k_line_chart_data(ts_code):
    """
    获取指定股票的K线图数据
    对于未闭市时段，会包含当日的实时数据
    """
    if not ts_code:
        return None
    
    try:
        today = datetime.now().strftime('%Y%m%d')
        
        # 获取最近20个交易日的数据
        end_date = today
        k_data = tushare_service.pro.daily(ts_code=ts_code, limit=20)
        
        # 检查当前是否在交易时间内（未闭市时段）
        if tushare_service.is_market_open() and not tushare_service.is_weekend():
            logger.debug(f"当前为未闭市时段，获取实时数据合并到K线")
            
            # 获取实时日K数据
            realtime_data = tushare_service.get_realtime_daily_data(ts_code)
            
            if not realtime_data.empty:
                # 移除K线数据中当天的旧数据
                if not k_data.empty:
                    k_data = k_data[k_data['trade_date'] != today]
                
                # 合并实时数据
                if not k_data.empty:
                    k_data = pd.concat([k_data, realtime_data], ignore_index=True)
                else:
                    k_data = realtime_data
        
        if k_data.empty:
            return None
        
        # 按照交易日期排序
        k_data = k_data.sort_values('trade_date')
        
        return k_data
    except Exception as e:
        logger.error(f"获取K线图数据时出错: {e}")
        return None