import tushare as ts
import pandas as pd
from datetime import datetime, timedelta
import logging
from dotenv import load_dotenv
import os
from functools import lru_cache

# 加载环境变量
load_dotenv()

logger = logging.getLogger(__name__)

# 从环境变量设置token
ts.set_token(os.getenv('TUSHARE_TOKEN'))
pro = ts.pro_api()

def test_token_validity():
    """
    测试 Tushare token 是否有效
    """
    try:
        # 尝试获取一个简单的数据集来验证 token 是否有效
        # 获取上证指数基本信息来测试
        df = pro.index_basic(market='SSE', fields='ts_code,name')
        if df.empty:
            logger.error("Tushare token 无效或权限不足，返回数据为空")
            return False
        else:
            logger.info("Tushare token 验证成功")
            return True
    except Exception as e:
        logger.error(f"Tushare token 验证失败: {e}")
        return False

def get_history_data_from_api(ts_code, end_date, limit=31):
    """
    智能获取历史数据：优先使用缓存，仅获取增量数据
    """
    try:
        from database import db_manager
        
        # 1. 检查缓存中最新的日期
        latest_cached_date = db_manager.get_latest_cached_date(ts_code)
        
        # 2. 如果缓存为空，或者请求的截止日期远超缓存（例如缓存太旧），则完全从API获取
        # 这里简化逻辑：只要有缓存，我们就尝试补全
        
        if latest_cached_date:
            # 如果缓存最新日期 >= 请求截止日期，说明尾部数据已有
            # 但我们需要检查是否有足够的数据量 (limit)。
            # 简单起见，我们先确保缓存一直更新到 end_date
            
            if latest_cached_date < end_date:
                # 存在数据空缺，获取增量数据
                # 计算开始日期：缓存最新日期 + 1天
                start_date = (datetime.strptime(latest_cached_date, '%Y%m%d') + timedelta(days=1)).strftime('%Y%m%d')
                logger.info(f"{ts_code} 缓存最新为 {latest_cached_date}, 获取增量数据: {start_date} -> {end_date}")
                
                # 获取增量数据
                new_data = pro.daily(ts_code=ts_code, start_date=start_date, end_date=end_date, fields='ts_code,trade_date,close,open,high,low,vol,amount,turnover_rate')
                
                if not new_data.empty:
                    # 保存增量数据到缓存
                    db_manager.save_history_data_to_cache(ts_code, new_data)
            
            # 3. 通过库内最老记录判别是否已经涵括了该股自上市以来的完整生命周期（解决停牌股漏判）
            force_return = False
            earliest_date = db_manager.get_earliest_cached_date(ts_code)
            if earliest_date:
                basic_info = get_stock_basic_info(ts_code)
                if not basic_info.empty and 'list_date' in basic_info.columns:
                    list_date_str = basic_info['list_date'].iloc[0]
                    if pd.notna(list_date_str):
                        earliest_dt = datetime.strptime(str(earliest_date), '%Y%m%d')
                        list_dt = datetime.strptime(str(list_date_str), '%Y%m%d')
                        # 如果数据库里的最老记录距离上市日不到 30 天，说明已经从创世开始缓存，无论笔数如何均强制放行
                        if (earliest_dt - list_dt).days <= 30:
                            force_return = True

            # 4. 尝试从缓存读取数据（如果是次新股则允许部分返回）
            cached_df = db_manager.get_history_data_from_cache(ts_code, end_date, limit, force_return=force_return)
            
            if cached_df is not None:
                return cached_df
            else:
                # 缓存数据量不足 limit 条，且并非上市时间导致 (例如之前只存了几天)
                # 这时我们需要获取更早的数据
                # 简单策略：如果缓存不够，直接从API获取完整的 limit 条数据并覆盖/补充
                logger.info(f"{ts_code} 缓存数据量不足 {limit} 条，从API重新获取完整历史")
                hist_df = pro.daily(ts_code=ts_code, end_date=end_date, limit=limit, fields='ts_code,trade_date,close,open,high,low,vol,amount,turnover_rate')
                if not hist_df.empty:
                    db_manager.save_history_data_to_cache(ts_code, hist_df)
                return hist_df
        
        else:
            # 无缓存，直接获取
            logger.info(f"{ts_code} 无缓存，从API获取")
            hist_df = pro.daily(ts_code=ts_code, end_date=end_date, limit=limit, fields='ts_code,trade_date,close,open,high,low,vol,amount,turnover_rate')
            if not hist_df.empty:
                db_manager.save_history_data_to_cache(ts_code, hist_df)
            return hist_df

    except Exception as e:
        logger.debug(f"获取{ts_code}历史数据时出错: {e}")
        return pd.DataFrame()

def get_latest_trade_date():
    """
    获取最近的交易日期
    """
    # 获取最近30天的交易日历（使用过去的日期）
    end_date = datetime.now().strftime('%Y%m%d')
    start_date = (datetime.now() - timedelta(days=30)).strftime('%Y%m%d')

    logger.info(f"查询交易日历范围: {start_date} 到 {end_date}")

    # 获取上交所的交易日历
    trade_cal = pro.trade_cal(exchange='SSE', start_date=start_date, end_date=end_date)
    # 筛选出交易日并按日期倒序排列
    trade_days = trade_cal[trade_cal['is_open'] == 1].sort_values('cal_date', ascending=False)

    if not trade_days.empty:
        # 获取最近的交易日
        latest_trade_date = trade_days.iloc[0]['cal_date']
        logger.info(f"最近的交易日为: {latest_trade_date}")
        return latest_trade_date
    else:
        # 如果没有获取到最近的交易日，则尝试使用更长的时间范围
        logger.warning("最近30天无交易日，尝试扩展到60天范围")
        start_date = (datetime.now() - timedelta(days=60)).strftime('%Y%m%d')
        trade_cal = pro.trade_cal(exchange='SSE', start_date=start_date, end_date=end_date)
        trade_days = trade_cal[trade_cal['is_open'] == 1].sort_values('cal_date', ascending=False)
        
        if not trade_days.empty:
            latest_trade_date = trade_days.iloc[0]['cal_date']
            logger.info(f"扩展后最近的交易日为: {latest_trade_date}")
            return latest_trade_date
        else:
            # 如果仍然没有获取到最近的交易日，报错退出
            logger.error("最近60天无交易日，请检查数据源")
            return None

def get_index_20d_change(ts_code='399300.SZ'):
    """
    获取宽基指数近20个交易日的涨跌幅
    """
    try:
        from services.tushare_service import pro
        end_date = datetime.now().strftime('%Y%m%d')
        start_date = (datetime.now() - timedelta(days=60)).strftime('%Y%m%d')
        df = pro.index_daily(ts_code=ts_code, start_date=start_date, end_date=end_date)
        if df is not None and len(df) >= 20:
            current_close = float(df.iloc[0]['close'])
            past_close = float(df.iloc[19]['close'])
            pct_chg = (current_close - past_close) / past_close
            return pct_chg
        return None
    except Exception as e:
        logger.error(f"Failed to get {ts_code} 20d index change: {e}")
        return None

def get_daily_basic_data(trade_date):
    """
    获取指定交易日的基本面数据
    """
    logger.info("开始获取基本面数据")
    df = pro.daily_basic(trade_date=trade_date, fields='ts_code,close,pe,pb,total_mv,float_share')
    logger.info(f"获取到{len(df)}条基本面数据")
    
    # 如果当天没有数据，尝试使用前一天的数据
    if len(df) == 0:
        logger.warning(f"未获取到{trade_date}的日度基本面数据，尝试使用前一天数据")
        prev_trade_date = get_previous_trade_date(trade_date)
        if prev_trade_date:
            logger.info(f"使用前一天交易日 {prev_trade_date} 的数据")
            df = pro.daily_basic(trade_date=prev_trade_date, fields='ts_code,close,pe,pb,total_mv,float_share')
            logger.info(f"从前一天获取到{len(df)}条基本面数据")
    
    return df

def get_previous_trade_date(target_date):
    """
    获取指定日期的前一个交易日
    """
    try:
        # 获取前7天的交易日历（考虑到节假日）
        target_datetime = datetime.strptime(target_date, '%Y%m%d')
        start_date = (target_datetime - timedelta(days=7)).strftime('%Y%m%d')
        end_date = (target_datetime - timedelta(days=1)).strftime('%Y%m%d')

        trade_cal = pro.trade_cal(exchange='SSE', start_date=start_date, end_date=end_date)
        trade_days = trade_cal[trade_cal['is_open'] == 1].sort_values('cal_date', ascending=False)
        
        if not trade_days.empty:
            return trade_days.iloc[0]['cal_date']
        else:
            return None
    except Exception as e:
        logger.error(f"获取{target_date}的前一个交易日时出错: {e}")
        return None

@lru_cache(maxsize=1024)
def get_stock_basic_info(ts_code):
    """
    获取股票基本信息
    """
    try:
        from database import db_manager
        fetch_date = datetime.now().strftime('%Y%m%d')
        cached_df = db_manager.get_tushare_cache('stock_basic', ts_code, fetch_date)
        if cached_df is not None:
            return cached_df
            
        basic_info = pro.stock_basic(ts_code=ts_code, fields='ts_code,symbol,name,area,industry,list_date,list_status')
        
        if not basic_info.empty:
            db_manager.set_tushare_cache('stock_basic', ts_code, fetch_date, basic_info)
            
        return basic_info
    except Exception as e:
        logger.debug(f"获取{ts_code}基本信息时出错: {e}")
        return pd.DataFrame()

@lru_cache(maxsize=1024)
def get_fina_indicator(ts_code, start_date=None):
    """
    获取财务指标数据
    """
    try:
        from database import db_manager
        fetch_date = datetime.now().strftime('%Y%m%d')
        cache_key = f"{ts_code}_{start_date}" if start_date else ts_code
        cached_df = db_manager.get_tushare_cache('fina_indicator', cache_key, fetch_date)
        if cached_df is not None:
            return cached_df
            
        import time; time.sleep(0.35)
        fina_df = pro.fina_indicator(ts_code=ts_code, start_date=start_date)
        
        if not fina_df.empty:
            db_manager.set_tushare_cache('fina_indicator', cache_key, fetch_date, fina_df)
            
        return fina_df
    except Exception as e:
        logger.debug(f"获取{ts_code}的财务指标数据时出错: {e}")
        return pd.DataFrame()

@lru_cache(maxsize=1024)
def get_cashflow(ts_code, start_date=None):
    """
    获取现金流量表数据
    
    Args:
        ts_code: 股票代码
        start_date: 开始日期 (YYYYMMDD格式)
    
    Returns:
        DataFrame: 包含现金流量表数据，主要关注 n_cashflow_act (经营活动产生的现金流量净额)
    """
    try:
        from database import db_manager
        fetch_date = datetime.now().strftime('%Y%m%d')
        cache_key = f"{ts_code}_{start_date}" if start_date else ts_code
        cached_df = db_manager.get_tushare_cache('cashflow', cache_key, fetch_date)
        if cached_df is not None:
            return cached_df
            
        import time; time.sleep(0.35)
        cashflow_df = pro.cashflow(ts_code=ts_code, start_date=start_date, 
                                    fields='ts_code,ann_date,end_date,n_cashflow_act')
                                    
        if not cashflow_df.empty:
            db_manager.set_tushare_cache('cashflow', cache_key, fetch_date, cashflow_df)
            
        return cashflow_df
    except Exception as e:
        logger.debug(f"获取{ts_code}的现金流量表数据时出错: {e}")
        return pd.DataFrame()

def is_market_open():
    """
    检查当前是否处于交易时间
    
    Returns:
        bool: 当前是否在交易时间内
    """
    now = datetime.now()
    current_time = now.time()
    
    # 中国股市交易时间:
    # 上午: 9:30 - 11:30
    # 下午: 13:00 - 15:00
    morning_start = datetime.strptime('09:30', '%H:%M').time()
    morning_end = datetime.strptime('11:30', '%H:%M').time()
    afternoon_start = datetime.strptime('13:00', '%H:%M').time()
    afternoon_end = datetime.strptime('15:00', '%H:%M').time()
    
    is_trading_time = (
        (morning_start <= current_time <= morning_end) or
        (afternoon_start <= current_time <= afternoon_end)
    )
    
    logger.debug(f"当前时间: {current_time}, 是否在交易时间: {is_trading_time}")
    return is_trading_time

def is_weekend():
    """
    检查当前是否是周末
    
    Returns:
        bool: 当前是否是周末
    """
    return datetime.now().weekday() >= 5

def get_realtime_daily_data(ts_code):
    """
    获取未闭市时段的实时日K数据
    
    对于未闭市的交易日，调用daily接口获取当日的实时交易数据
    
    Args:
        ts_code: 股票代码
    
    Returns:
        DataFrame: 包含实时日K数据的DataFrame，如果没有数据则返回空DataFrame
    """
    try:
        # 检查是否在交易时间内
        if is_weekend():
            logger.debug("当前是周末，无法获取实时数据")
            return pd.DataFrame()
        
        if not is_market_open():
            logger.debug("当前不在交易时间，无法获取实时数据")
            return pd.DataFrame()
        
        # 获取当前日期
        today = datetime.now().strftime('%Y%m%d')
        
        # 调用daily接口获取数据
        # 当日数据会在交易时段内持续更新
        realtime_df = pro.daily(ts_code=ts_code, start_date=today, end_date=today)
        
        if not realtime_df.empty:
            logger.debug(f"获取到{ts_code}的实时日K数据")
        else:
            logger.debug(f"未能获取到{ts_code}的实时日K数据，可能尚未开始交易")
        
        return realtime_df
        
    except Exception as e:
        logger.debug(f"获取{ts_code}实时日K数据时出错: {e}")
        return pd.DataFrame()

def get_realtime_daily_data_batch(ts_code_list):
    """
    批量获取未闭市时段的实时日K数据
    
    Args:
        ts_code_list: 股票代码列表
    
    Returns:
        DataFrame: 包含所有股票实时日K数据的DataFrame
    """
    try:
        # 检查是否在交易时间内
        if is_weekend() or not is_market_open():
            return pd.DataFrame()
        
        today = datetime.now().strftime('%Y%m%d')
        
        realtime_data_list = []
        batch_size = 100
        
        for i in range(0, len(ts_code_list), batch_size):
            batch_ts_codes = ts_code_list[i:i+batch_size]
            ts_code_str = ','.join(batch_ts_codes)
            
            batch_data = pro.daily(ts_code=ts_code_str, start_date=today, end_date=today)
            
            if not batch_data.empty:
                realtime_data_list.append(batch_data)
        
        if realtime_data_list:
            return pd.concat(realtime_data_list, ignore_index=True)
        else:
            return pd.DataFrame()
            
    except Exception as e:
        logger.debug(f"批量获取实时日K数据时出错: {e}")
        return pd.DataFrame()