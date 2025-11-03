import tushare as ts
import pandas as pd
from datetime import datetime, timedelta
import logging
from dotenv import load_dotenv
import os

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
    从API获取历史数据
    """
    try:
        hist_df = pro.daily(ts_code=ts_code, end_date=end_date, limit=limit)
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
        latest_trade_date = trade_days.iloc[1]['cal_date']
        logger.info(f"最近的交易日为: {latest_trade_date}")
        return latest_trade_date
    else:
        # 如果没有获取到最近的交易日，则尝试使用更长的时间范围
        logger.warning("最近30天无交易日，尝试扩展到60天范围")
        start_date = (datetime.now() - timedelta(days=60)).strftime('%Y%m%d')
        trade_cal = pro.trade_cal(exchange='SSE', start_date=start_date, end_date=end_date)
        trade_days = trade_cal[trade_cal['is_open'] == 1].sort_values('cal_date', ascending=False)
        
        if not trade_days.empty:
            latest_trade_date = trade_days.iloc[1]['cal_date']
            logger.info(f"扩展后最近的交易日为: {latest_trade_date}")
            return latest_trade_date
        else:
            # 如果仍然没有获取到最近的交易日，报错退出
            logger.error("最近60天无交易日，请检查数据源")
            return None

def get_daily_basic_data(trade_date):
    """
    获取指定交易日的基本面数据
    """
    logger.info("开始获取基本面数据")
    df = pro.daily_basic(trade_date=trade_date, fields='ts_code,close,pe,pb,total_mv')
    logger.info(f"获取到{len(df)}条基本面数据")
    return df

def get_stock_basic_info(ts_code):
    """
    获取股票基本信息
    """
    try:
        basic_info = pro.stock_basic(ts_code=ts_code)
        return basic_info
    except Exception as e:
        logger.debug(f"获取{ts_code}基本信息时出错: {e}")
        return pd.DataFrame()

def get_fina_indicator(ts_code, start_date=None):
    """
    获取财务指标数据
    """
    try:
        fina_df = pro.fina_indicator(ts_code=ts_code, start_date=start_date)
        return fina_df
    except Exception as e:
        logger.debug(f"获取{ts_code}的财务指标数据时出错: {e}")
        return pd.DataFrame()