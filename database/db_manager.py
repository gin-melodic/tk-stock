import sqlite3
import logging
from datetime import datetime
import pandas as pd

logger = logging.getLogger(__name__)

def init_db():
    """
    初始化SQLite数据库
    """
    conn = sqlite3.connect('stock_data.db')
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS daily_data (
            ts_code TEXT,
            trade_date TEXT,
            close REAL,
            PRIMARY KEY (ts_code, trade_date)
        )
    ''')
    
    # 创建保存最终筛选结果的表
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS filtered_stocks (
            ts_code TEXT PRIMARY KEY,
            trade_date TEXT,
            code TEXT,
            market_code TEXT,
            chinese_name TEXT,
            industry TEXT,
            close REAL,
            pe REAL,
            pb REAL,
            total_mv REAL,
            pct_chg_30d REAL,
            avg_roe REAL,
            positive_cash_flow INTEGER,
            debt_ratio REAL,
            expire_time TEXT
        )
    ''')
    
    conn.commit()
    conn.close()

def get_history_data_from_cache(ts_code, end_date, limit=31):
    """
    从缓存获取历史数据
    """
    conn = sqlite3.connect('stock_data.db')
    cursor = conn.cursor()
    
    # 尝试从缓存获取数据
    cursor.execute('''
        SELECT trade_date, close FROM daily_data 
        WHERE ts_code = ? AND trade_date <= ? 
        ORDER BY trade_date DESC LIMIT ?
    ''', (ts_code, end_date, limit))
    
    cached_data = cursor.fetchall()
    conn.close()
    
    # 如果缓存中有足够数据，直接返回
    if len(cached_data) >= limit:
        df = pd.DataFrame(cached_data, columns=['trade_date', 'close'])
        return df
    else:
        return None

def get_latest_cached_date(ts_code):
    """
    获取缓存中最新的交易日期
    """
    try:
        conn = sqlite3.connect('stock_data.db')
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT MAX(trade_date) FROM daily_data WHERE ts_code = ?
        ''', (ts_code,))
        
        result = cursor.fetchone()
        conn.close()
        
        return result[0] if result else None
    except Exception as e:
        logger.error(f"获取最新缓存日期时出错: {e}")
        return None

def save_history_data_to_cache(ts_code, hist_df):
    """
    将历史数据保存到缓存
    """
    if not hist_df.empty:
        conn = sqlite3.connect('stock_data.db')
        cursor = conn.cursor()
        
        # 将新数据存入缓存
        for _, row in hist_df.iterrows():
            cursor.execute('''
                INSERT OR REPLACE INTO daily_data (ts_code, trade_date, close)
                VALUES (?, ?, ?)
            ''', (ts_code, row['trade_date'], row['close']))
        
        conn.commit()
        conn.close()

def get_filtered_stocks_from_db(trade_date):
    """
    从数据库获取当天的筛选结果
    """
    try:
        conn = sqlite3.connect('stock_data.db')
        cursor = conn.cursor()
        
        # 查询当天的筛选结果
        cursor.execute('''
            SELECT ts_code, code, market_code, chinese_name, industry, close, pe, pb, total_mv, 
                   pct_chg_30d, avg_roe, positive_cash_flow, debt_ratio
            FROM filtered_stocks 
            WHERE trade_date = ?
            AND expire_time >= datetime('now', 'localtime')
        ''', (trade_date,))
        
        rows = cursor.fetchall()
        conn.close()
        
        if rows:
            # 转换为DataFrame
            columns = ['ts_code', '代码', '市场代码', '股票中文名', '所属板块', 'close', 'pe', 'pb', 'total_mv', 
                      'pct_chg_30d', 'avg_roe', 'positive_cash_flow', 'debt_ratio']
            df = pd.DataFrame(rows, columns=columns)
            return df
        else:
            return None
    except Exception as e:
        logger.error(f"从数据库获取筛选结果时出错: {e}")
        return None

def save_filtered_stocks_to_db(df, trade_date):
    """
    将筛选结果保存到数据库
    """
    try:
        conn = sqlite3.connect('stock_data.db')
        cursor = conn.cursor()
        
        # 删除之前的筛选结果
        cursor.execute("DELETE FROM filtered_stocks WHERE trade_date = ?", (trade_date,))
        
        # 计算当天23:59的过期时间
        expire_time = datetime.strptime(trade_date, '%Y%m%d').replace(hour=23, minute=59, second=59)
        
        # 插入新的筛选结果
        for _, row in df.iterrows():
            # 确保正确获取ts_code，可能在不同调用中列名不同
            ts_code = row.get('ts_code') or row.get('代码')
            code = row.get('代码') or (ts_code.split('.')[0] if ts_code and '.' in ts_code else None)
            market_code = row.get('市场代码') or (ts_code.split('.')[1] if ts_code and '.' in ts_code else None)
            chinese_name = row.get('股票中文名') or row.get('chinese_name')
            industry = row.get('所属板块') or row.get('industry')
            close = row.get('close') or row.get('收盘价')
            pe = row.get('pe') or row.get('市盈率')
            pb = row.get('pb') or row.get('市净率')
            total_mv = row.get('total_mv') or row.get('总市值')
            pct_chg_30d = row.get('pct_chg_30d') or row.get('30日跌幅')
            avg_roe = row.get('avg_roe') or row.get('平均ROE')
            positive_cash_flow = row.get('positive_cash_flow') or row.get('正现金流')
            debt_ratio = row.get('debt_ratio') or row.get('负债比率')
            
            cursor.execute('''
                INSERT OR REPLACE INTO filtered_stocks 
                (ts_code, trade_date, code, market_code, chinese_name, industry, close, pe, pb, total_mv, 
                 pct_chg_30d, avg_roe, positive_cash_flow, debt_ratio, expire_time)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                ts_code, trade_date, code, market_code, chinese_name, industry,
                close, pe, pb, total_mv, pct_chg_30d, 
                avg_roe, int(positive_cash_flow) if not pd.isna(positive_cash_flow) else None,
                debt_ratio, expire_time.strftime('%Y-%m-%d %H:%M:%S')
            ))
        
        conn.commit()
        conn.close()
        logger.info(f"成功保存{len(df)}条筛选结果到数据库")
    except Exception as e:
        logger.error(f"保存筛选结果到数据库时出错: {e}")