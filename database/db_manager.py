import sqlite3
import logging
from datetime import datetime
import pandas as pd
from io import StringIO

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
            vol REAL,
            PRIMARY KEY (ts_code, trade_date)
        )
    ''')
    try:
        cursor.execute("ALTER TABLE daily_data ADD COLUMN vol REAL")
    except sqlite3.OperationalError:
        pass
    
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
            win_rate_10d REAL,
            win_rate_samples INTEGER,
            expire_time TEXT,
            cache_key TEXT
        )
    ''')
    
    try:
        cursor.execute("ALTER TABLE filtered_stocks ADD COLUMN win_rate_10d REAL")
    except sqlite3.OperationalError:
        pass
    try:
        cursor.execute("ALTER TABLE filtered_stocks ADD COLUMN win_rate_samples INTEGER")
    except sqlite3.OperationalError:
        pass
    try:
        cursor.execute("ALTER TABLE filtered_stocks ADD COLUMN netprofit_yoy_t0 TEXT")
    except sqlite3.OperationalError:
        pass
    try:
        cursor.execute("ALTER TABLE filtered_stocks ADD COLUMN netprofit_yoy_t1 TEXT")
    except sqlite3.OperationalError:
        pass

    
    
    # 建立 tushare API 请求的本地按日缓存表
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS tushare_cache (
            api_name TEXT,
            ts_code TEXT,
            fetch_date TEXT,
            data_json TEXT,
            PRIMARY KEY (api_name, ts_code, fetch_date)
        )
    ''')

    # Prediction & backtest tables
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS kline_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts_code TEXT NOT NULL,
            stock_name TEXT,
            prediction_date TEXT NOT NULL,
            version INTEGER NOT NULL DEFAULT 1,
            calibration_params TEXT,
            ai_factors TEXT,
            status TEXT DEFAULT 'active',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(ts_code, prediction_date, version)
        )
    ''')

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS kline_prediction_candles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id INTEGER NOT NULL,
            trade_date TEXT NOT NULL,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            vol REAL,
            FOREIGN KEY (prediction_id) REFERENCES kline_predictions(id)
        )
    ''')

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS kline_backtest_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id INTEGER NOT NULL,
            backtest_date TEXT NOT NULL,
            days_compared INTEGER,
            direction_accuracy REAL,
            avg_price_deviation REAL,
            max_price_deviation REAL,
            close_rmse REAL,
            trend_correlation REAL,
            detail_json TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (prediction_id) REFERENCES kline_predictions(id)
        )
    ''')

    conn.commit()
    conn.close()

def get_tushare_cache(api_name, ts_code, fetch_date):
    """
    从数据库读取当天的 TuShare API 缓存结果
    """
    try:
        conn = sqlite3.connect('stock_data.db')
        cursor = conn.cursor()
        cursor.execute("SELECT data_json FROM tushare_cache WHERE api_name=? AND ts_code=? AND fetch_date=?", (api_name, ts_code, fetch_date))
        row = cursor.fetchone()
        conn.close()
        
        if row and row[0]:
            df = pd.read_json(StringIO(row[0]), orient='split')
            return df
        return None
    except Exception as e:
        logger.error(f"读取 TuShare 缓存时出错({api_name}, {ts_code}): {e}")
        return None

def set_tushare_cache(api_name, ts_code, fetch_date, df):
    """
    将 TuShare API 的结果按日缓存到数据库
    """
    try:
        if df is None or df.empty:
            return
        conn = sqlite3.connect('stock_data.db')
        cursor = conn.cursor()
        data_json = df.to_json(orient='split', date_format='iso')
        cursor.execute('''
            INSERT OR REPLACE INTO tushare_cache (api_name, ts_code, fetch_date, data_json)
            VALUES (?, ?, ?, ?)
        ''', (api_name, ts_code, fetch_date, data_json))
        conn.commit()
        conn.close()
    except Exception as e:
        logger.error(f"写入 TuShare 缓存时出错({api_name}, {ts_code}): {e}")

def get_history_data_from_cache(ts_code, end_date, limit=31, force_return=False):
    """
    从缓存获取历史数据
    """
    conn = sqlite3.connect('stock_data.db')
    cursor = conn.cursor()
    
    # 尝试从缓存获取数据
    cursor.execute('''
        SELECT trade_date, close, vol FROM daily_data 
        WHERE ts_code = ? AND trade_date <= ? 
        ORDER BY trade_date DESC LIMIT ?
    ''', (ts_code, end_date, limit))
    
    cached_data = cursor.fetchall()
    conn.close()
    
    # 如果缓存中有足够数据，或者允许强制返回，并且vol不为空，直接返回
    if len(cached_data) >= limit or force_return:
        if len(cached_data) == 0:
            return None
        df = pd.DataFrame(cached_data, columns=['trade_date', 'close', 'vol'])
        if df['vol'].isnull().any():
            return None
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

def get_earliest_cached_date(ts_code):
    """
    获取缓存中最老的交易日期
    """
    try:
        conn = sqlite3.connect('stock_data.db')
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT MIN(trade_date) FROM daily_data WHERE ts_code = ?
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
            vol = row.get('vol', None)
            cursor.execute('''
                INSERT OR REPLACE INTO daily_data (ts_code, trade_date, close, vol)
                VALUES (?, ?, ?, ?)
            ''', (ts_code, row['trade_date'], row['close'], vol))
        
        conn.commit()
        conn.close()

def get_filtered_stocks_from_db(trade_date, cache_key=None):
    """
    从数据库获取当天的筛选结果
    """
    try:
        conn = sqlite3.connect('stock_data.db')
        cursor = conn.cursor()

        sql = '''
            SELECT ts_code, code, market_code, chinese_name, industry, close, pe,
                pb, total_mv, pct_chg_30d, avg_roe, positive_cash_flow, debt_ratio,
                win_rate_10d, win_rate_samples, netprofit_yoy_t0, netprofit_yoy_t1
            FROM filtered_stocks
            WHERE expire_time >= datetime('now', 'localtime')
            AND trade_date = ?
        '''
        if cache_key:
            sql += " AND cache_key = ?"
        
        # 查询当天的筛选结果
        cursor.execute(sql, (trade_date,) + ((cache_key,) if cache_key else ()))
        
        rows = cursor.fetchall()
        conn.close()
        
        if rows:
            # 转换为DataFrame
            columns = ['ts_code', '代码', '市场代码', '股票中文名', '所属板块', 'close', 'pe', 'pb', 'total_mv', 
                      'pct_chg_30d', 'avg_roe', 'positive_cash_flow', 'debt_ratio', 'win_rate_10d', 'win_rate_samples',
                      'netprofit_yoy_t0', 'netprofit_yoy_t1']
            df = pd.DataFrame(rows, columns=columns)
            return df
        else:
            return None
    except Exception as e:
        logger.error(f"从数据库获取筛选结果时出错: {e}")
        return None

def save_filtered_stocks_to_db(df, trade_date, cache_key=None):
    """
    将筛选结果保存到数据库
    """
    try:
        conn = sqlite3.connect('stock_data.db')
        cursor = conn.cursor()
        
        # 删除之前的筛选结果
        if cache_key:
            cursor.execute("DELETE FROM filtered_stocks WHERE trade_date = ? AND cache_key = ?", (trade_date, cache_key))
        else:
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
            win_rate_10d = row.get('win_rate_10d') or row.get('10日胜率')
            win_rate_samples = row.get('win_rate_samples') or row.get('样本数')
            netprofit_yoy_t0 = row.get('netprofit_yoy_t0') or row.get('净利润增速(近期)')
            netprofit_yoy_t1 = row.get('netprofit_yoy_t1') or row.get('净利润增速(上期)')
            
            cursor.execute('''
                INSERT OR REPLACE INTO filtered_stocks 
                (ts_code, trade_date, code, market_code, chinese_name, industry, close, pe, pb, total_mv, 
                 pct_chg_30d, avg_roe, positive_cash_flow, debt_ratio, win_rate_10d, win_rate_samples, netprofit_yoy_t0, netprofit_yoy_t1, expire_time, cache_key)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                ts_code, trade_date, code, market_code, chinese_name, industry,
                close, pe, pb, total_mv, pct_chg_30d, 
                avg_roe, int(positive_cash_flow) if not pd.isna(positive_cash_flow) else None,
                debt_ratio, win_rate_10d if pd.notna(win_rate_10d) else None, win_rate_samples if pd.notna(win_rate_samples) else None, 
                str(netprofit_yoy_t0) if pd.notna(netprofit_yoy_t0) else None, 
                str(netprofit_yoy_t1) if pd.notna(netprofit_yoy_t1) else None, 
                expire_time.strftime('%Y-%m-%d %H:%M:%S'), cache_key
            ))
        
        conn.commit()
        conn.close()
        logger.info(f"成功保存{len(df)}条筛选结果到数据库")
    except Exception as e:
        logger.error(f"保存筛选结果到数据库时出错: {e}")

def clear_filtered_cache():
    """
    清除当天筛选结果缓存
    """
    try:
        conn = sqlite3.connect('stock_data.db')
        cursor = conn.cursor()
        cursor.execute("DELETE FROM filtered_stocks")
        conn.commit()
        conn.close()
        logger.info("成功清除所有筛选缓存")
        return True, "✅ 缓存已清除"
    except Exception as e:
        logger.error(f"清除缓存时出错: {e}")
        return False, f"❌ 清除缓存失败: {str(e)}"

def update_win_rate_to_db(ts_code, win_rate_10d, samples):
    """
    将计算完成的胜率更新到今日缓存中
    """
    try:
        conn = sqlite3.connect('stock_data.db')
        cursor = conn.cursor()
        cursor.execute('''
            UPDATE filtered_stocks 
            SET win_rate_10d = ?, win_rate_samples = ?
            WHERE ts_code = ? AND expire_time >= datetime('now', 'localtime')
        ''', (win_rate_10d, samples, ts_code))
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        logger.error(f"更新胜率到数据库时出错: {e}")
        return False


# ═══════════════════════════════════════════════════════════════════════════════
# Prediction persistence
# ═══════════════════════════════════════════════════════════════════════════════

def save_kline_prediction(ts_code, stock_name, prediction_date,
                          calibration_params, ai_factors, candles_df):
    """
    Save a K-line prediction result set.
    Auto-assigns version (1-5). If 5 versions exist, overwrites the oldest.
    Returns (success, message).
    """
    MAX_VERSIONS = 5
    try:
        conn = sqlite3.connect('stock_data.db')
        cursor = conn.cursor()

        # Check existing versions for this stock on this date
        cursor.execute(
            'SELECT id, version FROM kline_predictions '
            'WHERE ts_code=? AND prediction_date=? ORDER BY version',
            (ts_code, prediction_date),
        )
        existing = cursor.fetchall()

        if len(existing) < MAX_VERSIONS:
            # Assign next available version
            used_versions = {row[1] for row in existing}
            version = next(v for v in range(1, MAX_VERSIONS + 1) if v not in used_versions)
        else:
            # Overwrite oldest (lowest id)
            oldest_id = existing[0][0]
            version = existing[0][1]
            cursor.execute('DELETE FROM kline_prediction_candles WHERE prediction_id=?', (oldest_id,))
            cursor.execute('DELETE FROM kline_backtest_results WHERE prediction_id=?', (oldest_id,))
            cursor.execute('DELETE FROM kline_predictions WHERE id=?', (oldest_id,))
            logger.info(f"Overwriting oldest prediction id={oldest_id} for {ts_code} on {prediction_date}")

        cursor.execute(
            'INSERT INTO kline_predictions '
            '(ts_code, stock_name, prediction_date, version, calibration_params, ai_factors) '
            'VALUES (?, ?, ?, ?, ?, ?)',
            (ts_code, stock_name, prediction_date, version, calibration_params, ai_factors),
        )
        prediction_id = cursor.lastrowid

        # Insert candle data
        for _, row in candles_df.iterrows():
            cursor.execute(
                'INSERT INTO kline_prediction_candles '
                '(prediction_id, trade_date, open, high, low, close, vol) '
                'VALUES (?, ?, ?, ?, ?, ?, ?)',
                (prediction_id, row['trade_date'], row['open'], row['high'],
                 row['low'], row['close'], row['vol']),
            )

        conn.commit()
        conn.close()

        logger.info(
            f"Saved prediction: {ts_code} date={prediction_date} v{version} "
            f"({len(candles_df)} candles)"
        )
        return True, f"✅ 预测已保存: {stock_name} v{version} ({prediction_date})"

    except Exception as e:
        logger.error(f"Failed to save prediction: {e}", exc_info=True)
        return False, f"❌ 保存失败: {str(e)}"


def get_kline_predictions(ts_code=None):
    """
    Get list of saved predictions. If ts_code is None, returns all.
    Returns list of dicts.
    """
    try:
        conn = sqlite3.connect('stock_data.db')
        cursor = conn.cursor()

        if ts_code:
            cursor.execute(
                'SELECT id, ts_code, stock_name, prediction_date, version, '
                'calibration_params, ai_factors, status, created_at '
                'FROM kline_predictions WHERE ts_code=? ORDER BY prediction_date DESC, version',
                (ts_code,),
            )
        else:
            cursor.execute(
                'SELECT id, ts_code, stock_name, prediction_date, version, '
                'calibration_params, ai_factors, status, created_at '
                'FROM kline_predictions ORDER BY prediction_date DESC, version',
            )

        rows = cursor.fetchall()
        conn.close()

        return [
            {
                'id': r[0], 'ts_code': r[1], 'stock_name': r[2],
                'prediction_date': r[3], 'version': r[4],
                'calibration_params': r[5], 'ai_factors': r[6],
                'status': r[7], 'created_at': r[8],
            }
            for r in rows
        ]
    except Exception as e:
        logger.error(f"Failed to get predictions: {e}")
        return []


def get_kline_prediction_by_id(prediction_id):
    """Get a single prediction record by ID. Returns dict or None."""
    try:
        conn = sqlite3.connect('stock_data.db')
        cursor = conn.cursor()
        cursor.execute(
            'SELECT id, ts_code, stock_name, prediction_date, version, '
            'calibration_params, ai_factors, status, created_at '
            'FROM kline_predictions WHERE id=?',
            (prediction_id,),
        )
        r = cursor.fetchone()
        conn.close()

        if r:
            return {
                'id': r[0], 'ts_code': r[1], 'stock_name': r[2],
                'prediction_date': r[3], 'version': r[4],
                'calibration_params': r[5], 'ai_factors': r[6],
                'status': r[7], 'created_at': r[8],
            }
        return None
    except Exception as e:
        logger.error(f"Failed to get prediction by id: {e}")
        return None


def get_kline_prediction_candles(prediction_id):
    """Get predicted candles for a prediction. Returns DataFrame."""
    try:
        conn = sqlite3.connect('stock_data.db')
        cursor = conn.cursor()
        cursor.execute(
            'SELECT trade_date, open, high, low, close, vol '
            'FROM kline_prediction_candles WHERE prediction_id=? ORDER BY trade_date',
            (prediction_id,),
        )
        rows = cursor.fetchall()
        conn.close()

        if rows:
            return pd.DataFrame(rows, columns=['trade_date', 'open', 'high', 'low', 'close', 'vol'])
        return pd.DataFrame()
    except Exception as e:
        logger.error(f"Failed to get prediction candles: {e}")
        return pd.DataFrame()


def delete_kline_prediction(prediction_id):
    """Delete a prediction and its associated candles and backtest results."""
    try:
        conn = sqlite3.connect('stock_data.db')
        cursor = conn.cursor()
        cursor.execute('DELETE FROM kline_prediction_candles WHERE prediction_id=?', (prediction_id,))
        cursor.execute('DELETE FROM kline_backtest_results WHERE prediction_id=?', (prediction_id,))
        cursor.execute('DELETE FROM kline_predictions WHERE id=?', (prediction_id,))
        conn.commit()
        conn.close()
        return True, "✅ 预测记录已删除"
    except Exception as e:
        logger.error(f"Failed to delete prediction: {e}")
        return False, f"❌ 删除失败: {str(e)}"


# ═══════════════════════════════════════════════════════════════════════════════
# Backtest result persistence
# ═══════════════════════════════════════════════════════════════════════════════

def save_backtest_result(prediction_id, backtest_date, days_compared,
                         direction_accuracy, avg_price_deviation,
                         max_price_deviation, close_rmse,
                         trend_correlation, detail_json):
    """Save a backtest result."""
    try:
        conn = sqlite3.connect('stock_data.db')
        cursor = conn.cursor()
        cursor.execute(
            'INSERT INTO kline_backtest_results '
            '(prediction_id, backtest_date, days_compared, direction_accuracy, '
            'avg_price_deviation, max_price_deviation, close_rmse, '
            'trend_correlation, detail_json) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (prediction_id, backtest_date, days_compared,
             direction_accuracy, avg_price_deviation, max_price_deviation,
             close_rmse, trend_correlation, detail_json),
        )
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        logger.error(f"Failed to save backtest result: {e}")
        return False


def get_backtest_history(prediction_id=None):
    """
    Get backtest history. If prediction_id is given, filter by it.
    Returns list of dicts.
    """
    try:
        conn = sqlite3.connect('stock_data.db')
        cursor = conn.cursor()

        if prediction_id:
            cursor.execute(
                'SELECT br.*, kp.ts_code, kp.stock_name, kp.prediction_date, kp.version '
                'FROM kline_backtest_results br '
                'JOIN kline_predictions kp ON br.prediction_id = kp.id '
                'WHERE br.prediction_id=? ORDER BY br.created_at DESC',
                (prediction_id,),
            )
        else:
            cursor.execute(
                'SELECT br.*, kp.ts_code, kp.stock_name, kp.prediction_date, kp.version '
                'FROM kline_backtest_results br '
                'JOIN kline_predictions kp ON br.prediction_id = kp.id '
                'ORDER BY br.created_at DESC',
            )

        rows = cursor.fetchall()
        cols = [desc[0] for desc in cursor.description]
        conn.close()

        return [dict(zip(cols, r)) for r in rows]
    except Exception as e:
        logger.error(f"Failed to get backtest history: {e}")
        return []