import pandas as pd
import time
import logging
from services import tushare_service, core_logic

logger = logging.getLogger(__name__)

def listen_realtime_data(stocks_df):
    """
    实时监听股票数据
    对于未闭市时段，会实时获取当日的交易数据
    """
    logger.info("开始实时监听股票数据...")
    print("正在监听以下股票的实时数据:")
    
    # 显示需要监听的股票
    print(stocks_df[['代码', '市场代码', '股票中文名', '所属板块']])
    
    # 获取实时行情数据
    ts_codes = stocks_df['ts_code'].tolist()
    
    while True:
        try:
            # 检查是否在交易时间内
            if tushare_service.is_weekend():
                print("\n当前是周末，停止监听")
                break
            
            if not tushare_service.is_market_open():
                print("\n当前不在交易时间，30秒后重试...")
                time.sleep(30)
                continue
            
            # 获取实时数据 - 使用批量获取实时日K数据函数
            realtime_data = tushare_service.get_realtime_daily_data_batch(ts_codes)
            
            if not realtime_data.empty:
                print("\n实时行情数据:")
                # 确保数值列是数值类型
                numeric_columns = ['close', 'open', 'high', 'low', 'pre_close', 'change', 'pct_chg', 'vol', 'amount']
                for col in numeric_columns:
                    if col in realtime_data.columns:
                        realtime_data[col] = pd.to_numeric(realtime_data[col], errors='coerce')
                
                print(realtime_data[['ts_code', 'close', 'open', 'pre_close', 'change', 'pct_chg', 'vol']])
                
                # 计算并显示一些关键指标
                if 'change' in realtime_data.columns and 'pct_chg' in realtime_data.columns and 'vol' in realtime_data.columns:
                    # 移除NaN值
                    valid_data = realtime_data.dropna(subset=['change', 'pct_chg', 'vol'])
                    
                    if not valid_data.empty:
                        max_change_idx = valid_data['change'].idxmax()
                        min_change_idx = valid_data['change'].idxmin()
                        
                        max_change_stock = valid_data.loc[max_change_idx]
                        min_change_stock = valid_data.loc[min_change_idx]
                        
                        print(f"\n涨幅最大的股票: {max_change_stock['ts_code']}, 涨幅: {max_change_stock['pct_chg']:.2f}%")
                        print(f"跌幅最大的股票: {min_change_stock['ts_code']}, 跌幅: {min_change_stock['pct_chg']:.2f}%")
                        print(f"平均成交量: {valid_data['vol'].mean():.0f}")
            else:
                print("暂无实时数据（可能不在交易时间）")
            
            # 每隔30秒更新一次
            time.sleep(30)
            
        except KeyboardInterrupt:
            print("\n停止监听")
            break
        except Exception as e:
            logger.error(f"获取实时数据时出错: {e}")
            time.sleep(30)