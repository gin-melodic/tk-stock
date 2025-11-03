import tushare as ts
import pandas as pd
from datetime import datetime
import logging
import argparse
import time
from database import db_manager
from services import tushare_service, core_logic

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def listen_realtime_data(stocks_df):
    """
    实时监听股票数据
    """
    logger.info("开始实时监听股票数据...")
    print("正在监听以下股票的实时数据:")
    
    # 显示需要监听的股票
    print(stocks_df[['代码', '市场代码', '股票中文名', '所属板块']])
    
    # 获取实时行情数据
    ts_codes = stocks_df['ts_code'].tolist()
    
    while True:
        try:
            # 获取实时数据
            realtime_data = tushare_service.pro.realtime_quote(ts_code=ts_codes)
            
            if not realtime_data.empty:
                print("\n实时行情数据:")
                # 确保数值列是数值类型
                numeric_columns = ['price', 'open', 'pre_close', 'change', 'pct_chg', 'turnover_rate']
                for col in numeric_columns:
                    if col in realtime_data.columns:
                        realtime_data[col] = pd.to_numeric(realtime_data[col], errors='coerce')
                
                print(realtime_data[['ts_code', 'price', 'open', 'pre_close', 'change', 'pct_chg', 'turnover_rate']])
                
                # 计算并显示一些关键指标
                if 'change' in realtime_data.columns and 'pct_chg' in realtime_data.columns and 'turnover_rate' in realtime_data.columns:
                    # 移除NaN值
                    valid_data = realtime_data.dropna(subset=['change', 'pct_chg', 'turnover_rate'])
                    
                    if not valid_data.empty:
                        max_change_idx = valid_data['change'].idxmax()
                        min_change_idx = valid_data['change'].idxmin()
                        
                        max_change_stock = valid_data.loc[max_change_idx]
                        min_change_stock = valid_data.loc[min_change_idx]
                        
                        print(f"\n涨幅最大的股票: {max_change_stock['ts_code']}, 涨幅: {max_change_stock['pct_chg']:.2f}%")
                        print(f"跌幅最大的股票: {min_change_stock['ts_code']}, 跌幅: {min_change_stock['pct_chg']:.2f}%")
                        print(f"平均换手率: {valid_data['turnover_rate'].mean():.2f}%")
            
            # 每隔30秒更新一次
            time.sleep(30)
            
        except KeyboardInterrupt:
            print("\n停止监听")
            break
        except Exception as e:
            logger.error(f"获取实时数据时出错: {e}")
            time.sleep(30)

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='股票筛选程序')
    parser.add_argument('--listen', action='store_true', help='实时监听结果集中的股票数据')
    args = parser.parse_args()

    # 使用核心业务逻辑执行股票筛选
    status, result_df = core_logic.run_stock_selection(30, 40, 40, 20)
    
    if result_df is not None and not result_df.empty:
        print(status)
        print(result_df)
        # 如果有--listen参数，则监听实时数据
        if args.listen:
            listen_realtime_data(result_df)
    else:
        print(status)
        
        # 如果是数据库中获取的缓存数据，也尝试显示
        end_date = datetime.now().strftime('%Y%m%d')
        cached_results = db_manager.get_filtered_stocks_from_db(end_date)
        if cached_results is not None and not cached_results.empty:
            print("从数据库获取的当天筛选结果:")
            print(cached_results)
            # 如果有--listen参数，则监听实时数据
            if args.listen:
                listen_realtime_data(cached_results)

if __name__ == "__main__":
    main()
