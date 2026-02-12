import tushare as ts
import pandas as pd
from datetime import datetime, timedelta
import os
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# 设置 Tushare token
token = os.getenv('TUSHARE_TOKEN')
if not token:
    print("Error: TUSHARE_TOKEN not found in environment variables.")
    exit(1)

ts.set_token(token)
pro = ts.pro_api()

def check_data_availability():
    print("=== 检查当前日期股票数据可用性 ===")
    current_time = datetime.now()
    print(f"当前系统时间: {current_time}")
    
    today_str = current_time.strftime('%Y%m%d')
    print(f"今天的日期字符串: {today_str}")

    # 1. 检查交易日历
    print("\n[交易日历检查]")
    try:
        # 获取最近的交易日历
        start_date = (datetime.now() - timedelta(days=10)).strftime('%Y%m%d')
        df_cal = pro.trade_cal(exchange='SSE', start_date=start_date, end_date=today_str)
        # 筛选交易日并按日期倒序排列
        open_days = df_cal[df_cal['is_open'] == 1].sort_values('cal_date', ascending=False)
        
        print(f"最近5个交易日:")
        print(open_days.head(5)[['cal_date', 'is_open']])
        
        if open_days.empty:
            print("在查询范围内没有找到交易日。")
            return

        latest_open_day = open_days.iloc[0]['cal_date']
        print(f"\n最近的交易日是: {latest_open_day}")
        
        # 检查是否是今天
        if latest_open_day == today_str:
            print("今天是交易日")
        else:
            print(f"今天不是交易日，最近的是: {latest_open_day}")
            
    except Exception as e:
        print(f"获取交易日历时出错: {e}")
        return

    # 2. 检查daily_basic数据
    print(f"\n[daily_basic数据检查 - {latest_open_day}]")
    try:
        # 尝试获取最近交易日的daily_basic数据
        df_basic = pro.daily_basic(trade_date=latest_open_day)
        
        if df_basic.empty:
            print(f"ERROR: daily_basic接口在{latest_open_day}没有返回数据！")
            print("这可能是由于以下原因之一：")
            print("- Tushare积分不足获取该数据")
            print("- 该日期的数据尚未处理完成")
            print("- 今天不是交易日，因此没有当日数据")
        else:
            print(f"SUCCESS: daily_basic接口返回了 {len(df_basic)} 条数据")
            print("前5条数据示例:")
            print(df_basic[['ts_code', 'close', 'pe', 'pb', 'total_mv']].head())
            
    except Exception as e:
        print(f"获取daily_basic数据时出错: {e}")

    # 3. 检查daily数据
    print(f"\n[daily数据检查 - {latest_open_day}]")
    try:
        # 尝试获取最近交易日的daily数据
        df_daily = pro.daily(trade_date=latest_open_day)
        
        if df_daily.empty:
            print(f"ERROR: daily接口在{latest_open_day}没有返回数据！")
        else:
            print(f"SUCCESS: daily接口返回了 {len(df_daily)} 条数据")
            print("前5条数据示例:")
            print(df_daily[['ts_code', 'close', 'open', 'high', 'low', 'vol', 'amount']].head())
            
    except Exception as e:
        print(f"获取daily数据时出错: {e}")

    # 4. 检查过去几个交易日的daily_basic数据
    print(f"\n[过去几个交易日的daily_basic数据检查]")
    try:
        for i in range(len(open_days)):
            date_to_check = open_days.iloc[i]['cal_date']
            df_basic = pro.daily_basic(trade_date=date_to_check)
            
            print(f"日期 {date_to_check}: {len(df_basic)} 条记录", end="")
            if len(df_basic) > 0:
                print(" ✓")
            else:
                print(" ✗")
                
            # 只检查前3个日期
            if i >= 2:
                break
                
    except Exception as e:
        print(f"检查历史数据时出错: {e}")


if __name__ == "__main__":
    check_data_availability()