
import tushare as ts
import pandas as pd
from datetime import datetime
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

def check_stock_data(ts_code):
    print(f"--- Checking data for {ts_code} ---")
    current_time = datetime.now()
    print(f"Current System Time: {current_time}")
    
    today_str = current_time.strftime('%Y%m%d')
    print(f"Today's date string: {today_str}")

    # 1. Check Trade Calendar
    print("\n[Trade Calendar Check]")
    try:
        # Get calendar for a range covering today
        df_cal = pro.trade_cal(exchange='SSE', start_date='20260110', end_date=today_str)
        # Filter for open days and sort descending
        open_days = df_cal[df_cal['is_open'] == 1].sort_values('cal_date', ascending=False)
        
        print(f"Latest 5 open trading days (Exchange: SSE):")
        print(open_days.head(5)[['cal_date', 'is_open']])
        
        if open_days.empty:
            print("No open trading days found in range.")
            return

        latest_open_day = open_days.iloc[0]['cal_date']
        print(f"\nLatest open trading day on calendar is: {latest_open_day}")
        
    except Exception as e:
        print(f"Error fetching trade calendar: {e}")
        return

    # 2. Check Daily Data for the stock
    print(f"\n[Daily Data Check for {ts_code}]")
    try:
        # Fetch data for the last 5 days
        df_daily = pro.daily(ts_code=ts_code, start_date='20260110', end_date=today_str)
        
        if df_daily.empty:
            print(f"No daily data returned for {ts_code} in range.")
        else:
            print(f"Latest daily data records for {ts_code}:")
            print(df_daily[['ts_code', 'trade_date', 'close', 'open', 'high', 'low']].head(5))
            
            latest_data_date = df_daily.iloc[0]['trade_date']
            print(f"\nLatest data date available: {latest_data_date}")
            
            if latest_data_date == today_str:
                print(f"SUCCESS: Data for today ({today_str}) IS available.")
            else:
                print(f"WARNING: Data for today ({today_str}) is NOT available yet. Latest is {latest_data_date}.")

    except Exception as e:
        print(f"Error fetching daily data: {e}")

if __name__ == "__main__":
    # 002825 is usually 002825.SZ (Shenzhen)
    # The user just said 002825, but tushare requires suffix. 
    # Usually 00xxxx is SZ, 60xxxx is SH.
    check_stock_data('002825.SZ')
