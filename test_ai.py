import sys
import os
import pandas as pd
from dotenv import load_dotenv

# Ensure we can import from tk directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
load_dotenv()

from services.core_logic import run_stock_selection
from web_app import run_winrate_analysis
import gradio as gr

print("Running screening...")
status, display_df = run_stock_selection(145.0, 60.0, 50.0, 50.0, 0.0)

if display_df is None or display_df.empty:
    print("No candidates found.")
    sys.exit(0)

print(f"Running winrate analysis on {len(display_df)} candidates...")
# mock progress
def mock_progress(*args, **kwargs):
    pass

status_wr, winrate_df, _, _ = run_winrate_analysis(display_df, 3, 10, progress=mock_progress)

print("\n--- AI Pre-Filter Test ---")
if winrate_df is None or winrate_df.empty:
    print("No win rate data.")
else:
    initial_count = len(winrate_df)
    win_rate_val = pd.to_numeric(winrate_df['10日胜率'].astype(str).str.replace('%', '', regex=False).replace('N/A', 'NaN'), errors='coerce')
    avg_ret_val = pd.to_numeric(winrate_df['平均收益'].astype(str).str.replace('%', '', regex=False).replace('N/A', 'NaN'), errors='coerce')
    
    filtered_df = winrate_df[(win_rate_val >= 0.50) & (avg_ret_val > 0)].copy()
    if len(filtered_df) < 3:
        filtered_df = winrate_df[(win_rate_val >= 0.50) & (avg_ret_val > -0.001)].copy()
        
    if len(filtered_df) == 0:
        print("Pre-filter cleared all stocks. Bypassing filter to provide AI with context.")
        filtered_df = winrate_df.copy()
        
    print(f"Pre-filter: {initial_count} stocks → {len(filtered_df)} stocks passed to AI")
    print("\nPassed Stocks:")
    if not filtered_df.empty:
        print(filtered_df[['股票代码', '股票名称', '10日胜率', '平均收益']].to_markdown())

print("Test complete.")
