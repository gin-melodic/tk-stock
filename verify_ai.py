import sys
import os
import pandas as pd
from dotenv import load_dotenv

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
load_dotenv()

from services.core_logic import run_stock_selection
from web_app import run_winrate_analysis, do_ai_analysis

# mock progress
def mock_progress(*args, **kwargs):
    pass

print("Running screening...")
status, display_df = run_stock_selection(145.0, 60.0, 50.0, 50.0, 0.0)

if display_df is None or display_df.empty:
    print("No candidates found.")
    sys.exit(0)

print(f"Running winrate analysis on {len(display_df)} candidates...")
status_wr, winrate_df = run_winrate_analysis(display_df, 3, 10, progress=mock_progress)

print("\n--- Running AI Analysis ---")
generator = do_ai_analysis(winrate_df, display_df, progress=mock_progress)
last_stage1 = ""
last_stage2 = ""
for prompt, stage1, stage2 in generator:
    if stage1: last_stage1 = stage1
    if stage2: last_stage2 = stage2

with open('ai_results.txt', 'w', encoding='utf-8') as f:
    f.write("=== Stage 1 Output ===\n")
    f.write(last_stage1)
    f.write("\n\n=== Stage 2 Output ===\n")
    f.write(last_stage2)
print("Test complete. Wrote output to ai_results.txt")
