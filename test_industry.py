import sys
import os
import pandas as pd
from dotenv import load_dotenv

# Ensure we can import from tk directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
load_dotenv()

import sys
import os
import pandas as pd
from dotenv import load_dotenv

# Ensure we can import from tk directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
load_dotenv()

from services.core_logic import run_stock_selection

print("Running screening... (fetching data might take a few seconds)")

# core_logic.run_stock_selection returns (status, df)
status, display_df = run_stock_selection(145.0, 60.0, 50.0, 50.0, 0.0)

if display_df is None or display_df.empty:
    print("No candidates found.")
else:
    print("\n--- Top Candidates ---")
    if set(['代码', '股票中文名', '所属板块', '总市值(亿)']).issubset(display_df.columns):
        print(display_df[['代码', '股票中文名', '所属板块', '总市值(亿)']].head(10).to_markdown())
    else:
        print(display_df.head(5).to_markdown())
    
    print("\n--- Industry Column Stats ---")
    if '所属板块' in display_df.columns:
        print(display_df['所属板块'].value_counts())
        counts = display_df['所属板块'].astype(str).value_counts()
        pcts = counts / len(display_df) * 100
        
        if not pcts.empty:
            top_sector = pcts.idxmax()
            top_pct = pcts.max()
            sector_warning_text = f"**行业集中度概览：**\n" + ", ".join([f"{k}({v})" for k,v in counts.items()])
            if top_pct > 30:
                sector_warning_text += f"\n\n**⚠️ 行业集中度警告：** {top_sector} 占候选股票 {top_pct:.1f}%，建议人工核查是否接受该集中度风险。"
            
            print("\n--- Sector Concentration Warning UI Text ---")
            print(sector_warning_text)

print("Test complete.")
