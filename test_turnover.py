"""
测试新添加的30日换手率筛选功能
"""
import sys
sys.path.append('.')

from services import core_logic

def test_with_different_turnover_thresholds():
    print("测试不同换手率阈值的筛选效果...")
    
    thresholds = [5.0, 10.0, 15.0, 20.0]
    
    for threshold in thresholds:
        print(f"\n--- 测试30日换手率阈值: {threshold}% ---")
        status, result = core_logic.run_stock_selection(
            mv_percentile=30, 
            pe_percentile=40, 
            pb_percentile=40, 
            pct_chg_percentile=20, 
            min_turnover_30d=threshold
        )
        
        if result is not None and not result.empty:
            print(f"筛选结果: {status}")
            print(f"符合条件的股票数量: {len(result)}")
            if len(result) > 0:
                print("前5只股票:")
                for i, (_, row) in enumerate(result.head(5).iterrows()):
                    turnover_rate = row.get('30日换手率', 'N/A')
                    if isinstance(turnover_rate, (int, float)):
                        turnover_str = f"{turnover_rate:.2f}%"
                    else:
                        turnover_str = str(turnover_rate)
                    
                    print(f"  {i+1}. {row.get('股票中文名', 'N/A')} ({row.get('代码', 'N/A')}) - "
                          f"30日换手率: {turnover_str}")
        else:
            print(f"筛选结果: {status}")
            print("没有符合条件的股票")

if __name__ == "__main__":
    test_with_different_turnover_thresholds()