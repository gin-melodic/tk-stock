import tushare as ts
import pandas as pd
import requests
import json
import time
from datetime import datetime, timedelta
import os
from dotenv import load_dotenv

load_dotenv()
token = os.getenv('TUSHARE_TOKEN')
if not token:
    print("Error: TUSHARE_TOKEN not found in environment variables.")
    exit(1)
ts.set_token(token)
pro = ts.pro_api()

# ============================================================
# 工具函数层
# ============================================================

def _em_session() -> requests.Session:
    """构造带反爬头的东方财富 Session"""
    s = requests.Session()
    s.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "*/*",
        "Accept-Language": "zh-CN,zh;q=0.9",
        "Referer": "https://quote.eastmoney.com/",
        "Connection": "keep-alive",
    })
    return s

_SESSION = _em_session()

# ── 1. 单股实时行情（push2 /qt/stock/get）────────────────────
_SINGLE_FIELDS = "f43,f44,f45,f46,f47,f48,f57,f58,f60,f170,f171,f31,f32,f33,f34"
_SINGLE_MAP = {
    "f43": "最新价", "f44": "最高价", "f45": "最低价", "f46": "今开",
    "f47": "成交量(手)", "f48": "成交额(元)", "f57": "代码", "f58": "名称",
    "f60": "昨收", "f170": "涨跌幅(%)", "f171": "涨跌额",
    "f31": "卖一价", "f32": "买一价", "f33": "卖一量", "f34": "买一量",
}
_PRICE_FIELDS = {"f43","f44","f45","f46","f60","f31","f32","f171"}

def _secid(ts_code: str) -> str:
    code, mkt = ts_code.split(".")
    return f"1.{code}" if mkt == "SH" else (f"0.{code}" if mkt == "SZ" else f"0.{code}")

def fetch_em_single(ts_code: str) -> dict | None:
    url = (f"https://push2.eastmoney.com/api/qt/stock/get"
           f"?secid={_secid(ts_code)}&fields={_SINGLE_FIELDS}")
    try:
        data = _SESSION.get(url, timeout=5).json().get("data", {})
        if not data:
            return None
        result = {}
        for fid, label in _SINGLE_MAP.items():
            v = data.get(fid)
            if fid in _PRICE_FIELDS and v is not None:
                v = v / 100
            elif fid == "f170" and v is not None:
                v = v / 100
            result[label] = v
        result["更新时间"] = datetime.now().strftime("%H:%M:%S")
        return result
    except Exception as e:
        print(f"  [push2/single] 出错: {e}")
        return None

# ── 2. 批量实时行情（push2 /qt/clist/get）────────────────────
_BATCH_FIELDS = "f2,f3,f4,f5,f6,f7,f10,f12,f14,f15,f16,f17,f18"
_BATCH_COL = {
    "f2":"最新价","f3":"涨跌幅(%)","f4":"涨跌额","f5":"成交量(手)",
    "f6":"成交额(元)","f7":"振幅(%)","f10":"量比",
    "f12":"代码","f14":"名称","f15":"最高","f16":"最低",
    "f17":"今开","f18":"昨收",
}
# 各板块 fs 筛选器
_FS_MAP = {
    "沪A主板":  "m:1+t:2",
    "科创板":    "m:1+t:23",
    "深A主板":  "m:0+t:6",
    "中小板":    "m:0+t:80",
    "创业板":    "m:0+t:81",
    "北交所":    "m:0+t:81,m:0+t:77",   # BJ
}

def fetch_em_clist(fs: str, page_size: int = 5000) -> pd.DataFrame:
    """通过 push2 clist 接口分页拉取某板块全量实时行情"""
    url = "https://push2.eastmoney.com/api/qt/clist/get"
    all_rows = []
    pn = 1
    while True:
        params = {
            "fid": "f3", "po": "1", "pz": page_size, "pn": pn,
            "np": "1", "fltt": "2", "invt": "2",
            "fs": fs, "fields": _BATCH_FIELDS,
        }
        try:
            resp = _SESSION.get(url, params=params, timeout=8)
            jdata = resp.json().get("data") or {}
            diff = jdata.get("diff", [])
            if not diff:
                break
            all_rows.extend(diff)
            total = jdata.get("total", 0)
            if len(all_rows) >= total:
                break
            pn += 1
            time.sleep(0.3)
        except Exception as e:
            print(f"  [clist] 分页 {pn} 出错: {e}")
            break
    if not all_rows:
        return pd.DataFrame()
    df = pd.DataFrame(all_rows).rename(columns=_BATCH_COL)
    for col in ["最新价","涨跌额","最高","最低","今开","昨收"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce") / 100
    for col in ["涨跌幅(%)","振幅(%)"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce") / 100
    return df

# ── 3. 新浪财经 hq.sinajs.cn（单股/多股备用）────────────────
def fetch_sina_realtime(ts_codes: list[str]) -> pd.DataFrame:
    """
    新浪财经实时行情，无反爬，支持批量。
    ts_code 格式: ['000001.SZ', '600519.SH']
    """
    def _sina_code(ts_code):
        code, mkt = ts_code.split(".")
        return f"sh{code}" if mkt == "SH" else f"sz{code}"

    symbols = ",".join(_sina_code(c) for c in ts_codes)
    url = f"https://hq.sinajs.cn/list={symbols}"
    headers = {
        "Referer": "https://finance.sina.com.cn",
        "User-Agent": "Mozilla/5.0",
    }
    try:
        resp = requests.get(url, headers=headers, timeout=5)
        resp.encoding = "gbk"
        rows = []
        for line in resp.text.strip().split("\n"):
            if "=" not in line:
                continue
            name_part, val_part = line.split("=", 1)
            vals = val_part.strip().strip('";').split(",")
            if len(vals) < 32:
                continue
            rows.append({
                "名称": vals[0], "今开": float(vals[1] or 0),
                "昨收": float(vals[2] or 0), "最新价": float(vals[3] or 0),
                "最高": float(vals[4] or 0),  "最低": float(vals[5] or 0),
                "成交量(手)": int(float(vals[8] or 0) / 100),
                "成交额(元)": float(vals[9] or 0),
                "日期": vals[30], "时间": vals[31],
            })
        return pd.DataFrame(rows)
    except Exception as e:
        print(f"  [sina] 出错: {e}")
        return pd.DataFrame()


# ============================================================
# 主检测函数
# ============================================================
def check_data_availability():
    print("=== 检查当前日期股票数据可用性 ===")
    current_time = datetime.now()
    print(f"当前系统时间: {current_time}")
    today_str = current_time.strftime('%Y%m%d')

    # 1. 交易日历
    print("\n[1] 交易日历检查")
    try:
        start_date = (datetime.now() - timedelta(days=10)).strftime('%Y%m%d')
        df_cal = pro.trade_cal(exchange='SSE', start_date=start_date, end_date=today_str)
        open_days = df_cal[df_cal['is_open'] == 1].sort_values('cal_date', ascending=False)
        print(open_days.head(5)[['cal_date', 'is_open']].to_string(index=False))
        latest_open_day = open_days.iloc[0]['cal_date']
        is_today = latest_open_day == today_str
        print(f"最近交易日: {latest_open_day}  {'(今天是交易日)' if is_today else '(今天非交易日)'}")
    except Exception as e:
        print(f"  出错: {e}"); return

    # 2. daily_basic
    print(f"\n[2] daily_basic 数据检查 - {latest_open_day}")
    try:
        df_basic = pro.daily_basic(trade_date=latest_open_day)
        if df_basic.empty:
            print("  ERROR: 无数据（积分不足 / 数据未就绪 / 非交易日）")
        else:
            print(f"  SUCCESS: {len(df_basic)} 条")
            print(df_basic[['ts_code','close','pe','pb','total_mv']].head().to_string(index=False))
    except Exception as e:
        print(f"  出错: {e}")

    # 3. daily
    print(f"\n[3] daily 数据检查 - {latest_open_day}")
    try:
        df_daily = pro.daily(trade_date=latest_open_day)
        if df_daily.empty:
            print("  ERROR: 无数据")
        else:
            print(f"  SUCCESS: {len(df_daily)} 条")
            print(df_daily[['ts_code','close','open','high','low','vol','amount']].head().to_string(index=False))
    except Exception as e:
        print(f"  出错: {e}")

    # 4. 历史 daily_basic
    print("\n[4] 过去3个交易日 daily_basic 检查")
    try:
        for i in range(min(3, len(open_days))):
            d = open_days.iloc[i]['cal_date']
            n = len(pro.daily_basic(trade_date=d))
            print(f"  {d}: {n} 条 {'✓' if n > 0 else '✗'}")
    except Exception as e:
        print(f"  出错: {e}")

    # ==========================================================
    # 5. 实时行情 —— 东方财富 push2 + 新浪财经双通道
    # ==========================================================
    print("\n" + "="*54)
    print("[5] 实时行情检查（东方财富 push2 + 新浪财经 双通道）")
    print("="*54)

    # 5a. 单股 push2（已验证可用）
    print("\n  [5a] 单股实时 - 000001.SZ  via push2/qt/stock/get")
    r = fetch_em_single("000001.SZ")
    if r:
        print(f"  SUCCESS: {r}")
    else:
        print("  ERROR: 未获取到数据")

    # 5b. 批量 - 各板块 push2 clist（直接 HTTP，绕过 AKShare）
    print("\n  [5b] 批量实时 - 各板块  via push2/qt/clist/get")
    summary = {}
    for label, fs in _FS_MAP.items():
        df = fetch_em_clist(fs)
        cnt = len(df)
        summary[label] = cnt
        if cnt > 0:
            cols = [c for c in ["代码","名称","最新价","涨跌幅(%)","成交量(手)"] if c in df.columns]
            print(f"\n  ── {label} ({cnt} 只) ──")
            print(df[cols].head(3).to_string(index=False))
            if "涨跌幅(%)" in df.columns:
                top3 = df.nlargest(3, "涨跌幅(%)")[cols]
                print(f"  涨幅 Top3: {top3.to_string(index=False)}")
        else:
            print(f"  {label}: ERROR - 未返回数据（非交易时段 or 网络问题）")
    print(f"\n  板块汇总: { {k: v for k,v in summary.items()} }")

    # 5c. 新浪财经备用通道（无 Referer 限制，极稳定）
    print("\n  [5c] 备用通道 - 新浪财经 hq.sinajs.cn（多股批量）")
    sample_codes = ["000001.SZ", "600519.SH", "300750.SZ", "000858.SZ", "601318.SH"]
    df_sina = fetch_sina_realtime(sample_codes)
    if df_sina.empty:
        print("  ERROR: 未获取到数据")
    else:
        print(f"  SUCCESS: {len(df_sina)} 条")
        print(df_sina.to_string(index=False))

    # 5d. 盘口数据（push2 单股，卖一~买一）
    print("\n  [5d] 盘口数据（买卖一档）- 来自 5a 结果")
    if r:
        for k in ["卖一价","卖一量","买一价","买一量"]:
            print(f"    {k}: {r.get(k, 'N/A')}")
        print("  注: 若卖一/买一为 None，表明交易已收盘或非交易时段")


if __name__ == "__main__":
    check_data_availability()
