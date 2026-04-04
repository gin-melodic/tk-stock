# -*- coding: utf-8 -*-
"""
Real-time stock quote service using Sina Finance API.
Extracted from web_app.py for separation of concerns.
"""

import logging
import pandas as pd

logger = logging.getLogger(__name__)


def get_realtime_quotes(ts_codes: list[str]) -> pd.DataFrame:
    """
    Fetch real-time A-share quotes via Sina Finance API.
    ts_codes format: ['000529.SZ', '603201.SH', ...]

    Returns DataFrame with columns:
        ts_code, 代码, 股票名称, 当前价格, 开盘价, 昨收价,
        涨跌额, 涨跌幅%, 成交量, 成交额, 最高价, 最低价, 换手率%, 振幅%
    """
    try:
        import requests

        if not ts_codes:
            return pd.DataFrame()

        code_map = {}  # sina_code -> ts_code
        sina_codes = []

        for ts in ts_codes:
            parts = ts.split('.')
            pure_code = parts[0]
            if len(parts) == 2:
                market = parts[1].lower()
                sina_code = market + pure_code
            else:
                if pure_code.startswith('6'):
                    sina_code = 'sh' + pure_code
                elif pure_code.startswith(('8', '4', '9')):
                    sina_code = 'bj' + pure_code
                else:
                    sina_code = 'sz' + pure_code

            sina_codes.append(sina_code)
            code_map[sina_code] = ts

        rows = []
        headers = {
            "Referer": "http://finance.sina.com.cn",
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
        }

        # Batch requests to avoid URL length limits
        for i in range(0, len(sina_codes), 100):
            batch = sina_codes[i : i + 100]
            url = f"http://hq.sinajs.cn/list={','.join(batch)}"
            res = requests.get(url, headers=headers, timeout=5)
            res.encoding = 'gbk'
            text = res.text

            for line in text.split('\n'):
                if '="' not in line:
                    continue
                key, val = line.split('="')
                sina_code = key.split('_')[-1]
                val = val.rstrip('";\\r')
                if not val:
                    continue

                data = val.split(',')
                if len(data) < 32:
                    continue

                name = data[0]
                open_p = float(data[1])
                pre_close = float(data[2])
                price = float(data[3])
                high = float(data[4])
                low = float(data[5])
                vol = float(data[8])
                amount = float(data[9])

                if pre_close == 0:
                    continue

                change = price - pre_close
                pct_chg = change / pre_close * 100
                amplitude = (high - low) / pre_close * 100 if pre_close > 0 else 0

                rows.append({
                    'ts_code': code_map.get(sina_code, sina_code),
                    '代码': sina_code[-6:],
                    '股票名称': name,
                    '当前价格': price,
                    '开盘价': open_p,
                    '昨收价': pre_close,
                    '涨跌额': change,
                    '涨跌幅%': round(pct_chg, 2),
                    '成交量': vol,
                    '成交额': amount,
                    '最高价': high,
                    '最低价': low,
                    '换手率%': None,
                    '振幅%': round(amplitude, 2),
                })

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)
        wanted = [
            'ts_code', '代码', '股票名称', '当前价格', '开盘价', '昨收价',
            '涨跌额', '涨跌幅%', '成交量', '成交额', '最高价', '最低价',
            '换手率%', '振幅%',
        ]
        existing = [c for c in wanted if c in df.columns]
        return df[existing].reset_index(drop=True)

    except Exception as e:
        logger.error(f"Sina real-time quote fetch failed: {e}", exc_info=True)
        return pd.DataFrame()
