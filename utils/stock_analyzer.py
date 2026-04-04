import pandas as pd
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

def calculate_30d_turnover_rate(ts_code, latest_trade_date, get_history_data_func, current_float_share=None):
    """
    计算30日累计换手率
    """
    try:
        hist_df = get_history_data_func(ts_code, latest_trade_date, 31)
        if hist_df is not None and len(hist_df) >= 2:
            if current_float_share and current_float_share > 0 and 'vol' in hist_df.columns:
                # 'vol' unit is 'hands' (100 shares), 'float_share' unit is 10000 shares
                total_vol = hist_df['vol'].head(30).sum()
                # turnover_rate % = total_vol * 100 / (float_share * 10000) * 100
                total_turnover = total_vol / current_float_share
                return total_turnover
            elif 'turnover_rate' in hist_df.columns:
                # 计算30日累计换手率
                turnover_rates = hist_df['turnover_rate'].head(30).dropna()
                if len(turnover_rates) > 0:
                    total_turnover = turnover_rates.sum()
                    return total_turnover
                else:
                    return None
            else:
                return None
        else:
            return None
    except Exception as e:
        logger.debug(f"处理股票{ts_code}的30日换手率时出错: {e}")
        return None

def calculate_30d_change(ts_code, latest_trade_date, get_history_data_func):
    """
    计算30日涨跌幅
    """
    try:
        hist_df = get_history_data_func(ts_code, latest_trade_date, 31)
        if len(hist_df) >= 30:
            recent_price = hist_df.iloc[0]['close'] 
            old_price = hist_df.iloc[29]['close']
            pct_chg = (recent_price - old_price) / old_price * 100
            return pct_chg
        else:
            return None
    except Exception as e:
        logger.debug(f"处理股票{ts_code}时出错: {e}")
        return None

def calculate_90d_change(ts_code, latest_trade_date, get_history_data_func):
    """
    计算90日涨跌幅
    """
    try:
        hist_df = get_history_data_func(ts_code, latest_trade_date, 91)
        if len(hist_df) >= 90:
            recent_price = hist_df.iloc[0]['close'] 
            old_price = hist_df.iloc[89]['close']
            pct_chg = (recent_price - old_price) / old_price * 100
            return pct_chg
        else:
            return None
    except Exception as e:
        logger.debug(f"处理股票{ts_code}时出错: {e}")
        return None

def calculate_recent_5d_changes(ts_code, get_history_data_func):
    """
    计算近5个交易日的涨跌幅
    """
    try:
        # 获取最近7个交易日的数据（确保至少有5个交易日的数据）
        hist_df = get_history_data_func(ts_code, datetime.now().strftime('%Y%m%d'), 7)
        if hist_df is not None and len(hist_df) >= 5:
            changes = []
            # 计算连续5天的涨跌幅
            for i in range(5):
                if i < len(hist_df) - 1:
                    today_close = hist_df.iloc[i]['close']
                    yesterday_close = hist_df.iloc[i + 1]['close']
                    change = (today_close - yesterday_close) / yesterday_close * 100
                    changes.append(round(change, 2))
                else:
                    changes.append(None)
            return changes
        else:
            return [None, None, None, None, None]
    except Exception as e:
        logger.debug(f"处理股票{ts_code}近5日涨跌幅时出错: {e}")
        return [None, None, None, None, None]

def get_annual_roe(ts_code, years=3, get_fina_indicator_func=None):
    """
    获取指定股票最近几年的年度ROE数据
    
    Args:
        ts_code: 股票代码
        years: 需要获取的年数
        get_fina_indicator_func: 用于获取财务指标数据的函数
    """
    try:
        # 获取最近几年的财务指标数据
        current_year = datetime.now().year
        start_year = current_year - years
        
        # 获取财务指标数据（不传start_date以复用缓存）
        fina_df = get_fina_indicator_func(ts_code=ts_code) if get_fina_indicator_func else pd.DataFrame()
        
        # 筛选年度数据（报告期类型为年报）
        if not fina_df.empty and 'end_date' in fina_df.columns:
            fina_df['end_date'] = pd.to_datetime(fina_df['end_date'].astype(str), format='%Y%m%d', errors='coerce')
            fina_df = fina_df[fina_df['end_date'].dt.year >= start_year]
            annual_data = fina_df[fina_df['end_date'].dt.month == 12]
        
            # 提取ROE数据
            roe_data = annual_data['roe'].dropna()
            
            # 返回最近几年的平均ROE，即使数据不足也返回现有数据的平均值
            if len(roe_data) > 0:
                return roe_data.head(min(years, len(roe_data))).mean()
        return None
    except Exception as e:
        logger.debug(f"获取{ts_code}的ROE数据时出错: {e}")
        return None

def get_netprofit_yoy(ts_code, get_fina_indicator_func=None):
    """
    获取指定股票最近2个报告期的净利润同比增长率 (netprofit_yoy)
    """
    try:
        fina_df = get_fina_indicator_func(ts_code=ts_code) if get_fina_indicator_func else pd.DataFrame()
        if not fina_df.empty and 'netprofit_yoy' in fina_df.columns:
            if 'end_date' in fina_df.columns:
                fina_df['end_date'] = pd.to_datetime(fina_df['end_date'].astype(str), format='%Y%m%d', errors='coerce')
                fina_df = fina_df.sort_values('end_date', ascending=False)
            
            yoy_data = fina_df['netprofit_yoy'].dropna()
            
            t0, t1 = None, None
            if len(yoy_data) >= 2:
                t0 = yoy_data.iloc[0]
                t1 = yoy_data.iloc[1]
            elif len(yoy_data) == 1:
                t0 = yoy_data.iloc[0]
            
            return t0, t1
        return None, None
    except Exception as e:
        logger.debug(f"获取{ts_code}的净利润增速数据时出错: {e}")
        return None, None

def get_cash_flow(ts_code, years=3, get_cashflow_func=None):
    """
    检查指定股票最近几年的经营性现金流是否连续为正
    
    Args:
        ts_code: 股票代码
        years: 需要检查的年数
        get_cashflow_func: 用于获取现金流量表数据的函数 (使用 cashflow API)
    """
    try:
        # 获取最近几年的现金流量表数据
        current_year = datetime.now().year
        start_year = current_year - years
        
        # 获取现金流量表数据 (n_cashflow_act 在 cashflow API 中，不在 fina_indicator 中)
        cashflow_df = get_cashflow_func(ts_code=ts_code) if get_cashflow_func else pd.DataFrame()
        
        if cashflow_df.empty:
            logger.debug(f"{ts_code}: 现金流量表数据为空")
            return None
        
        # 提取经营性现金流数据
        if 'n_cashflow_act' not in cashflow_df.columns:
            logger.debug(f"{ts_code}: 现金流量表中没有 n_cashflow_act 字段")
            return None
            
        ncf_data = cashflow_df['n_cashflow_act'].dropna()  # 经营活动产生的现金流量净额
        
        # 检查最近几年是否连续为正，即使数据不足也尝试处理
        if len(ncf_data) > 0:
            recent_data = ncf_data.head(min(years, len(ncf_data)))
            return (recent_data > 0).all()  # 全为正则返回True
        else:
            return None  # 没有数据则返回None
    except Exception as e:
        logger.debug(f"获取{ts_code}的现金流数据时出错: {e}")
        return None

def get_debt_ratio(ts_code, get_fina_indicator_func=None):
    """
    获取指定股票的资产负债率
    
    Args:
        ts_code: 股票代码
        get_fina_indicator_func: 用于获取财务指标数据的函数
    """
    try:
        # 获取最新的财务指标数据
        fina_df = get_fina_indicator_func(ts_code=ts_code) if get_fina_indicator_func else pd.DataFrame()
        
        if not fina_df.empty and 'debt_to_assets' in fina_df.columns:
            if 'end_date' in fina_df.columns:
                fina_df['end_date'] = pd.to_datetime(fina_df['end_date'].astype(str), format='%Y%m%d', errors='coerce')
                fina_df = fina_df.sort_values('end_date', ascending=False)
            
            # 提取资产负债率数据
            debt_ratio = fina_df['debt_to_assets'].dropna()
            
            if len(debt_ratio) > 0:
                return debt_ratio.iloc[0]  # 返回最新数据
            else:
                return None
        return None
    except Exception as e:
        logger.debug(f"获取{ts_code}的资产负债率数据时出错: {e}")
        return None

def is_st_stock(name):
    """
    检查股票是否为ST/*ST股票
    """
    return name.startswith('ST') or name.startswith('*ST') or '退' in name

def filter_stocks_by_basic_indicators(df):
    """
    根据基本指标筛选股票
    """
    # 基于市场数据分位数动态设定筛选条件
    logger.info("开始智能筛选股票")
    
    # 计算各指标的分位数作为筛选阈值
    mv_threshold = df['total_mv'].quantile(0.3)  # 市值较低的30%
    pe_threshold = df['pe'].quantile(0.4)        # PE较低的40%
    pb_threshold = df['pb'].quantile(0.4)        # PB较低的40%
    pct_threshold = df['pct_chg_30d'].quantile(0.2)  # 跌幅较大的20%
    
    logger.info(f"动态筛选条件: 市值<{mv_threshold/10000:.2f}亿, PE<{pe_threshold:.2f}, PB<{pb_threshold:.2f}, 30日跌幅<{pct_threshold:.2f}%")
    
    # 应用动态筛选条件
    filtered = df[(df['total_mv'] < mv_threshold) & 
                  (df['pe'] < pe_threshold) & 
                  (df['pb'] < pb_threshold) & 
                  (df['pct_chg_30d'] < pct_threshold)].copy()
    
    logger.info(f"初步筛选完成，符合条件的股票数量: {len(filtered)}")
    
    # 如果筛选结果仍然太少，适度放宽条件
    if len(filtered) < 20:
        logger.info("筛选结果较少，适度放宽条件")
        mv_threshold = df['total_mv'].quantile(0.5)   # 市值较低的50%
        pe_threshold = df['pe'].quantile(0.6)         # PE较低的60%
        pb_threshold = df['pb'].quantile(0.6)         # PB较低的60%
        pct_threshold = df['pct_chg_30d'].quantile(0.3)  # 跌幅较大的30%
        
        logger.info(f"放宽后筛选条件: 市值<{mv_threshold/10000:.2f}亿, PE<{pe_threshold:.2f}, PB<{pb_threshold:.2f}, 30日跌幅<{pct_threshold:.2f}%")
        
        filtered = df[(df['total_mv'] < mv_threshold) & 
                      (df['pe'] < pe_threshold) & 
                      (df['pb'] < pb_threshold) & 
                      (df['pct_chg_30d'] < pct_threshold)].copy()
        
        logger.info(f"放宽条件后，符合条件的股票数量: {len(filtered)}")
    
    return filtered

def filter_stocks_by_quality(filtered_stocks, get_stock_basic_info_func=None, get_fina_indicator_func=None, get_history_data_func=None, get_cashflow_func=None, ma20_multiplier=1.00, bottlenecks=None):
    """
    根据质量指标筛选股票
    
    Args:
        filtered_stocks: 待筛选的股票DataFrame
        get_stock_basic_info_func: 用于获取股票基本信息的函数
        get_fina_indicator_func: 用于获取财务指标数据的函数
        get_history_data_func: 用于获取历史股价数据的函数
        get_cashflow_func: 用于获取现金流量表数据的函数
        ma20_multiplier: MA20 均线乘数要求
        bottlenecks: 记录每个阶段筛选掉的记录数
    """
    if bottlenecks is None:
        bottlenecks = {}
        
    def log_stage(stage_name, before, after, is_by_design=False):
        excluded = before - after
        bottlenecks[stage_name] = {'before': before, 'after': after, 'excluded': excluded, 'is_by_design': is_by_design}
        logger.info(f"INFO - [{stage_name}] 前: {before} 只 → 后: {after} 只 (排除 {excluded} 只)")
    # 获取股票名称用于ST股判断
    stock_names = {}
    for ts_code in filtered_stocks['ts_code']:
        try:
            basic_info = get_stock_basic_info_func(ts_code=ts_code) if get_stock_basic_info_func else pd.DataFrame()
            if not basic_info.empty:
                stock_names[ts_code] = basic_info.iloc[0]['name']
        except Exception as e:
            logger.debug(f"获取{ts_code}基本信息时出错: {e}")
    
    # 收集额外的财务数据
    roe_list = []
    cash_flow_list = []
    debt_ratio_list = []
    st_filter_list = []
    turnover_30d_list = []
    netprofit_yoy_t0_list = []
    netprofit_yoy_t1_list = []
    
    index = 0
    for idx, row in filtered_stocks.iterrows():
        ts_code = row['ts_code']
        index += 1
        logger.info(f"正在处理 {ts_code} ({index}/{len(filtered_stocks)}) 的财务数据")
        
        # 获取ROE（近3年均值>10%）
        avg_roe = get_annual_roe(ts_code, get_fina_indicator_func=get_fina_indicator_func)
        roe_list.append(avg_roe)
        
        # 检查经营性现金流是否连续为正 (使用 cashflow API)
        positive_cash_flow = get_cash_flow(ts_code, get_cashflow_func=get_cashflow_func)
        cash_flow_list.append(positive_cash_flow)
        
        # 获取资产负债率
        debt_ratio = get_debt_ratio(ts_code, get_fina_indicator_func=get_fina_indicator_func)
        debt_ratio_list.append(debt_ratio)
        
        # 检查是否为ST股
        is_st = False
        if ts_code in stock_names:
            is_st = is_st_stock(stock_names[ts_code])
        st_filter_list.append(is_st)
        
        # 获取近两期净利润增速
        np_t0, np_t1 = get_netprofit_yoy(ts_code, get_fina_indicator_func=get_fina_indicator_func)
        netprofit_yoy_t0_list.append(np_t0)
        netprofit_yoy_t1_list.append(np_t1)
        
        # 计算30日累计换手率
        try:
            # 使用当前交易日来获取历史数据
            latest_trade_date = datetime.now().strftime('%Y%m%d')
            float_share = row.get('float_share')
            turnover_30d = calculate_30d_turnover_rate(ts_code, latest_trade_date, get_history_data_func, current_float_share=float_share)
        except Exception as e:
            logger.debug(f"计算{ts_code}的30日换手率时出错: {e}")
            turnover_30d = None
        turnover_30d_list.append(turnover_30d)
    
    # 添加到DataFrame
    filtered_stocks.loc[:, 'avg_roe'] = roe_list
    filtered_stocks.loc[:, 'positive_cash_flow'] = cash_flow_list
    filtered_stocks.loc[:, 'debt_ratio'] = debt_ratio_list
    filtered_stocks.loc[:, 'is_st'] = st_filter_list
    filtered_stocks.loc[:, 'turnover_rate_30d'] = turnover_30d_list
    filtered_stocks.loc[:, 'netprofit_yoy_t0'] = netprofit_yoy_t0_list
    filtered_stocks.loc[:, 'netprofit_yoy_t1'] = netprofit_yoy_t1_list
    # 计算行业中位数资产负债率
    valid_debt_ratios = [r for r in debt_ratio_list if r is not None]
    if valid_debt_ratios:
        median_debt_ratio = pd.Series(valid_debt_ratios).median()
        logger.info(f"行业中位数资产负债率: {median_debt_ratio:.4f}")
    else:
        median_debt_ratio = None
        logger.warning("无法计算行业中位数资产负债率")
    
    # 应用质量/安全过滤条件
    quality_filtered = filtered_stocks.copy()
    
    # ROE筛选 - 基于实际数据分布动态设定相对宽松的阈值（过滤倒数10%即可）
    roe_data = [r for r in roe_list if r is not None]
    if roe_data:
        roe_threshold = max(0, pd.Series(roe_data).quantile(0.1))  # 最低ROE容忍要求
        logger.info(f"ROE动态宽松阈值: >{roe_threshold:.2f}%")
        # 输出ROE数据统计信息
        logger.info(f"ROE数据统计: \n{pd.Series(roe_data).describe()}")
    else:
        roe_threshold = 0
        logger.info("无有效ROE数据")
        
    roe_filtered = quality_filtered.copy()
    if roe_data:
        before_roe = len(quality_filtered)
        roe_filtered = quality_filtered[
            (quality_filtered['avg_roe'] > roe_threshold) & 
            (quality_filtered['avg_roe'].notna())
        ]
        log_stage("Stage 2 - ROE下限过滤", before_roe, len(roe_filtered))
    
    # 连续利润下滑过滤
    from services.core_logic import PROFIT_YOY_FLOOR
    decline_filtered = roe_filtered.copy()
    before_decline = len(decline_filtered)
    decline_filtered = decline_filtered[
        ~((decline_filtered['netprofit_yoy_t0'] < PROFIT_YOY_FLOOR) & 
          (decline_filtered['netprofit_yoy_t1'] < PROFIT_YOY_FLOOR) &
          decline_filtered['netprofit_yoy_t0'].notna() & 
          decline_filtered['netprofit_yoy_t1'].notna())
    ]
    log_stage("Stage 2 - 连续利润下滑过滤", before_decline, len(decline_filtered))
    
    # 经营性现金流筛选 - 适度放宽条件
    # 允许部分股票现金流为负，只剔除现金流持续为负或严重为负的股票
    cash_filtered = decline_filtered.copy()  # 暂时不进行现金流严格筛选
    
    # 如果有有效现金流数据，做轻度筛选
    valid_cash_flow = [(i, cf) for i, cf in enumerate(cash_flow_list) if cf is not None]
    if valid_cash_flow and len(decline_filtered) > 0:
        before_cash = len(decline_filtered)
        # 计算现金流阈值，允许最多有一个年度为负
        cash_flow_threshold = -1  # 允许单年度最大负现金流为-1
        cash_filtered = decline_filtered[
            (decline_filtered['positive_cash_flow'] == True) | 
            (decline_filtered['positive_cash_flow'].isna()) |
            ((decline_filtered['positive_cash_flow'] == False) & (decline_filtered['avg_roe'] > roe_threshold * 1.2 if roe_data else True))
        ]
        log_stage("Stage 2 - 现金流初筛", before_cash, len(cash_filtered))
    else:
        logger.info("无有效现金流数据，跳过现金流筛选")
    
    # 资产负债率筛选 - 基于行业中位数动态设定阈值，但更加宽松
    debt_filtered = cash_filtered.copy()
    if median_debt_ratio is not None:
        before_debt = len(cash_filtered)
        # 资产负债率阈值设为行业中位数的较高百分比，给更多股票机会
        debt_threshold = median_debt_ratio * 2.0  # 进一步放宽到200%
        
        debt_filtered = cash_filtered[
            (cash_filtered['debt_ratio'] < debt_threshold) & 
            (cash_filtered['debt_ratio'].notna())
        ]
        log_stage("Stage 2 - 资产负债率初筛", before_debt, len(debt_filtered))
    else:
        logger.info("无法计算资产负债率阈值，跳过资产负债率筛选")
    
    # 换手率筛选 - 筛选30日累计换手率高于指定阈值的股票
    # 注意：我们不会在这里筛选，因为筛选阈值是作为参数传递给run_stock_selection的
    # 我们只是计算换手率并将其添加到DataFrame中
    turnover_filtered = debt_filtered.copy()
    
    # 剔除ST、*ST、重大风险提示的个股
    before_st = len(turnover_filtered)
    quality_filtered = turnover_filtered[
        turnover_filtered['is_st'] == False
    ]
    log_stage("Stage 2 - ST复筛", before_st, len(quality_filtered))
    
    # 添加短期均线（MA20）多头/右侧企稳条件，取代原有左侧连续大跌条件
    if get_history_data_func:
        momentum_filtered = []
        momentum_check_count = 0
        momentum_match_count = 0
        
        for idx, row in quality_filtered.iterrows():
            ts_code = row['ts_code']
            try:
                # 获取最近22个交易日的数据以计算MA20均线
                hist_df = get_history_data_func(ts_code, datetime.now().strftime('%Y%m%d'), 22)
                momentum_check_count += 1
                
                should_keep = True
                
                if len(hist_df) >= 20:
                    current_close = hist_df.iloc[0]['close']
                    ma20 = hist_df['close'].head(20).mean()
                    
                    logger.info(f"动量检测 - {ts_code}: 收盘价={current_close:.2f}, MA20={ma20:.2f}")
                    
                    # Right-side entry: price must reclaim MA20 * multiplier, with volume contraction confirming stabilization
                    if current_close >= ma20 * ma20_multiplier:
                        if 'vol' in hist_df.columns:
                            vol_20d_avg = hist_df['vol'].head(20).mean()
                            recent_5d_vol = hist_df['vol'].head(5)
                            days_below_avg = (recent_5d_vol < vol_20d_avg).sum()
                            
                            if days_below_avg >= 3:
                                momentum_match_count += 1
                                should_keep = True
                            else:
                                should_keep = False
                        else:
                            momentum_match_count += 1
                            should_keep = True
                    else:
                        should_keep = False
                else:
                    # 数据不足暂时放行
                    should_keep = True
                
                if should_keep:
                    momentum_filtered.append(idx)
                    
            except Exception as e:
                logger.info(f"检查{ts_code}均线系统时出错: {e}")
                momentum_filtered.append(idx)
        
        # 应用筛选结果
        before_momentum = len(quality_filtered)
        quality_filtered = quality_filtered.loc[momentum_filtered]
        log_stage("Stage 3 - MA20动量企稳过滤", before_momentum, len(quality_filtered))
    else:
        logger.info("未提供历史数据获取函数，跳过均线动量筛选")

    logger.info(f"质量/安全二次过滤完成，最终符合条件的股票数量: {len(quality_filtered)}")
    
    return quality_filtered, roe_data, median_debt_ratio

def enrich_stock_info(stocks_df, get_stock_basic_info_func=None, get_history_data_func=None):
    """
    丰富股票信息，添加中文名、所属板块和近期涨跌幅等
    
    Args:
        stocks_df: 股票DataFrame
        get_stock_basic_info_func: 用于获取股票基本信息的函数
        get_history_data_func: 用于获取历史股价数据的函数
    """
    # 获取股票中文名和所属板块
    stock_info_dict = {}
    for ts_code in stocks_df['ts_code']:
        try:
            basic_info = get_stock_basic_info_func(ts_code=ts_code) if get_stock_basic_info_func else pd.DataFrame()
            if not basic_info.empty:
                stock_info_dict[ts_code] = {
                    'name': basic_info.iloc[0].get('name', '未知'),
                    'industry': basic_info.iloc[0].get('industry', '未知')
                }
        except Exception as e:
            logger.debug(f"获取{ts_code}基本信息时出错: {e}")
            stock_info_dict[ts_code] = {
                'name': '未知',
                'industry': '未知'
            }
    
    # 添加股票中文名和所属板块列
    stocks_df['股票中文名'] = stocks_df['ts_code'].map(lambda x: stock_info_dict.get(x, {}).get('name', '未知'))
    stocks_df['所属板块'] = stocks_df['ts_code'].map(lambda x: stock_info_dict.get(x, {}).get('industry', '未知'))
    
    # 将ts_code分割为代码和市场代码
    stocks_df['代码'] = stocks_df['ts_code'].str.split('.').str[0]
    stocks_df['市场代码'] = stocks_df['ts_code'].str.split('.').str[1]
    
    # 添加近5个交易日收盘价信息
    if get_history_data_func:
        recent_5d_prices_data = {}
        recent_5d_dates = []
        # 获取一个示例股票的历史数据以确定最近5个交易日的日期
        sample_ts_code = stocks_df['ts_code'].iloc[0] if len(stocks_df) > 0 else None
        if sample_ts_code:
            try:
                sample_hist_df = get_history_data_func(sample_ts_code, datetime.now().strftime('%Y%m%d'), 7)
                if sample_hist_df is not None and len(sample_hist_df) >= 5:
                    # 获取最近5个交易日的日期并格式化为月/日的形式
                    recent_5d_dates = [date.strftime('%m/%d') for date in pd.to_datetime(sample_hist_df['trade_date']).head(5)]
            except Exception as e:
                logger.debug(f"获取示例股票{sample_ts_code}的历史数据时出错: {e}")
        
        # 获取每只股票最近5个交易日的收盘价
        for ts_code in stocks_df['ts_code']:
            try:
                hist_df = get_history_data_func(ts_code, datetime.now().strftime('%Y%m%d'), 7)
                if hist_df is not None and len(hist_df) >= 5:
                    prices = hist_df['close'].head(5).tolist()  # 获取收盘价
                    recent_5d_prices_data[ts_code] = prices
                else:
                    recent_5d_prices_data[ts_code] = [None, None, None, None, None]
            except Exception as e:
                logger.debug(f"处理股票{ts_code}近5日收盘价时出错: {e}")
                recent_5d_prices_data[ts_code] = [None, None, None, None, None]
        
        # 为每一个交易日创建单独的列，列名为具体的日期
        for i in range(5):
            if recent_5d_dates and i < len(recent_5d_dates):
                col_name = recent_5d_dates[i]
            else:
                col_name = f"近{i+1}日收盘价"
            stocks_df[col_name] = stocks_df['ts_code'].map(lambda x: recent_5d_prices_data.get(x, [None]*5)[i])
    
    return stocks_df
