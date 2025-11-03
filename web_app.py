import gradio as gr
import pandas as pd
from datetime import datetime
import logging
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from services import core_logic

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 全局变量用于存储实时监控数据
monitoring_stocks = None
monitoring_active = False
refresh_interval = 30  # 默认刷新间隔30秒
countdown_value = 0  # 倒计时值

def run_stock_selection(mv_percentile, pe_percentile, pb_percentile, pct_chg_percentile):
    """
    执行股票筛选
    """
    return core_logic.run_stock_selection(mv_percentile, pe_percentile, pb_percentile, pct_chg_percentile)

def start_monitoring(selected_stocks, interval):
    """
    开始监控选定的股票（仅监控选股结果中的股票）
    """
    global monitoring_stocks, monitoring_active, refresh_interval, countdown_value
    if selected_stocks is None or len(selected_stocks) == 0:
        return "错误: 请先进行股票筛选并选择要监控的股票", None, 0
    
    # 仅监控用户筛选出的股票
    monitoring_stocks = selected_stocks
    refresh_interval = int(interval)
    countdown_value = refresh_interval  # 初始化倒计时
    monitoring_active = True
    return f"开始监控{len(monitoring_stocks)}只股票，刷新间隔{refresh_interval}秒", monitoring_stocks, countdown_value

def stop_monitoring():
    """
    停止监控
    """
    global monitoring_active, countdown_value
    monitoring_active = False
    countdown_value = 0
    return "已停止监控", None, 0

def get_realtime_data():
    """
    获取实时股票数据和倒计时（仅获取已选择监控的股票数据）
    """
    global monitoring_stocks, monitoring_active, refresh_interval, countdown_value
    
    # 更新倒计时
    if monitoring_active:
        countdown_value = max(0, countdown_value - 1)
        if countdown_value <= 0:
            countdown_value = refresh_interval
    else:
        countdown_value = 0
    
    # 检查是否有需要监控的股票
    if not monitoring_active or monitoring_stocks is None:
        return "监控未启动", None, countdown_value
    
    status, data = core_logic.get_realtime_data(monitoring_stocks)
    return status, data, countdown_value

def get_k_line_chart(selected_row):
    """
    获取指定股票的K线图
    """
    if selected_row is None or len(selected_row) == 0:
        return None
    
    # 正确处理选中行的数据
    # selected_row 是一个包含选中行数据的字典
    try:
        # 现在使用中文列名"股票代码"来获取股票代码
        ts_code = selected_row["股票代码"]
    except (KeyError, TypeError):
        # 如果无法通过列名获取，尝试通过索引获取
        try:
            # 确保我们获取的是股票代码列的值
            if hasattr(selected_row, 'iloc'):
                ts_code = selected_row.iloc[0]
            else:
                ts_code = list(selected_row.values())[0]
        except (IndexError, AttributeError):
            return None
    
    # 如果ts_code仍然是一个Series对象，提取其值
    if hasattr(ts_code, 'iloc'):
        ts_code = ts_code.iloc[0] if len(ts_code) > 0 else None
    elif hasattr(ts_code, '__iter__') and not isinstance(ts_code, str):
        # 处理可迭代对象但不是字符串的情况
        try:
            ts_code = next(iter(ts_code), None)
        except TypeError:
            ts_code = None
    
    # 检查ts_code是否有效
    if not ts_code:
        return None
    
    # 特别处理Series对象，确保获取标量值
    if hasattr(ts_code, 'item'):
        try:
            ts_code = ts_code.item()
        except ValueError:
            # 如果Series包含多个元素，使用iloc获取第一个
            if hasattr(ts_code, 'iloc'):
                ts_code = ts_code.iloc[0]
    
    try:
        # 获取K线图数据
        k_data = core_logic.get_k_line_chart_data(ts_code)
        
        if k_data is None or k_data.empty:
            return None
        
        # 创建K线图
        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.1,
            subplot_titles=[f'{ts_code} K线图', '成交量'],
            row_width=[0.3, 0.7]
        )
        
        # 添加K线图
        fig.add_trace(
            go.Candlestick(
                x=k_data['trade_date'],
                open=k_data['open'],
                high=k_data['high'],
                low=k_data['low'],
                close=k_data['close'],
                name="K线"
            ),
            row=1, col=1
        )
        
        # 添加成交量柱状图
        fig.add_trace(
            go.Bar(
                x=k_data['trade_date'],
                y=k_data['vol'],
                name="成交量",
                marker_color='lightblue'
            ),
            row=2, col=1
        )
        
        # 更新布局
        fig.update_layout(
            title=f'{ts_code} 最近20个交易日K线图',
            xaxis_title='交易日期',
            yaxis_title='价格',
            xaxis2_title='交易日期',
            yaxis2_title='成交量',
            height=600,
            showlegend=False
        )
        
        # 更新X轴格式
        fig.update_xaxes(type='category')
        
        return fig
    except Exception as e:
        logger.error(f"获取K线图时出错: {e}")
        return None

# 创建Gradio界面
with gr.Blocks(title="智能选股系统") as demo:
    gr.Markdown("# 智能选股系统")
    
    with gr.Tab("智能选股"):
        with gr.Column():
            gr.Markdown("## 筛选参数设置")
            mv_percentile = gr.Slider(
                minimum=10, 
                maximum=90, 
                value=30, 
                step=5, 
                label="市值分位数 (%)",
                info="市值低于该分位数的股票"
            )
            pe_percentile = gr.Slider(
                minimum=10, 
                maximum=90, 
                value=40, 
                step=5, 
                label="PE分位数 (%)",
                info="PE低于该分位数的股票"
            )
            pb_percentile = gr.Slider(
                minimum=10, 
                maximum=90, 
                value=40, 
                step=5, 
                label="PB分位数 (%)",
                info="PB低于该分位数的股票"
            )
            pct_chg_percentile = gr.Slider(
                minimum=10, 
                maximum=90, 
                value=20, 
                step=5, 
                label="30日跌幅分位数 (%)",
                info="30日跌幅低于该分位数的股票"
            )
            select_btn = gr.Button("开始选股", variant="primary")
            
            selection_status = gr.Textbox(label="状态")
            # 修改表格显示，使其独占整行
            stock_data = gr.Dataframe(
                label="选股结果", 
                interactive=False, 
                wrap=True,
                headers=["代码", "市场代码", "股票中文名", "所属板块", "收盘价", "市盈率", "市净率", "总市值", "30日跌幅", "平均ROE", "正现金流", "负债比率"],
                datatype=["str", "str", "str", "str", "number", "number", "number", "number", "number", "number", "str", "number"]
            )
            select_btn.click(
                fn=run_stock_selection,
                inputs=[mv_percentile, pe_percentile, pb_percentile, pct_chg_percentile],
                outputs=[selection_status, stock_data]
            )
    
    with gr.Tab("监控"):
        with gr.Column():
            gr.Markdown("## 实时监控设置")
            refresh_interval_input = gr.Number(
                value=30, 
                label="刷新间隔 (秒)",
                info="数据刷新的时间间隔"
            )
            start_monitor_btn = gr.Button("开始监控", variant="primary")
            stop_monitor_btn = gr.Button("停止监控")
            
            monitor_status = gr.Textbox(label="监控状态")
            countdown_display = gr.Number(label="下次刷新倒计时 (秒)")
            # 修改表格显示，使其独占整行
            realtime_data = gr.Dataframe(
                label="实时行情数据", 
                interactive=False, 
                wrap=True,
                headers=["股票代码", "股票中文名", "所属板块", "当前价格", "开盘价", "昨收价", "涨跌额", "涨跌幅%", "成交量"],
                datatype=["str", "str", "str", "number", "number", "number", "number", "number", "number"]
            )
            # 添加K线图显示区域
            k_line_chart = gr.Plot(label="K线图")
            
            # 当用户选择表格中的一行时，显示对应股票的K线图
            realtime_data.select(
                fn=get_k_line_chart,
                inputs=[realtime_data],
                outputs=[k_line_chart]
            )
            
            start_monitor_btn.click(
                fn=start_monitoring,
                inputs=[stock_data, refresh_interval_input],
                outputs=[monitor_status, realtime_data, countdown_display]
            )
            
            stop_monitor_btn.click(
                fn=stop_monitoring,
                inputs=[],
                outputs=[monitor_status, realtime_data, countdown_display]
            )
            
            # 使用Gradio 5.46.0版本的Timer组件正确方法
            timer = gr.Timer(1, active=True)  # 创建每秒触发一次的定时器
            timer.tick(
                fn=get_realtime_data,
                inputs=[],
                outputs=[monitor_status, realtime_data, countdown_display]
            )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)