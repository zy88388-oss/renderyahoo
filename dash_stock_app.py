import dash
from dash import html, dcc, Input, Output
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# ==========================================
# 1. 輔助函式：計算 Yahoo 版本的 RSI
# ==========================================
def calculate_yahoo_rsi(series, period):
    """計算 RSI 函式，採用與 Yahoo Finance 相同的平滑算法"""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)

    # 採用 alpha = 1 / period 且 adjust=False 進行指數移動平均
    avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()

    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


# ==========================================
# 2. 初始設定 Dash 應用程式
# ==========================================
# 套用 Bootstrap 的 FLATLY 現代主題
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.FLATLY])
server = app.server

# ==========================================
# 3. 網頁版面配置 (Layout)
# ==========================================
app.layout = dbc.Container([
    # 標題區塊
    dbc.Row([
        dbc.Col(html.H1("📈 股市六大技術指標分析系統", className="text-center my-4", style={'fontFamily': 'Microsoft JhengHei'}))
    ]),
    
    # 控制面板 (Bootstrap 卡片元件)
    dbc.Card([
        dbc.CardBody([
            dbc.Row([
                # 股票代號輸入區
                dbc.Col([
                    dbc.Label("股票代號：", className="fw-bold"),
                    dbc.Input(
                        id='stock-id-input', 
                        type='text', 
                        value='2330.TW', 
                        className="text-center",
                        debounce=True  # 按下 Enter 或失去焦點才觸發更新
                    )
                ], md=4, sm=12, className="mb-3 mb-md-0"),
                
                # 起始日期選擇器 (預設為一年前)
                dbc.Col([
                    dbc.Label("起始日期：", className="fw-bold"),
                    dbc.Input(
                        id='start-date', 
                        type='date', 
                        value=(datetime.today() - timedelta(days=365)).strftime('%Y-%m-%d')
                    )
                ], md=4, sm=12, className="mb-3 mb-md-0"),
                
                # 結束日期選擇器 (預設為今天)
                dbc.Col([
                    dbc.Label("結束日期：", className="fw-bold"),
                    dbc.Input(
                        id='end-date', 
                        type='date', 
                        value=datetime.today().strftime('%Y-%m-%d')
                    )
                ], md=4, sm=12)
            ], className="align-items-center")
        ])
    ], className="mb-4 shadow-sm"),
    
    # 互動式圖表容器 (用 dcc.Loading 包裝，可顯示載入中動畫)
    dbc.Row([
        dbc.Col(
            dcc.Loading(
                id="loading-1",
                type="default",
                children=dcc.Graph(id='stock-graph')
            )
        )
    ])
], fluid=True, style={'padding': '20px', 'maxWidth': '1400px'}) # 放大容器寬度以適合多指標閱讀

# ==========================================
# 4. 互動回呼 (Callback) 邏輯
# ==========================================
@app.callback(
    Output('stock-graph', 'figure'),
    [Input('stock-id-input', 'value'),
     Input('start-date', 'value'),
     Input('end-date', 'value')]
)
def update_graph(stock_id, start_date, end_date):
    if not stock_id or not start_date or not end_date:
        return dash.no_update

    # 將日期轉換為 datetime 格式
    start = datetime.strptime(start_date, '%Y-%m-%d')
    end = datetime.strptime(end_date, '%Y-%m-%d')

    # 【重點】提早 90 天抓資料 (Warm-up Period)
    # 確保 MA, MACD, RSI, KDJ 在畫布起點時數值已經穩定，避免前端出現失準或 NaN
    fetch_start = start - timedelta(days=90)
    
    # 抓取 Yahoo Finance 資料
    data = yf.download(stock_id, start=fetch_start, end=end, auto_adjust=False)

    if data.empty:
        return go.Figure().update_layout(title=f"找不到 {stock_id} 的資料", font=dict(family='Microsoft JhengHei'))

    # 展平欄位名稱 (應對 yfinance 新版 MultiIndex)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    # --- 1. 計算 MA 與 布林通道 ---
    data["MA5"] = data["Close"].rolling(window=5).mean()
    data["MA10"] = data["Close"].rolling(window=10).mean()
    data["MA20"] = data["Close"].rolling(window=20).mean()
    data["20_STD"] = data["Close"].rolling(window=20).std()
    data["Upper"] = data["MA20"] + (data["20_STD"] * 2)
    data["Lower"] = data["MA20"] - (data["20_STD"] * 2)

    # --- 2. 計算 OBV 與成交量顏色 ---
    direction = np.select(
        [data["Close"] > data["Close"].shift(1), data["Close"] < data["Close"].shift(1)],
        [1, -1], default=0
    )
    data["OBV"] = (direction * data["Volume"]).cumsum()
    conditions = [data["Close"] > data["Close"].shift(1), data["Close"] < data["Close"].shift(1)]
    data["Volume_Color"] = np.select(conditions, ["red", "green"], default="gray")

    # --- 3. 計算 KDJ ---
    n = 9
    low_min = data['Low'].rolling(window=n).min()
    high_max = data['High'].rolling(window=n).max()
    data['RSV'] = ((data['Close'] - low_min) / (high_max - low_min)) * 100
    data['K'] = data['RSV'].ewm(alpha=1/3, adjust=False).mean()
    data['D'] = data['K'].ewm(alpha=1/3, adjust=False).mean()
    data['J'] = 3 * data['D'] - 2 * data['K']

    # --- 4. 計算 MACD ---
    fast_period, slow_period, signal_period = 12, 26, 9
    data['EMA12'] = data['Close'].ewm(span=fast_period, adjust=True).mean()
    data['EMA26'] = data['Close'].ewm(span=slow_period, adjust=True).mean()
    data['DIF'] = data['EMA12'] - data['EMA26']
    data['MACD'] = data['DIF'].ewm(span=signal_period, adjust=True).mean()
    data['MACD Histogram'] = data['DIF'] - data['MACD']
    data['MACD_Color'] = np.where(data['MACD Histogram'] >= 0, 'red', 'green')

    # --- 5. 計算 RSI ---
    data['RSI5'] = calculate_yahoo_rsi(data['Close'], period=5)
    data['RSI10'] = calculate_yahoo_rsi(data['Close'], period=10)

    # --- 6. 計算 乖離率 (BIAS) ---
    data['BIAS10'] = ((data['Close'] - data['MA10']) / data['MA10']) * 100
    data['BIAS20'] = ((data['Close'] - data['MA20']) / data['MA20']) * 100
    data['B10-B20'] = data['BIAS10'] - data['BIAS20']
    data['BIAS_Color'] = np.where(data['B10-B20'] >= 0, 'red', 'green')

    # --- 計算非交易日 (用以隱藏 X 軸休市日) ---
    all_days = pd.date_range(start=data.index.min(), end=data.index.max(), freq="D")
    smholiday = [d.strftime("%Y-%m-%d") for d in all_days.difference(data.index) if d.weekday() < 5]

    # 【裁切資料】只保留使用者選擇的起始日之後的資料 (丟棄計算用的暖身期資料)
    data = data.loc[start:].copy()

    # ==========================================
    # 5. 建立六層子圖結構
    # ==========================================
    # 注意：row_width 比例是「從下往上」對應 Row 6 到 Row 1 的相對高度
    fig = make_subplots(
        rows=6, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.02,
        row_width=[1, 1, 1, 1, 1, 4], # 主圖佔4等份，其他副圖各佔1等份
        specs=[
            [{"secondary_y": False}], # Row 1: K線
            [{"secondary_y": True}],  # Row 2: 成交量 / OBV
            [{"secondary_y": False}], # Row 3: KDJ
            [{"secondary_y": True}],  # Row 4: MACD
            [{"secondary_y": False}], # Row 5: RSI
            [{"secondary_y": False}]  # Row 6: BIAS
        ]
    )

    # [Row 1] 主圖：K線、均線、布林通道
    fig.add_trace(go.Candlestick(x=data.index, open=data["Open"], high=data["High"], low=data["Low"], close=data["Close"], name="K線", increasing_line_color="red", decreasing_line_color="green"), row=1, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=data["MA5"], mode="lines", name="MA5", line=dict(color="cyan", width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=data["MA10"], mode="lines", name="MA10", line=dict(color="purple", width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=data["MA20"], mode="lines", name="MA20", line=dict(color="orange", width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=data["Upper"], mode="lines", name="布林上軌", line=dict(color="rgba(0,0,0,0.4)", width=1, dash="dashdot")), row=1, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=data["Lower"], mode="lines", name="布林下軌", line=dict(color="rgba(0,0,0,0.4)", width=1, dash="dash")), row=1, col=1)

    # [Row 2] 副圖：成交量 + OBV
    fig.add_trace(go.Bar(x=data.index, y=data["Volume"], name="成交量", marker_color=data["Volume_Color"], opacity=0.7), row=2, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(x=data.index, y=data["OBV"], mode="lines", name="OBV", line=dict(color="blue", width=1.5)), row=2, col=1, secondary_y=True)

    # [Row 3] 副圖：KDJ
    fig.add_trace(go.Scatter(x=data.index, y=data["K"], mode="lines", name="K", line=dict(color="cyan", width=1)), row=3, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=data["D"], mode="lines", name="D", line=dict(color="purple", width=1)), row=3, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=data["J"], mode="lines", name="J", line=dict(color="orange", width=1)), row=3, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="gray", line_width=1, row=3, col=1) # 超買線
    fig.add_hline(y=30, line_dash="dash", line_color="gray", line_width=1, row=3, col=1) # 超賣線

    # [Row 4] 副圖：MACD
    fig.add_trace(go.Scatter(x=data.index, y=data["DIF"], mode="lines", name="DIF", line=dict(color="cyan", width=1)), row=4, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(x=data.index, y=data["MACD"], mode="lines", name="MACD", line=dict(color="purple", width=1)), row=4, col=1, secondary_y=False)
    fig.add_trace(go.Bar(x=data.index, y=data["MACD Histogram"], name="MACD 柱狀圖", marker_color=data["MACD_Color"], opacity=0.7), row=4, col=1, secondary_y=True)
    fig.add_hline(y=0, line_dash="dash", line_color="gray", line_width=1, row=4, col=1, secondary_y=True)

    # [Row 5] 副圖：RSI
    fig.add_trace(go.Scatter(x=data.index, y=data["RSI5"], mode="lines", name="RSI5", opacity=0.7, line=dict(color="cyan", width=1)), row=5, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=data["RSI10"], mode="lines", name="RSI10", opacity=0.7, line=dict(color="purple", width=1)), row=5, col=1)

    # [Row 6] 副圖：BIAS
    fig.add_trace(go.Scatter(x=data.index, y=data["BIAS10"], mode="lines", name="BIAS10", opacity=0.7, line=dict(color="cyan", width=1)), row=6, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=data["BIAS20"], mode="lines", name="BIAS20", opacity=0.7, line=dict(color="purple", width=1)), row=6, col=1)
    fig.add_trace(go.Bar(x=data.index, y=data["B10-B20"], name="B10-B20", marker_color=data["BIAS_Color"], opacity=0.7), row=6, col=1)

    # ==========================================
    # 6. 版面(Layout)與座標軸設定
    # ==========================================
    fig.update_layout(
        height=1200, # 高度加大確保6個圖表不會重疊
        template='plotly_white',
        title={
            'text': f"{stock_id} 六大技術指標綜合分析",
            'y': 0.98, 'x': 0.5, 'xanchor': 'center', 'yanchor': 'top',
            'font': dict(size=24, family='Microsoft JhengHei')
        },
        yaxis_title="股票價格",
        yaxis2_title="Volume",
        yaxis3_title="OBV",   
        yaxis4_title="KDJ",   
        yaxis5_title="MACD",  
        yaxis6_title="Hist",  # Histogram 位於 Row 4 的 secondary_y
        yaxis7_title="RSI",
        yaxis8_title="BIAS",
        hovermode="x unified",
        xaxis_rangeslider_visible=False, # 關閉自帶的 Rangeslider 節省空間
        font=dict(family="Microsoft JhengHei, Arial, sans-serif", size=12),
        margin=dict(l=50, r=50, t=80, b=50) # 邊距微調
    )

    # 統一隱藏所有 X 軸的假日與週末，並為 Row 1 頂部加入時間切換按鈕
    fig.update_xaxes(
        rangebreaks=[dict(bounds=["sat", "mon"]), dict(values=smholiday)]
    )
    
    # 在第一個 X 軸 (主圖上方) 加入時間跨度快捷鍵
    fig.update_layout(
        xaxis=dict(
            rangeselector=dict(
                buttons=[
                    dict(count=1, label="1m", step="month", stepmode="backward"),
                    dict(count=3, label="3m", step="month", stepmode="backward"),
                    dict(count=6, label="6m", step="month", stepmode="backward"),
                    dict(count=1, label="YTD", step="year", stepmode="todate"),
                    dict(count=1, label="1y", step="year", stepmode="backward"),
                    dict(step="all"),
                ],
                bgcolor="rgba(200,200,200,0.5)"
            )
        )
    )

    return fig

# ==========================================
# 啟動 Server
# ==========================================
if __name__ == '__main__':
    # 執行於 Port 5003
    app.run(use_reloader=False, debug=True, port=5003)