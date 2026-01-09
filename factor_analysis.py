import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output, callback
import warnings
warnings.filterwarnings('ignore')

# 读取数据
print("正在加载数据...")
df = pd.read_parquet('c:/Users/魔法师/Desktop/基金项目/个股因子20260109处理后.parquet')

# 基金因子列表
fundamental_factors = [
    '规模分位', '下行风险分位', '1m动量分位', '3m动量分位', '6m动量分位', '12m动量分位',
    '10季度仓位', '换手分位', '新高分位', '夏普分位', '胜率分位', '顺境分位', '逆境分位',
    '机构持有', '板块beta分位', '板块alpha分位', '板块集中度分位', '一年板块beta分位',
    '一年板块alpha分位', '风格beta分位', '风格alpha分位', '风格集中度分位', '一年风格beta分位',
    '一年风格alpha分位', '个股集中度分位点', '交易能力分位点', '行业集中度分位点', '市值分位点',
    '估值分位点', '估值分位分位点', '抱团程度分位点'
]

# 其他因子列表
other_factors = [
    '规模', '板块制造', '板块医药', '板块周期', '板块基地', '板块消费', '板块港股其它',
    '板块科技', '板块金融', '板块R2', '板块仓位', '风格大盘成长', '风格大盘价值',
    '风格中盘成长', '风格中盘价值', '风格小盘成长', '风格小盘价值', '风格R2', '风格仓位',
    '股权风险溢价'
]

# 基金未来表现数据
future_performance = [
    '综合3D超额分位', '综合6D超额分位', '综合12D超额分位', '综合未来下行分位',
    '未来一年风格alpha', '未来一年板块alpha', '1D', '3D', '6D', '12D'
]

# 将日期列转换为日期类型
df['日期'] = pd.to_datetime(df['日期'])

# 创建分位数分组函数
def get_quantile_group(series, n=10):
    """将序列分成n个分位数组"""
    if series.dropna().empty:
        return pd.Series([np.nan] * len(series), index=series.index)
    
    # 如果数据点少于分位数数量，减少分位数数量
    unique_values = series.nunique()
    if unique_values < n:
        n = max(2, unique_values)
    
    try:
        quantiles = np.linspace(0, 1, n+1)
        groups = pd.qcut(series, quantiles, labels=False, duplicates='drop')
        return groups
    except:
        # 如果qcut失败，使用uniform分布
        return pd.cut(series, n, labels=False)

# 计算IC和RankIC
def calculate_ic(df, factor_col, target_col):
    """计算IC和RankIC"""
    df_clean = df[[factor_col, target_col]].dropna()
    if len(df_clean) == 0:
        return np.nan, np.nan, np.nan
    
    # 计算IC (相关系数)
    ic = df_clean[factor_col].corr(df_clean[target_col])
    
    # 计算RankIC (秩相关系数)
    rank_ic = df_clean[factor_col].rank().corr(df_clean[target_col].rank())
    
    # 计算ICIR (信息比率)
    ic_ir = ic / df_clean[factor_col].std() if df_clean[factor_col].std() != 0 else 0
    
    return ic, rank_ic, ic_ir

# 计算净值表现统计
def calculate_stats(nav_series):
    """计算净值表现统计"""
    if len(nav_series) < 2:
        return {}
    
    returns = nav_series.pct_change().dropna()
    if len(returns) == 0:
        return {}
    
    total_return = nav_series.iloc[-1] / nav_series.iloc[0] - 1
    annual_return = (nav_series.iloc[-1] / nav_series.iloc[0]) ** (12 / len(nav_series)) - 1 if len(nav_series) > 0 else 0
    volatility = returns.std() * np.sqrt(12)  # 年化波动率
    sharpe = annual_return / volatility if volatility != 0 else 0
    
    # 计算最大回撤
    if len(nav_series) > 0:
        rolling_max = nav_series.expanding().max()
        drawdown = (nav_series - rolling_max) / rolling_max
        max_drawdown = drawdown.min()
    else:
        max_drawdown = 0
    
    return {
        '总收益': total_return,
        '年化收益': annual_return,
        '波动率': volatility,
        '夏普': sharpe,
        '最大回撤': max_drawdown
    }

# 初始化Dash应用
app = dash.Dash(__name__)

app.layout = html.Div([
    html.H1("基金因子统计分析系统", 
             style={'textAlign': 'center', 'fontFamily': 'Microsoft YaHei', 'marginBottom': '30px',
                    'fontSize': '28px', 'color': '#2c3e50', 'fontWeight': 'bold'}),
    
    dcc.Tabs(id="tabs", value='tab-1', children=[
        # 第一个标签页：所有因子表现
        dcc.Tab(label='因子整体表现', value='tab-1', children=[
            html.Div([
                html.H3("基金因子与未来表现关系", 
                         style={'textAlign': 'center', 'fontFamily': 'Microsoft YaHei', 'color': '#34495e'}),
                html.Div([
                    html.Label("选择未来表现指标:", 
                               style={'fontSize': '16px', 'fontWeight': 'bold', 'color': '#2c3e50'}),
                    dcc.Dropdown(
                        id='performance-dropdown',
                        options=[{'label': col, 'value': col} for col in future_performance],
                        value=future_performance[0]
                    ),
                ], style={'width': '48%', 'display': 'inline-block', 'padding': '0 20px'}),
                dcc.Graph(id='factor-performance-heatmap', style={'height': '1000px'})
            ])
        ]),
        
        # 第二个标签页：单一因子表现
        dcc.Tab(label='单一因子分析', value='tab-2', children=[
            html.Div([
                html.H3("单一因子表现分析", 
                         style={'textAlign': 'center', 'fontFamily': 'Microsoft YaHei', 'color': '#34495e'}),
                html.Div([
                    html.Div([
                        html.Label("选择因子:", 
                                   style={'fontSize': '16px', 'fontWeight': 'bold', 'color': '#2c3e50'}),
                        dcc.Dropdown(
                            id='factor-dropdown',
                            options=[{'label': col, 'value': col} for col in fundamental_factors + other_factors],
                            value=fundamental_factors[0]
                        ),
                    ], style={'width': '48%', 'display': 'inline-block', 'padding': '0 20px'}),
                    
                    html.Div([
                        html.Label("选择未来收益指标:", 
                                   style={'fontSize': '16px', 'fontWeight': 'bold', 'color': '#2c3e50'}),
                        dcc.Dropdown(
                            id='return-dropdown',
                            options=[{'label': f"1D", 'value': '1D'}, 
                                    {'label': f"3D^(1/3)", 'value': '3D_root'}, 
                                    {'label': f"6D^(1/6)", 'value': '6D_root'}, 
                                    {'label': f"12D^(1/12)", 'value': '12D_root'}],
                            value='1D'
                        ),
                    ], style={'width': '48%', 'float': 'right', 'display': 'inline-block'})
                ]),
                
                dcc.Graph(id='factor-net-value'),
                dcc.Graph(id='factor-ic-chart'),
                
                html.Div(id='factor-stats-table', 
                         style={'overflowX': 'auto', 'marginTop': '20px'})
            ])
        ]),
        
        # 第三个标签页：双因子表现
        dcc.Tab(label='双因子分析', value='tab-3', children=[
            html.Div([
                html.H3("双因子分析", 
                         style={'textAlign': 'center', 'fontFamily': 'Microsoft YaHei', 'color': '#34495e'}),
                
                html.Div([
                    html.Div([
                        html.Label("选择第一个因子:", 
                                   style={'fontSize': '16px', 'fontWeight': 'bold', 'color': '#2c3e50'}),
                        dcc.Dropdown(
                            id='factor1-dropdown',
                            options=[{'label': col, 'value': col} for col in fundamental_factors + other_factors],
                            value=fundamental_factors[0]
                        ),
                    ], style={'width': '48%', 'display': 'inline-block', 'padding': '0 20px'}),
                    
                    html.Div([
                        html.Label("选择第二个因子:", 
                                   style={'fontSize': '16px', 'fontWeight': 'bold', 'color': '#2c3e50'}),
                        dcc.Dropdown(
                            id='factor2-dropdown',
                            options=[{'label': col, 'value': col} for col in fundamental_factors + other_factors],
                            value=fundamental_factors[1]
                        ),
                    ], style={'width': '48%', 'float': 'right', 'display': 'inline-block'})
                ]),
                
                html.Div([
                    html.Div([
                        html.Label("选择未来收益指标:", 
                                   style={'fontSize': '16px', 'fontWeight': 'bold', 'color': '#2c3e50'}),
                        dcc.Dropdown(
                            id='double-return-dropdown',
                            options=[{'label': f"1D", 'value': '1D'}, 
                                    {'label': f"3D^(1/3)", 'value': '3D_root'}, 
                                    {'label': f"6D^(1/6)", 'value': '6D_root'}, 
                                    {'label': f"12D^(1/12)", 'value': '12D_root'}],
                            value='1D'
                        ),
                    ], style={'width': '48%', 'display': 'inline-block', 'padding': '0 20px'}),
                ]),
                
                html.H4("4个组合的净值曲线", 
                         style={'textAlign': 'center', 'fontFamily': 'Microsoft YaHei', 'color': '#34495e'}),
                html.Div(id='double-factor-combo-info', 
                         style={'textAlign': 'center', 'fontFamily': 'Microsoft YaHei', 'color': '#34495e', 'fontSize': '16px'}),
                dcc.Graph(id='double-factor-net-value'),
                html.Div(id='double-factor-stats-table', 
                         style={'overflowX': 'auto', 'marginTop': '20px'}),
                
                html.Hr(),
                
                html.H3("16组表现数据", 
                         style={'textAlign': 'center', 'fontFamily': 'Microsoft YaHei', 'color': '#34495e'}),
                html.Div([
                    html.Label("选择未来表现指标:", 
                               style={'fontSize': '16px', 'fontWeight': 'bold', 'color': '#2c3e50'}),
                    dcc.Dropdown(
                        id='double-performance-dropdown',
                        options=[{'label': col, 'value': col} for col in future_performance],
                        value=future_performance[0]
                    ),
                ], style={'width': '48%', 'display': 'inline-block', 'padding': '0 20px'}),
                dcc.Graph(id='double-factor-performance-heatmap')
            ])
        ])
    ])
], style={'fontFamily': 'Microsoft YaHei', 'padding': '20px', 'backgroundColor': '#f8f9fa'})

# 回调函数：因子整体表现热力图
@app.callback(
    Output('factor-performance-heatmap', 'figure'),
    Input('performance-dropdown', 'value')
)
def update_factor_performance_heatmap(performance_col):
    # 计算每个因子与未来表现的关系
    results = {}
    
    for factor in fundamental_factors:
        # 计算分位数组
        df_factor = df[df[factor].notna() & df[performance_col].notna()]
        if len(df_factor) == 0:
            results[factor] = [np.nan] * 10
            continue
            
        df_factor['factor_group'] = get_quantile_group(df_factor[factor], n=10)
        
        # 计算每组的平均未来表现
        grouped = df_factor.groupby('factor_group')[performance_col].mean()
        results[factor] = [grouped.get(i, np.nan) for i in range(10)]
    
    # 转换为DataFrame
    results_df = pd.DataFrame(results, index=range(10))
    
    # 创建热力图
    fig = go.Figure(data=go.Heatmap(
        z=results_df.values.T,
        x=results_df.index,
        y=results_df.columns,
        colorscale='RdYlGn_r',  # 红-黄-绿反向颜色映射（大值红色，小值绿色）
        text=np.round(results_df.values.T, 3),
        texttemplate="%{text}",
        textfont={"size": 10},
        colorbar=dict(title="平均未来表现")
    ))
    
    fig.update_layout(
        title="基金因子与未来表现关系热力图",
        xaxis_title="分位数组",
        yaxis_title="因子",
        height=1000,
        yaxis={'automargin': True, 'tickfont': {'size': 12}},  # 自动调整边距并增大字体
        xaxis={'automargin': True, 'tickfont': {'size': 12}}   # 自动调整边距并增大字体
    )
    
    return fig

# 回调函数：单一因子分析
@app.callback(
    [Output('factor-net-value', 'figure'),
     Output('factor-ic-chart', 'figure'),
     Output('factor-stats-table', 'children')],
    [Input('factor-dropdown', 'value'),
     Input('return-dropdown', 'value')]
)
def update_single_factor_analysis(factor, return_type):
    # 处理收益率数据
    # if return_type == '3D_root':
    #     target_col = '3D_processed'
    #     df['3D_processed'] = np.sign(df['3D'].dropna()) * (np.abs(df['3D'].dropna()) ** (1/3))
    #     # 对于缺失值，用NaN填充
    #     df['3D_processed'] = df['3D_processed'].reindex(df.index)
    # elif return_type == '6D_root':
    #     target_col = '6D_processed'
    #     df['6D_processed'] = np.sign(df['6D'].dropna()) * (np.abs(df['6D'].dropna()) ** (1/6))
    #     df['6D_processed'] = df['6D_processed'].reindex(df.index)
    # elif return_type == '12D_root':
    #     target_col = '12D_processed'
    #     df['12D_processed'] = np.sign(df['12D'].dropna()) * (np.abs(df['12D'].dropna()) ** (1/12))
    #     df['12D_processed'] = df['12D_processed'].reindex(df.index)
    # else:
    #     target_col = return_type if return_type in df.columns else '1D'
    if return_type == '3D_root':
        target_col = '3D_processed'
        df['3D_processed'] = (df['3D'] + 1) ** (1/3)-1
    elif return_type == '6D_root':
        target_col = '6D_processed'
        df['6D_processed'] = (df['6D'] + 1) ** (1/6)-1
    elif return_type == '12D_root':
        target_col = '12D_processed'
        df['12D_processed'] = (df['12D'] + 1) ** (1/12)-1
    else:
        target_col = return_type if return_type in df.columns else '1D'



    
    # 确保目标列存在且非空
    if target_col not in df.columns:
        # 如果是12D等原始列，直接使用
        target_col = return_type if return_type in df.columns else '1D'
    
    # 计算分位数组
    df_factor = df[df[factor].notna() & df[target_col].notna()]
    if len(df_factor) == 0:
        # 返回空图
        fig_net_value = go.Figure()
        fig_net_value.update_layout(title="分组净值曲线", xaxis_title="日期", yaxis_title="净值")
        
        fig_ic = go.Figure()
        fig_ic.update_layout(title="IC和RankIC时间序列", xaxis_title="日期", yaxis_title="IC值")
        
        stats_table = html.Table([
            html.Thead([html.Tr([html.Th('无数据'), html.Th('无数据'), html.Th('无数据'),
                                 html.Th('无数据'), html.Th('无数据')])]),
        ], style={'width': '100%', 'marginTop': '20px', 'borderCollapse': 'collapse'})
        
        return fig_net_value, fig_ic, stats_table
    
    df_factor['factor_group'] = get_quantile_group(df_factor[factor], n=5)
    
    # 按日期和分组计算平均收益
    group_returns = df_factor.groupby(['日期', 'factor_group'])[target_col].mean().reset_index()
    
    # 创建净值曲线
    fig_net_value = go.Figure()
    
    # 定义颜色
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6']
    
    # 计算每组的净值
    for group in range(5):
        group_data = group_returns[group_returns['factor_group'] == group].sort_values('日期')
        if len(group_data) == 0:
            continue
        nav = (1 + group_data[target_col]).cumprod()
        fig_net_value.add_trace(go.Scatter(
            x=group_data['日期'], 
            y=nav, 
            mode='lines', 
            name=f'第{group+1}组',
            line=dict(width=2, color=colors[group % len(colors)])
        ))
    
    # 计算多空组合（第5组/第1组）
    group5_data = group_returns[group_returns['factor_group'] == 4].sort_values('日期')
    group1_data = group_returns[group_returns['factor_group'] == 0].sort_values('日期')
    
    if len(group5_data) > 0 and len(group1_data) > 0:
        # 确保两个序列的日期对齐
        merged = pd.merge(group5_data[['日期', target_col]], group1_data[['日期', target_col]], 
                          on='日期', suffixes=('_g5', '_g1'))
        if len(merged) > 0:
            # merged['long_short'] = merged[f'{target_col}_g5'] - merged[f'{target_col}_g1']
            # long_short_nav = (1 + merged['long_short']).cumprod()
            
            #merged['long_short'] = merged[f'{target_col}_g5'] - merged[f'{target_col}_g1']
            long_short_nav = (1 + merged[f'{target_col}_g5']).cumprod()/ (1 + merged[f'{target_col}_g1']).cumprod()


            fig_net_value.add_trace(go.Scatter(
                x=merged['日期'], 
                y=long_short_nav, 
                mode='lines', 
                name='多空组合(第5组/第1组)',
                line=dict(width=2, dash='dash', color='#34495e')
            ))
    
    fig_net_value.update_layout(
        title="分组净值曲线",
        xaxis_title="日期",
        yaxis_title="净值",
        hovermode='x',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    # 计算IC和RankIC
    fig_ic = go.Figure()
    
    # 按日期计算IC和RankIC
    ic_data = []
    rank_ic_data = []
    dates = []
    
    for date in df_factor['日期'].unique():
        date_data = df_factor[df_factor['日期'] == date]
        if len(date_data) > 1:  # 确保有足够的数据点
            ic, rank_ic, _ = calculate_ic(date_data, factor, target_col)
            if not (np.isnan(ic) or np.isnan(rank_ic)):
                ic_data.append(ic)
                rank_ic_data.append(rank_ic)
                dates.append(date)
    
    if len(ic_data) > 0:
        fig_ic.add_trace(go.Scatter(x=dates, y=ic_data, mode='lines', name='IC', line=dict(color='#3498db')))
        fig_ic.add_trace(go.Scatter(x=dates, y=rank_ic_data, mode='lines', name='RankIC', line=dict(color='#e74c3c')))
    
    fig_ic.update_layout(
        title="IC和RankIC时间序列",
        xaxis_title="日期",
        yaxis_title="IC值",
        hovermode='x',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    # 计算各组的统计信息（只计算5个组，不包括多空组合和ICIR）
    stats_data = []
    for group in range(5):
        group_data = group_returns[group_returns['factor_group'] == group].sort_values('日期')
        if len(group_data) == 0:
            continue
        nav = (1 + group_data[target_col]).cumprod()
        stats = calculate_stats(nav)
        
        stats_data.append({
            '组别': f'第{group+1}组',
            '总收益': f"{stats.get('总收益', 0):.2%}",
            '年化收益': f"{stats.get('年化收益', 0):.2%}",
            '波动率': f"{stats.get('波动率', 0):.2%}",
            '夏普': f"{stats.get('夏普', 0):.2f}",
            '最大回撤': f"{stats.get('最大回撤', 0):.2%}"
        })
    
    # 创建统计表格
    if stats_data:
        stats_table = html.Table([
            html.Thead([
                html.Tr([
                    html.Th('组别', style={'padding': '8px', 'border': '1px solid #ddd', 'backgroundColor': '#34495e', 'color': 'white'}), 
                    html.Th('总收益', style={'padding': '8px', 'border': '1px solid #ddd', 'backgroundColor': '#34495e', 'color': 'white'}), 
                    html.Th('年化收益', style={'padding': '8px', 'border': '1px solid #ddd', 'backgroundColor': '#34495e', 'color': 'white'}),
                    html.Th('波动率', style={'padding': '8px', 'border': '1px solid #ddd', 'backgroundColor': '#34495e', 'color': 'white'}), 
                    html.Th('夏普', style={'padding': '8px', 'border': '1px solid #ddd', 'backgroundColor': '#34495e', 'color': 'white'}), 
                    html.Th('最大回撤', style={'padding': '8px', 'border': '1px solid #ddd', 'backgroundColor': '#34495e', 'color': 'white'})
                ])
            ]),
            html.Tbody([
                html.Tr([
                    html.Td(row['组别'], style={'padding': '8px', 'border': '1px solid #ddd'}), 
                    html.Td(row['总收益'], style={'padding': '8px', 'border': '1px solid #ddd'}), 
                    html.Td(row['年化收益'], style={'padding': '8px', 'border': '1px solid #ddd'}),
                    html.Td(row['波动率'], style={'padding': '8px', 'border': '1px solid #ddd'}), 
                    html.Td(row['夏普'], style={'padding': '8px', 'border': '1px solid #ddd'}), 
                    html.Td(row['最大回撤'], style={'padding': '8px', 'border': '1px solid #ddd'})
                ], style={'backgroundColor': '#f9f9f9' if i % 2 == 0 else 'white'}) for i, row in enumerate(stats_data)
            ])
        ], style={'width': '100%', 'marginTop': '20px', 'borderCollapse': 'collapse', 'fontFamily': 'Microsoft YaHei'})
    else:
        stats_table = html.Div("无数据", style={'textAlign': 'center', 'marginTop': '20px', 'fontSize': '18px'})
    
    return fig_net_value, fig_ic, stats_table

# 回调函数：双因子分析 - 组合信息
@app.callback(
    Output('double-factor-combo-info', 'children'),
    [Input('factor1-dropdown', 'value'),
     Input('factor2-dropdown', 'value')]
)
def update_combo_info(factor1, factor2):
    info_text = [
        html.P([
            html.Span(f"组合1: 低{factor1} × 低{factor2}", style={'color': '#3498db', 'margin': '0 15px'}),
            html.Span(f"组合2: 低{factor1} × 高{factor2}", style={'color': '#e74c3c', 'margin': '0 15px'}),
            html.Span(f"组合3: 高{factor1} × 低{factor2}", style={'color': '#2ecc71', 'margin': '0 15px'}),
            html.Span(f"组合4: 高{factor1} × 高{factor2}", style={'color': '#f39c12', 'margin': '0 15px'})
        ])
    ]
    return info_text

# 回调函数：双因子分析
@app.callback(
    [Output('double-factor-net-value', 'figure'),
     Output('double-factor-stats-table', 'children'),
     Output('double-factor-performance-heatmap', 'figure')],
    [Input('factor1-dropdown', 'value'),
     Input('factor2-dropdown', 'value'),
     Input('double-return-dropdown', 'value'),
     Input('double-performance-dropdown', 'value')]
)
def update_double_factor_analysis(factor1, factor2, return_type, performance_col):
    # 处理收益率数据
    # if return_type == '3D_root':
    #     target_col = '3D_processed'
    #     df['3D_processed'] = np.sign(df['3D'].dropna()) * (np.abs(df['3D'].dropna()) ** (1/3))
    #     df['3D_processed'] = df['3D_processed'].reindex(df.index)
    # elif return_type == '6D_root':
    #     target_col = '6D_processed'
    #     df['6D_processed'] = np.sign(df['6D'].dropna()) * (np.abs(df['6D'].dropna()) ** (1/6))
    #     df['6D_processed'] = df['6D_processed'].reindex(df.index)
    # elif return_type == '12D_root':
    #     target_col = '12D_processed'
    #     df['12D_processed'] = np.sign(df['12D'].dropna()) * (np.abs(df['12D'].dropna()) ** (1/12))
    #     df['12D_processed'] = df['12D_processed'].reindex(df.index)
    # else:
    #     target_col = return_type if return_type in df.columns else '1D'
    
    if return_type == '3D_root':
        target_col = '3D_processed'
        df['3D_processed'] = (df['3D'] + 1) ** (1/3)-1
    elif return_type == '6D_root':
        target_col = '6D_processed'
        df['6D_processed'] = (df['6D'] + 1) ** (1/6)-1
    elif return_type == '12D_root':
        target_col = '12D_processed'
        df['12D_processed'] = (df['12D'] + 1) ** (1/12)-1
    else:
        target_col = return_type if return_type in df.columns else '1D'



    # 确保目标列存在
    if target_col not in df.columns:
        target_col = return_type if return_type in df.columns else '1D'
    
    # 计算两个因子的分位数组
    df_factor = df[df[factor1].notna() & df[factor2].notna() & df[target_col].notna()]
    if len(df_factor) == 0:
        # 返回空图
        fig_net_value = go.Figure()
        fig_net_value.update_layout(title="双因子分组净值曲线", xaxis_title="日期", yaxis_title="净值")
        
        stats_table = html.Table([
            html.Thead([html.Tr([html.Th('无数据'), html.Th('无数据'), html.Th('无数据'),
                                 html.Th('无数据'), html.Th('无数据')])]),
        ], style={'width': '100%', 'marginTop': '20px', 'borderCollapse': 'collapse'})
        
        fig_heatmap = go.Figure()
        fig_heatmap.update_layout(title="16组表现数据热力图", xaxis_title="因子2分组", yaxis_title="因子1分组")
        
        return fig_net_value, stats_table, fig_heatmap
    
    df_factor['factor1_group'] = get_quantile_group(df_factor[factor1], n=4)  # 4分组
    df_factor['factor2_group'] = get_quantile_group(df_factor[factor2], n=4)  # 4分组
    
    # 为了4个组合分析，将因子1和因子2各自分为高低两组
    df_factor['factor1_binary'] = (df_factor['factor1_group'] >= 2).astype(int)
    df_factor['factor2_binary'] = (df_factor['factor2_group'] >= 2).astype(int)
    
    # 组合两个二元分组得到4个组合
    df_factor['binary_combined_group'] = df_factor['factor1_binary'] * 2 + df_factor['factor2_binary']

    # 按日期和二元组合分组计算平均收益
    binary_grouped_returns = df_factor.groupby(['日期', 'binary_combined_group'])[target_col].mean().reset_index()
    
    # 创建净值曲线
    fig_net_value = go.Figure()
    
    # 定义颜色
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
    group_labels = [f'低{factor1}×低{factor2}', f'低{factor1}×高{factor2}', 
                    f'高{factor1}×低{factor2}', f'高{factor1}×高{factor2}']
    
    # 计算4个组合的净值（高低因子的组合）
    for group in range(4):  # 4个组合
        group_data = binary_grouped_returns[binary_grouped_returns['binary_combined_group'] == group].sort_values('日期')
        if len(group_data) > 0:
            nav = (1 + group_data[target_col]).cumprod()
            fig_net_value.add_trace(go.Scatter(
                x=group_data['日期'], 
                y=nav, 
                mode='lines', 
                name=group_labels[group],
                line=dict(width=2, color=colors[group % len(colors)])
            ))
    
    fig_net_value.update_layout(
        title="双因子分组净值曲线",
        xaxis_title="日期",
        yaxis_title="净值",
        hovermode='x',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    # 计算4个组合的统计信息
    stats_data = []
    for group in range(4):  # 只计算4个组合
        group_data = binary_grouped_returns[binary_grouped_returns['binary_combined_group'] == group].sort_values('日期')
        if len(group_data) > 0:
            nav = (1 + group_data[target_col]).cumprod()
            stats = calculate_stats(nav)
            
            stats_data.append({
                '组合': group_labels[group],
                '总收益': f"{stats.get('总收益', 0):.2%}",
                '年化收益': f"{stats.get('年化收益', 0):.2%}",
                '波动率': f"{stats.get('波动率', 0):.2%}",
                '夏普': f"{stats.get('夏普', 0):.2f}",
                '最大回撤': f"{stats.get('最大回撤', 0):.2%}"
            })
    
    # 创建统计表格
    if stats_data:
        stats_table = html.Table([
            html.Thead([
                html.Tr([
                    html.Th('组合', style={'padding': '8px', 'border': '1px solid #ddd', 'backgroundColor': '#34495e', 'color': 'white'}), 
                    html.Th('总收益', style={'padding': '8px', 'border': '1px solid #ddd', 'backgroundColor': '#34495e', 'color': 'white'}), 
                    html.Th('年化收益', style={'padding': '8px', 'border': '1px solid #ddd', 'backgroundColor': '#34495e', 'color': 'white'}),
                    html.Th('波动率', style={'padding': '8px', 'border': '1px solid #ddd', 'backgroundColor': '#34495e', 'color': 'white'}), 
                    html.Th('夏普', style={'padding': '8px', 'border': '1px solid #ddd', 'backgroundColor': '#34495e', 'color': 'white'}), 
                    html.Th('最大回撤', style={'padding': '8px', 'border': '1px solid #ddd', 'backgroundColor': '#34495e', 'color': 'white'})
                ])
            ]),
            html.Tbody([
                html.Tr([
                    html.Td(row['组合'], style={'padding': '8px', 'border': '1px solid #ddd'}), 
                    html.Td(row['总收益'], style={'padding': '8px', 'border': '1px solid #ddd'}), 
                    html.Td(row['年化收益'], style={'padding': '8px', 'border': '1px solid #ddd'}),
                    html.Td(row['波动率'], style={'padding': '8px', 'border': '1px solid #ddd'}), 
                    html.Td(row['夏普'], style={'padding': '8px', 'border': '1px solid #ddd'}), 
                    html.Td(row['最大回撤'], style={'padding': '8px', 'border': '1px solid #ddd'})
                ], style={'backgroundColor': '#f9f9f9' if i % 2 == 0 else 'white'}) for i, row in enumerate(stats_data)
            ])
        ], style={'width': '100%', 'marginTop': '20px', 'borderCollapse': 'collapse', 'fontFamily': 'Microsoft YaHei'})
    else:
        stats_table = html.Div("无数据", style={'textAlign': 'center', 'marginTop': '20px', 'fontSize': '18px'})
    
    # 计算16组与未来表现的热力图（使用完整的4x4分组），加上行列平均值形成5x5矩阵
    results = {}
    for i in range(4):  # 4组因子1
        for j in range(4):  # 4组因子2
            group_data = df_factor[(df_factor['factor1_group'] == i) & (df_factor['factor2_group'] == j)]
            if len(group_data) > 0:
                avg_performance = group_data[performance_col].mean()
                results[(i, j)] = avg_performance
            else:
                results[(i, j)] = np.nan
    
    # 构建5x5矩阵，前4行4列是原始数据，第5行是列均值，第5列是行均值
    matrix = np.zeros((5, 5)) * np.nan  # 5x5矩阵
    
    # 填充原始4x4数据
    for i in range(4):
        for j in range(4):
            matrix[i, j] = results.get((i, j), np.nan)
    
    # 计算并填充列均值（第5行）
    for j in range(4):
        col_vals = [matrix[i, j] for i in range(4) if not np.isnan(matrix[i, j])]
        if col_vals:
            matrix[4, j] = np.mean(col_vals)
    
    # 计算并填充行均值（第5列）
    for i in range(4):
        row_vals = [matrix[i, j] for j in range(4) if not np.isnan(matrix[i, j])]
        if row_vals:
            matrix[i, 4] = np.mean(row_vals)
    
    # 计算总体均值放在右下角（第5行第5列）
    all_vals = [matrix[i, j] for i in range(4) for j in range(4) if not np.isnan(matrix[i, j])]
    if all_vals:
        matrix[4, 4] = np.mean(all_vals)
    
    # 创建热力图，使用具体因子名作为轴标签
    fig_heatmap = go.Figure(data=go.Heatmap(
        z=matrix,
        x=[f'{factor2}_分组{i+1}' for i in range(4)] + ['均值'],  # 4组标签 + 均值
        y=[f'{factor1}_分组{i+1}' for i in range(4)] + ['均值'],  # 4组标签 + 均值
        colorscale='RdYlGn_r',  # 红-黄-绿反向颜色映射（大值红色，小值绿色）
        text=np.round(matrix, 3),
        texttemplate="%{text}",
        textfont={"size": 12},
        colorbar=dict(title="平均未来表现"),
        showscale=True,
        # 减小默认间隙
        xgap=1,  
        ygap=1   
    ))
    
    fig_heatmap.update_layout(
        title="25组表现数据热力图（含行列均值）",  # 标题更新
        xaxis_title=f"{factor2}分组",
        yaxis_title=f"{factor1}分组",
        margin=dict(t=50, b=100, l=100, r=50),
        # 添加更细的分隔线以区分均值区域，间隙为原行高的三分之一
        shapes=[
            # 水平分隔线（在均值行上方，位置为原行高的三分之一处）
            dict(
                type="line",
                xref="x",
                yref="y",
                x0=-0.5,
                y0=3.48,  # 位置大约在3和4之间，约为原行高的1/3
                x1=4.5,
                y1=3.48,
                line=dict(color="white", width=10)  # 白色粗线，形成间隙效果
            ),
            # 垂直分隔线（在均值列左侧，位置为原行高的三分之一处）
            dict(
                type="line",
                xref="x",
                yref="y",
                x0=3.48,  # 位置大约在3和4之间，约为原行高的1/3
                y0=-0.5,
                x1=3.48,
                y1=4.5,
                line=dict(color="white", width=10)  # 白色粗线，形成间隙效果
            )
        ]
    )
    
    return fig_net_value, stats_table, fig_heatmap

if __name__ == '__main__':
    app.run(debug=True)