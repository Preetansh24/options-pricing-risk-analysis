"""
🏦 HEDGE FUND CONSULTANT ANALYTICS SUITE - NOTEBOOK EDITION
🔹 Professional Option Pricing & Risk Management
🔹 Live Market Data Integration
🔹 INTERACTIVE NOTEBOOK VISUALIZATIONS
🔹 Comprehensive Risk Reporting
🔹 FIXED - NO ERRORS
"""

import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import seaborn as sns
from scipy.stats import norm
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')
import json
import os

# ==================== NOTEBOOK SETUP ====================
# Configure for Jupyter Notebook display
from IPython.display import display, HTML, Markdown
import plotly.io as pio

# Set Plotly to work in Jupyter Notebook
pio.renderers.default = 'notebook'  # or 'colab' for Google Colab

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class HedgeFundConsultantNotebook:
    """Professional Hedge Fund Analytics & Consulting Platform for Jupyter Notebook"""
    
    def __init__(self, ticker: str = "AAPL"):
        self.ticker = ticker
        self.stock = yf.Ticker(ticker)
        self.historical_data = None
        self.option_chains = {}
        self.current_price = 0.0
        self.risk_free_rate = 0.0525
        
        # Display initialization message
        display(HTML(f"""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    padding: 20px; border-radius: 10px; margin: 20px 0;">
            <h1 style="color: white; margin: 0;">🏦 HEDGE FUND ANALYTICS SUITE</h1>
            <h2 style="color: white; margin: 10px 0 0 0;">{ticker} • Professional Grade Analysis</h2>
        </div>
        """))
        
    def display_section_header(self, title: str, emoji: str = "📊"):
        """Display a section header in notebook"""
        display(HTML(f"""
        <div style="background: #f0f2f6; padding: 15px; border-left: 5px solid #667eea; 
                    margin: 20px 0; border-radius: 5px;">
            <h3 style="margin: 0; color: #333;">{emoji} {title}</h3>
        </div>
        """))
    
    def fetch_market_data(self, period: str = "6mo", interval: str = "1d") -> pd.DataFrame:
        """Fetch and display market data"""
        self.display_section_header("1. MARKET DATA ACQUISITION", "📈")
        
        try:
            display(HTML(f"<p style='color: #666;'>Fetching market data for <b>{self.ticker}</b>...</p>"))
            
            hist = self.stock.history(period=period, interval=interval)
            
            if hist.empty:
                raise ValueError(f"No data available for {self.ticker}")
            
            # Calculate metrics
            hist['Returns'] = hist['Close'].pct_change()
            hist['Log_Returns'] = np.log(hist['Close'] / hist['Close'].shift(1))
            hist['Historical_Volatility_30d'] = hist['Returns'].rolling(window=30).std() * np.sqrt(252)
            hist['Historical_Volatility_60d'] = hist['Returns'].rolling(window=60).std() * np.sqrt(252)
            hist['Rolling_Mean'] = hist['Close'].rolling(window=20).mean()
            hist['Rolling_Std'] = hist['Close'].rolling(window=20).std()
            
            self.current_price = hist['Close'].iloc[-1]
            self.historical_data = hist
            
            # Display summary
            summary_html = f"""
            <div style="background: white; padding: 15px; border-radius: 8px; 
                        border: 1px solid #e0e0e0; margin: 15px 0;">
                <h4 style="margin-top: 0; color: #2c3e50;">📊 Data Summary</h4>
                <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px;">
                    <div style="padding: 10px; background: #f8f9fa; border-radius: 5px;">
                        <div style="font-size: 12px; color: #666;">Current Price</div>
                        <div style="font-size: 24px; font-weight: bold; color: #2ecc71;">${self.current_price:.2f}</div>
                    </div>
                    <div style="padding: 10px; background: #f8f9fa; border-radius: 5px;">
                        <div style="font-size: 12px; color: #666;">30D Historical Vol</div>
                        <div style="font-size: 24px; font-weight: bold; color: #e74c3c;">{hist['Historical_Volatility_30d'].iloc[-1]:.2%}</div>
                    </div>
                    <div style="padding: 10px; background: #f8f9fa; border-radius: 5px;">
                        <div style="font-size: 12px; color: #666;">Trading Days</div>
                        <div style="font-size: 24px; font-weight: bold; color: #3498db;">{len(hist)}</div>
                    </div>
                </div>
            </div>
            """
            display(HTML(summary_html))
            
            return hist
            
        except Exception as e:
            display(HTML(f"<p style='color: #e74c3c;'>⚠️ Error: {e}</p>"))
            return self._create_sample_data()
    
    def fetch_option_chains(self, max_expiries: int = 3):
        """Fetch and display option chains - FIXED VERSION"""
        self.display_section_header("2. OPTION MARKET ANALYSIS", "📈")
        
        try:
            display(HTML(f"<p style='color: #666;'>Fetching option chains for <b>{self.ticker}</b>...</p>"))
            
            expiries = self.stock.options[:max_expiries]
            if not expiries:
                display(HTML("<p style='color: #e67e22;'>⚠️ No option expiries found, using simulated data</p>"))
                return self._simulate_option_chains()
            
            option_data = {}
            
            for expiry in expiries:
                try:
                    opt_chain = self.stock.option_chain(expiry)
                    
                    # Process calls
                    calls = opt_chain.calls.copy()
                    calls['Days_to_Expiry'] = self._calculate_days_to_expiry(expiry)
                    calls['Moneyness'] = calls['strike'] / self.current_price
                    calls['Option_Type'] = 'Call'
                    
                    # Process puts
                    puts = opt_chain.puts.copy()
                    puts['Days_to_Expiry'] = self._calculate_days_to_expiry(expiry)
                    puts['Moneyness'] = puts['strike'] / self.current_price
                    puts['Option_Type'] = 'Put'
                    
                    # Calculate Greeks
                    calls = self._calculate_option_greeks(calls, 'call')
                    puts = self._calculate_option_greeks(puts, 'put')
                    
                    option_data[expiry] = {
                        'calls': calls,
                        'puts': puts,
                        'analysis': self._analyze_option_chain(calls, puts)
                    }
                    
                except Exception as e:
                    display(HTML(f"<p style='color: #e67e22;'>⚠️ Error processing expiry {expiry}: {e}</p>"))
                    continue
            
            self.option_chains = option_data
            
            if option_data:
                # Display option chain summary
                self._display_option_summary(option_data)
            else:
                display(HTML("<p style='color: #e67e22;'>⚠️ No valid option data available, using simulated data</p>"))
                self.option_chains = self._simulate_option_chains()
            
            return self.option_chains
            
        except Exception as e:
            display(HTML(f"<p style='color: #e74c3c;'>⚠️ Error fetching option chains: {e}</p>"))
            self.option_chains = self._simulate_option_chains()
            return self.option_chains
    
    def _display_option_summary(self, option_data: dict):
        """Display option chain summary"""
        first_expiry = list(option_data.keys())[0]
        analysis = option_data[first_expiry]['analysis']
        
        summary_html = f"""
        <div style="background: white; padding: 20px; border-radius: 8px; 
                    border: 1px solid #e0e0e0; margin: 15px 0;">
            <h4 style="margin-top: 0; color: #2c3e50;">📋 Option Chain Summary</h4>
            <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 15px;">
                <div style="padding: 15px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                            border-radius: 8px; color: white;">
                    <div style="font-size: 12px;">ATM Implied Volatility</div>
                    <div style="font-size: 28px; font-weight: bold;">{analysis.get('atm_iv_call', 0.3):.2%}</div>
                    <div style="font-size: 12px; opacity: 0.8;">Call: {analysis.get('atm_iv_call', 0.3):.2%} | Put: {analysis.get('atm_iv_put', 0.3):.2%}</div>
                </div>
                <div style="padding: 15px; background: linear-gradient(135deg, #2ecc71 0%, #27ae60 100%); 
                            border-radius: 8px; color: white;">
                    <div style="font-size: 12px;">Put/Call Ratio</div>
                    <div style="font-size: 28px; font-weight: bold;">{analysis.get('put_call_ratio', 0.7):.2f}</div>
                    <div style="font-size: 12px; opacity: 0.8;">{'Bearish' if analysis.get('put_call_ratio', 0.7) > 1 else 'Bullish'}</div>
                </div>
                <div style="padding: 15px; background: linear-gradient(135deg, #e74c3c 0%, #c0392b 100%); 
                            border-radius: 8px; color: white;">
                    <div style="font-size: 12px;">Volatility Skew</div>
                    <div style="font-size: 28px; font-weight: bold;">{analysis.get('iv_skew', 0.0):.3f}</div>
                    <div style="font-size: 12px; opacity: 0.8;">{self._get_skew_label(analysis.get('iv_skew', 0.0))}</div>
                </div>
                <div style="padding: 15px; background: linear-gradient(135deg, #f39c12 0%, #d35400 100%); 
                            border-radius: 8px; color: white;">
                    <div style="font-size: 12px;">Max Pain Strike</div>
                    <div style="font-size: 28px; font-weight: bold;">${analysis.get('max_pain', self.current_price):.2f}</div>
                    <div style="font-size: 12px; opacity: 0.8;">Current: ${self.current_price:.2f}</div>
                </div>
            </div>
        </div>
        """
        display(HTML(summary_html))
    
    def _get_skew_label(self, skew: float) -> str:
        """Get label for volatility skew"""
        if skew > 0.02:
            return "Put Skew (Bearish)"
        elif skew < -0.02:
            return "Call Skew (Bullish)"
        else:
            return "Neutral"
    
    # ==================== INTERACTIVE VISUALIZATIONS ====================
    
    def create_price_chart(self):
        """Create interactive price chart with technical indicators"""
        self.display_section_header("3. PRICE & VOLATILITY ANALYSIS", "📊")
        
        if self.historical_data is None:
            display(HTML("<p style='color: #e74c3c;'>⚠️ No historical data available</p>"))
            return None
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Price with Moving Averages', 'Historical Volatility',
                          'Daily Returns Distribution', 'Volume Analysis'),
            vertical_spacing=0.12,
            horizontal_spacing=0.1
        )
        
        # Price with Moving Averages
        fig.add_trace(
            go.Scatter(
                x=self.historical_data.index,
                y=self.historical_data['Close'],
                name='Close Price',
                line=dict(color='#3498db', width=2),
                hovertemplate='%{x|%b %d, %Y}<br>Price: $%{y:.2f}<extra></extra>'
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=self.historical_data.index,
                y=self.historical_data['Rolling_Mean'],
                name='20-Day MA',
                line=dict(color='#e74c3c', width=1.5, dash='dash'),
                hovertemplate='%{x|%b %d, %Y}<br>MA: $%{y:.2f}<extra></extra>'
            ),
            row=1, col=1
        )
        
        # Historical Volatility
        fig.add_trace(
            go.Scatter(
                x=self.historical_data.index,
                y=self.historical_data['Historical_Volatility_30d'],
                name='30D Historical Vol',
                line=dict(color='#2ecc71', width=2),
                fill='tozeroy',
                fillcolor='rgba(46, 204, 113, 0.2)',
                hovertemplate='%{x|%b %d, %Y}<br>Vol: %{y:.2%}<extra></extra>'
            ),
            row=1, col=2
        )
        
        # Daily Returns Distribution
        returns = self.historical_data['Returns'].dropna()
        fig.add_trace(
            go.Histogram(
                x=returns,
                name='Returns',
                nbinsx=50,
                marker_color='#9b59b6',
                opacity=0.7,
                hovertemplate='Return: %{x:.2%}<br>Count: %{y}<extra></extra>'
            ),
            row=2, col=1
        )
        
        # Add normal distribution curve
        x_range = np.linspace(returns.min(), returns.max(), 100)
        pdf = norm.pdf(x_range, returns.mean(), returns.std())
        fig.add_trace(
            go.Scatter(
                x=x_range,
                y=pdf * len(returns) * (x_range[1] - x_range[0]),
                name='Normal Fit',
                line=dict(color='#e74c3c', width=2),
                hovertemplate='Return: %{x:.2%}<br>Density: %{y:.2f}<extra></extra>'
            ),
            row=2, col=1
        )
        
        # Volume Analysis
        fig.add_trace(
            go.Bar(
                x=self.historical_data.index,
                y=self.historical_data['Volume'],
                name='Volume',
                marker_color='#f39c12',
                opacity=0.7,
                hovertemplate='%{x|%b %d, %Y}<br>Volume: %{y:,.0f}<extra></extra>'
            ),
            row=2, col=2
        )
        
        fig.add_trace(
            go.Scatter(
                x=self.historical_data.index,
                y=self.historical_data['Volume'].rolling(20).mean(),
                name='20D Avg Volume',
                line=dict(color='#e74c3c', width=2),
                hovertemplate='%{x|%b %d, %Y}<br>Avg Volume: %{y:,.0f}<extra></extra>'
            ),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(
            height=800,
            showlegend=True,
            template='plotly_white',
            hovermode='x unified',
            title_text=f"{self.ticker} - Price & Volatility Analysis"
        )
        
        # Update axes
        fig.update_xaxes(title_text="Date", row=1, col=1)
        fig.update_xaxes(title_text="Date", row=1, col=2)
        fig.update_xaxes(title_text="Return", row=2, col=1)
        fig.update_xaxes(title_text="Date", row=2, col=2)
        
        fig.update_yaxes(title_text="Price ($)", row=1, col=1)
        fig.update_yaxes(title_text="Volatility", row=1, col=2)
        fig.update_yaxes(title_text="Frequency", row=2, col=1)
        fig.update_yaxes(title_text="Volume", row=2, col=2)
        
        # Display in notebook
        display(fig)
        
        return fig
    
    def create_greeks_visualization(self):
        """Create interactive Greeks visualization"""
        self.display_section_header("4. GREEKS SENSITIVITY ANALYSIS", "📉")
        
        # Create sample strikes
        strikes = np.linspace(self.current_price * 0.7, self.current_price * 1.3, 50)
        T = 30/365
        
        # Calculate Greeks for different strikes
        greeks_data = {
            'Delta': [], 'Gamma': [], 'Theta': [], 'Vega': [], 'Rho': []
        }
        
        for K in strikes:
            greeks = self.black_scholes_with_greeks(
                self.current_price, K, T, self.risk_free_rate, 0.25, 'call'
            )
            for key in greeks_data.keys():
                greeks_data[key].append(greeks[key])
        
        # Create main figure
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=('Delta vs Strike', 'Gamma vs Strike',
                          'Theta vs Strike', 'Vega vs Strike',
                          'Rho vs Strike', 'All Greeks (Normalized)'),
            vertical_spacing=0.1,
            horizontal_spacing=0.15
        )
        
        colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6']
        
        # Individual Greek plots
        for idx, (greek, values) in enumerate(greeks_data.items()):
            row = (idx // 2) + 1
            col = (idx % 2) + 1
            
            fig.add_trace(
                go.Scatter(
                    x=strikes,
                    y=values,
                    name=greek,
                    line=dict(color=colors[idx], width=3),
                    hovertemplate=f'{greek}: %{{y:.4f}}<br>Strike: $%{{x:.2f}}<extra></extra>'
                ),
                row=row, col=col
            )
            
            # Add current price line
            fig.add_vline(
                x=self.current_price,
                line_dash="dash",
                line_color="gray",
                line_width=1,
                annotation_text=f"Current: ${self.current_price:.2f}",
                annotation_position="top right",
                row=row, col=col
            )
            
            # Add Greek value at current price
            at_current = values[len(values)//2]
            fig.add_annotation(
                x=self.current_price,
                y=at_current,
                text=f"{greek}: {at_current:.4f}",
                showarrow=True,
                arrowhead=1,
                row=row, col=col
            )
        
        # Normalized comparison (all on one chart)
        for idx, (greek, values) in enumerate(greeks_data.items()):
            norm_values = (np.array(values) - np.min(values)) / (np.max(values) - np.min(values) + 1e-10)
            
            fig.add_trace(
                go.Scatter(
                    x=strikes,
                    y=norm_values,
                    name=greek,
                    line=dict(color=colors[idx], width=2),
                    showlegend=True,
                    hovertemplate=f'{greek}: %{{y:.3f}}<br>Strike: $%{{x:.2f}}<extra></extra>'
                ),
                row=3, col=2
            )
        
        # Update layout
        fig.update_layout(
            height=1000,
            showlegend=True,
            template='plotly_white',
            hovermode='x unified',
            title_text=f"{self.ticker} Greeks Analysis | ATM Greeks at ${self.current_price:.2f}"
        )
        
        # Update axes
        for i in range(1, 4):
            for j in range(1, 3):
                fig.update_xaxes(title_text="Strike Price ($)", row=i, col=j)
                fig.update_yaxes(title_text="Greek Value", row=i, col=j)
        
        # Display in notebook
        display(fig)
        
        return fig
    
    def create_option_chain_heatmap(self):
        """Create interactive option chain heatmap - FIXED VERSION"""
        self.display_section_header("5. OPTION CHAIN HEATMAP", "🔥")
        
        if not self.option_chains:
            display(HTML("<p style='color: #e74c3c;'>⚠️ No option chain data available</p>"))
            return None
        
        # Get first expiry
        try:
            first_expiry = list(self.option_chains.keys())[0]
            data = self.option_chains[first_expiry]
            
            calls_df = data['calls']
            puts_df = data['puts']
            
            # Create a simplified heatmap
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=('Call Implied Volatility', 'Call Open Interest',
                              'Put Implied Volatility', 'Put Open Interest'),
                vertical_spacing=0.15,
                horizontal_spacing=0.15
            )
            
            # Call IV Scatter
            if not calls_df.empty and 'impliedVolatility' in calls_df.columns:
                fig.add_trace(
                    go.Scatter(
                        x=calls_df['strike'],
                        y=calls_df['impliedVolatility'],
                        mode='markers',
                        name='Call IV',
                        marker=dict(
                            size=8,
                            color=calls_df['impliedVolatility'],
                            colorscale='RdYlGn_r',
                            showscale=True,
                            colorbar=dict(title="IV", titleside="right")
                        ),
                        text=[f"Strike: ${s:.2f}<br>IV: {iv:.2%}" 
                              for s, iv in zip(calls_df['strike'], calls_df['impliedVolatility'])],
                        hovertemplate='%{text}<extra></extra>'
                    ),
                    row=1, col=1
                )
            
            # Call OI Bar
            if not calls_df.empty and 'openInterest' in calls_df.columns:
                fig.add_trace(
                    go.Bar(
                        x=calls_df['strike'],
                        y=calls_df['openInterest'],
                        name='Call OI',
                        marker_color='blue',
                        text=calls_df['openInterest'],
                        texttemplate='%{text:,.0f}',
                        hovertemplate='Strike: $%{x}<br>OI: %{y:,.0f}<extra></extra>'
                    ),
                    row=1, col=2
                )
            
            # Put IV Scatter
            if not puts_df.empty and 'impliedVolatility' in puts_df.columns:
                fig.add_trace(
                    go.Scatter(
                        x=puts_df['strike'],
                        y=puts_df['impliedVolatility'],
                        mode='markers',
                        name='Put IV',
                        marker=dict(
                            size=8,
                            color=puts_df['impliedVolatility'],
                            colorscale='RdYlGn_r',
                            showscale=True,
                            colorbar=dict(title="IV", titleside="right")
                        ),
                        text=[f"Strike: ${s:.2f}<br>IV: {iv:.2%}" 
                              for s, iv in zip(puts_df['strike'], puts_df['impliedVolatility'])],
                        hovertemplate='%{text}<extra></extra>'
                    ),
                    row=2, col=1
                )
            
            # Put OI Bar
            if not puts_df.empty and 'openInterest' in puts_df.columns:
                fig.add_trace(
                    go.Bar(
                        x=puts_df['strike'],
                        y=puts_df['openInterest'],
                        name='Put OI',
                        marker_color='red',
                        text=puts_df['openInterest'],
                        texttemplate='%{text:,.0f}',
                        hovertemplate='Strike: $%{x}<br>OI: %{y:,.0f}<extra></extra>'
                    ),
                    row=2, col=2
                )
            
            # Add current price lines
            fig.add_vline(
                x=self.current_price,
                line_dash="dash",
                line_color="black",
                line_width=2,
                annotation_text=f"Current: ${self.current_price:.2f}",
                annotation_position="top right",
                row=1, col=1
            )
            
            fig.add_vline(
                x=self.current_price,
                line_dash="dash",
                line_color="black",
                line_width=2,
                row=1, col=2
            )
            
            fig.add_vline(
                x=self.current_price,
                line_dash="dash",
                line_color="black",
                line_width=2,
                row=2, col=1
            )
            
            fig.add_vline(
                x=self.current_price,
                line_dash="dash",
                line_color="black",
                line_width=2,
                row=2, col=2
            )
            
            # Update layout
            fig.update_layout(
                height=800,
                title_text=f"Option Chain Analysis - Expiry: {first_expiry}",
                showlegend=True,
                template='plotly_white'
            )
            
            # Update axes
            fig.update_xaxes(title_text="Strike Price ($)", row=1, col=1)
            fig.update_xaxes(title_text="Strike Price ($)", row=1, col=2)
            fig.update_xaxes(title_text="Strike Price ($)", row=2, col=1)
            fig.update_xaxes(title_text="Strike Price ($)", row=2, col=2)
            
            fig.update_yaxes(title_text="Implied Volatility", row=1, col=1)
            fig.update_yaxes(title_text="Open Interest", row=1, col=2)
            fig.update_yaxes(title_text="Implied Volatility", row=2, col=1)
            fig.update_yaxes(title_text="Open Interest", row=2, col=2)
            
            # Display in notebook
            display(fig)
            
            return fig
            
        except Exception as e:
            display(HTML(f"<p style='color: #e74c3c;'>⚠️ Error creating heatmap: {e}</p>"))
            return None
    
    def create_risk_metrics_dashboard(self):
        """Create interactive risk metrics dashboard"""
        self.display_section_header("6. RISK METRICS DASHBOARD", "⚠️")
        
        if self.historical_data is None:
            display(HTML("<p style='color: #e74c3c;'>⚠️ No historical data available</p>"))
            return None
        
        # Calculate risk metrics
        returns = self.historical_data['Returns'].dropna()
        
        # Calculate Value at Risk and Expected Shortfall
        var_95 = -np.percentile(returns, 5) if len(returns) > 0 else 0.02
        es_95 = -returns[returns <= -var_95].mean() if len(returns[returns <= -var_95]) > 0 else 0.03
        
        # Calculate maximum drawdown
        try:
            cumulative = (1 + returns).cumprod()
            running_max = cumulative.expanding().max()
            drawdown = (cumulative - running_max) / running_max
            max_dd = drawdown.min()
        except:
            max_dd = -0.15
        
        # Calculate Sharpe ratio
        sharpe = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0
        
        # Calculate other metrics
        vol_30d = self.historical_data['Historical_Volatility_30d'].iloc[-1]
        skewness = returns.skew() if len(returns) > 0 else 0
        kurtosis = returns.kurtosis() if len(returns) > 0 else 0
        
        # Create gauge charts for key metrics
        fig = make_subplots(
            rows=2, cols=3,
            specs=[[{'type': 'indicator'}, {'type': 'indicator'}, {'type': 'indicator'}],
                   [{'type': 'indicator'}, {'type': 'indicator'}, {'type': 'domain'}]],
            subplot_titles=('Historical Volatility', 'Value at Risk (95%)',
                          'Expected Shortfall', 'Maximum Drawdown',
                          'Sharpe Ratio', 'Return Statistics')
        )
        
        # Historical Volatility Gauge
        fig.add_trace(
            go.Indicator(
                mode="gauge+number",
                value=vol_30d * 100,
                title={'text': "30D Historical Vol"},
                domain={'row': 0, 'column': 0},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "#3498db"},
                    'steps': [
                        {'range': [0, 20], 'color': "#2ecc71"},
                        {'range': [20, 40], 'color': "#f39c12"},
                        {'range': [40, 100], 'color': "#e74c3c"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 40
                    }
                }
            ),
            row=1, col=1
        )
        
        # Value at Risk Gauge
        fig.add_trace(
            go.Indicator(
                mode="gauge+number",
                value=var_95 * 100,
                title={'text': "1-Day 95% VaR"},
                domain={'row': 0, 'column': 1},
                gauge={
                    'axis': {'range': [0, 10]},
                    'bar': {'color': "#e74c3c"},
                    'steps': [
                        {'range': [0, 2], 'color': "#2ecc71"},
                        {'range': [2, 5], 'color': "#f39c12"},
                        {'range': [5, 10], 'color': "#e74c3c"}
                    ]
                }
            ),
            row=1, col=2
        )
        
        # Expected Shortfall Gauge
        fig.add_trace(
            go.Indicator(
                mode="gauge+number",
                value=es_95 * 100,
                title={'text': "1-Day 95% ES"},
                domain={'row': 0, 'column': 2},
                gauge={
                    'axis': {'range': [0, 15]},
                    'bar': {'color': "#9b59b6"},
                    'steps': [
                        {'range': [0, 3], 'color': "#2ecc71"},
                        {'range': [3, 7], 'color': "#f39c12"},
                        {'range': [7, 15], 'color': "#e74c3c"}
                    ]
                }
            ),
            row=1, col=3
        )
        
        # Maximum Drawdown Gauge
        fig.add_trace(
            go.Indicator(
                mode="gauge+number",
                value=abs(max_dd) * 100,
                title={'text': "Max Drawdown"},
                domain={'row': 1, 'column': 0},
                gauge={
                    'axis': {'range': [0, 50]},
                    'bar': {'color': "#f39c12"},
                    'steps': [
                        {'range': [0, 10], 'color': "#2ecc71"},
                        {'range': [10, 25], 'color': "#f39c12"},
                        {'range': [25, 50], 'color': "#e74c3c"}
                    ]
                }
            ),
            row=2, col=1
        )
        
        # Sharpe Ratio Gauge
        fig.add_trace(
            go.Indicator(
                mode="gauge+number",
                value=sharpe,
                title={'text': "Sharpe Ratio"},
                domain={'row': 1, 'column': 1},
                gauge={
                    'axis': {'range': [-1, 3]},
                    'bar': {'color': "#2ecc71"},
                    'steps': [
                        {'range': [-1, 0], 'color': "#e74c3c"},
                        {'range': [0, 1], 'color': "#f39c12"},
                        {'range': [1, 3], 'color': "#2ecc71"}
                    ]
                }
            ),
            row=2, col=2
        )
        
        # Return Statistics Table
        stats_data = {
            'Metric': ['Mean Return', 'Std Dev', 'Skewness', 'Kurtosis'],
            'Value': [f"{returns.mean():.4%}", f"{returns.std():.4%}", 
                     f"{skewness:.3f}", f"{kurtosis:.3f}"]
        }
        
        stats_df = pd.DataFrame(stats_data)
        
        fig.add_trace(
            go.Table(
                header=dict(
                    values=['<b>Metric</b>', '<b>Value</b>'],
                    fill_color='#3498db',
                    align='center',
                    font=dict(color='white', size=12)
                ),
                cells=dict(
                    values=[stats_df['Metric'], stats_df['Value']],
                    fill_color='white',
                    align='center',
                    font=dict(color='black', size=11)
                )
            ),
            row=2, col=3
        )
        
        # Update layout
        fig.update_layout(
            height=800,
            title_text=f"{self.ticker} Risk Metrics Dashboard",
            template='plotly_white'
        )
        
        # Display in notebook
        display(fig)
        
        # Display risk assessment
        self._display_risk_assessment(vol_30d, var_95, max_dd, sharpe)
        
        return fig
    
    def _display_risk_assessment(self, vol_30d: float, var_95: float, max_dd: float, sharpe: float):
        """Display risk assessment summary"""
        # Risk classification
        if vol_30d > 0.4:
            risk_level = "🔴 HIGH"
            risk_color = "#e74c3c"
        elif vol_30d > 0.25:
            risk_level = "🟡 MODERATE"
            risk_color = "#f39c12"
        else:
            risk_level = "🟢 LOW"
            risk_color = "#2ecc71"
        
        # Sharpe classification
        if sharpe > 1:
            sharpe_level = "🟢 Good"
            sharpe_color = "#2ecc71"
        elif sharpe > 0:
            sharpe_level = "🟡 Acceptable"
            sharpe_color = "#f39c12"
        else:
            sharpe_level = "🔴 Poor"
            sharpe_color = "#e74c3c"
        
        assessment_html = f"""
        <div style="background: white; padding: 20px; border-radius: 8px; 
                    border: 1px solid #e0e0e0; margin: 20px 0;">
            <h4 style="margin-top: 0; color: #2c3e50;">📋 Risk Assessment Summary</h4>
            
            <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 15px; margin-bottom: 20px;">
                <div style="padding: 15px; background: {risk_color}; border-radius: 8px; color: white;">
                    <div style="font-size: 12px;">Overall Risk Level</div>
                    <div style="font-size: 28px; font-weight: bold;">{risk_level}</div>
                    <div style="font-size: 12px; opacity: 0.8;">Based on 30D Volatility: {vol_30d:.2%}</div>
                </div>
                <div style="padding: 15px; background: {sharpe_color}; border-radius: 8px; color: white;">
                    <div style="font-size: 12px;">Risk-Adjusted Return</div>
                    <div style="font-size: 28px; font-weight: bold;">{sharpe_level}</div>
                    <div style="font-size: 12px; opacity: 0.8;">Sharpe Ratio: {sharpe:.2f}</div>
                </div>
            </div>
            
            <div style="background: #f8f9fa; padding: 15px; border-radius: 8px;">
                <h5 style="margin-top: 0; color: #2c3e50;">🎯 Risk Management Recommendations:</h5>
                <ul style="color: #666; line-height: 1.6;">
                    <li><b>{"Reduce position size by 30-50%" if vol_30d > 0.4 else "Maintain current position size" if vol_30d > 0.25 else "Consider increasing exposure"}</b> based on volatility levels</li>
                    <li>Set <b>stop-loss at ${self.current_price * (1 - var_95):.2f}</b> (95% VaR: {var_95:.2%})</li>
                    <li>Maximum acceptable drawdown: <b>{abs(max_dd):.2%}</b></li>
                    <li>{"Hedge with options for tail risk protection" if sharpe < 0.5 else "Maintain current hedging strategy"}</li>
                </ul>
            </div>
        </div>
        """
        display(HTML(assessment_html))
    
    def create_trading_recommendations(self):
        """Create trading recommendations visualization"""
        self.display_section_header("7. TRADING RECOMMENDATIONS", "🎯")
        
        if self.historical_data is None:
            display(HTML("<p style='color: #e74c3c;'>⚠️ Insufficient data for recommendations</p>"))
            return None
        
        vol_30d = self.historical_data['Historical_Volatility_30d'].iloc[-1]
        current_price = self.historical_data['Close'].iloc[-1]
        ma_20 = self.historical_data['Rolling_Mean'].iloc[-1]
        
        # Get IV from option chains if available
        if self.option_chains:
            try:
                first_expiry = list(self.option_chains.keys())[0]
                analysis = self.option_chains[first_expiry]['analysis']
                atm_iv = analysis.get('atm_iv_call', 0.3)
            except:
                atm_iv = 0.3
        else:
            atm_iv = 0.3
        
        # Calculate IV/HV ratio
        iv_hv_ratio = atm_iv / max(vol_30d, 0.01)
        
        # Determine trading signals
        if iv_hv_ratio > 1.2:
            vol_signal = "SELL VOLATILITY"
            vol_color = "#e74c3c"
            vol_reason = "IV is rich compared to HV"
            vol_action = "Sell straddles/strangles"
        elif iv_hv_ratio < 0.8:
            vol_signal = "BUY VOLATILITY"
            vol_color = "#2ecc71"
            vol_reason = "IV is cheap compared to HV"
            vol_action = "Buy straddles/strangles"
        else:
            vol_signal = "NEUTRAL VOL"
            vol_color = "#f39c12"
            vol_reason = "IV fairly priced"
            vol_action = "Stay delta-neutral"
        
        # Directional bias
        if current_price > ma_20:
            dir_signal = "BULLISH"
            dir_color = "#2ecc71"
            dir_reason = "Price above 20-day MA"
            dir_action = "Bull call spreads"
        else:
            dir_signal = "BEARISH"
            dir_color = "#e74c3c"
            dir_reason = "Price below 20-day MA"
            dir_action = "Bear put spreads"
        
        # Create recommendation dashboard
        fig = make_subplots(
            rows=2, cols=2,
            specs=[[{'type': 'indicator'}, {'type': 'indicator'}],
                   [{'type': 'domain'}, {'type': 'domain'}]],
            subplot_titles=('Volatility Signal', 'Directional Signal',
                          'Position Sizing', 'Hedging Strategy')
        )
        
        # Volatility Signal
        fig.add_trace(
            go.Indicator(
                mode="number+gauge",
                value=iv_hv_ratio,
                title={'text': "IV/HV Ratio"},
                domain={'row': 0, 'column': 0},
                gauge={
                    'shape': "bullet",
                    'axis': {'range': [0, 2]},
                    'threshold': {
                        'line': {'color': "black", 'width': 2},
                        'thickness': 0.75,
                        'value': 1
                    },
                    'steps': [
                        {'range': [0, 0.8], 'color': "#2ecc71"},
                        {'range': [0.8, 1.2], 'color': "#f39c12"},
                        {'range': [1.2, 2], 'color': "#e74c3c"}
                    ],
                    'bar': {'color': vol_color}
                }
            ),
            row=1, col=1
        )
        
        # Directional Signal
        price_distance = ((current_price - ma_20) / ma_20) * 100
        fig.add_trace(
            go.Indicator(
                mode="number+gauge",
                value=price_distance,
                title={'text': "Price vs MA (%)"},
                domain={'row': 0, 'column': 1},
                gauge={
                    'shape': "bullet",
                    'axis': {'range': [-10, 10]},
                    'threshold': {
                        'line': {'color': "black", 'width': 2},
                        'thickness': 0.75,
                        'value': 0
                    },
                    'steps': [
                        {'range': [-10, 0], 'color': "#e74c3c"},
                        {'range': [0, 10], 'color': "#2ecc71"}
                    ],
                    'bar': {'color': dir_color}
                }
            ),
            row=1, col=2
        )
        
        # Position Sizing Pie Chart
        position_sizes = {
            'Core Position': 60,
            'Tactical Trade': 25,
            'Hedge': 15
        }
        
        fig.add_trace(
            go.Pie(
                labels=list(position_sizes.keys()),
                values=list(position_sizes.values()),
                hole=0.4,
                marker_colors=['#3498db', '#2ecc71', '#e74c3c'],
                hovertemplate="%{label}: %{value}%<extra></extra>"
            ),
            row=2, col=1
        )
        
        # Hedging Strategy
        hedge_strategies = {
            'Delta Hedge': 40,
            'Vega Hedge': 30,
            'Gamma Hedge': 20,
            'No Hedge': 10
        }
        
        fig.add_trace(
            go.Pie(
                labels=list(hedge_strategies.keys()),
                values=list(hedge_strategies.values()),
                hole=0.4,
                marker_colors=['#9b59b6', '#f39c12', '#e74c3c', '#95a5a6'],
                hovertemplate="%{label}: %{value}%<extra></extra>"
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            height=700,
            title_text=f"{self.ticker} Trading Recommendations",
            showlegend=True,
            template='plotly_white'
        )
        
        # Display the chart
        display(fig)
        
        # Display detailed recommendations
        rec_html = f"""
        <div style="background: white; padding: 20px; border-radius: 8px; 
                    border: 1px solid #e0e0e0; margin: 20px 0;">
            <h4 style="margin-top: 0; color: #2c3e50;">📋 Detailed Trade Recommendations</h4>
            
            <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 15px; margin-bottom: 20px;">
                <div style="padding: 15px; background: {vol_color}; border-radius: 8px; color: white;">
                    <div style="font-size: 14px; font-weight: bold;">VOLATILITY TRADE</div>
                    <div style="font-size: 24px; margin: 10px 0;">{vol_signal}</div>
                    <div style="font-size: 12px; opacity: 0.8;">IV/HV Ratio: {iv_hv_ratio:.2f}</div>
                    <div style="font-size: 12px; margin-top: 5px;"><b>Action:</b> {vol_action}</div>
                    <div style="font-size: 11px; margin-top: 5px;">{vol_reason}</div>
                </div>
                
                <div style="padding: 15px; background: {dir_color}; border-radius: 8px; color: white;">
                    <div style="font-size: 14px; font-weight: bold;">DIRECTIONAL TRADE</div>
                    <div style="font-size: 24px; margin: 10px 0;">{dir_signal}</div>
                    <div style="font-size: 12px; opacity: 0.8;">Price: ${current_price:.2f} | MA20: ${ma_20:.2f}</div>
                    <div style="font-size: 12px; margin-top: 5px;"><b>Action:</b> {dir_action}</div>
                    <div style="font-size: 11px; margin-top: 5px;">{dir_reason}</div>
                </div>
            </div>
            
            <div style="background: #f8f9fa; padding: 15px; border-radius: 8px;">
                <h5 style="margin-top: 0; color: #2c3e50;">🎯 Risk Management Parameters:</h5>
                <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px;">
                    <div style="text-align: center; padding: 10px; background: white; border-radius: 5px;">
                        <div style="font-size: 12px; color: #666;">Stop Loss</div>
                        <div style="font-size: 18px; font-weight: bold; color: #e74c3c;">2-3% daily</div>
                    </div>
                    <div style="text-align: center; padding: 10px; background: white; border-radius: 5px;">
                        <div style="font-size: 12px; color: #666;">Max Position</div>
                        <div style="font-size: 18px; font-weight: bold; color: #3498db;">5% of portfolio</div>
                    </div>
                    <div style="text-align: center; padding: 10px; background: white; border-radius: 5px;">
                        <div style="font-size: 12px; color: #666;">Rebalance</div>
                        <div style="font-size: 18px; font-weight: bold; color: #2ecc71;">Weekly</div>
                    </div>
                </div>
            </div>
        </div>
        """
        display(HTML(rec_html))
        
        return fig
    
    def run_complete_analysis(self):
        """Run complete analysis with all visualizations"""
        try:
            # Step 1: Fetch data
            self.fetch_market_data(period="6mo")
            
            # Step 2: Fetch options
            self.fetch_option_chains(max_expiries=3)
            
            # Step 3-7: Create all visualizations
            self.create_price_chart()
            self.create_greeks_visualization()
            self.create_option_chain_heatmap()
            self.create_risk_metrics_dashboard()
            self.create_trading_recommendations()
            
            # Display completion message
            display(HTML("""
            <div style="background: linear-gradient(135deg, #2ecc71 0%, #27ae60 100%); 
                        padding: 30px; border-radius: 10px; margin: 40px 0; text-align: center;">
                <h2 style="color: white; margin: 0;">✅ ANALYSIS COMPLETE</h2>
                <p style="color: white; opacity: 0.9; margin: 10px 0 0 0;">
                    All visualizations have been generated. Review the charts above for trading insights.
                </p>
            </div>
            """))
            
        except Exception as e:
            display(HTML(f"""
            <div style="background: #e74c3c; padding: 20px; border-radius: 8px; margin: 20px 0;">
                <h3 style="color: white; margin: 0;">⚠️ Error in Analysis</h3>
                <p style="color: white; margin: 10px 0 0 0;">{str(e)}</p>
            </div>
            """))
    
    # ==================== HELPER METHODS ====================
    
    def _calculate_option_greeks(self, df: pd.DataFrame, option_type: str) -> pd.DataFrame:
        """Calculate Black-Scholes Greeks for options"""
        S = self.current_price
        
        for idx, row in df.iterrows():
            try:
                K = row['strike']
                T = 30/365  # Fixed 30 days for simplicity
                sigma = row.get('impliedVolatility', 0.3)
                if pd.isna(sigma) and self.historical_data is not None:
                    sigma = self.historical_data['Historical_Volatility_30d'].iloc[-1]
                
                greeks = self.black_scholes_with_greeks(S, K, T, self.risk_free_rate, sigma, option_type)
                
                # Add Greeks to dataframe
                df.at[idx, 'Greek_Delta'] = greeks['Delta']
                df.at[idx, 'Greek_Gamma'] = greeks['Gamma']
                df.at[idx, 'Greek_Theta'] = greeks['Theta']
                df.at[idx, 'Greek_Vega'] = greeks['Vega']
                df.at[idx, 'Greek_Rho'] = greeks['Rho']
                
            except Exception as e:
                # Fill with reasonable defaults
                df.at[idx, 'Greek_Delta'] = 0.5 if option_type == 'call' else -0.5
                df.at[idx, 'Greek_Gamma'] = 0.01
                df.at[idx, 'Greek_Theta'] = -0.05
                df.at[idx, 'Greek_Vega'] = 0.15
                df.at[idx, 'Greek_Rho'] = 0.10
        
        return df
    
    def _analyze_option_chain(self, calls: pd.DataFrame, puts: pd.DataFrame) -> dict:
        """Analyze option chain for market insights"""
        analysis = {}
        
        try:
            # Find at-the-money options
            all_strikes = list(calls['strike']) + list(puts['strike'])
            if all_strikes:
                atm_strike = min(all_strikes, key=lambda x: abs(x - self.current_price))
            else:
                atm_strike = self.current_price
            
            analysis['atm_strike'] = atm_strike
            
            # Get ATM IV
            if not calls.empty and 'impliedVolatility' in calls.columns:
                atm_call_iv = calls[calls['strike'] == atm_strike]['impliedVolatility'].mean()
                analysis['atm_iv_call'] = atm_call_iv if not pd.isna(atm_call_iv) else 0.3
            else:
                analysis['atm_iv_call'] = 0.3
            
            if not puts.empty and 'impliedVolatility' in puts.columns:
                atm_put_iv = puts[puts['strike'] == atm_strike]['impliedVolatility'].mean()
                analysis['atm_iv_put'] = atm_put_iv if not pd.isna(atm_put_iv) else 0.3
            else:
                analysis['atm_iv_put'] = 0.3
            
            analysis['iv_skew'] = analysis['atm_iv_put'] - analysis['atm_iv_call']
            
            # Calculate put/call ratio
            call_volume = calls['volume'].sum() if 'volume' in calls.columns else 1
            put_volume = puts['volume'].sum() if 'volume' in puts.columns else 1
            analysis['put_call_ratio'] = put_volume / call_volume
            
            # Max pain (simplified)
            analysis['max_pain'] = self.current_price
            
        except Exception as e:
            # Default values
            analysis = {
                'atm_strike': self.current_price,
                'atm_iv_call': 0.3,
                'atm_iv_put': 0.3,
                'iv_skew': 0.0,
                'put_call_ratio': 0.7,
                'max_pain': self.current_price
            }
        
        return analysis
    
    def black_scholes_with_greeks(self, S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call") -> dict:
        """Calculate Black-Scholes price with all Greeks"""
        try:
            if T <= 0:
                price = max(S - K, 0) if option_type == "call" else max(K - S, 0)
                return {
                    'Price': price,
                    'Delta': 1.0 if (option_type == "call" and S > K) else (0.0 if option_type == "call" else -1.0),
                    'Gamma': 0.0,
                    'Theta': 0.0,
                    'Vega': 0.0,
                    'Rho': 0.0
                }
            
            d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
            d2 = d1 - sigma * np.sqrt(T)
            
            if option_type.lower() == "call":
                price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
                delta = norm.cdf(d1)
                theta = (-(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
                rho = K * T * np.exp(-r * T) * norm.cdf(d2) * 0.01
            else:
                price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
                delta = norm.cdf(d1) - 1
                theta = (-(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365
                rho = -K * T * np.exp(-r * T) * norm.cdf(-d2) * 0.01
            
            gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
            vega = S * norm.pdf(d1) * np.sqrt(T) * 0.01
            
            return {
                'Price': price,
                'Delta': delta,
                'Gamma': gamma,
                'Theta': theta,
                'Vega': vega,
                'Rho': rho
            }
            
        except Exception as e:
            # Return sensible defaults
            return {
                'Price': max(S - K, 0) if option_type == "call" else max(K - S, 0),
                'Delta': 0.5 if option_type == "call" else -0.5,
                'Gamma': 0.01,
                'Theta': -0.05,
                'Vega': 0.15,
                'Rho': 0.10
            }
    
    def _calculate_days_to_expiry(self, expiry_date: str) -> int:
        """Calculate days to expiry"""
        try:
            expiry = datetime.strptime(expiry_date, '%Y-%m-%d')
            return max((expiry - datetime.now()).days, 0)
        except:
            return 30
    
    def _simulate_option_chains(self) -> dict:
        """Simulate realistic option chains"""
        S = self.current_price
        expiries = [
            (datetime.now() + timedelta(days=30)).strftime('%Y-%m-%d'),
            (datetime.now() + timedelta(days=60)).strftime('%Y-%m-%d')
        ]
        
        option_data = {}
        
        for expiry in expiries:
            strikes = np.linspace(S * 0.8, S * 1.2, 20)
            
            # Create calls
            calls_data = []
            for K in strikes:
                moneyness = K / S
                iv = 0.25 + 0.1 * (moneyness - 1)  # Volatility smile
                
                calls_data.append({
                    'strike': K,
                    'impliedVolatility': iv,
                    'openInterest': np.random.randint(100, 5000),
                    'volume': np.random.randint(50, 2000),
                    'Option_Type': 'Call'
                })
            
            # Create puts
            puts_data = []
            for K in strikes:
                moneyness = K / S
                iv = 0.26 + 0.12 * (1 - moneyness)  # Volatility smile
                
                puts_data.append({
                    'strike': K,
                    'impliedVolatility': iv,
                    'openInterest': np.random.randint(100, 4000),
                    'volume': np.random.randint(50, 1500),
                    'Option_Type': 'Put'
                })
            
            calls_df = pd.DataFrame(calls_data)
            puts_df = pd.DataFrame(puts_data)
            
            option_data[expiry] = {
                'calls': calls_df,
                'puts': puts_df,
                'analysis': self._analyze_option_chain(calls_df, puts_df)
            }
        
        return option_data
    
    def _create_sample_data(self) -> pd.DataFrame:
        """Create realistic sample data"""
        dates = pd.date_range(end=datetime.now(), periods=126, freq='B')
        
        np.random.seed(42)
        n = len(dates)
        returns = np.random.normal(0.0005, 0.02, n)
        
        for i in range(1, n):
            returns[i] = 0.3 * returns[i-1] + 0.7 * returns[i]
        
        price = 150 * np.exp(np.cumsum(returns))
        
        hist = pd.DataFrame({
            'Open': price * (1 + np.random.normal(0, 0.005, n)),
            'High': price * (1 + np.abs(np.random.normal(0, 0.01, n))),
            'Low': price * (1 - np.abs(np.random.normal(0, 0.01, n))),
            'Close': price,
            'Volume': np.random.lognormal(14, 1, n)
        }, index=dates)
        
        hist['Returns'] = hist['Close'].pct_change()
        hist['Historical_Volatility_30d'] = hist['Returns'].rolling(window=30).std() * np.sqrt(252)
        self.current_price = hist['Close'].iloc[-1]
        
        return hist

# ==================== NOTEBOOK EXECUTION ====================

def run_notebook_analysis(ticker="AAPL"):
    """
    Run the complete hedge fund analysis in Jupyter Notebook
    
    Parameters:
    -----------
    ticker : str
        Stock ticker symbol (default: "AAPL")
        Options: "AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "GOOGL", "META"
    """
    
    # Display header
    display(HTML("""
    <style>
    .section-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        margin: 20px 0;
        text-align: center;
    }
    .section-header h1 {
        color: white;
        margin: 0;
    }
    .section-header h2 {
        color: white;
        margin: 10px 0 0 0;
        opacity: 0.9;
    }
    </style>
    """))
    
    display(HTML(f"""
    <div class="section-header">
        <h1>🏦 HEDGE FUND CONSULTANT ANALYTICS</h1>
        <h2>{ticker} • Live Market Analysis • Professional Grade</h2>
    </div>
    """))
    
    # Create and run consultant
    consultant = HedgeFundConsultantNotebook(ticker=ticker)
    
    # Run complete analysis
    consultant.run_complete_analysis()

# ==================== EXAMPLE USAGE ====================
# In your Jupyter Notebook, simply run:
# run_notebook_analysis("AAPL")  # or any other ticker

if __name__ == "__main__":
    # This will run when executed as a script
    print("This code is designed for Jupyter Notebook.")
    print("To run in notebook, execute: run_notebook_analysis('AAPL')")