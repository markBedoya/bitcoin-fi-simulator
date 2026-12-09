import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from src.data_pipeline import load_prices
from src.model import *

st.set_page_config(page_title='Bitcoin Cycle Analytics',page_icon='₿',layout='wide')
st.title('Bitcoin Cycle Analytics')
st.caption('Daily market data · Bottom-only power law · Historical and projected cycles')
@st.cache_data(ttl=3600,show_spinner=False)
def get_data(refresh=False):return load_prices(refresh)
refresh=st.button('Refresh price data')
if refresh:get_data.clear()
raw,meta=get_data(refresh)
if meta.get('error'):st.warning('Live retrieval failed: '+meta['error'])
if meta.get('snapshot_used'):st.info('Using uploaded daily reference prices for available dates from 2025 onward through the snapshot end; Coin Metrics supplies newer dates and historical observations where available. Sources may differ.')
s=raw.set_index('date').price_usd.sort_index(); latest=s.index.max()
st.caption(f"Source: {meta['source']} · Latest observation: {latest:%Y-%m-%d} UTC · Model v1.7")
try: initial=pd.Timestamp(latest if refresh or st.query_params.get('date','latest')=='latest' else st.query_params['date'])
except Exception:initial=latest
initial=min(max(initial,s.index.min()),latest)
if refresh or st.session_state.get('follow_latest', st.query_params.get('date','latest')=='latest') and st.session_state.get('previous_latest') != latest.date():
    st.session_state['analysis_date']=latest.date()
def date_changed():
    st.session_state['follow_latest']=st.session_state['analysis_date']==latest.date()
date=pd.Timestamp(st.date_input('Analysis date',initial.date(),min_value=s.index.min().date(),max_value=latest.date(),key='analysis_date',on_change=date_changed))
st.session_state['previous_latest']=latest.date()
if refresh:st.session_state['follow_latest']=True
s=s.loc[:date]; date=s.index.max(); anchors=bottoms(s); models=combinations(anchors)
if not models:st.info('At least two observed cycle-bottom windows are required.');st.stop()
target=projected_bottom_date(anchors)
lowest=conservative_model(models,target)
auto='auto'
options=[auto]+['+'.join(k) for k in models]
requested=st.query_params.get('model',auto)
# Keep automatic mode in the URL rather than pinning its current winner.
if st.session_state.get('model_choice',requested) not in options:
    st.session_state['model_choice']=auto
if 'model_choice' not in st.session_state:
    st.session_state['model_choice']=requested if requested in options else auto
choice=st.selectbox('Bottom power-law model',options,key='model_choice',format_func=lambda k: ('Auto — Most conservative ('+' + '.join(lowest)+')') if k==auto else k.replace('+',' + ')+(' — lowest projected bottom' if k=='+'.join(lowest) else ''))
selected=lowest if choice==auto else tuple(choice.split('+'))
st.query_params['date']='latest' if date==latest else str(date.date());st.query_params['model']=choice
st.caption(f"Lowest projected bottom on {target:%Y-%m-%d}: {' + '.join(lowest)} · ${price(models[lowest],target):,.0f}. Selected: {' + '.join(selected)}.")
coeff=models[selected]; cycles=bottom_cycles(s,anchors,coeff); nextc=cycles[-1]; target=nextc['end']; spot=float(s.iloc[-1]); floor=price(coeff,date)
cols=st.columns(4);cols[0].metric('Bitcoin price',f'${spot:,.0f}');cols[1].metric('Modeled bottom',f'${floor:,.0f}');cols[2].metric('Price / bottom',f'{spot/floor:.3f}×');cols[3].metric('Above modeled bottom',f'{spot/floor-1:.2%}')
cols=st.columns(4);cols[0].metric('Projected next bottom',f"${nextc['endprice']:,.0f}",str(target.date()),delta_color='off');cols[1].metric('Average cycle length',f"{nextc['days']:,} days");cols[2].metric('ATH drawdown',f'{1-spot/s.max():.1%}');cols[3].metric('Annualized return to next bottom',f"{(nextc['endprice']/spot)**(365.25/max(1,(target-date).days))-1:.1%}" if target>date else 'N/A')
st.caption('Daily reference prices are not intraday exchange lows. Current bottom is provisional; projections are not guaranteed floors.')
st.subheader('Historical bottom forecast accuracy')
backtest,haircut=bottom_backtest(anchors,target)
st.dataframe(backtest,hide_index=True,use_container_width=True,column_config={**{k:st.column_config.NumberColumn(format='dollar') for k in ['Estimated bottom','Observed bottom']},'Actual vs estimate':st.column_config.NumberColumn(format='percent')})
adjustment=adjusted_bottom_curve(anchors,target)
if adjustment is not None:
    c=st.columns(3); c[0].metric('Latest two-bottom forecast',f"${adjustment['baseline']:,.0f}"); c[1].metric('Power-decay forecast error',f"{-adjustment['haircut']:.2%}"); c[2].metric('Adjusted next bottom',f"${adjustment['adjusted']:,.0f}",f'{target:%Y-%m-%d}',delta_color='off')
    st.caption('Power decay fitted to observed downside errors by cycle index. Piecewise power laws connect observed bottoms and the adjusted forecast. Two errors are not sufficient to validate a price floor.')
else: st.info('Adjusted curve requires at least two negative forecast errors with a declining fitted magnitude.')
st.caption('Backtest evaluates each fit on the actual next bottom date; it tests price accuracy conditional on timing, not the ability to predict the date. Forecast row always uses the latest two available anchors.')
st.header('1 · Bitcoin bottom power law')
chart_start=max(s.index.min(),pd.Timestamp('2014-01-01'))
chart_history=s.loc[chart_start:]
f=go.Figure();f.add_scatter(x=chart_history.index,y=chart_history,mode='lines',name='Bitcoin daily price',line=dict(color='#159a9c',width=1.5)); dates=pd.date_range(chart_start,max(target,date),freq='7D').union(pd.DatetimeIndex([target]));f.add_scatter(x=dates,y=price(coeff,dates),name='Selected bottom power law',line=dict(color='#9571d5',width=3));
for k,(d,p) in anchors.items():
    f.add_scatter(x=[d],y=[p],mode='markers',marker=dict(color='#d4a32d',size=9,symbol='circle' if k in selected else 'circle-open'),name=f'{k} · {d:%Y-%m-%d} · ${p:,.0f}');f.add_annotation(x=d,y=float(np.log10(p)),text=f'${p:,.0f}',showarrow=True,ax=0,ay=35)
if adjustment is not None:
    h=adjustment['historical']; q=adjustment['future']
    f.add_scatter(x=h.index,y=h.values,mode='lines',name='Adjusted curve · observed bottoms',line=dict(color='#e09b32',width=2.5))
    f.add_scatter(x=q.index,y=q.values,mode='lines',name=f"Adjusted projection · {target:%Y-%m-%d} · ${adjustment['adjusted']:,.0f} (−{adjustment['haircut']:.2%})",line=dict(color='#e09b32',width=2.5,dash='dash'))
    f.add_scatter(x=[target],y=[adjustment['adjusted']],mode='markers',marker=dict(color='#e09b32',size=10),showlegend=False)
f.add_scatter(x=[target],y=[price(coeff,target)],mode='markers',name=f'Projected bottom · {target:%Y-%m-%d} · ${price(coeff,target):,.0f}',marker=dict(color='#9571d5',size=10));f.update_layout(xaxis_range=[chart_start,max(target,date)],yaxis_type='log',height=540,yaxis_title='USD',legend=dict(orientation='h'),margin=dict(t=20));st.plotly_chart(f,use_container_width=True)
comparison=pd.DataFrame([{'Anchors':' + '.join(k),'Selected date fitted price':price(v,date),'Projected bottom':price(v,target),'Exponent':v[1],'Selected':k==selected} for k,v in models.items()]).sort_values('Projected bottom'); bar=go.Figure(go.Bar(x=comparison['Projected bottom'],y=comparison.Anchors,orientation='h',marker_color=['#9571d5' if x else '#94a3b8' for x in comparison.Selected],text=[f'${x:,.0f}' for x in comparison['Projected bottom']],textposition='auto'));bar.update_layout(height=420,yaxis_autorange='reversed',margin=dict(t=15),xaxis_title=f'Projected price on {target:%Y-%m-%d}');st.plotly_chart(bar,use_container_width=True);st.dataframe(comparison,hide_index=True,use_container_width=True)

def show_cycles(cs,halving=False):
    fig=go.Figure(); colors=['#e39b34','#a36ad4','#269d70','#3b82f6','#e76f51'];
    for i,c in enumerate(cs):
        origin=c['center'] if halving else c['start'];m=c['monthly']; name=f"{c['start'].year}–{c['end'].year}"; color=colors[i%len(colors)]
        if len(m):fig.add_scatter(x=(m.index-origin).days,y=m/c['base'],customdata=np.column_stack([m.index.strftime('%Y-%m-%d'),m.values]),hovertemplate='%{customdata[0]}<br>$%{customdata[1]:,.0f}<br>%{y:.2f}×',name=name,line=dict(color=color))
        if c['projected'] and len(c['future']):
            q=c['future'];fig.add_scatter(x=(q.index-origin).days,y=q/c['base'],name=name+' projected',line=dict(color=color,dash='dash'),customdata=q.index.strftime('%Y-%m-%d'),hovertemplate='%{customdata}<br>%{y:.2f}×')
    if halving:fig.add_vline(x=0,line_dash='dot',annotation_text='Halving')
    fig.update_layout(height=520,yaxis_type='log',yaxis_title='Monthly average / first monthly average (×)',xaxis_title='Days relative to halving' if halving else 'Days since cycle bottom',legend=dict(orientation='h'),margin=dict(t=20));st.plotly_chart(fig,use_container_width=True)
    t=table(cs); formats={k:st.column_config.NumberColumn(format='dollar') for k in ['Start price','Peak price','End price']};formats.update({k:st.column_config.NumberColumn(format='percent') for k in ['Peak-to-end drawdown','Cycle CAGR','Monthly DCA XIRR']});st.dataframe(t,hide_index=True,use_container_width=True,column_config=formats);st.download_button('Download cycle table CSV',t.to_csv(index=False),file_name=('halving' if halving else 'bottom')+'_cycles.csv',key='csv'+str(halving))
st.header('2 · Bottom-to-bottom cycles');show_cycles(cycles)
st.header('3 · Halving-aligned cycles');hc=halving_cycles(s,coeff)
if hc:show_cycles(hc,True)
else:st.info('Insufficient historical halving windows.')
with st.expander('Methodology and limitations'):
    st.markdown(open('docs/MODEL_SPECIFICATION.md').read())
