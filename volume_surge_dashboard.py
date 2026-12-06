import pandas as pd
import numpy as np
import requests
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BASE = 'https://api-fxpractice.oanda.com/v3'

def get(token, path, **params):
    r = requests.get(BASE + path, headers={'Authorization': 'Bearer '+token}, params=params, timeout=30)
    r.raise_for_status()
    return r.json()

@st.cache_data(ttl=600, show_spinner=False)
def instruments(token, account):
    if not account:
        account = get(token, '/accounts')['accounts'][0]['id']
    return sorted(x['name'] for x in get(token, f'/accounts/{account}/instruments')['instruments'])

@st.cache_data(ttl=300, show_spinner=False)
def candles(token, instrument, tf, n):
    rows, cursor = {}, None
    while len(rows) < n:
        params = dict(granularity=tf, price='M', count=min(5000, n-len(rows)+2), smooth='false')
        if cursor: params['to'] = cursor
        batch = get(token, f'/instruments/{instrument}/candles', **params)['candles']
        if not batch: break
        for c in batch:
            if c['complete'] and (not cursor or c['time'] < cursor):
                m = c['mid']; rows[c['time']] = [float(m[k]) for k in 'ohlc']+[int(c['volume'])]
        new = batch[0]['time']
        if cursor and new >= cursor: break
        cursor = new
    df = pd.DataFrame.from_dict(rows, orient='index', columns=['open','high','low','close','volume'])
    df.index = pd.to_datetime(df.index, utc=True); df.index.name='time'
    return df.sort_index().tail(n)

def simulate(df, length=20, mult=1.5, cool=1.1, cost=0., start=0):
    d=df.copy(); d['avg']=d.volume.rolling(length).mean(); d['threshold']=d.avg*mult
    d['surge']=d.volume>d.threshold
    trades=[]; ranges=[]; setup=None; active=None; in_cluster=False
    for i,(ts,b) in enumerate(d.iterrows()):
        if i<start or pd.isna(b.avg): continue
        surge=bool(b.surge)
        if active is not None:
            opposite=b.close<active['low'] if active['direction']=='Long' else b.close>active['high']
            reason='Opposite close' if opposite else 'New surge' if surge else 'Volume cooldown' if b.avg<=active['cooldown_level'] else None
            if reason:
                sign=1 if active['direction']=='Long' else -1
                pnl=sign*(b.close-active['entry'])-cost
                trades.append({**active,'exit_time':ts,'exit':b.close,'reason':reason,'pnl':pnl,'R':pnl/active['risk']})
                active=None
        if surge:
            if not in_cluster:
                baseline=d.avg.iloc[i-1] if i else np.nan
                setup={'start':ts,'high':b.high,'low':b.low,'baseline':baseline,'surge_count':1,'end':ts}
            else:
                setup['high']=max(setup['high'],b.high); setup['low']=min(setup['low'],b.low); setup['surge_count']+=1; setup['end']=ts
            in_cluster=True
            continue
        in_cluster=False
        if active is not None or setup is None: continue
        direction='Long' if b.close>setup['high'] else 'Short' if b.close<setup['low'] else None
        if direction:
            risk= b.close-setup['low'] if direction=='Long' else setup['high']-b.close
            if risk>0 and pd.notna(setup['baseline']):
                active={**setup,'direction':direction,'entry_time':ts,'entry':b.close,'risk':risk,'cooldown_level':setup['baseline']*cool}
                ranges.append(active.copy())
            setup=None
    return d,pd.DataFrame(trades),active,ranges


def time_range_stats(trades, hours=4, timezone='Asia/Singapore'):
    if trades.empty:
        return pd.DataFrame()
    t = trades.copy()
    local = pd.to_datetime(t['entry_time'], utc=True).dt.tz_convert(timezone)
    t['bucket'] = (local.dt.hour // hours) * hours
    result = t.groupby('bucket').agg(
        samples=('R', 'size'),
        wins=('R', lambda x: (x > 0).sum()),
        losses=('R', lambda x: (x < 0).sum()),
        breakeven=('R', lambda x: (x == 0).sum()),
        win_rate=('R', lambda x: 100 * (x > 0).mean()),
        total_R=('R', 'sum'),
        mean_R=('R', 'mean')
    )
    result.index = [f'{h:02d}:00–{(h + hours) % 24:02d}:00' for h in result.index]
    result.index.name = 'time_range'
    return result

def main():
    st.set_page_config(page_title='Volume Surge Breakout Research',layout='wide')
    st.title('Volume Surge Breakout Research')
    st.caption('Historical simulation only. No orders are submitted. Candle times are UTC opening timestamps; simulated fills use candle closes.')
    try:
        token=str(st.secrets['OANDA_API_KEY']).strip(); account=str(st.secrets.get('OANDA_ACCOUNT_ID','')).strip()
        if not token: raise ValueError('Missing token')
        names=instruments(token,account)
    except Exception as e:
        st.error('Unable to load practice instruments. Check Streamlit secrets and API access. '+type(e).__name__); st.stop()
    if not names: st.error('No instruments returned.'); st.stop()
    with st.sidebar:
        symbol=st.selectbox('Instrument',names,index=names.index('XAU_USD') if 'XAU_USD' in names else 0)
        tf=st.selectbox('Timeframe',['M5','M15','M30','H1','H2','H3','H4','H6','H8','H12','D','W'],index=6)
        n=st.number_input('Historical candles',100,50000,5000,100)
        length=st.number_input('Average volume length',1,500,20)
        mult=st.number_input('Volume multiplier',1.0,20.,1.5,.1)
        cool=st.number_input('Cooldown / pre-surge average',0.1,5.,1.1,.05)
        cost=st.number_input('Round-trip cost (price units)',0.,value=0.,format='%.6f')
        st.subheader('Time range statistics')
        show_time_stats = st.checkbox('Show time range statistics', value=True)
        time_interval = st.selectbox('Time interval (hours)', [1, 2, 3, 4, 6, 8, 12], index=3)
        stats_timezone = st.selectbox('Statistics timezone', ['Asia/Singapore', 'UTC', 'America/New_York', 'Europe/London', 'Asia/Tokyo', 'Australia/Sydney'])
        min_samples = st.number_input('Minimum time range samples', min_value=1, value=30)
        if st.button('Refresh data'): candles.clear()
    try:
        with st.spinner('Loading historical candles...'):
            raw=candles(token,symbol,tf,int(n+length+1))
    except Exception as e:
        st.error('Historical data request failed: '+type(e).__name__); st.stop()
    if len(raw)<=length: st.warning('Not enough completed candles.'); st.stop()
    start=max(0,len(raw)-n)
    d,t,active,ranges=simulate(raw,length,mult,cool,cost,start)
    st.caption(f'{len(d)-start:,} analysis candles · {symbol} · {tf} · OANDA price-update volume')
    total=len(t); wins=int((t.R>0).sum()) if total else 0; losses=int((t.R<0).sum()) if total else 0
    cols=st.columns(6)
    for col,label,value in zip(cols,['Closed trades','Wins','Losses','Win rate','Total R','Mean R'],[total,wins,losses,f'{wins/total:.1%}' if total else '—',f'{t.R.sum():.2f}' if total else '—',f'{t.R.mean():.3f}' if total else '—']): col.metric(label,value)
    st.caption(f'Breakeven: {total-wins-losses} · Unresolved trades: {int(active is not None)}. Initial R is entry-to-opposite-range-edge distance; exits use actual simulated close, so losses may exceed 1R.')
    if total:
        st.subheader('Historical cumulative R'); st.line_chart(t.set_index('exit_time').R.cumsum())
        st.subheader('Exit reason breakdown')
        summary=t.groupby('reason').R.agg(samples='size',total_R='sum',mean_R='mean',win_rate=lambda x:100*(x>0).mean())
        st.dataframe(summary,use_container_width=True)
        st.subheader('Trade log'); st.dataframe(t,use_container_width=True)
        st.download_button('Export trade log',t.to_csv(index=False),'volume_surge_trades.csv','text/csv')
    if active: st.subheader('Unresolved historical position'); st.dataframe(pd.DataFrame([active]),use_container_width=True)
    if total and show_time_stats:
        st.subheader('Historical Time Range Performance')
        st.caption(f'{stats_timezone} · {time_interval}-hour intervals · Breakout candle opening timestamps. Resolved historical observations only; breakevens included in denominator.')
        time_stats = time_range_stats(t, time_interval, stats_timezone)
        time_stats['sufficient_samples'] = time_stats['samples'] >= min_samples
        st.dataframe(time_stats.style.format({'win_rate': '{:.2f}%', 'total_R': '{:.2f}', 'mean_R': '{:.3f}'}), use_container_width=True)
        st.caption('Buckets below the sample threshold remain visible for transparency. Historical comparisons are descriptive, not validated forecasts.')
        st.markdown('**Historical win rate (%)**')
        st.bar_chart(time_stats['win_rate'])
        st.markdown('**Historical mean R**')
        st.bar_chart(time_stats['mean_R'])
        st.download_button('Export time range statistics', time_stats.to_csv(), 'time_range_statistics.csv', 'text/csv')
        if tf in ('D', 'W'):
            st.info('Daily and weekly candles often share an opening hour, so intraday bucket comparisons may not be informative.')
    st.subheader('Historical chart')
    view=d.iloc[start:].tail(st.slider('Chart candles',50,1000,200))
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,row_heights=[.7,.3],vertical_spacing=.05)
    fig.add_trace(go.Candlestick(x=view.index,open=view.open,high=view.high,low=view.low,close=view.close,name='Price'),row=1,col=1)
    fig.add_trace(go.Bar(x=view.index,y=view.volume,marker_color=np.where(view.surge,'#eab308','#888888'),name='Volume'),row=2,col=1)
    for k in ['avg','threshold']: fig.add_trace(go.Scatter(x=view.index,y=view[k],name=k),row=2,col=1)
    for r in ranges:
        if r['entry_time']>=view.index[0]:
            fig.add_shape(type='rect',x0=max(r['start'],view.index[0]),x1=r['entry_time'],y0=r['low'],y1=r['high'],fillcolor='rgba(234,179,8,.13)',line=dict(color='#eab308'),row=1,col=1)
            fig.add_trace(go.Scatter(x=[r['entry_time']],y=[r['entry']],mode='markers',marker=dict(symbol='triangle-up' if r['direction']=='Long' else 'triangle-down',size=11),name='Simulated entry',showlegend=False),row=1,col=1)
    if total:
        sub=t[t.exit_time>=view.index[0]]
        fig.add_trace(go.Scatter(x=sub.exit_time,y=sub.exit,mode='markers',marker=dict(symbol='x',size=9),name='Simulated exit'),row=1,col=1)
    fig.update_layout(height=650,xaxis_rangeslider_visible=False); st.plotly_chart(fig,use_container_width=True)
    st.caption('Mid-price close fills are an approximation; spreads, gaps and execution effects can materially change results. No independent validation of predictive performance.')

if __name__=='__main__': main()
