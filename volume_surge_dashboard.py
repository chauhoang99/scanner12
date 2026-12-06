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

def trading_day(ts):
    # Use the New York 17:00 session boundary, including DST.
    local = pd.Timestamp(ts)
    if local.tzinfo is None:
        local = local.tz_localize('UTC')
    local = local.tz_convert('America/New_York')
    return local.date() + pd.Timedelta(days=int(local.hour >= 17))

def simulate(df, length=20, mult=1.5, cool=1.1, cost=0., start=0, max_wait=10,
             use_range_filter=True, range_length=20, range_mult=1.5):
    d=df.copy(); d['avg']=d.volume.rolling(length).mean(); d['threshold']=d.avg*mult
    d['volume_surge'] = d.volume > d.threshold
    d['price_range'] = d.high - d.low
    d['avg_range'] = d.price_range.rolling(range_length).mean()
    d['range_threshold'] = d.avg_range * range_mult
    d['range_surge'] = d.price_range > d.range_threshold
    d['surge'] = (d.volume_surge & d.range_surge) if use_range_filter else d.volume_surge
    trades=[]; ranges=[]; setup=None; active=None; in_cluster=False
    for i,(ts,b) in enumerate(d.iterrows()):
        if i<start or pd.isna(b.avg) or (use_range_filter and pd.isna(b.avg_range)): continue
        surge=bool(b.surge)
        day = trading_day(ts)
        # Expire pending ranges at the session boundary; never merge
        # consecutive surge candles belonging to different trading days.
        if setup is not None and setup['trading_day'] != day:
            setup = None
            in_cluster = False
        if active is not None:
            midpoint=(active['high']+active['low'])/2
            opposite=b.close<midpoint if active['direction']=='Long' else b.close>midpoint
            reason='Opposite half close' if opposite else 'New surge' if surge else 'Volume cooldown' if b.avg<=active['cooldown_level'] else None
            if reason:
                sign=1 if active['direction']=='Long' else -1
                pnl=sign*(b.close-active['entry'])-cost
                trades.append({**active,'exit_time':ts,'exit':b.close,'reason':reason,'pnl':pnl,'R':pnl/active['risk']})
                active=None
        if surge:
            if not in_cluster:
                baseline=d.avg.iloc[i-1] if i else np.nan
                setup={'start':ts,'trading_day':day,'high':b.high,'low':b.low,'baseline':baseline,'surge_count':1,'end':ts,'non_surge_count':0}
            else:
                # Replace the breakout range with the latest surge candle's range.
                setup['high']=b.high; setup['low']=b.low; setup['surge_count']+=1; setup['end']=ts
            in_cluster=True
            continue
        in_cluster=False
        if active is not None or setup is None: continue
        setup['non_surge_count'] += 1
        if setup['non_surge_count'] > max_wait:
            setup=None
            continue
        direction='Long' if b.close>setup['high'] else 'Short' if b.close<setup['low'] else None
        if direction:
            risk= b.close-setup['low'] if direction=='Long' else setup['high']-b.close
            if risk>0 and pd.notna(setup['baseline']):
                active={**setup,'direction':direction,'entry_time':ts,'entry':b.close,'risk':risk,'cooldown_level':setup['baseline']*cool}
                ranges.append(active.copy())
            setup=None
        elif setup['non_surge_count'] >= max_wait:
            setup=None
    return d,pd.DataFrame(trades),active,ranges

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
        use_range_filter=st.checkbox('Enable price range surge filter', value=True)
        range_length=st.number_input('Average price range length',1,500,20,disabled=not use_range_filter)
        range_mult=st.number_input('Price range surge multiplier',1.0,20.,1.5,.1,disabled=not use_range_filter)
        st.caption('Range surge uses High − Low and its simple moving average, including the current candle.')
        max_wait=st.number_input('Maximum non-surge candles before breakout',1,1000,10)
        st.caption('Breakout range uses only the last surge candle high and low.')
        st.caption('Breakouts must occur in the same trading day as the surge cluster (17:00 New York session boundary).')
        cool=st.number_input('Cooldown / pre-surge average',0.1,5.,1.1,.05)
        cost=st.number_input('Round-trip cost (price units)',0.,value=0.,format='%.6f')
        if st.button('Refresh data'): candles.clear()
    warmup=max(length, range_length) if use_range_filter else length
    try:
        with st.spinner('Loading historical candles...'):
            raw=candles(token,symbol,tf,int(n+warmup+1))
    except Exception as e:
        st.error('Historical data request failed: '+type(e).__name__); st.stop()
    if len(raw)<=warmup: st.warning('Not enough completed candles.'); st.stop()
    if tf in ('D','W'):
        st.warning('Same-trading-day entries normally require intraday candles; daily and weekly candles cannot form a surge and a later breakout within one trading day.')
    start=max(0,len(raw)-n)
    d,t,active,ranges=simulate(raw,length,mult,cool,cost,start,int(max_wait),use_range_filter,int(range_length),float(range_mult))
    st.caption(f'{len(d)-start:,} analysis candles · {symbol} · {tf} · OANDA price-update volume')
    st.caption(f'Surge definition: {"Volume + range" if use_range_filter else "Volume only"} · {int(d.iloc[start:].surge.sum()):,} qualifying surge candles. Gold volume bars indicate qualifying combined surges when the filter is enabled.')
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
    st.subheader('Historical chart')
    view=d.iloc[start:].tail(st.slider('Chart candles',50,1000,200))
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,row_heights=[.7,.3],vertical_spacing=.05)
    fig.add_trace(go.Candlestick(x=view.index,open=view.open,high=view.high,low=view.low,close=view.close,name='Price'),row=1,col=1)
    fig.add_trace(go.Bar(x=view.index,y=view.volume,marker_color=np.where(view.surge,'#eab308','#888888'),name='Volume'),row=2,col=1)
    for k in ['avg','threshold']: fig.add_trace(go.Scatter(x=view.index,y=view[k],name=k),row=2,col=1)
    for r in ranges:
        if r['entry_time']>=view.index[0]:
            fig.add_shape(type='rect',x0=max(r['end'],view.index[0]),x1=r['entry_time'],y0=r['low'],y1=r['high'],fillcolor='rgba(234,179,8,.13)',line=dict(color='#eab308'),row=1,col=1)
            fig.add_trace(go.Scatter(x=[r['entry_time']],y=[r['entry']],mode='markers',marker=dict(symbol='triangle-up' if r['direction']=='Long' else 'triangle-down',size=11),name='Simulated entry',showlegend=False),row=1,col=1)
    if total:
        sub=t[t.exit_time>=view.index[0]]
        fig.add_trace(go.Scatter(x=sub.exit_time,y=sub.exit,mode='markers',marker=dict(symbol='x',size=9),name='Simulated exit'),row=1,col=1)
    fig.update_layout(height=650,xaxis_rangeslider_visible=False); st.plotly_chart(fig,use_container_width=True)
    st.caption('Mid-price close fills are an approximation; spreads, gaps and execution effects can materially change results. No independent validation of predictive performance.')

if __name__=='__main__': main()
