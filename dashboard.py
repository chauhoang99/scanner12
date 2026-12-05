import time
import numpy as np
import pandas as pd
import requests
import streamlit as st
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE = 'https://api-fxpractice.oanda.com/v3'
SECONDS = {'M1':60,'M5':300,'M15':900,'M30':1800,'H1':3600,'H2':7200,'H3':10800,'H4':14400,'H6':21600,'H8':28800,'H12':43200,'D':86400,'W':604800}
STATES = [t+v+c for t in 'UML' for v in 'UML' for c in 'GR']

def zone(price, low, high):
    relative = (price-low)/(high-low)
    return 'L' if relative < 1/3 else 'M' if relative < 2/3 else 'U'

def client(token):
    s = requests.Session()
    s.headers['Authorization'] = f'Bearer {token}'
    s.mount('https://', HTTPAdapter(max_retries=Retry(total=4, backoff_factor=1, status_forcelist=[429,500,502,503,504])))
    return s

def get(s, path, **params):
    r = s.get(BASE + path, params=params, timeout=40)
    r.raise_for_status()
    return r.json()

def iso(t):
    return pd.Timestamp(t).isoformat().replace('+00:00','Z')

def candles(s, symbol, tf, **params):
    data = get(s, f'/instruments/{symbol}/candles', granularity=tf, price='M', dailyAlignment=17, alignmentTimezone='America/New_York', **params)['candles']
    return [{'time':pd.Timestamp(c['time']), **{k:float(c['mid'][k]) for k in ('o','h','l','c')}, 'volume':c['volume']} for c in data if c['complete']]

@st.cache_data(ttl=300, show_spinner=False)
def instruments(token, account):
    with client(token) as s:
        if not account:
            account = get(s,'/accounts')['accounts'][0]['id']
        return sorted(x['name'] for x in get(s,f'/accounts/{account}/instruments')['instruments'])

def auto_ltf(tf):
    n = SECONDS[tf]/60
    return 'M1' if n<=30 else 'M5' if n<=180 else 'M15' if n<=480 else 'H1' if n<=1440 else 'H2' if n<=4320 else 'H4'

@st.cache_data(ttl=300, show_spinner=False)
def load(token, symbol, tf, ltf, count):
    with client(token) as s:
        rows = []
        end = None
        while len(rows)<count+1:
            params = {'count':min(5000,count+1-len(rows)+1)}
            if end is not None: params['to']=iso(end)
            batch = candles(s,symbol,tf,**params)
            if end is not None: batch = [r for r in batch if r['time']<end]
            if not batch: break
            rows = batch + rows
            end = batch[0]['time']
        h = pd.DataFrame(rows).drop_duplicates('time').sort_values('time').tail(count+1).reset_index(drop=True) if rows else pd.DataFrame()
        if len(h)<3: raise ValueError('Not enough completed chart candles.')
        # Fetch through the next chart boundary. The newest completed chart bar
        # is excluded if its nominal end is not yet known from a subsequent bar.
        # For fixed intraday bars the nominal boundary is exact; daily/weekly
        # boundaries use New York local time to account for daylight saving.
        def end_of(t):
            if tf in ('D','W'):
                return (t.tz_convert('America/New_York') + pd.DateOffset(days=1 if tf=='D' else 7)).tz_convert('UTC')
            return t + pd.Timedelta(seconds=SECONDS[tf])
        ends = pd.Series([end_of(t) for t in h.time])
        # OANDA H8/H12 bars can span a DST change; cap at next observed start.
        for i in range(len(h)-1): ends.iloc[i]=min(ends.iloc[i],h.time.iloc[i+1])
        start, finish = h.time.iloc[0], min(ends.iloc[-1],pd.Timestamp.now(tz='UTC'))
        lower=[]
        step=pd.Timedelta(seconds=SECONDS[ltf]*4000)
        progress=st.progress(0.0, text='Fetching lower-timeframe candles')
        cursor=start
        while cursor<finish:
            stop=min(cursor+step,finish)
            lower.extend(candles(s,symbol,ltf,**{'from':iso(cursor),'to':iso(stop)}))
            cursor=stop
            progress.progress(min(1.,float((cursor-start)/(finish-start))),text='Fetching lower-timeframe candles')
        progress.empty()
    if not lower: raise ValueError('No lower-timeframe candles returned.')
    l=pd.DataFrame(lower).drop_duplicates('time').sort_values('time')
    # Assign each intrabar to the preceding chart start, then reject gaps.
    idx=np.searchsorted(h.time.to_numpy(dtype='datetime64[ns]'),l.time.to_numpy(dtype='datetime64[ns]'),side='right')-1
    l['parent']=idx
    l=l[l.parent>=0].copy()
    l=l[l.time.to_numpy(dtype='datetime64[ns]')<ends.to_numpy(dtype='datetime64[ns]')[l.parent.to_numpy()]]
    h['tpoc']=np.nan; h['vpoc']=np.nan; h['state']=None; h['intrabar_count']=0
    h['tpoc_zone']=None; h['vpoc_zone']=None
    h['color']=np.select([h.c>h.o,h.c<h.o],['G','R'],default='Doji')
    for i,g in l.groupby('parent',sort=False):
        low,high=h.loc[i,['l','h']]
        if high<=low or g.volume.max()<=0: continue
        prices=g.c.to_numpy()
        # Right-closed bins, including the lowest boundary. Fixes the Pine
        # script's missing equality at the first bin boundary.
        edges=np.linspace(low,high,11)
        bins=np.clip(np.searchsorted(edges,prices,side='left')-1,0,9)
        t=int(np.bincount(bins,minlength=10).argmax())
        vrow=int(np.argmax(g.volume.to_numpy())); v=int(bins[vrow])
        tp, vp = (edges[t]+edges[t+1])/2, prices[vrow]
        tz, vz = zone(tp,low,high), zone(vp,low,high)
        color=h.at[i,'color']
        state=tz+vz+color if color in ('G','R') else None
        h.loc[i,['tpoc','vpoc','tpoc_zone','vpoc_zone','state','intrabar_count']]=[tp,vp,tz,vz,state,len(g)]
    return h.tail(count).reset_index(drop=True)

def wilson(k,n):
    if not n: return (np.nan,np.nan)
    p=k/n; z=1.959964; d=1+z*z/n
    center=(p+z*z/(2*n))/d
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return (100*(center-half),100*(center+half))

def analyze(h, lookback=2):
    a=h.copy()
    a['first']=a.state.shift(1); a['second']=a.state
    a['Pattern']=a.state if lookback==1 else a['first']+' → '+a['second']
    a['next_time']=a.time.shift(-1)
    nh,nl,nc,no=(a[k].shift(-1) for k in ('h','l','c','o'))
    up=nh>a.h; down=nl<a.l
    a['High break']=up; a['Low break']=down
    a['High only']=up&~down; a['Low only']=down&~up
    a['Both']=up&down; a['Neither']=~up&~down
    a['Close above']=nc>a.h; a['Close below']=nc<a.l
    a['Close inside']=~(a['Close above']|a['Close below'])
    a['Green']=nc>no; a['Red']=nc<no; a['Doji']=nc==no
    a['Next Strat']=np.select([up&down,up,down],['3','2U','2D'],default='1')
    return a.dropna(subset=['Pattern','next_time']).copy()

METRICS=['High break','Low break','High only','Low only','Both','Neither','Close above','Close below','Close inside','Green','Red','Doji']
def summarize(a, lookback=2):
    rows=[]
    patterns=STATES if lookback==1 else [f'{x} → {y}' for x in STATES for y in STATES]
    groups=dict(tuple(a.groupby('Pattern')))
    for pattern in patterns:
        g=groups.get(pattern,a.iloc[:0]); n=len(g)
        row={'Pattern':pattern,'Samples':n}
        for m in ['Green','Red','Doji']+[m for m in METRICS if m not in ('Green','Red','Doji')]:
            row[m+' %']=100*g[m].mean() if n else np.nan
        for m in ['1','2U','2D','3']: row['Strat '+m+' %']=100*(g['Next Strat']==m).mean() if n else np.nan
        for m in ['Green','Red','High break','Low break']:
            lo,hi=wilson(g[m].sum(),n); row[m+' 95% CI']=f'{lo:.1f}–{hi:.1f}%' if n else '—'
        rows.append(row)
    return pd.DataFrame(rows)

st.set_page_config(page_title='POC sequence research',layout='wide')
st.title('TPOC + VPOC + candle color research')
st.caption('State order: TPOC zone, VPOC zone, candle color. U/M/L = upper/middle/lower third; G/R = green/red.')
st.caption('Historical descriptive analysis • OANDA practice • completed midpoint candles • no order execution')
with st.sidebar:
    try:
        token = str(st.secrets.get('OANDA_API_KEY', '')).strip()
        account = str(st.secrets.get('OANDA_ACCOUNT_ID', '')).strip()
    except FileNotFoundError:
        st.error('Streamlit secrets are missing. Configure OANDA_API_KEY in secrets.toml or Streamlit Cloud Secrets.')
        st.stop()
    if not token:
        st.error('OANDA_API_KEY is missing from Streamlit secrets.')
        st.stop()
    try: symbols=instruments(token,account)
    except (requests.RequestException,IndexError,KeyError) as e: st.error(f'Cannot fetch instruments: {e}'); st.stop()
    if not symbols: st.error('No instruments found.'); st.stop()
    symbol=st.selectbox('Instrument',symbols,index=symbols.index('XAU_USD') if 'XAU_USD' in symbols else 0)
    tfs=[x for x in SECONDS if x!='M1']
    tf=st.selectbox('Timeframe',tfs,index=tfs.index('H4'))
    options=['Auto']+[x for x in SECONDS if SECONDS[x]<SECONDS[tf]]
    selection=st.selectbox('Lower timeframe',options)
    ltf=auto_ltf(tf) if selection=='Auto' else selection
    count=st.number_input('Historical completed candles',min_value=100,max_value=50000,value=5000,step=100)
    lookback=st.radio('Pattern lookback', [1,2], index=1, horizontal=True)
    minimum=st.number_input('Minimum samples',min_value=1,value=30)
    st.caption(f'Lower timeframe: {ltf} • Pattern length: {lookback} • Price bins: 10')
    run=st.button('Load and analyse',type='primary')
    key=(symbol,tf,ltf,int(count),account,token)
if run:
    try:
        with st.spinner('Loading historical data…'): h=load(token,symbol,tf,ltf,int(count))
        st.session_state['poc_data']=(key,h)
    except (requests.RequestException,ValueError,KeyError) as e: st.error(str(e)); st.stop()
if 'poc_data' not in st.session_state or st.session_state['poc_data'][0]!=key:
    st.info('Select settings and click Load and analyse.'); st.stop()
h=st.session_state['poc_data'][1]; a=analyze(h,lookback); summary=summarize(a,lookback)
c1,c2,c3=st.columns(3)
c1.metric('Completed candles',len(h)); c2.metric('Valid pattern samples',len(a)); c3.metric('Excluded input candles',int(h.state.isna().sum()))
st.caption(f'{h.time.min()} — {h.time.max()} (UTC). Windows overlap; Wilson intervals are nominal and do not account for serial dependence.')
current=h.state.tail(lookback).tolist()
if all(pd.notna(x) for x in current):
    label=' → '.join(current); st.subheader('Latest completed pattern: '+label)
    row=summary[summary.Pattern==label].iloc[0]
    st.write(f"Historical samples: {row['Samples']}")
    if row['Samples']<minimum: st.warning('Insufficient samples for the selected threshold.')
    st.dataframe(summary[summary.Pattern==label],hide_index=True)
else: st.warning('Latest pattern contains missing POC data or a doji.')
st.subheader('Historical pattern statistics')
visible=summary[summary.Samples>=minimum]
st.dataframe(visible,hide_index=True,column_config={c:st.column_config.NumberColumn(format='%.2f%%') for c in summary if c.endswith(' %')})
metric=st.selectbox('Heatmap metric',['Green','Red','Doji']+[m for m in METRICS if m not in ('Green','Red','Doji')])
if lookback==2:
    matrix=visible.assign(First=visible.Pattern.str.split(' → ').str[0],Second=visible.Pattern.str.split(' → ').str[1]).pivot(index='First',columns='Second',values=metric+' %').reindex(index=STATES,columns=STATES)
else:
    matrix=visible.set_index('Pattern')[[metric+' %']].reindex(STATES)
st.dataframe(matrix.style.background_gradient(cmap='Blues',vmin=0,vmax=100).format('{:.1f}%',na_rep='—'),use_container_width=True)
st.subheader('Unconditional baseline')
st.dataframe(pd.DataFrame([{m+' %':100*a[m].mean() for m in METRICS}]),hide_index=True)
st.subheader('Recent candle classifications')
st.dataframe(h.tail(30).sort_values('time',ascending=False),hide_index=True)
st.download_button('Download all pattern statistics',summary.to_csv(index=False),'poc_statistics.csv','text/csv')
st.download_button('Download historical observations',a.to_csv(index=False),'poc_observations.csv','text/csv')
st.caption('OANDA volume counts price updates, not exchange-traded volume. POC values are approximations. Results are in-sample, not validated forecasts.')
