import time
import numpy as np
import pandas as pd
import requests
import streamlit as st
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE = 'https://api-fxpractice.oanda.com/v3'
SECONDS = {'M1':60,'M5':300,'M15':900,'M30':1800,'H1':3600,'H2':7200,'H3':10800,'H4':14400,'H6':21600,'H8':28800,'H12':43200,'D':86400,'W':604800}
STATES = ['UG','MG','LG','UR','MR','LR']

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
    idx=np.searchsorted(h.time.astype('int64').to_numpy(),l.time.astype('int64').to_numpy(),side='right')-1
    l['parent']=idx
    l=l[l.parent>=0].copy()
    l=l[l.time.astype('int64').to_numpy()<ends.astype('int64').to_numpy()[l.parent.to_numpy()]]
    h['tpoc']=np.nan; h['state']=None; h['intrabar_count']=0; h['tpoc_concentration_pct']=np.nan
    h['color']=np.select([h.c>h.o,h.c<h.o],['Green','Red'],default='Doji')
    for i,g in l.groupby('parent',sort=False):
        low,high=h.loc[i,['l','h']]
        h.loc[i,'intrabar_count']=len(g)
        if high<=low: continue
        # Count lower-timeframe closes in ten equal price zones.
        # Exact internal boundaries belong to the lower zone, as in the
        # original Pine logic, except the omitted first boundary is fixed.
        edges=np.linspace(low,high,11)
        closes=g.c.to_numpy(dtype=float)
        closes=closes[np.isfinite(closes) & (closes>=low) & (closes<=high)]
        if not len(closes): continue
        bins=np.searchsorted(edges[1:-1],closes,side='left')
        counts=np.bincount(bins,minlength=10)
        winner=int(np.argmax(counts))
        price=float((edges[winner]+edges[winner+1])/2)
        h.loc[i,'tpoc_concentration_pct']=100*counts[winner]/len(closes)
        h.loc[i,'tpoc']=price
        fraction=(price-low)/(high-low)
        zone='L' if fraction<1/3 else 'M' if fraction<2/3 else 'U'
        if h.loc[i,'color']!='Doji':
            h.loc[i,'state']=zone+h.loc[i,'color'][0]
    return h.tail(count).reset_index(drop=True)

def wilson(k,n):
    if not n: return (np.nan,np.nan)
    p=k/n; z=1.959964; d=1+z*z/n
    center=(p+z*z/(2*n))/d
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return (100*(center-half),100*(center+half))

from itertools import product

def analyze(h, lookback):
    a=h.copy()
    a['pattern']=a.state if lookback==1 else a.state.shift(1).str.cat(a.state,sep=' → ')
    a['next_color']=a.color.shift(-1)
    a['next_time']=a.time.shift(-1)
    return a.dropna(subset=['pattern','next_color','next_time']).copy()

def summarize(a, lookback):
    rows=[]
    for seq in product(STATES,repeat=lookback):
        pattern=' → '.join(seq)
        g=a[a.pattern==pattern]; n=len(g)
        row={'Pattern':pattern,'Samples':n}
        for color in ['Green','Red','Doji']:
            k=int((g.next_color==color).sum())
            row[color+' count']=k
            row[color+' %']=100*k/n if n else np.nan
            lo,hi=wilson(k,n)
            row[color+' 95% CI']=f'{lo:.1f}–{hi:.1f}%' if n else '—'
        rows.append(row)
    return pd.DataFrame(rows)

st.set_page_config(page_title='TPOC color research',layout='wide')
st.title('TPOC and candle color research')
st.caption('Historical conditional frequencies • OANDA Practice • completed midpoint candles')
with st.sidebar:
    try:
        token=str(st.secrets.get('OANDA_API_KEY','')).strip()
        account=str(st.secrets.get('OANDA_ACCOUNT_ID','')).strip()
    except FileNotFoundError:
        st.error('Configure OANDA_API_KEY in Streamlit secrets.'); st.stop()
    if not token:
        st.error('OANDA_API_KEY is missing from Streamlit secrets.'); st.stop()
    try: symbols=instruments(token,account)
    except (requests.RequestException,IndexError,KeyError) as e:
        st.error(f'Cannot fetch instruments: {e}'); st.stop()
    if not symbols: st.error('No instruments found.'); st.stop()
    symbol=st.selectbox('Instrument',symbols,index=symbols.index('XAU_USD') if 'XAU_USD' in symbols else 0)
    tfs=[x for x in SECONDS if x!='M1']
    tf=st.selectbox('Timeframe',tfs,index=tfs.index('H4'))
    options=['Auto']+[x for x in SECONDS if SECONDS[x]<SECONDS[tf] and SECONDS[tf]%SECONDS[x]==0]
    selection=st.selectbox('Lower timeframe',options)
    ltf=auto_ltf(tf) if selection=='Auto' else selection
    count=st.number_input('Historical completed candles',min_value=100,max_value=50000,value=5000,step=100)
    lookback=st.radio('Pattern length (candles)',[1,2],horizontal=True)
    minimum=st.number_input('Minimum samples',min_value=1,value=30)
    st.caption(f'Lower timeframe: {ltf} • {6**lookback} possible patterns')
    run=st.button('Load and analyse',type='primary')
    key=(symbol,tf,ltf,int(count),account,token)
if run:
    try:
        with st.spinner('Loading historical data…'): h=load(token,symbol,tf,ltf,int(count))
        st.session_state['tpoc_data']=(key,h)
    except (requests.RequestException,ValueError,KeyError) as e:
        st.error(str(e)); st.stop()
if 'tpoc_data' not in st.session_state or st.session_state['tpoc_data'][0]!=key:
    st.info('Select settings and click Load and analyse.'); st.stop()
h=st.session_state['tpoc_data'][1]
a=analyze(h,lookback); summary=summarize(a,lookback)
c1,c2,c3=st.columns(3)
c1.metric('Completed candles',len(h)); c2.metric('Valid pattern samples',len(a)); c3.metric('Unclassified candles',int(h.state.isna().sum()))
st.caption(f'{h.time.min()} — {h.time.max()} (UTC). Doji input candles and missing TPOC windows are excluded; doji outcomes are retained.')
percent_config={c:st.column_config.NumberColumn(format='%.2f%%') for c in summary if c.endswith(' %')}
st.subheader('Unconditional baseline (eligible outcomes)')
baseline=pd.DataFrame([{'Samples':len(a),**{c+' %':100*(a.next_color==c).mean() for c in ['Green','Red','Doji']}}])
st.dataframe(baseline,hide_index=True,column_config=percent_config)
st.subheader('Latest completed pattern')
current=h.state.tail(lookback).tolist()
if len(current)==lookback and all(pd.notna(x) for x in current):
    label=' → '.join(current); st.write(label)
    row=summary[summary.Pattern==label]
    st.dataframe(row,hide_index=True,column_config=percent_config)
    if row.Samples.iloc[0]<minimum: st.warning('Insufficient historical samples for this pattern.')
else: st.info('Latest pattern is unclassified (doji or missing TPOC).')
st.subheader('Historical pattern statistics')
visible=summary[summary.Samples>=minimum].copy()
st.dataframe(visible,hide_index=True,column_config=percent_config)
if visible.empty: st.info('No patterns meet the minimum sample threshold.')
else:
    st.subheader('Next candle color frequencies')
    st.bar_chart(visible.set_index('Pattern')[['Green %','Red %','Doji %']])
if lookback==2:
    st.subheader('Two-candle frequency matrix')
    metric=st.selectbox('Matrix outcome',['Green','Red','Doji'])
    matrix=visible.assign(First=visible.Pattern.str.split(' → ').str[0],Second=visible.Pattern.str.split(' → ').str[1]).pivot(index='First',columns='Second',values=metric+' %').reindex(index=STATES,columns=STATES)
    st.dataframe(matrix.style.background_gradient(cmap='Greens' if metric=='Green' else 'Reds' if metric=='Red' else 'Greys',vmin=0,vmax=100).format('{:.1f}%',na_rep='—'))
st.subheader('Recent completed candles')
st.dataframe(h.tail(30).sort_values('time',ascending=False),hide_index=True)
st.download_button('Download all pattern statistics',summary.to_csv(index=False),'tpoc_color_statistics.csv','text/csv')
st.download_button('Download historical observations',a.to_csv(index=False),'tpoc_color_observations.csv','text/csv')
st.caption('TPOC is the midpoint of the most populated of ten equal price zones, using lower-timeframe closes (lowest zone wins a tie). This approximates time concentration, not actual tick-level dwell time. Frequencies are in-sample descriptive statistics, not validated predictions. Wilson intervals are nominal; overlapping windows and serial dependence can affect uncertainty.')
