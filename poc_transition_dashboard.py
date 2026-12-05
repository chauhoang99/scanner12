import time
import numpy as np
import pandas as pd
import requests
import streamlit as st
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE = 'https://api-fxpractice.oanda.com/v3'
SECONDS = {'M1':60,'M5':300,'M15':900,'M30':1800,'H1':3600,'H2':7200,'H3':10800,'H4':14400,'H6':21600,'H8':28800,'H12':43200,'D':86400,'W':604800}
from itertools import product
STATES = ['U','D','S']
PATTERNS = ['-'.join(x) for x in product(STATES, repeat=4)]
OUTCOMES = ['-'.join(x) for x in product(STATES, repeat=3)]
VARIABLES = ['VPOC vs TPOC','VPOC move','TPOC move']
MARGINALS = [f'{v} {s}' for v in VARIABLES for s in STATES]
STRAT_TYPES = ['2U', '2D', '3', '1']
STRAT_COLS = [f'Strat {x}' for x in STRAT_TYPES]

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
        cursor=start
        while cursor<finish:
            stop=min(cursor+step,finish)
            lower.extend(candles(s,symbol,ltf,**{'from':iso(cursor),'to':iso(stop)}))
            cursor=stop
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
    return h.tail(count+1).reset_index(drop=True)

def compare(left, right, tolerance=0.0):
    delta = left - right
    result = pd.Series(np.select([delta > tolerance, delta < -tolerance], ['U','D'], default='S'), index=left.index, dtype=object)
    equal = np.isclose(left, right, rtol=0, atol=tolerance + 1e-12, equal_nan=False)
    result.loc[equal] = 'S'
    return result.where(np.isfinite(delta))


def analyze(h, tolerance=0.0):
    a = h.copy()
    a['VPOC vs TPOC'] = compare(a.vpoc, a.tpoc, tolerance)
    a['VPOC move'] = compare(a.vpoc, a.vpoc.shift(1), tolerance)
    a['TPOC move'] = compare(a.tpoc, a.tpoc.shift(1), tolerance)
    a['Previous VPOC vs TPOC'] = a[VARIABLES[0]].shift(1)
    state = a[VARIABLES[0]] + '-' + a[VARIABLES[1]] + '-' + a[VARIABLES[2]]
    a['Pattern'] = state + '-' + a['Previous VPOC vs TPOC']
    a['Next outcome'] = state.shift(-1)
    a['Next time'] = a.time.shift(-1)
    # Classify the outcome candle against the input candle's range.
    up = a.h.shift(-1) > a.h
    down = a.l.shift(-1) < a.l
    valid = a[['h', 'l']].notna().all(axis=1) & a[['h', 'l']].shift(-1).notna().all(axis=1)
    a['Next Strat'] = pd.Series(np.select([up & down, up, down], ['3', '2U', '2D'], default='1'), index=a.index).where(valid)
    for v in VARIABLES:
        a['Next '+v] = a[v].shift(-1)
    samples = a.loc[a.Pattern.notna() & a['Next outcome'].notna()].copy()
    return a, samples


def summarize(samples):
    counts = pd.crosstab(samples.Pattern, samples['Next outcome']).reindex(index=PATTERNS, columns=OUTCOMES, fill_value=0)
    n = counts.sum(axis=1)
    rates = counts.div(n.replace(0, np.nan), axis=0)*100
    result = pd.concat([n.rename('Samples'), rates], axis=1)
    for i,v in enumerate(VARIABLES):
        for state in STATES:
            result[f'{v} {state}'] = rates[[o for o in OUTCOMES if o.split('-')[i]==state]].sum(axis=1,min_count=1)
    for strat in STRAT_TYPES:
        strat_counts = samples.loc[samples['Next Strat'].eq(strat)].groupby('Pattern').size().reindex(PATTERNS, fill_value=0)
        result[f'Strat {strat}'] = 100 * strat_counts.div(n.replace(0, np.nan))
    result['Most frequent outcome'] = rates.fillna(-1).idxmax(axis=1).where(n>0,'—')
    result['Highest %'] = rates.max(axis=1)
    return result.rename_axis('Pattern').reset_index()


def main():
    st.set_page_config(page_title='POC relationship and movement research', layout='wide')
    st.title('VPOC / TPOC transition statistics')
    st.caption('Pattern: current VPOC vs TPOC – VPOC vs previous VPOC – TPOC vs previous TPOC – previous VPOC vs previous TPOC. Outcome: the first three comparisons on the next candle. U/D/S = higher/lower/same. Historical conditional frequencies only.')
    with st.sidebar:
        try:
            token = str(st.secrets.get('OANDA_API_KEY','')).strip()
            account = str(st.secrets.get('OANDA_ACCOUNT_ID','')).strip()
        except FileNotFoundError:
            st.error('Configure OANDA_API_KEY in Streamlit secrets.'); st.stop()
        if not token:
            st.error('OANDA_API_KEY is missing.'); st.stop()
        try: symbols = instruments(token,account)
        except (requests.RequestException,ValueError,IndexError,KeyError) as e:
            st.error(f'Instrument discovery failed: {e}'); st.stop()
        if not symbols: st.error('No instruments available.'); st.stop()
        symbol = st.selectbox('Instrument',symbols,index=symbols.index('XAU_USD') if 'XAU_USD' in symbols else 0)
        tfs = [x for x in SECONDS if x!='M1']
        tf = st.selectbox('Timeframe',tfs,index=tfs.index('H4'))
        options = ['Auto']+[x for x in SECONDS if SECONDS[x]<SECONDS[tf] and SECONDS[tf]%SECONDS[x]==0 and SECONDS[x]<=14400]
        choice = st.selectbox('Lower timeframe',options)
        ltf = auto_ltf(tf) if choice=='Auto' else choice
        count = st.number_input('Historical completed candles', min_value=100,max_value=50000,value=5000,step=100)
        minimum = st.number_input('Minimum samples', min_value=1,value=30)
        tolerance = st.number_input('Same POC tolerance (absolute price units)',min_value=0.0,value=0.0,format='%.8f',step=0.00001)
        st.caption(f'Lower timeframe: {ltf} | 10 TPOC bins | 81 theoretical input patterns | 27 next states')
        run = st.button('Load / refresh data',type='primary')
    key=(symbol,tf,ltf,int(count),account,token)
    if run:
        try:
            with st.spinner('Fetching OANDA candles…'):
                h=load(token,symbol,tf,ltf,int(count))
            st.session_state['poc_transition_data']=(key,h)
        except (requests.RequestException,ValueError,KeyError) as e:
            st.error(f'Data loading failed: {e}'); st.stop()
    if 'poc_transition_data' not in st.session_state or st.session_state['poc_transition_data'][0]!=key:
        st.info('Choose settings and click Load / refresh data.'); st.stop()
    h=st.session_state['poc_transition_data'][1]
    a,samples=analyze(h,float(tolerance)); summary=summarize(samples)
    c1,c2,c3=st.columns(3)
    c1.metric('Completed candles (excluding warmup)',max(0,len(h)-1)); c2.metric('Resolved samples',len(samples)); c3.metric('Observed patterns',int((summary.Samples>0).sum()))
    st.caption(f'{h.time.iloc[0]} — {h.time.iloc[-1]} UTC. One extra prior candle is requested for initial comparison.')
    st.caption('U = higher, D = lower, S = same within tolerance. The same absolute tolerance applies to all four input comparisons. No color or Strat input filters. Strat probabilities describe the next candle range relative to the current candle.')
    cols=['Pattern','Samples']+MARGINALS+STRAT_COLS+['Most frequent outcome','Highest %']
    allcols=['Pattern','Samples']+MARGINALS+STRAT_COLS+OUTCOMES+['Most frequent outcome','Highest %']
    config={c:st.column_config.NumberColumn(format='%.2f%%') for c in allcols if c not in ('Pattern','Samples','Most frequent outcome')}
    latest=a.Pattern.iloc[-1]
    st.subheader('Latest completed pattern')
    if pd.notna(latest):
        row=summary[summary.Pattern==latest]
        st.dataframe(row[cols],hide_index=True,column_config=config)
        if int(row.Samples.iloc[0])<minimum: st.warning('Below minimum sample threshold.')
        st.caption(f"VPOC: {a.vpoc.iloc[-2]:.8g} → {a.vpoc.iloc[-1]:.8g} | TPOC: {a.tpoc.iloc[-2]:.8g} → {a.tpoc.iloc[-1]:.8g}")
        if int(row.Samples.iloc[0])>0:
            st.bar_chart(row[OUTCOMES].T.rename(columns={row.index[0]:'Frequency (%)'}))
    else: st.warning('Latest pattern unavailable: missing current or previous POC data.')
    st.subheader('Historical conditional frequencies')
    visible=summary[summary.Samples>=minimum].copy()
    sort=st.selectbox('Sort by',['Samples','Highest %']+MARGINALS+STRAT_COLS+OUTCOMES)
    visible=visible.sort_values(sort,ascending=False)
    st.dataframe(visible[cols],hide_index=True,column_config=config,use_container_width=True)
    st.subheader('Joint outcome heatmap (27 possible next states)')
    if len(visible):
        st.dataframe(visible.set_index('Pattern')[OUTCOMES].style.background_gradient(cmap='Blues',vmin=0,vmax=100).format('{:.1f}%',na_rep='—'),use_container_width=True)
    else: st.info('No patterns meet the minimum sample threshold.')
    st.subheader('Baseline (all eligible historical outcomes)')
    baseline={o:100*(samples['Next outcome']==o).mean() for o in OUTCOMES}
    baseline.update({f'{v} {s}':100*(samples['Next '+v]==s).mean() for v in VARIABLES for s in STATES})
    baseline.update({f'Strat {x}':100*samples['Next Strat'].eq(x).mean() for x in STRAT_TYPES})
    st.dataframe(pd.DataFrame([baseline])[MARGINALS+STRAT_COLS],hide_index=True,column_config=config)
    st.caption('Only completed candles with valid consecutive POC comparisons are counted. All 27 joint probabilities sum to 100% for nonempty patterns, as do each set of three marginal probabilities (before rounding). The four Strat probabilities also sum to 100% for valid OHLC data. Equal highs/lows are not breaks.')
    st.subheader('Recent candle classifications')
    st.dataframe(a[['time','o','h','l','c','vpoc','tpoc','intrabar_count']+VARIABLES+['Previous VPOC vs TPOC','Pattern','Next outcome','Next Strat']].tail(50).iloc[::-1],hide_index=True)
    st.download_button('Download all 81 pattern statistics',summary[allcols].to_csv(index=False),'poc_transition_statistics.csv','text/csv')
    st.download_button('Download historical observations',samples.to_csv(index=False),'poc_transition_observations.csv','text/csv')
    st.caption('OANDA volume is a price-update count. POC values are approximations based on available intrabars. These in-sample frequencies are not validated forecasts.')

if __name__=='__main__':
    main()
