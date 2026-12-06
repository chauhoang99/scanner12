import pandas as pd
import numpy as np
import requests
import streamlit as st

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

def study(raw, n=5000, length=20, mult=1.5, range_length=20, range_mult=1.5, use_range=True):
    d = raw.copy().sort_index()
    d['avg_volume'] = d.volume.rolling(length).mean()
    d['range'] = d.high - d.low
    d['avg_range'] = d['range'].rolling(range_length).mean()
    d['volume_surge'] = d.volume > d.avg_volume * mult
    d['range_surge'] = d['range'] > d.avg_range * range_mult
    d['surge'] = d.volume_surge & d.range_surge if use_range else d.volume_surge
    up = d.high > d.high.shift(1)
    down = d.low < d.low.shift(1)
    d['strat'] = np.select([up & down, up, down], ['3','2U','2D'], default='1')
    d.loc[d.high.shift(1).isna() | d.low.shift(1).isna(), 'strat'] = None
    d['color'] = np.select([d.close > d.open, d.close < d.open], ['G','R'], default='Doji')
    d['next_strat'] = d.strat.shift(-1)
    d['next_color'] = d.color.shift(-1)
    d['next_time'] = d.index.to_series().shift(-1)
    d['volume_ratio'] = d.volume / d.avg_volume.replace(0,np.nan)
    d['range_ratio'] = d['range'] / d.avg_range.replace(0,np.nan)
    eligible = d.avg_volume.notna() & d.next_strat.notna() & d.strat.eq('1')
    if use_range:
        eligible &= d.avg_range.notna()
    d = d.tail(n)
    base = d.loc[eligible.reindex(d.index)]
    return d, base[base.surge].copy(), base.copy()


def wilson(k,n):
    if not n: return (np.nan,np.nan)
    z=1.959964; p=k/n; den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return 100*max(0,center-half),100*min(1,center+half)


def distribution(events, baseline, field, labels):
    rows=[]
    for label in labels:
        if isinstance(field,tuple):
            k=int(((events[field[0]]==label[0]) & (events[field[1]]==label[1])).sum())
            b=int(((baseline[field[0]]==label[0]) & (baseline[field[1]]==label[1])).sum())
            name=''.join(label) if label[1]!='Doji' else label[0]+' Doji'
        else:
            k=int(events[field].eq(label).sum()); b=int(baseline[field].eq(label).sum()); name=label
        n=len(events); m=len(baseline)
        p=100*k/n if n else np.nan; q=100*b/m if m else np.nan
        lo,hi=wilson(k,n)
        rows.append({'Outcome':name,'Count':k,'Samples':n,'Probability %':p,'All inside bars %':q,'Difference (pp)':p-q,'95% CI low':lo,'95% CI high':hi})
    return pd.DataFrame(rows).set_index('Outcome')


def main():
    st.set_page_config(page_title='Surge Inside Bar Research',layout='wide')
    st.title('Surge Inside Bar Research')
    st.caption('Historical conditional frequencies only. No orders or trading signals. OANDA volume is price-update activity.')
    try:
        token=str(st.secrets['OANDA_API_KEY']).strip(); account=str(st.secrets.get('OANDA_ACCOUNT_ID','')).strip()
        names=instruments(token,account)
        if not names: raise ValueError('No instruments')
    except Exception as e:
        st.error('Unable to load OANDA Practice instruments. Check secrets and API access: '+type(e).__name__); st.stop()
    with st.sidebar:
        symbol=st.selectbox('Instrument',names,index=names.index('XAU_USD') if 'XAU_USD' in names else 0)
        tf=st.selectbox('Timeframe',['M5','M15','M30','H1','H2','H3','H4','H6','H8','H12','D','W'],index=6)
        n=st.number_input('Historical candles',100,50000,5000,100)
        length=st.number_input('Average volume length',1,500,20)
        mult=st.number_input('Volume multiplier',1.0,20.,1.5,.1)
        use_range=st.checkbox('Require price range surge',True)
        range_length=st.number_input('Average range length',1,500,20,disabled=not use_range)
        range_mult=st.number_input('Range multiplier',1.0,20.,1.5,.1,disabled=not use_range)
        min_samples=st.number_input('Minimum samples (warning)',1,10000,30)
        color=st.selectbox('Inside bar color filter',['All','G','R','Doji'])
        if st.button('Refresh data'): candles.clear()
    try:
        with st.spinner('Loading completed candles...'):
            raw=candles(token,symbol,tf,int(n+max(length,range_length)+1))
    except Exception as e:
        st.error('Historical data request failed: '+type(e).__name__); st.stop()
    d,events,base=study(raw,n,length,mult,range_length,range_mult,use_range)
    if color!='All':
        events=events[events.color.eq(color)]; base=base[base.color.eq(color)]
    a,b,c=st.columns(3)
    a.metric('Analysis candles',len(d)); b.metric('Eligible inside bars',len(base)); c.metric('Surge inside bars',len(events))
    if len(events)<min_samples: st.warning('Sample count is below the configured minimum. Estimates may be imprecise.')
    st.caption('A surge inside bar must satisfy the volume threshold and, when enabled, the high-low range threshold. Both averages include the current candle. The next completed candle is counted regardless of its own surge status or trading day.')
    tables=[]
    for title,field,labels in [('Next Strat type','next_strat',['1','2U','2D','3']),('Next candle color','next_color',['G','R','Doji']),('Joint Strat and color',('next_strat','next_color'),[(s,c) for s in ['1','2U','2D','3'] for c in ['G','R','Doji']])]:
        st.subheader(title)
        tab=distribution(events,base,field,labels); tables.append(tab.assign(Analysis=title))
        st.dataframe(tab.round(2),use_container_width=True)
        if len(events): st.bar_chart(tab[['Probability %','All inside bars %']])
    st.caption('Baseline includes all eligible inside bars, including surge inside bars. Wilson intervals assume independent observations; serial dependence and changing market conditions can make them overly optimistic.')
    st.subheader('Historical surge inside bar observations')
    st.dataframe(events[['open','high','low','close','volume','volume_ratio','range_ratio','color','next_time','next_strat','next_color']],use_container_width=True)
    st.download_button('Export observations',events.to_csv(),'surge_inside_bar_observations.csv','text/csv')
    st.download_button('Export statistics',pd.concat(tables).to_csv(),'surge_inside_bar_statistics.csv','text/csv')
    if len(d):
        last=d.iloc[-1]
        st.subheader('Latest completed candle')
        st.write({'Time':str(d.index[-1]),'Strat':last.strat,'Color':last.color,'Volume surge':bool(last.volume_surge),'Range surge':bool(last.range_surge),'Combined surge':bool(last.surge)})

if __name__=='__main__': main()
