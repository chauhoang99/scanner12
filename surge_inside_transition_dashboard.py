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
    d['surge_strat'] = d.strat.shift(1)
    d['surge_color'] = d.color.shift(1)
    d['surge_time'] = d.index.to_series().shift(1)
    d['prior_surge'] = d.surge.shift(1, fill_value=False)
    d['next_strat'] = d.strat.shift(-1)
    d['next_color'] = d.color.shift(-1)
    d['next_time'] = d.index.to_series().shift(-1)
    d['volume_ratio'] = d.volume / d.avg_volume.replace(0,np.nan)
    d['range_ratio'] = d['range'] / d.avg_range.replace(0,np.nan)
    eligible = d.avg_volume.shift(1).notna() & d.next_strat.notna() & d.strat.eq('1') & d.surge_strat.isin(['2U','2D'])
    if use_range:
        eligible &= d.avg_range.shift(1).notna()
    d = d.tail(n)
    base = d.loc[eligible.reindex(d.index)]
    return d, base[base.prior_surge].copy(), base.copy()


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
        rows.append({'Outcome':name,'Count':k,'Samples':n,'Probability %':p,'All same-type setups %':q,'Difference (pp)':p-q,'95% CI low':lo,'95% CI high':hi})
    return pd.DataFrame(rows).set_index('Outcome')


def main():
    st.set_page_config(page_title='Surge → Inside Bar Research',layout='wide')
    st.title('Surge → Inside Bar Research')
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
        color=st.selectbox('Surge bar color filter',['All','G','R','Doji'])
        if st.button('Refresh data'): candles.clear()
    try:
        with st.spinner('Loading completed candles...'):
            raw=candles(token,symbol,tf,int(n+max(length,range_length)+2))
    except Exception as e:
        st.error('Historical data request failed: '+type(e).__name__); st.stop()
    d,events,base=study(raw,n,length,mult,range_length,range_mult,use_range)
    if color!='All':
        events=events[events.surge_color.eq(color)]; base=base[base.surge_color.eq(color)]
    a,b,c=st.columns(3)
    a.metric('Analysis candles',len(d)); b.metric('Eligible 2 → 1 setups',len(base)); c.metric('Surge → 1 setups',len(events))
    if len(events)<min_samples: st.warning('Sample count is below the configured minimum. Estimates may be imprecise.')
    st.caption('Both moving averages include the current candle. A must be a surge 2U or 2D; B must be an inside bar relative to A. C is the immediately following completed candle, regardless of surge status or trading day. B may be surge or non-surge.')
    types = ['1','2U','2D','3']
    st.subheader('Next Strat type after surge → 1')
    rows = []
    for kind in ['2U','2D']:
        e = events[events.surge_strat.eq(kind)]
        row = {'Setup': kind + ' surge → 1', 'Samples': len(e)}
        for outcome in types:
            row[outcome + ' %'] = 100 * e.next_strat.eq(outcome).mean() if len(e) else np.nan
        rows.append(row)
    matrix = pd.DataFrame(rows).set_index('Setup')
    st.dataframe(matrix.round(2), use_container_width=True)
    st.bar_chart(matrix[[x+' %' for x in types]])
    st.download_button('Export transition matrix', matrix.to_csv(), 'surge_strat_transitions.csv', 'text/csv')
    st.subheader('Detailed statistics by surge type')
    kind = st.selectbox('First candle Strat type', ['2U','2D'])
    selected = events[events.surge_strat.eq(kind)]
    reference = base[base.surge_strat.eq(kind)]
    if len(selected) < min_samples:
        st.warning(f'Only {len(selected)} resolved samples for surge type {kind}; below the configured minimum.')
    tables=[]
    for title,field,labels in [('Next Strat type','next_strat',types),('Next candle color','next_color',['G','R','Doji']),('Joint Strat and color',('next_strat','next_color'),[(s,c) for s in types for c in ['G','R','Doji']])]:
        st.subheader(title)
        tab=distribution(selected,reference,field,labels); tables.append(tab.assign(Analysis=title, Surge_type=kind))
        st.dataframe(tab.round(2),use_container_width=True)
        if len(selected): st.bar_chart(tab[['Probability %','All same-type setups %']])
    st.caption('Baseline includes all eligible 2U → 1 or 2D → 1 setups of the selected type, including surge setups. Wilson intervals assume independent observations; serial dependence and changing conditions can make them overly optimistic.')
    st.subheader('Historical surge → 1 observations')
    st.dataframe(events[['surge_time','surge_strat','surge_color','open','high','low','close','strat','color','surge','next_time','next_strat','next_color']],use_container_width=True)
    st.download_button('Export observations',events.to_csv(),'surge_strat_observations.csv','text/csv')
    st.download_button('Export selected type statistics',pd.concat(tables).to_csv(),'surge_strat_statistics.csv','text/csv')
    if len(d):
        last=d.iloc[-1]
        st.subheader('Latest completed candle')
        st.write({'Time':str(d.index[-1]), 'Strat':last.strat, 'Color':last.color, 'Current setup': str(last.surge_strat) + ' surge → 1' if last.prior_surge and last.surge_strat in ('2U','2D') and last.strat == '1' else 'None'})

if __name__=='__main__': main()
