"""Historical volume-surge direction research. No order execution."""
from itertools import product
import math
import numpy as np
import pandas as pd
import requests
import streamlit as st
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE = 'https://api-fxpractice.oanda.com/v3'
SECONDS = {'M1':60,'M5':300,'M15':900,'M30':1800,'H1':3600,'H2':7200,'H3':10800,'H4':14400,'H6':21600,'H8':28800,'H12':43200,'D':86400,'W':604800}
MODELS = {'A — Color':['color'], 'B — Close zone':['close_zone'], 'C — Color + close zone':['color','close_zone'], 'D — Color + close zone + Strat':['color','close_zone','strat'], 'E — Color + close zone + VPOC':['color','close_zone','vpoc_zone'], 'F — Color + close zone + TPOC':['color','close_zone','tpoc_zone'], 'G — Color + close zone + both POCs':['color','close_zone','vpoc_zone','tpoc_zone']}

def client(token):
    s=requests.Session(); s.headers['Authorization']='Bearer '+token
    s.mount('https://',HTTPAdapter(max_retries=Retry(total=3,backoff_factor=0.8,status_forcelist=[429,500,502,503,504])))
    return s

def get(s,path,**params):
    r=s.get(BASE+path,params=params,timeout=40); r.raise_for_status(); return r.json()

def iso(t): return pd.Timestamp(t).isoformat().replace('+00:00','Z')

@st.cache_data(ttl=600,show_spinner=False)
def instruments(token,account):
    with client(token) as s:
        if not account: account=get(s,'/accounts')['accounts'][0]['id']
        return sorted(x['name'] for x in get(s,f'/accounts/{account}/instruments')['instruments'])

def batch(s,symbol,tf,**params):
    return get(s,f'/instruments/{symbol}/candles',granularity=tf,price='M',dailyAlignment=17,alignmentTimezone='America/New_York',**params)['candles']

def frame(rows):
    data=[(pd.Timestamp(c['time']),*[float(c['mid'][k]) for k in 'ohlc'],int(c['volume'])) for c in rows if c['complete']]
    d=pd.DataFrame(data,columns=['time','open','high','low','close','volume'])
    d['time']=pd.to_datetime(d.time,utc=True)
    return d.drop_duplicates('time').sort_values('time').reset_index(drop=True)

@st.cache_data(ttl=300,show_spinner=False)
def load(token,symbol,tf,n):
    rows=[]; end=None; count=0
    with client(token) as s:
        while count<n:
            params={'count':min(5000,n-count+2)}
            if end is not None: params['to']=end
            b=batch(s,symbol,tf,**params)
            if not b: break
            eligible=[c for c in b if c['complete'] and (end is None or c['time']<end)]
            rows.extend(eligible); count+=len(eligible)
            new=b[0]['time']
            if end is not None and new>=end: break
            end=new
    return frame(rows).tail(n).reset_index(drop=True)

@st.cache_data(ttl=300,show_spinner=False)
def lower_data(token,symbol,ltf,start,end):
    rows=[]; cursor=pd.Timestamp(start); end=pd.Timestamp(end)
    step=pd.Timedelta(seconds=SECONDS[ltf]*4000)
    with client(token) as s:
        while cursor<end:
            stop=min(cursor+step,end)
            rows.extend(batch(s,symbol,ltf,**{'from':iso(cursor),'to':iso(stop)}))
            cursor=stop
    return frame(rows)

def day(ts):
    t=pd.Timestamp(ts).tz_convert('America/New_York')
    return t.date()+pd.Timedelta(days=int(t.hour>=17))

def color(o,c): return 'G' if c>o else 'R' if c<o else 'Doji'
def zone(p,l,h):
    if not np.isfinite(p): return None
    if h<=l: return 'M'
    r=(p-l)/(h-l)
    return 'L' if r<1/3 else 'M' if r<2/3 else 'U'
def strat(h,l,ph,pl):
    u=h>ph; d=l<pl
    return '3' if u and d else '2U' if u else '2D' if d else '1'

def auto_ltf(tf):
    n=SECONDS[tf]/60
    return 'M1' if n<=30 else 'M5' if n<=180 else 'M15' if n<=480 else 'H1' if n<=1440 else 'H2' if n<=4320 else 'H4'

def observations(raw,length=20,mult=1.5,horizon=10,same_day=True,start=0,lower=None):
    """Cluster inputs use only surge bars; outcomes stop at next surge/day/horizon.
    Right-censored breakout outcomes are not counted as No BO."""
    d=raw.copy().reset_index(drop=True)
    d['avg']=d.volume.rolling(length,min_periods=length).mean()
    d['surge']=d.avg.notna() & (d.volume>d.avg*mult)
    days=[day(t) for t in d.time]
    clusters=[]; bars=[]; i=max(start,0); n=len(d)
    # Don't treat a cluster already in progress at the analysis boundary as complete.
    if i>0 and i<n and d.surge.iloc[i] and d.surge.iloc[i-1] and (not same_day or days[i]==days[i-1]):
        while i<n and d.surge.iloc[i] and (not same_day or days[i]==days[i-1]): i+=1
    lt=None if lower is None else lower.time.to_numpy(dtype='datetime64[ns]')
    while i<n:
        if not d.surge.iloc[i]: i+=1; continue
        a=i; j=i+1
        while j<n and d.surge.iloc[j] and (not same_day or days[j]==days[a]): j+=1
        if j==n: break # cluster end not yet observed
        g=d.iloc[a:j]; hi=float(g.high.max()); lo=float(g.low.min()); op=float(g.open.iloc[0]); cl=float(g.close.iloc[-1]); cid=len(clusters)
        rec={'cluster_id':cid,'start':g.time.iloc[0],'end':g.time.iloc[-1],'known_at':d.time.iloc[j], 'surge_count':len(g),'high':hi,'low':lo,'color':color(op,cl),'close_zone':zone(cl,lo,hi),'strat':strat(hi,lo,d.high.iloc[a-1],d.low.iloc[a-1]) if a>0 else None,'vpoc_zone':None,'tpoc_zone':None,'vpoc':np.nan,'tpoc':np.nan}
        if lt is not None and len(lt):
            # Next chart opening marks the end of the cluster. No outcome intrabars included.
            left=np.searchsorted(lt,np.datetime64(pd.Timestamp(g.time.iloc[0]).tz_convert('UTC').tz_localize(None)),side='left')
            right=np.searchsorted(lt,np.datetime64(pd.Timestamp(d.time.iloc[j]).tz_convert('UTC').tz_localize(None)),side='left')
            sub=lower.iloc[left:right]
            if len(sub):
                edges=np.linspace(lo,hi,11); bins=np.clip(np.searchsorted(edges,sub.close.to_numpy(),side='left')-1,0,9)
                k=np.bincount(bins,minlength=10).argmax(); tp=float((edges[k]+edges[k+1])/2)
                rec.update(tpoc=tp,tpoc_zone=zone(tp,lo,hi))
                if sub.volume.max()>0:
                    vp=float(sub.close.iloc[int(np.argmax(sub.volume.to_numpy()))]); rec.update(vpoc=vp,vpoc_zone=zone(vp,lo,hi))
        bo=None; bo_bar=None; k=j; step=0
        while k<n and step<horizon and not d.surge.iloc[k] and (not same_day or days[k]==days[a]):
            b=d.iloc[k]; prev=d.iloc[k-1]; step+=1
            direction='Up' if b.close>hi else 'Down' if b.close<lo else 'Inside'
            if bo is None and direction!='Inside': bo=direction; bo_bar=step
            bars.append({'cluster_id':cid,'bar':step,'time':b.time,'color':color(b.open,b.close),'strat':strat(b.high,b.low,prev.high,prev.low),'range_close':direction})
            k+=1
        if bo is not None: status='Breakout'
        elif step==horizon or k<n: bo='No BO'; status='Resolved'
        else: status='Censored'
        rec.update({'breakout':bo,'breakout_bar':bo_bar,'observed_bars':step,'status':status,'resolved_at':d.time.iloc[j+bo_bar-1] if bo_bar is not None else (d.time.iloc[k] if k<n else d.time.iloc[-1])})
        clusters.append(rec); i=j
    return pd.DataFrame(clusters),pd.DataFrame(bars),d

def patterns(c,model):
    fields=MODELS[model]; c=c.copy()
    valid=c[fields].notna().all(axis=1)
    if 'color' in fields: valid &= c.color.isin(['G','R'])
    c=c.loc[valid].copy(); c['Pattern']=c[fields].astype(str).agg('-'.join,axis=1)
    return c

def wilson(k,n):
    if not n:return (np.nan,np.nan)
    p=k/n; z=1.95996398454; den=1+z*z/n; center=(p+z*z/(2*n))/den; half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return (100*max(0,center-half),100*min(1,center+half))

def summary(c,b):
    rows=[]
    for p,g in c.groupby('Pattern',sort=True):
        first=b[(b.cluster_id.isin(g.cluster_id)) & (b.bar==1)] if len(b) else b
        resolved=g[g.breakout.notna()]; n=len(resolved); nf=len(first)
        r={'Pattern':p,'Samples':len(g),'First bar samples':nf,'BO samples':n,'Censored':len(g)-n}
        for col,values in [('color',['G','R','Doji']),('strat',['1','2U','2D','3'])]:
            for v in values:r[{'G':'Green','R':'Red'}.get(v,v)+' %']=100*(first[col]==v).mean() if nf else np.nan
        for v in ['Up','Down','No BO']:
            count=int((resolved.breakout==v).sum()); label='BO '+v if v!='No BO' else v
            r[label+' %']=100*count/n if n else np.nan
            if v!='No BO':
                l,h=wilson(count,n); r[label+' 95% CI']=f'{l:.1f}–{h:.1f}%' if n else '—'
        rows.append(r)
    return pd.DataFrame(rows)

def bar_summary(c,b,horizon):
    sub=b[b.cluster_id.isin(c.cluster_id)] if len(b) else b
    out=[]
    for k in range(1,horizon+1):
        x=sub[sub.bar==k] if len(sub) else sub; r={'Bar':k,'Samples':len(x)}
        for col,vals in [('color',['G','R','Doji']),('strat',['1','2U','2D','3']),('range_close',['Up','Down','Inside'])]:
            for v in vals:r[{'G':'Green','R':'Red','Up':'Close above','Down':'Close below','Inside':'Close inside'}.get(v,v)+' %']=100*(x[col]==v).mean() if len(x) else np.nan
        out.append(r)
    return pd.DataFrame(out)

def validation(c,split):
    # Compare empirical training frequencies to a training-only unconditional baseline.
    # Use only outcomes resolved before the split for training; test later clusters.
    train=c[(c.known_at<split)&(c.resolved_at<split)&c.breakout.notna()]
    test=c[(c.start>=split)&c.breakout.notna()]
    if not len(train) or not len(test): return None
    labels=['Up','Down','No BO']; base=np.array([(train.breakout==x).sum() for x in labels],float); base=(base+1)/(len(train)+3)
    counts={p:np.array([(g.breakout==x).sum() for x in labels],float) for p,g in train.groupby('Pattern')}
    pred=np.array([(counts[p]+1)/(counts[p].sum()+3) if p in counts else base for p in test.Pattern]); y=np.array([[x==v for v in labels] for x in test.breakout],float)
    return {'Training clusters':len(train),'Test clusters':len(test),'Pattern Brier':float(np.mean(np.sum((pred-y)**2,axis=1))),'Baseline Brier':float(np.mean(np.sum((base-y)**2,axis=1))),'Unseen test patterns':int((~test.Pattern.isin(counts)).sum())}

def main():
    st.set_page_config(page_title='Volume Surge Direction Research',layout='wide'); st.title('Volume Surge Direction Research')
    st.caption('Historical conditional frequencies only. No orders, signals or execution. OANDA volume counts price updates, not centralized exchange volume.')
    try:
        token=str(st.secrets['OANDA_API_KEY']).strip(); account=str(st.secrets.get('OANDA_ACCOUNT_ID','')).strip(); names=instruments(token,account)
    except Exception as e: st.error('Unable to load practice instruments. Check Streamlit secrets/API access: '+type(e).__name__); st.stop()
    if not names: st.warning('No instruments.'); st.stop()
    with st.sidebar:
        symbol=st.selectbox('Instrument',names,index=names.index('XAU_USD') if 'XAU_USD' in names else 0)
        tfs=[x for x in SECONDS if x!='M1']; tf=st.selectbox('Timeframe',tfs,index=tfs.index('H4'))
        n=st.number_input('Historical candles',100,50000,5000,100)
        length=st.number_input('Average volume length',1,500,20); mult=st.number_input('Volume surge multiplier',1.,20.,1.5,.1)
        horizon=st.number_input('Maximum non-surge candles',1,100,10); same=st.checkbox('Same trading day only (New York 17:00)',True)
        minimum=st.number_input('Minimum cluster samples',1,50000,30); model=st.selectbox('Research model',list(MODELS),index=2)
        needs=any(x in MODELS[model] for x in ['vpoc_zone','tpoc_zone'])
        ltf=auto_ltf(tf)
        if needs:
            opts=[x for x in SECONDS if SECONDS[x]<SECONDS[tf] and SECONDS[tf]%SECONDS[x]==0]
            ltf=st.selectbox('Lower timeframe',opts,index=opts.index(ltf) if ltf in opts else 0)
        test_fraction=st.slider('Chronological test fraction (%)',10,50,30)
        if st.button('Refresh historical data'): load.clear(); lower_data.clear()
    try:
        with st.spinner('Loading completed candles...'): raw=load(token,symbol,tf,int(n+length+1))
        if len(raw)<=length: st.warning('Insufficient candle history.'); st.stop()
        start=max(0,len(raw)-n); lower=None
        if needs:
            # Last chart bar cannot be a completed cluster with known following bar;
            # fetching through its opening is sufficient.
            with st.spinner('Loading lower-timeframe prices for POC models...'): lower=lower_data(token,symbol,ltf,iso(raw.time.iloc[start]),iso(raw.time.iloc[-1]))
        c,b,d=observations(raw,length,mult,horizon,same,start,lower)
    except Exception as e: st.error('Data or analysis failed: '+type(e).__name__); st.stop()
    st.caption(f'{symbol} · {tf} · {len(raw)-start:,} chart candles · {int(d.surge.iloc[start:].sum()):,} surge candles')
    if same and tf in ('D','W'): st.warning('Same-day restriction usually leaves no follow-up bars on daily/weekly timeframes.')
    if c.empty: st.warning('No completed surge clusters.'); st.stop()
    c=patterns(c,model)
    if c.empty: st.warning('No clusters have valid inputs for this model.'); st.stop()
    allstats=summary(c,b); stats=allstats[allstats.Samples>=minimum].sort_values('Samples',ascending=False)
    st.subheader('Historical pattern frequencies'); st.caption('Samples = eligible clusters; First bar samples and BO samples are separate denominators. Censored breakout windows are excluded from BO rates. Clusters with zero follow-up bars at a known day boundary count as no breakout.')
    st.dataframe(stats.round(2),use_container_width=True,hide_index=True)
    if stats.empty: st.info('No patterns meet minimum samples. Lower the filter to inspect sparse data.')
    base=c.copy(); base['Pattern']='All eligible clusters'; st.subheader('Unconditional baseline'); st.dataframe(summary(base,b).round(2),hide_index=True,use_container_width=True)
    choices=stats.Pattern.tolist() if not stats.empty else allstats.Pattern.tolist()
    selected=st.selectbox('Inspect pattern',choices); chosen=c[c.Pattern==selected]
    st.subheader('Non-surge candles by position'); bybar=bar_summary(chosen,b,horizon); st.dataframe(bybar.round(2),hide_index=True,use_container_width=True)
    st.line_chart(bybar.set_index('Bar')[['Green %','Red %','Doji %']]); st.bar_chart(bybar.set_index('Bar').Samples)
    st.subheader('First breakout direction'); st.bar_chart(stats.set_index('Pattern')[['BO Up %','BO Down %','No BO %']]) if not stats.empty else None
    split=raw.time.iloc[start+int((len(raw)-start)*(1-test_fraction/100))]
    st.subheader('Chronological holdout check'); st.caption(f'Split: {split}. Training-only Laplace-smoothed three-outcome probabilities; lower multiclass Brier score is better. Unseen patterns use the training baseline. No model tuning on the holdout.')
    result=validation(c,split)
    if result: st.dataframe(pd.DataFrame([result]).round(4),hide_index=True)
    else: st.info('Insufficient resolved clusters on one side of the split.')
    st.caption('Wilson intervals are descriptive, unadjusted for repeated testing or serial dependence. Later bars have smaller, conditional samples. A cluster is identified retrospectively when the next non-surge candle closes; first-bar frequencies are descriptive, not a real-time forecast before that candle closes.')
    st.subheader('Cluster observations'); st.dataframe(c,use_container_width=True,hide_index=True)
    st.download_button('Export pattern statistics',allstats.to_csv(index=False),'surge_patterns.csv','text/csv'); st.download_button('Export cluster observations',c.to_csv(index=False),'surge_clusters.csv','text/csv'); st.download_button('Export follow-up candles',b[b.cluster_id.isin(c.cluster_id)].to_csv(index=False) if len(b) else '', 'surge_followup.csv','text/csv')
    st.caption('Aggregate cluster color uses first open and last close. Cluster Strat compares the full cluster range to the candle before it; follow-up Strat compares each candle to its immediate predecessor. POC models use intrabar closes across the full cluster: TPOC = midpoint of busiest of ten equal price bins; VPOC = close of the highest-volume intrabar. Ties choose the first maximum. Partial intrabar history can affect POC results.')

if __name__=='__main__': main()
