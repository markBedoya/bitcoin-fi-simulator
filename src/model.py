"""Version 1.0: pure calculations; no UI or network dependencies."""
import itertools
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

ORIGIN=pd.Timestamp('2009-01-03')
WINDOWS=[('2015','2014-01-01','2016-01-01'),('2018','2018-01-01','2020-01-01'),('2022','2022-01-01','2024-01-01'),('2026','2025-01-01','2028-01-01')]
HALVINGS=pd.to_datetime(['2012-11-28','2016-07-09','2020-05-11','2024-04-20'])
DEFAULT=('2018','2022')

def bottoms(data):
    out={}
    for name,start,end in WINDOWS:
        s=data.loc[(data.index>=start)&(data.index<end)]
        if len(s):
            d=s.idxmin(); out[name]=(d,float(s.loc[d]))
    return out

def fit(anchors,keys):
    x=np.array([(anchors[k][0]-ORIGIN).days for k in keys]); y=np.array([anchors[k][1] for k in keys])
    b,a=np.polyfit(np.log(x),np.log(y),1)
    return float(a),float(b)

def price(coeff,date):
    t=(pd.DatetimeIndex(pd.to_datetime(np.atleast_1d(date)))-ORIGIN).days.to_numpy()
    v=np.exp(coeff[0]+coeff[1]*np.log(t))
    return float(v[0]) if len(v)==1 else v

def combinations(anchors):
    return {k:fit(anchors,k) for n in range(2,len(anchors)+1) for k in itertools.combinations(anchors,n)}

def projected_bottom_date(anchors):
    dates=[d for d,_ in anchors.values()]
    if len(dates)<2: raise ValueError('At least two anchors required')
    return dates[-1]+pd.Timedelta(days=round(np.mean([(b-a).days for a,b in zip(dates,dates[1:])])))

def conservative_model(models,target):
    return min(models,key=lambda k:(price(models[k],target),k))


def monthly(data,start,end):
    s=data.loc[start:end]; groups=s.groupby(s.index.to_period('M'))
    if s.empty:return pd.Series(dtype=float)
    # First plotted date is the actual boundary; final date is last observed day.
    v=groups.mean(); dates=[g.index[-1] for _,g in groups]; dates[0]=start
    return pd.Series(v.to_numpy(),index=pd.DatetimeIndex(dates)) if len(v) else pd.Series(dtype=float)

def xirr(m,end,endprice):
    if len(m)<2:return np.nan
    units=(1/m).sum(); t=(end-m.index).days.to_numpy()/365.25
    def f(r):return units*endprice-np.sum((1+r)**t)
    try:return brentq(f,-.9999,1000)
    except ValueError:return np.nan

def cycle(data,start,end,center=None,anchor_prices=None):
    m=monthly(data,start,end); peak=m.idxmax(); p=float(m.max()); a,z=anchor_prices or (float(m.iloc[0]),float(m.iloc[-1])); days=(end-start).days
    return dict(start=start,end=end,center=center,monthly=m,base=float(m.iloc[0]),startprice=a,endprice=z,peak=peak,peakprice=p,days=days,drawdown=1-z/p,projected=False)

def forecast(data,history,start,end,coeff,center=None,startprice=None):
    offsets=[(c['peak']-(c['center'] if center is not None else c['start'])).days for c in history]
    peak=(center if center is not None else start)+pd.Timedelta(days=round(np.mean(offsets)))
    peak=min(max(peak,start+pd.Timedelta(days=1)),end-pd.Timedelta(days=1))
    ds=[c['drawdown'] for c in history if 0<c['drawdown']<1]
    decay=np.mean([1-b/a for a,b in zip(ds,ds[1:])]) if len(ds)>1 else 0
    dd=float(np.clip(ds[-1]*(1-decay) if ds else .35,.01,.95))
    z=price(coeff,end); p=z/(1-dd); a=startprice if startprice is not None else price(coeff,start)
    m=monthly(data,start,min(end,data.index.max())) if start<=data.index.max() else pd.Series(dtype=float)
    base=float(m.iloc[0]) if len(m) else a
    if center is not None and len(m): a=base
    # Forecast joins last observed monthly average; no fabricated historical prices.
    join=m.index[-1] if len(m) else start; j=float(m.iloc[-1]) if len(m) else a
    nodes=[join]; vals=[j]
    if join<peak: nodes.append(peak); vals.append(p)
    if join<end: nodes.append(end); vals.append(z)
    future=pd.Series(dtype=float)
    if len(nodes)>1:
        dates=pd.date_range(join,end,freq='D'); x=np.array([(d-join).days for d in nodes]); future=pd.Series(np.exp(PchipInterpolator(x,np.log(vals))((dates-join).days)),index=dates)
    return dict(start=start,end=end,center=center,monthly=m,base=base,startprice=a,endprice=z,peak=peak,peakprice=p,days=(end-start).days,drawdown=dd,projected=True,future=future)

def bottom_cycles(data,anchors,coeff):
    points=list(anchors.values()); hist=[cycle(data,a[0],b[0],anchor_prices=(a[1],b[1])) for a,b in zip(points,points[1:])]
    if not hist:return []
    start,a=points[-1]; end=projected_bottom_date(anchors)
    return hist+[forecast(data,hist,start,end,coeff,startprice=a)]

def halving_cycles(data,coeff):
    hs=list(HALVINGS[HALVINGS<=data.index.max()]);
    if len(hs)<2:return []
    interval=round(np.mean(np.diff(pd.DatetimeIndex(hs).values)/np.timedelta64(1,'D'))); hs.append(hs[-1]+pd.Timedelta(days=interval)); hs.append(hs[-1]+pd.Timedelta(days=interval))
    bounds=[a+pd.Timedelta(days=(b-a).days//2) for a,b in zip(hs,hs[1:])]; hist=[]; out=[]
    for i in range(1,len(hs)-1):
        start,end=bounds[i-1],bounds[i]; center=hs[i]
        if end<=data.index.max():
            c=cycle(data,start,end,center); hist.append(c); out.append(c)
        elif hist:
            out.append(forecast(data,hist,start,end,coeff,center));
    return out

def table(cycles):
    rows=[]
    for c in cycles:
        a,z,p,n=c['startprice'],c['endprice'],c['peakprice'],c['days']; years=n/365.25
        row={'Cycle':f"{c['start'].year}–{c['end'].year}"+(' forecast' if c['projected'] else ''),'Start date':c['start'].date().isoformat(),'Start price':a,'Peak date':c['peak'].date().isoformat(),'Peak price':p,'End date':c['end'].date().isoformat(),'End price':z,'Elapsed days':n,'Peak multiple':p/a,'Peak-to-end drawdown':1-z/p,'Cycle CAGR':(z/a)**(1/years)-1,'Monthly DCA XIRR':np.nan if c['projected'] else xirr(c['monthly'],c['end'],z)}
        for r in [.20,.18,.16]:
            cap=z/(1+r)**years; row[f'{r:.0%} CAGR purchase range']=f'${a:,.0f}–${cap:,.0f}' if cap>=a else 'No range'
        rows.append(row)
    return pd.DataFrame(rows)


def bottom_backtest(anchors, target):
    """Evaluate consecutive two-anchor fits at the realized next bottom date.
    Downside adjustment uses the largest observed proportional undershoot only.
    """
    keys=list(anchors); rows=[]; misses=[]
    for i in range(2,len(keys)+1):
        pair=tuple(keys[i-2:i]); future=i==len(keys)
        d,actual=(target,None) if future else anchors[keys[i]]
        estimate=price(fit(anchors,pair),d)
        error=None if actual is None else actual/estimate-1
        if error is not None: misses.append(error)
        rows.append({'Fit':' + '.join(pair),'Target':str(d.date()),'Estimated bottom':estimate,'Observed bottom':actual,'Actual vs estimate':error,'Status':'Forecast' if future else ('Provisional' if keys[i]=='2026' else 'Historical')})
    haircut=max([0.]+[-e for e in misses]) if misses else None
    return pd.DataFrame(rows),haircut


def adjusted_bottom_curve(anchors,target,horizons=3):
    """Fit power decay to consecutive negative forecast errors; no hardcoded haircut."""
    backtest,_=bottom_backtest(anchors,target)
    errors=backtest['Actual vs estimate'].dropna().to_numpy(dtype=float)
    if len(errors)<2 or np.any(errors>=0): return None
    n=np.arange(1,len(errors)+1,dtype=float)
    exponent,intercept=np.polyfit(np.log(n),np.log(-errors),1)
    if exponent>=0: return None
    if horizons < 1: raise ValueError('At least one forecast required')
    interval=target-list(anchors.values())[-1][0]
    if interval.days <= 0: raise ValueError('Target must follow latest bottom')
    points=list(anchors.values()); projections=[]
    for i in range(horizons):
        d=target+i*interval
        haircut=float(np.exp(intercept+exponent*np.log(len(errors)+1+i)))
        pair={'a':points[-2],'b':points[-1]}
        baseline=price(fit(pair,('a','b')),d)
        adjusted=baseline*(1-haircut)
        projections.append(dict(date=d,haircut=haircut,baseline=baseline,adjusted=adjusted))
        points.append((d,adjusted))
    segments=[]
    for (a,p),(b,q) in zip(points,points[1:]):
        dates=pd.date_range(a,b,freq='7D').union(pd.DatetimeIndex([b]))
        coeff=fit({'a':(a,p),'b':(b,q)},('a','b'))
        segments.append(pd.Series(price(coeff,dates),index=dates))
    split=len(anchors)-1
    return dict(**{k:v for k,v in projections[0].items() if k!='date'},exponent=float(exponent),historical=pd.concat(segments[:split]).groupby(level=0).first(),future=pd.concat(segments[split:]).groupby(level=0).first(),projections=projections)
