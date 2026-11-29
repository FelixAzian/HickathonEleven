import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from event_study_v3 import EVENTS, COUNTRIES, dates, bins, centered
from event_study_v3_filtered import score_file, select, FILTERS

SERIES = ['France', 'UK', 'Italy', 'USA', 'assemblee', 'senat']
LABELS = {'all':'All speeches','no_procedural':'Non-procedural',
          'min20':'At least 20 words','min50':'At least 50 words',
          'assemblee':'National Assembly','senat':'Senate'}
COLORS = dict(zip(FILTERS, ['#1f77b4','#ff7f0e','#2ca02c','#d62728']))


def bootstrap_means(g, valid_bins, n_boot, rng):
    """Resample whole calendar days within each bin, weighted by speech counts."""
    daily = g.groupby(['bin','date']).score.agg(['sum','count'])
    draws = {}
    for k in valid_bins:
        h = daily.xs(k, level='bin')
        sums = h['sum'].to_numpy(); counts = h['count'].to_numpy()
        n = len(h)
        idx = rng.integers(0,n,size=(n_boot,n))
        draws[k] = sums[idx].sum(axis=1)/counts[idx].sum(axis=1)
    return draws


def interval(x):
    return np.quantile(x,[.025,.975])


def analyze(g, a, rng):
    k = a.window//a.bin_days
    r = centered(bins(g, np.arange(-k,k), a.threshold, a.min_days), a.min_pre)
    for c in ['mean_ci_low','mean_ci_high','delta_ci_low','delta_ci_high']:
        r[c] = np.nan
    pre = r.index[(r.index<0)&r.valid].tolist()
    post = r.index[(r.index>=0)&r.valid].tolist()
    summary = dict(n_before=int(r.loc[r.index<0,'n'].sum()),
                   n_after=int(r.loc[r.index>=0,'n'].sum()),
                   valid_pre=len(pre), valid_post=len(post), usable=bool(r.usable.iloc[0]),
                   delta_post=np.nan, post_ci_low=np.nan, post_ci_high=np.nan,
                   delta_first_bin=np.nan, first_ci_low=np.nan, first_ci_high=np.nan)
    if not summary['usable']: return r, summary
    summary['delta_post'] = r.loc[post,'delta'].mean()
    summary['delta_first_bin'] = r.loc[0,'delta']
    draws = bootstrap_means(g, pre+post, a.n_bootstrap, rng)
    # Keep the original valid-bin selection fixed. No dropping/reselecting in draws.
    # Bootstrap baseline uses exactly the same equally weighted pre-event bins.
    ref = np.mean([draws[j] for j in pre],axis=0)
    base_ok = all(r.loc[j,'days']>=a.min_ci_days for j in pre)
    for j in pre+post:
        if r.loc[j,'days']<a.min_ci_days: continue
        r.loc[j,['mean_ci_low','mean_ci_high']] = interval(draws[j])
        if base_ok:
            r.loc[j,['delta_ci_low','delta_ci_high']] = interval(draws[j]-ref)
    if base_ok and all(r.loc[j,'days']>=a.min_ci_days for j in post):
        summary['post_ci_low'],summary['post_ci_high'] = interval(np.mean([draws[j] for j in post],axis=0)-ref)
    if base_ok and 0 in post and r.loc[0,'days']>=a.min_ci_days:
        summary['first_ci_low'],summary['first_ci_high'] = interval(draws[0]-ref)
    return r, summary


def plot_event(table,event,date,out,filters):
    fig,axes = plt.subplots(2,3,figsize=(15,9),sharex=True,sharey=True)
    for ax,s in zip(axes.flat,SERIES):
        g=table[table.series.eq(s)]
        any_curve=False
        for f in filters:
            h=g[g['filter'].eq(f)].sort_values('bin')
            if h.empty or not h.usable.any(): continue
            x=h.mid_days.to_numpy(float); y=h.delta.to_numpy(float)
            lo=h.delta_ci_low.to_numpy(float); hi=h.delta_ci_high.to_numpy(float)
            ax.plot(x,y,'o-',ms=3,lw=1.5,color=COLORS[f],label=LABELS[f])
            ax.fill_between(x,lo,hi,color=COLORS[f],alpha=.10)
            ax.vlines(x,lo,hi,color=COLORS[f],alpha=.45,lw=.8)
            any_curve=True
        if not any_curve: ax.text(.5,.5,'Insufficient data',transform=ax.transAxes,ha='center')
        ax.axvline(0,color='black',ls=':',lw=1); ax.axhline(0,color='grey',lw=.8)
        ax.set_title(LABELS.get(s,s)); ax.grid(alpha=.2)
    handles,labels=[],[]
    for ax in axes.flat:
        for h,l in zip(*ax.get_legend_handles_labels()):
            if l not in labels: handles.append(h); labels.append(l)
    if handles: fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.93),ncol=4,frameon=False)
    fig.suptitle(f"{event.replace('_',' ')} — {date}",fontsize=16)
    fig.supxlabel('Days relative to event',y=.055)
    fig.supylabel('Change in anger score (V3 lexical proxy)')
    fig.text(.5,.015,'Pointwise 95% day-cluster bootstrap intervals; missing bands indicate insufficient active days.',ha='center',fontsize=9)
    fig.tight_layout(rect=(.025,.075,1,.88)); fig.savefig(out/f'{event}_filters_ci.png',dpi=180); plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',default='results/event_study_v3_filtered/scored_with_filters.csv')
    p.add_argument('--data',default='data/x_train_final.csv'); p.add_argument('--italy',default='data/x.Italia.csv')
    p.add_argument('--model',default='results/aligned_pca/aligned_models.joblib')
    p.add_argument('--output',default='results/event_study_v3_ci')
    p.add_argument('--window',type=int,default=180); p.add_argument('--bin-days',type=int,default=30)
    p.add_argument('--min-n',type=int,default=100); p.add_argument('--min-source',type=int,default=20)
    p.add_argument('--min-days',type=int,default=3); p.add_argument('--min-pre',type=int,default=3)
    p.add_argument('--min-ci-days',type=int,default=5); p.add_argument('--n-bootstrap',type=int,default=2000)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--chunk-size',type=int,default=20000)
    p.add_argument('--filters',nargs='+',choices=FILTERS,default=FILTERS)
    p.add_argument('--recompute',action='store_true'); p.add_argument('--italian-regex',action='store_true')
    a=p.parse_args()
    if min(a.window,a.bin_days,a.min_n,a.min_source,a.min_days,a.min_pre,a.min_ci_days,a.chunk_size)<1 or a.window%a.bin_days or a.min_pre>a.window//a.bin_days or a.n_bootstrap<100:
        p.error('Positive parameters, window divisible by bin-days, at least 100 bootstrap draws.')
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    if Path(a.cache).exists() and not a.recompute:
        d=pd.read_csv(a.cache,dtype={'date':str},low_memory=False)
        print('Using cached frozen V3 scores:',a.cache,flush=True)
        for c in ['procedural','has_text']:
            if d[c].dtype!=bool:
                d[c]=d[c].astype(str).str.lower().map({'true':True,'false':False,'1':True,'0':False})
                if d[c].isna().any(): raise ValueError(f'Invalid boolean values in {c}')
                d[c]=d[c].astype(bool)
    else:
        m=joblib.load(a.model); d=score_file(a.data,m,False,a.chunk_size,False)
        if Path(a.italy).exists():
            d=pd.concat([d[d.source.ne('italy')],score_file(a.italy,m,True,a.chunk_size,a.italian_regex)],ignore_index=True)
        else: print('WARNING: Italy missing')
        d.to_csv(out/'scored_with_filters.csv',index=False)
    d['date']=dates(d.date); d['score']=pd.to_numeric(d.score,errors='coerce')
    d=d.replace({'score':{np.inf:np.nan,-np.inf:np.nan}}).dropna(subset=['date','score'])
    d['country']=d.source.map(COUNTRIES); d=d.dropna(subset=['country'])
    rng=np.random.default_rng(a.seed); tables=[]; summaries=[]
    for event,date,theme in EVENTS:
        t=pd.Timestamp(date); g=d[(d.date>=t-pd.Timedelta(days=a.window))&(d.date<t+pd.Timedelta(days=a.window))].copy()
        g['bin']=((g.date-t).dt.days//a.bin_days).astype(int); event_tables=[]
        for f in a.filters:
            sub=select(g,f)
            for s in SERIES:
                a.threshold=a.min_source if s in ['assemblee','senat'] else a.min_n
                h=sub[sub.source.eq(s)] if s in ['assemblee','senat'] else sub[sub.country.eq(s)]
                r,summary=analyze(h,a,rng)
                r=r.rename_axis('bin').reset_index(); r['mid_days']=(r.bin+.5)*a.bin_days
                meta=dict(event=event,date=date,theme=theme,series=s,filter=f)
                for key,val in meta.items(): r[key]=val
                event_tables.append(r); summaries.append({**meta,**summary})
        tab=pd.concat(event_tables,ignore_index=True); tables.append(tab)
        plot_event(tab,event,date,out,a.filters); print(event,'done',flush=True)
    pd.concat(tables,ignore_index=True).to_csv(out/'event_bins_ci.csv',index=False)
    pd.DataFrame(summaries).to_csv(out/'event_summary_ci.csv',index=False)
    print('Saved:',out.resolve())

if __name__=='__main__': main()
