import argparse
from pathlib import Path
import re
import joblib
import numpy as np
import pandas as pd
from eda_explore import PROCEDURAL
from event_study_v3 import EVENTS, COUNTRIES, dates, event_analysis

FILTERS = ['all', 'no_procedural', 'min20', 'min50']
# Optional, exploratory Italian equivalents; not part of original EDA.
ITALIAN = re.compile(r'la parola (ha|spetta|passa|è)|ha facoltà di parlare|'
                     r'la seduta (è|viene) (sospesa|tolta|ripresa)|'
                     r'parere (favorevole|contrario)|emendamento n\.?\s*\d|'
                     r'ritiro l.emendamento|metto ai voti', re.I)

def score_file(path, m, italy, chunksize, italian_regex):
    base=m['base_model']; b=list(base['features']); new=list(m['new_features'])
    features=list(m['features']); fit=m['models']['scores_0.95']
    if features != b+new:
        raise ValueError('Unexpected saved feature order')
    required=['date','clean_text']+features+([] if italy else ['source'])
    header=pd.read_csv(path,nrows=0).columns
    missing=set(required)-set(header)
    if missing:
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    w=np.asarray(fit['weights'],float); parts=[]
    for d in pd.read_csv(path,usecols=required,dtype={'date':str},chunksize=chunksize,low_memory=False):
        d['date']=dates(d.date)
        if italy: d['source']='italy'
        d[features]=d[features].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
        d=d.dropna(subset=['date']+b); d=d[d.source.isin(COUNTRIES)].copy()
        if d.empty: continue
        xb=base['scaler'].transform(d[b]); xn=((d[new].fillna(m['median'])-m['mean'])/m['std']).to_numpy()
        s=(np.column_stack([xb,xn])@w-fit['mean'])/fit['std']
        text=d.clean_text.fillna('').astype(str); n=text.str.split().str.len()
        proc=text.map(lambda x: bool(PROCEDURAL.search(x)))
        if italy and italian_regex: proc=proc | text.map(lambda x: bool(ITALIAN.search(x)))
        parts.append(pd.DataFrame({'date':d.date,'source':d.source,'score':s,'n_words':n,'procedural':proc & (n<30),'has_text':text.str.strip().ne('')}))
    if not parts: raise ValueError(f'No valid rows in {path}')
    return pd.concat(parts,ignore_index=True).replace([np.inf,-np.inf],np.nan).dropna(subset=['score'])

def select(d, f):
    if f=='all': return d
    keep=d.has_text & ~d.procedural
    if f=='min20': keep &= d.n_words>=20
    if f=='min50': keep &= d.n_words>=50
    return d.loc[keep].copy()


def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='data/x_train_final.csv'); p.add_argument('--italy',default='data/x_Italia.csv'); p.add_argument('--model',default='results/aligned_pca/aligned_models.joblib'); p.add_argument('--output',default='results/event_study_v3_filtered'); p.add_argument('--window',type=int,default=180); p.add_argument('--bin-days',type=int,default=30); p.add_argument('--min-n',type=int,default=100); p.add_argument('--min-source',type=int,default=20); p.add_argument('--min-days',type=int,default=3); p.add_argument('--min-pre',type=int,default=3); p.add_argument('--chunk-size',type=int,default=20000); p.add_argument('--filters',nargs='+',choices=FILTERS,default=FILTERS); p.add_argument('--italian-regex',action='store_true'); p.add_argument('--show',action='store_true'); a=p.parse_args()
    if min(a.window,a.bin_days,a.min_n,a.min_source,a.min_days,a.min_pre,a.chunk_size)<1 or a.window%a.bin_days or a.min_pre>a.window//a.bin_days: p.error('Positive parameters; window divisible by bin-days; min-pre <= window/bin-days')
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True); m=joblib.load(a.model); cutoff=pd.Timestamp(m['cutoff'])
    d=score_file(a.data,m,False,a.chunk_size,False)
    if Path(a.italy).exists():
        d=pd.concat([d[d.source!='italy'],score_file(a.italy,m,True,a.chunk_size,a.italian_regex)],ignore_index=True)
    else: print('WARNING: Italian file missing; Italy excluded')
    d['country']=d.source.map(COUNTRIES); d.to_csv(out/'scored_with_filters.csv',index=False)
    summaries=[]; curves=[]; retention=[]
    for f in a.filters:
        sub=select(d,f); dest=out/f; dest.mkdir(exist_ok=True)
        n=d.groupby('source').size(); kept=sub.groupby('source').size().reindex(n.index,fill_value=0)
        retention.append(pd.DataFrame({'filter':f,'source':n.index,'n_total':n.values,'n_kept':kept.values,'fraction_kept':(kept/n).values}))
        for event,date,theme in EVENTS:
            r,s=event_analysis(sub,event,date,theme,a,dest,cutoff); r['filter']=f; s['filter']=f; curves.append(r); summaries.append(s)
        print(f, 'retained',len(sub),'/',len(d),flush=True)
    pd.concat(retention,ignore_index=True).to_csv(out/'filter_retention.csv',index=False)
    summary=pd.concat(summaries,ignore_index=True); summary.to_csv(out/'event_summary.csv',index=False)
    bins=pd.concat(curves,ignore_index=True); bins.to_csv(out/'event_bins.csv',index=False)
    summary.pivot(index=['event','series'],columns='filter',values='delta_post').to_csv(out/'filter_comparison.csv')
    summary.pivot(index=['event','series'],columns='filter',values='usable').to_csv(out/'feasibility.csv')
    # Compare on identical valid bins across filters, avoiding changing baselines.
    import matplotlib.pyplot as plt
    common=[]
    for (event,series),g in bins.groupby(['event','series']):
        wide=g.pivot(index='bin',columns='filter',values='mean').reindex(columns=a.filters).dropna()
        pre=wide[wide.index<0]; post=wide[wide.index>=0]
        if len(pre)<a.min_pre or post.empty: continue
        for f in a.filters: common.append({'event':event,'series':series,'filter':f,'valid_pre':len(pre),'valid_post':len(post),'delta_post':post[f].mean()-pre[f].mean()})
    pd.DataFrame(common,columns=['event','series','filter','valid_pre','valid_post','delta_post']).to_csv(out/'common_bins_comparison.csv',index=False)
    for event,_,_ in EVENTS:
        fig,axes=plt.subplots(2,3,figsize=(14,8),sharex=True)
        for ax,series in zip(axes.flat,['France','UK','Italy','USA','assemblee','senat']):
            g=bins[(bins.event==event)&(bins.series==series)]
            for f,h in g.groupby('filter',sort=False):
                if h.usable.any(): ax.plot(h.mid_days,h.delta,marker='o',label=f)
            ax.axvline(0,color='black',ls=':'); ax.axhline(0,color='grey',lw=.8); ax.set_title(series); ax.grid(alpha=.2)
            if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=8)
        fig.suptitle(event+' | V3 sensitivity to speech filters'); fig.supxlabel('Days relative to event'); fig.supylabel('V3 change vs pre-event'); fig.tight_layout(); fig.savefig(out/f'{event}_filters.png',dpi=150); plt.close(fig)
    print('Saved:',out.resolve())
if __name__=='__main__': main()