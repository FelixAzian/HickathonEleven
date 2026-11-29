import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

EVENTS = [
 ('Lehman','2008-09-15','economie/emploi'),
 ('Dette_italienne','2011-11-12','finances publiques'),
 ('Retraites_France','2010-10-12','retraites/social'),
 ('Crise_migratoire_UE','2015-09-22','immigration/asile'),
 ('Brexit','2016-06-23','europe/souverainete'),
 ('COP21','2015-12-12','climat/energie'),
 ('Covid19','2020-03-11','sante/crise sanitaire'),
 ('Referendum_Italie','2016-12-04','institutions/democratie'),
 ('Crimee','2014-03-18','international/defense'),
 ('Cambridge_Analytica','2018-03-27','numerique/ia/info'),
 ('Dissolution','2024-06-09','institutions/democratie'),
]
COUNTRIES={'assemblee':'France','senat':'France','uk_commons':'UK','us_congress':'USA','italy':'Italy'}
COLORS={'France':'#2563eb','UK':'#d97706','Italy':'#15803d','USA':'#9333ea','assemblee':'#2563eb','senat':'#dc2626','France_fixe':'#111827'}

def dates(s):
    return pd.to_datetime(s, format='mixed', errors='coerce', utc=True).dt.tz_localize(None).dt.normalize()

def load_main(path):
    header=pd.read_csv(path,nrows=0).columns
    score=next((x for x in ['V3_original','scores_0.95'] if x in header),None)
    if score is None: raise ValueError('No V3_original or scores_0.95 column in '+str(path))
    d=pd.read_csv(path,usecols=['date','source',score],dtype={'date':str}).rename(columns={score:'score'})
    d['date']=dates(d.date); d['score']=pd.to_numeric(d.score,errors='coerce')
    d=d.replace([np.inf,-np.inf],np.nan).dropna(subset=['date','source','score'])
    d=d[d.source.isin(COUNTRIES)].copy(); return d

def load_italy(path, model, out, chunk_size):
    header=pd.read_csv(path,nrows=0).columns.tolist()
    if 'V3_original' in header or 'scores_0.95' in header:
        c='V3_original' if 'V3_original' in header else 'scores_0.95'
        d=pd.read_csv(path,usecols=['date',c],dtype={'date':str}).rename(columns={c:'score'})
        d['source']='italy'; d['date']=dates(d.date); d['score']=pd.to_numeric(d.score,errors='coerce')
        return d.replace([np.inf,-np.inf],np.nan).dropna(subset=['date','score'])
    m=joblib.load(model); base=m['base_model']; b=list(base['features']); new=list(m['new_features']); features=list(m['features']); fit=m['models']['scores_0.95']
    if features != b+new: raise ValueError('Unexpected saved feature order')
    missing=sorted(set(['date']+features)-set(header))
    if missing:
        (out/'italy_missing_features.txt').write_text('\n'.join(missing),encoding='utf-8')
        raise ValueError('Italian columns missing: '+', '.join(missing))
    w=np.asarray(fit['weights'],float); parts=[]; counts=[]
    for d in pd.read_csv(path,usecols=['date']+features,dtype={'date':str},chunksize=chunk_size,low_memory=False):
        d['date']=dates(d.date)
        for c in features: d[c]=pd.to_numeric(d[c],errors='coerce').replace([np.inf,-np.inf],np.nan)
        counts.append(d[features].isna().sum().rename('missing')); d=d.dropna(subset=['date']+b)
        if d.empty: continue
        xb=base['scaler'].transform(d[b]); xn=((d[new].fillna(m['median'])-m['mean'])/m['std']).to_numpy()
        x=np.column_stack([xb,xn]); s=(x@w-fit['mean'])/fit['std']
        parts.append(pd.DataFrame({'date':d.date.to_numpy(),'source':'italy','score':s}))
    if counts: pd.concat(counts,axis=1).sum(axis=1).rename('missing_count').to_csv(out/'italy_missing_values.csv')
    if not parts: raise ValueError('No Italian rows with complete baseline features')
    d=pd.concat(parts,ignore_index=True).replace([np.inf,-np.inf],np.nan).dropna(subset=['score'])
    d.to_csv(out/'italy_scored_v3.csv',index=False); return d

def bins(g, ks, min_n, min_days):
    r=g.groupby('bin').agg(n=('score','size'),days=('date','nunique'),mean=('score','mean')).reindex(ks)
    r[['n','days']]=r[['n','days']].fillna(0).astype(int)
    r['valid']=(r.n>=min_n)&(r.days>=min_days); r['mean']=r['mean'].where(r.valid)
    return r

def centered(r,min_pre):
    pre=r.loc[r.index<0,'mean'].dropna(); post=r.loc[r.index>=0,'mean'].dropna()
    r=r.copy(); r['baseline']=pre.mean() if len(pre)>=min_pre else np.nan
    r['delta']=r['mean']-r.baseline; r['usable']=len(pre)>=min_pre and len(post)>0
    return r


def event_analysis(d,event,date,theme,a,out,cutoff):
    t=pd.Timestamp(date); k=a.window//a.bin_days; ks=np.arange(-k,k); mid=(ks+.5)*a.bin_days
    g=d.loc[(d.date>=t-pd.Timedelta(days=a.window))&(d.date<t+pd.Timedelta(days=a.window))].copy()
    g['bin']=((g.date-t).dt.days//a.bin_days).astype(int)
    series={}
    for c in ['France','UK','Italy','USA']:
        series[c]=bins(g[g.country.eq(c)],ks,a.min_n,a.min_days)
    for s in ['assemblee','senat']:
        series[s]=bins(g[g.source.eq(s)],ks,a.min_source,a.min_days)
    # Fixed weights based on all pre-event speeches; never redistribute absent chamber weight.
    pre=g[(g.country=='France')&(g.bin<0)].source.value_counts().reindex(['assemblee','senat'],fill_value=0)
    fixed=series['France'].copy(); fixed['mean']=np.nan
    if (pre>0).all():
        p=pre/pre.sum(); fixed['mean']=(p['assemblee']*series['assemblee']['mean']+p['senat']*series['senat']['mean']).where(fixed.valid)
    fixed['valid']=fixed['mean'].notna(); series['France_fixe']=fixed
    series={s:centered(r,a.min_pre) for s,r in series.items()}
    rows=[]; summary=[]
    for s,r in series.items():
        q=r.reset_index().rename(columns={'index':'bin'}); q['event']=event; q['date']=date; q['theme']=theme; q['series']=s; q['mid_days']=mid; rows.append(q)
        before=r.loc[r.index<0]; after=r.loc[r.index>=0]; usable=bool(r.usable.iloc[0]); summary.append(dict(event=event,date=date,theme=theme,series=s,n_before=before.n.sum(),n_after=after.n.sum(),valid_pre=before.valid.sum(),valid_post=after.valid.sum(),usable=usable,delta_post=after.delta.mean() if usable else np.nan,delta_first_bin=after.delta.iloc[0] if usable else np.nan,model_fitted_before_window=(cutoff<=t-pd.Timedelta(days=a.window)) if cutoff is not None else None))
    fig,ax=plt.subplots(2,2,figsize=(14,9),sharex=True)
    for axis, names, col, title in [(ax[0,0],['France','UK','Italy','USA'],'delta','Pays : variation par rapport a avant'),(ax[0,1],['France','UK','Italy','USA'],'mean','Pays : score V3 brut'),(ax[1,0],['assemblee','senat','France','France_fixe'],'delta','France : chambres et composition fixe')]:
        for s in names:
            r=series[s]
            if not r.usable.iloc[0]: continue
            axis.plot(mid,r[col],marker='o',label=s,color=COLORS[s],linestyle='--' if s=='France_fixe' else '-')
        axis.set_title(title); axis.axvline(0,color='black',ls=':'); axis.grid(alpha=.2)
        if col=='delta': axis.axhline(0,color='grey',lw=.8)
        if axis.lines and any(not x.get_label().startswith('_') for x in axis.lines): axis.legend(fontsize=8)
        else: axis.text(.5,.5,'Pas de serie avant/apres exploitable',transform=axis.transAxes,ha='center')
    for s in ['France','UK','Italy','USA','assemblee','senat']:
        r=series[s]
        if r.n.sum(): ax[1,1].plot(mid,r.n,marker='o',label=s,color=COLORS[s],ls='--' if s in ['assemblee','senat'] else '-')
    ax[1,1].set(title='Effectifs par intervalle (tous discours)',yscale='symlog'); ax[1,1].axvline(0,color='black',ls=':'); ax[1,1].grid(alpha=.2)
    if ax[1,1].get_legend_handles_labels()[0]: ax[1,1].legend(fontsize=8)
    for axis in ax[1,:]: axis.set_xlabel('Jours relatifs a la date evenement')
    for axis in ax[0,:]: axis.set_ylabel('Score V3'); ax[1,0].set_ylabel('Variation V3')
    fig.suptitle(f'{event} | {date} | {theme} — analyse descriptive'); fig.tight_layout(); fig.savefig(out/f'{event}.png',dpi=150)
    if a.show: plt.show()
    plt.close(fig)
    return pd.concat(rows,ignore_index=True),pd.DataFrame(summary)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--scores',default='results/three_scores/scored_speeches.csv'); p.add_argument('--italy',default='data/x_Italia.csv'); p.add_argument('--model',default='results/aligned_pca/aligned_models.joblib'); p.add_argument('--output',default='results/event_study_v3'); p.add_argument('--window',type=int,default=180); p.add_argument('--bin-days',type=int,default=30); p.add_argument('--min-n',type=int,default=100); p.add_argument('--min-source',type=int,default=20); p.add_argument('--min-days',type=int,default=3); p.add_argument('--min-pre',type=int,default=3); p.add_argument('--chunk-size',type=int,default=20000); p.add_argument('--show',action='store_true'); a=p.parse_args()
    if min(a.window,a.bin_days,a.min_n,a.min_source,a.min_days,a.min_pre,a.chunk_size)<1 or a.window%a.bin_days or a.min_pre>a.window//a.bin_days: p.error('Positive parameters; window divisible by bin-days; min-pre <= window/bin-days')
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True); d=load_main(a.scores); cutoff=None
    if Path(a.model).exists(): cutoff=pd.Timestamp(joblib.load(a.model)['cutoff'])
    try:
        it=load_italy(a.italy,a.model,out,a.chunk_size); d=pd.concat([d[d.source!='italy'],it],ignore_index=True); print('Italy scored:',len(it),flush=True)
    except (ValueError,FileNotFoundError,KeyError) as e:
        print('WARNING: Italy not added:',e,flush=True)
        (out/'italy_warning.txt').write_text(str(e),encoding='utf-8')
    d['country']=d.source.map(COUNTRIES); d=d.dropna(subset=['country']); coverage=d.groupby('source').date.agg(['count','min','max']); print(coverage.to_string()); coverage.to_csv(out/'coverage.csv')
    rr=[]; ss=[]
    for event,date,theme in EVENTS:
        r,s=event_analysis(d,event,date,theme,a,out,cutoff); rr.append(r); ss.append(s); print(event,':',', '.join(s.loc[s.usable & s.series.isin(['France','UK','Italy','USA']),'series']) or 'none',flush=True)
    pd.concat(rr,ignore_index=True).to_csv(out/'event_bins.csv',index=False); summary=pd.concat(ss,ignore_index=True); summary.to_csv(out/'event_summary.csv',index=False)
    summary.pivot(index='event',columns='series',values='usable').to_csv(out/'feasibility.csv'); print('Saved:',out.resolve())

if __name__=='__main__': main()