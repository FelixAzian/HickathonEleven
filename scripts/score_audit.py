"""Sensitivity audit for the constrained political tension score."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
import joblib

FEATURES = ['nrc_V_mean','nrc_A_mean','nrc_D_mean',
            'ctx_negative_high_arousal_fraction','en_confrontation_density',
            'en_cooperation_density']
SIGNS = np.array([-1.,1.,0.,1.,1.,-1.])
COUNTRIES = {'assemblee':'France','senat':'France','uk_commons':'UK','us_congress':'USA'}
EVENTS = [('Brexit','2016-06-23'),('Trump_election','2016-11-08'),
          ('Gilets_jaunes','2018-11-17'),('Covid_confinement','2020-03-17'),
          ('Biden_election','2020-11-03'),('Reforme_retraites','2023-01-19'),
          ('Dissolution','2024-06-09'),('Crise_financiere','2008-09-15'),
          ('Invasion_Ukraine','2022-02-24')]
SCORES = ['original','winsorized','without_en','institution_z']
K = np.arange(-4,4)
MID = 3*K+1.5


def fit_direction(X):
    cov = np.cov(X, rowvar=False)
    bounds = [(0,1) if s>0 else (-1,0) if s<0 else (0,0) for s in SIGNS]
    rng = np.random.default_rng(42)
    starts = [SIGNS/np.linalg.norm(SIGNS)]
    starts += [np.eye(6)[j]*SIGNS[j] for j in np.flatnonzero(SIGNS)]
    for _ in range(50):
        w = rng.random(6)*SIGNS
        starts.append(w/np.linalg.norm(w))
    valid = []
    for w in starts:
        r = minimize(lambda v: -v@cov@v, w, jac=lambda v: -2*cov@v,
                     bounds=bounds, constraints={'type':'eq','fun':lambda v:v@v-1,
                     'jac':lambda v:2*v}, method='SLSQP',
                     options={'ftol':1e-10,'maxiter':1000})
        if r.success and abs(np.linalg.norm(r.x)-1)<1e-6 and np.all(r.x*SIGNS>=-1e-6):
            valid.append(r)
    if not valid: raise RuntimeError('No feasible constrained PCA')
    return min(valid,key=lambda r:r.fun).x


def standardize_score(x, ref):
    mu, sd = x[ref].mean(), x[ref].std()
    if not np.isfinite(sd) or sd<1e-12: raise ValueError('Constant reference score')
    return (x-mu)/sd


def load(path):
    required = ['date','source',*FEATURES]
    optional = ['id','nrc_word_coverage','log_n_words','log_n_tokens']
    reader = pd.read_csv if path.suffix.lower()=='.csv' else pd.read_excel
    header = reader(path,nrows=0).columns
    cols = required + [c for c in optional if c in header]
    df = reader(path,usecols=cols)
    df['date'] = pd.to_datetime(df.date,errors='coerce')
    df['country'] = df.source.map(COUNTRIES)
    # Language proxy only: language of institution, not language detection.
    df['language_proxy'] = np.where(df.country.eq('France'),'FR','EN')
    for c in FEATURES + [c for c in optional if c.startswith(('nrc_','log_')) and c in df]:
        df[c] = pd.to_numeric(df[c],errors='coerce').replace([np.inf,-np.inf],np.nan)
    n = len(df)
    df = df.dropna(subset=['date','country',*FEATURES]).copy().reset_index(drop=True)
    print(f'Retained {len(df)}/{n}',flush=True)
    return df


def audit_scores(df, ref, saved):
    raw = df[FEATURES]
    if saved is not None:
        scaler = saved['scaler']
        w = np.asarray(saved['weights']['constrained_pca'])
        if list(saved['features']) != FEATURES: raise ValueError('Feature order differs from saved model')
        X = scaler.transform(raw)
        norm = saved['normalization']['constrained_pca_score']
        df['original'] = (X@w-norm['mean'])/norm['std']
    else:
        scaler = StandardScaler().fit(raw.loc[ref]); X = scaler.transform(raw)
        w = fit_direction(X[ref]); df['original'] = standardize_score(X@w,ref)
    # Winsorization: all bounds, scaler and weights learned on reference only.
    lo, hi = raw.loc[ref].quantile(.01), raw.loc[ref].quantile(.99)
    clipped = raw.clip(lower=lo,upper=hi,axis=1)
    Xw = StandardScaler().fit(clipped.loc[ref]).transform(clipped)
    ww = fit_direction(Xw[ref])
    df['winsorized'] = standardize_score(Xw@ww,ref)
    # Ablation: freeze original direction, remove both en_ features; restandardize.
    wa = w.copy(); wa[4:] = 0
    df['without_en'] = standardize_score(X@wa,ref)
    # Sensitivity to institutional location/scale; not a language correction.
    stats = df.loc[ref].groupby('source').original.agg(['mean','std'])
    df['institution_z'] = (df.original-df.source.map(stats['mean']))/df.source.map(stats['std'].replace(0,np.nan))
    weights = pd.DataFrame({'feature':FEATURES,'original':w,'winsorized':ww,
                            'without_en':wa,'clip_low':lo.values,'clip_high':hi.values,
                            'reference_clipped_fraction':((raw.loc[ref]<lo)|(raw.loc[ref]>hi)).mean().values})
    return weights

def diagnostics(df, out):
    rows=[]; agreement=[]; tails=[]
    cols=FEATURES+SCORES+[c for c in ['nrc_word_coverage','log_n_words','log_n_tokens'] if c in df]
    val=df.loc[df.split.eq('validation')]
    for split, data in df.groupby('split'):
        for grouping in ['language_proxy','source']:
            for name,g in data.groupby(grouping):
                for col in cols:
                    x=g[col].dropna()
                    rows.append(dict(split=split,grouping=grouping,group=name,variable=col,n=len(x),
                        mean=x.mean(),std=x.std(),median=x.median(),p01=x.quantile(.01),p99=x.quantile(.99),
                        zero_fraction=x.eq(0).mean()))
                for score in SCORES:
                    x=g[score].dropna(); tails.append(dict(split=split,grouping=grouping,group=name,score=score,
                        n=len(x),abs_gt_5=x.abs().gt(5).mean(),abs_gt_10=x.abs().gt(10).mean()))
    for grouping in ['country','source']:
        for name,g in [('ALL',val),*val.groupby(grouping)]:
            for score in SCORES[1:]:
                agreement.append(dict(grouping=grouping,group=name,score=score,n=len(g),
                    spearman=g[['original',score]].corr(method='spearman').iloc[0,1]))
    pd.DataFrame(rows).to_csv(out/'lexicon_diagnostics.csv',index=False)
    pd.DataFrame(tails).to_csv(out/'extreme_rates.csv',index=False)
    pd.DataFrame(agreement).to_csv(out/'agreement.csv',index=False)
    # Keep identifiers to retrieve exact texts from the original dataset.
    ix=df.original.abs().nlargest(100).index
    df.loc[ix].to_csv(out/'extreme_speeches.csv',index=False)
    print(pd.DataFrame(agreement).query("grouping=='country'").to_string(index=False),flush=True)


def event_audit(df,out,min_n):
    results=[]; shares=[]
    for event,date in EVENTS:
        date=pd.Timestamp(date)
        bounds=[date+pd.DateOffset(months=int(k)) for k in range(-12,13,3)]
        d=df.loc[df.date.ge(bounds[0])&df.date.lt(bounds[-1])].copy()
        d['quarter']=pd.cut(d.date,bounds,labels=K,right=False).astype(int)
        for country,g in d.groupby('country'):
            sources=list(COUNTRIES.keys()); sources=[s for s in sources if COUNTRIES[s]==country]
            for score in SCORES:
                h=g.dropna(subset=[score]); pre=h.loc[h.quarter<0]
                counts=pre.source.value_counts().reindex(sources,fill_value=0)
                if counts.sum()==0: continue
                weights=counts/counts.sum(); active=weights[weights>0].index
                # Observed and fixed composition on SAME source set; no substitution for missing institutions.
                h=h[h.source.isin(active)]
                a=h.groupby(['quarter','source'])[score].agg(['mean','size'])
                vals=[]
                for k in K:
                    q=h[h.quarter.eq(k)]; n=len(q)
                    ns=q.source.value_counts().reindex(active,fill_value=0)
                    m=q.groupby('source')[score].mean().reindex(active)
                    fixed=float((m*weights.loc[active]).sum()) if (ns>=min_n).all() else np.nan
                    observed=q[score].mean() if n>=min_n else np.nan
                    vals.append(dict(event=event,country=country,quarter=k,score=score,n=n,
                                     observed=observed,fixed=fixed))
                    if score=='original':
                        for s in active:
                            shares.append(dict(event=event,country=country,quarter=k,source=s,n=int(ns[s]),
                                observed_share=ns[s]/n if n else np.nan,reference_share=weights[s]))
                v=pd.DataFrame(vals)
                # Same pre quarters for both curves to isolate composition effect.
                common=v.quarter.lt(0)&v.observed.notna()&v.fixed.notna()
                for col in ['observed','fixed']:
                    v[col+'_delta']=v[col]-v.loc[common,col].mean()
                results.append(v)
    if not results: raise ValueError('No event coverage')
    r=pd.concat(results,ignore_index=True); r.to_csv(out/'event_sensitivity.csv',index=False)
    pd.DataFrame(shares).to_csv(out/'institution_shares.csv',index=False)
    for event,e in r.groupby('event'):
        fig,axes=plt.subplots(2,3,figsize=(15,8),sharex=True)
        for j,country in enumerate(['France','UK','USA']):
            g=e[e.country.eq(country)]
            ax=axes[0,j]; bx=axes[1,j]
            for score in SCORES:
                h=g[g.score.eq(score)].set_index('quarter').reindex(K)
                ax.plot(MID,h.observed_delta,'o-',label=score)
            h=g[g.score.eq('original')].set_index('quarter').reindex(K)
            bx.plot(MID,h.observed_delta,'o-',label='Observed mix')
            bx.plot(MID,h.fixed_delta,'s--',label='Fixed mix')
            for a in [ax,bx]:
                a.axvline(0,color='grey',ls='--'); a.axhline(0,color='grey',lw=.8)
                a.set_xticks(np.arange(-12,13,3)); a.grid(alpha=.2); a.legend(fontsize=8)
            ax.set_title(country+' — score sensitivity'); bx.set_title(country+' — composition')
            bx.set_xlabel('Months relative to event')
        axes[0,0].set_ylabel('Change vs pre-event mean'); axes[1,0].set_ylabel('Change vs pre-event mean')
        fig.suptitle(event+' | descriptive sensitivity audit'); fig.tight_layout()
        fig.savefig(out/f'{event}_audit.png',dpi=150); plt.close(fig)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='data/x_train_final.csv')
    p.add_argument('--model',default=None,help='Trusted local constrained score_model.joblib')
    p.add_argument('--cutoff',default=None); p.add_argument('--output',default='results/score_audit')
    p.add_argument('--min-n',type=int,default=5); args=p.parse_args()
    if args.min_n<1: p.error('--min-n must be positive')
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    df=load(Path(args.data)); saved=joblib.load(args.model) if args.model else None
    if saved is not None:
        cutoff=pd.Timestamp(saved['cutoff'])
        if args.cutoff and pd.Timestamp(args.cutoff)!=cutoff: p.error('cutoff differs from saved model')
    else: cutoff=pd.Timestamp(args.cutoff) if args.cutoff else df.date.quantile(.7)
    ref=df.date.lt(cutoff).to_numpy()
    if ref.sum()<20 or (~ref).sum()<20: raise ValueError('Insufficient reference or validation data')
    df['split']=np.where(ref,'reference','validation')
    print('Reference cutoff:',cutoff,flush=True)
    weights=audit_scores(df,ref,saved); weights.to_csv(out/'audit_weights.csv',index=False)
    diagnostics(df,out); event_audit(df,out,args.min_n)
    df.to_csv(out/'audited_speeches.csv',index=False)
    print('Saved:',out.resolve(),flush=True)

if __name__=='__main__': main()