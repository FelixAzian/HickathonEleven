import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from scipy.optimize import minimize

COUNTRIES={'assemblee':'France','senat':'France','uk_commons':'UK','us_congress':'USA'}
EVENTS=[('Crise_financiere','2008-09-15',None),('Brexit','2016-06-23','UK'),('Trump_election','2016-11-08','USA'),('Gilets_jaunes','2018-11-17','France'),('Covid_confinement','2020-03-17',None),('Biden_election','2020-11-03','USA'),('Invasion_Ukraine','2022-02-24',None),('Reforme_retraites','2023-01-19','France'),('Dissolution','2024-06-09','France')]
MODELS=['V1','V2','V3']; TAU={'V2':.9,'V3':.95}
VARIANTS=['original','winsorized','winsor_refit','without_en','language_z','institution_z','native_weights','transfer_weights']
K=np.arange(-4,4); MID=3*K+1.5

def fit_aligned(C, a, tau, mode, seed=42):
    a = a / np.linalg.norm(a)
    if tau == 1:  # explicit frozen baseline, including in score mode
        return a.copy()
    v = C @ a
    va = float(a @ v)
    if va <= 1e-14:
        raise ValueError('Anchor has zero variance')
    def alignment(w):
        if mode == 'weights':
            return float(w @ a)
        return float(w @ v / np.sqrt(va * max(w @ C @ w, 1e-14)))
    def jac(w):
        if mode == 'weights': return a
        q = max(float(w @ C @ w), 1e-14)
        return (v - (w @ v) * (C @ w) / q) / np.sqrt(va*q)
    _, U = np.linalg.eigh(C)
    pc = U[:, -1]
    if alignment(pc) < 0: pc = -pc
    if alignment(pc) >= tau - 1e-9: return pc
    rng = np.random.default_rng(seed)
    starts = [a, pc]
    for _ in range(10):
        z = a + .5*rng.normal(size=len(a))/np.sqrt(len(a))
        starts.append(z/np.linalg.norm(z))
    candidates = [a]
    for start in starts:
        r = minimize(lambda w: -w@C@w, start, jac=lambda w: -2*C@w,
            method='SLSQP', constraints=[
                {'type':'eq','fun':lambda w:w@w-1,'jac':lambda w:2*w},
                {'type':'ineq','fun':lambda w:alignment(w)-tau,'jac':jac}],
            options={'maxiter':500,'ftol':1e-10})
        if r.success and abs(r.x@r.x-1)<1e-6 and alignment(r.x)>=tau-1e-6:
            candidates.append(r.x/np.linalg.norm(r.x))
    return max(candidates,key=lambda w:w@C@w)

def corr(a,b):
    if len(a)<3 or np.std(a)==0 or np.std(b)==0: return np.nan
    return float(spearmanr(a,b).statistic)


SIGNS=np.array([-1.,1.,0.,1.,1.,-1.])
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

def covariance(X,mask):
    return np.atleast_2d(np.cov(X[mask],rowvar=False))

def fit_all(C,a,b):
    # fit_direction from old audit accepts samples; here solve from covariance directly.
    cov=C[:b,:b]; bounds=[(-1,0) if s<0 else (0,1) if s>0 else (0,0) for s in SIGNS]
    rng=np.random.default_rng(42)
    starts=[SIGNS/np.linalg.norm(SIGNS)]+[np.eye(b)[j]*SIGNS[j] for j in np.flatnonzero(SIGNS)]
    for _ in range(20):
        x=rng.random(b)*SIGNS; starts.append(x/np.linalg.norm(x))
    candidates=[]
    for x in starts:
        r=minimize(lambda w:-w@cov@w,x,jac=lambda w:-2*cov@w,bounds=bounds,method='SLSQP',constraints={'type':'eq','fun':lambda w:w@w-1,'jac':lambda w:2*w},options={'ftol':1e-10,'maxiter':500})
        if r.success and abs(r.x@r.x-1)<1e-6: candidates.append(r.x)
    if not candidates: raise RuntimeError('No feasible V1 fit')
    w=max(candidates,key=lambda x:x@cov@x)
    # V2/V3 keep the frozen V1 anchor, as in the original aligned fit.
    return {'V1':np.r_[w,np.zeros(len(a)-b)],**{k:fit_aligned(C,a,t,'scores') for k,t in TAU.items()}}

def normalize(z,ref):
    mu=z[ref].mean(); sd=z[ref].std()
    return (z-mu)/sd if sd>1e-12 else np.full(len(z),np.nan)

def pearson(a,b):
    ok=np.isfinite(a)&np.isfinite(b)
    if ok.sum()<3 or np.std(a[ok])==0 or np.std(b[ok])==0: return np.nan
    return np.corrcoef(a[ok],b[ok])[0,1]

def rho(a,b):
    ok=np.isfinite(a)&np.isfinite(b)
    return corr(a[ok],b[ok])

def read_data(args,m):
    base=list(m['base_model']['features']); cols=list(m['features']); new=list(m['new_features'])
    if cols!=base+new or len(base)!=6: raise ValueError('Unexpected saved feature schema')
    header=pd.read_csv(args.data,nrows=0).columns
    optional=[x for x in ['id','nrc_word_coverage','log_n_words','log_n_tokens'] if x in header and x not in cols]
    d=pd.read_csv(args.data,usecols=['date','source']+cols+optional,low_memory=False)
    d['row_id']=np.arange(len(d)); d['date']=pd.to_datetime(d.date,errors='coerce',format='mixed'); d['country']=d.source.map(COUNTRIES)
    for c in cols: d[c]=pd.to_numeric(d[c],errors='coerce').replace([np.inf,-np.inf],np.nan)
    d=d.dropna(subset=['date','country']+base).reset_index(drop=True)
    d['language']=np.where(d.country.eq('France'),'FR','EN'); ref=d.date.lt(pd.Timestamp(m['cutoff'])).to_numpy()
    if min(ref.sum(),(~ref).sum())<20: raise ValueError('Insufficient reference/validation')
    return d,ref,base,new

def event_audit(d,out,min_n,min_source,min_pre,cutoff):
    rows=[]; shares=[]
    for event,date,target in EVENTS:
        t=pd.Timestamp(date); bounds=[t+pd.DateOffset(months=int(k)) for k in range(-12,13,3)]
        sub=d.loc[d.date.ge(bounds[0])&d.date.lt(bounds[-1])].copy()
        sub['quarter']=pd.cut(sub.date,bounds,labels=K,right=False).astype(int)
        for country in ['France','UK','USA']:
            h=sub[sub.country.eq(country)]; sources=[s for s,c in COUNTRIES.items() if c==country]
            counts=h[h.quarter.lt(0)].source.value_counts().reindex(sources,fill_value=0)
            # Require all known institutions in pre-window for fixed composition.
            mix=counts/counts.sum() if counts.sum() else counts.astype(float)*np.nan
            for k in K:
                ns=h[h.quarter.eq(k)].source.value_counts().reindex(sources,fill_value=0)
                for s in sources: shares.append(dict(event=event,country=country,quarter=k,source=s,n=ns[s],reference_share=mix[s],observed_share=ns[s]/ns.sum() if ns.sum() else np.nan))
            for model in MODELS:
                for variant in VARIANTS:
                    col=f'{model}_{variant}'; vals=[]
                    for k in K:
                        q=h[h.quarter.eq(k)].dropna(subset=[col]); ns=q.source.value_counts().reindex(sources,fill_value=0); n=len(q)
                        obs=q[col].mean() if n>=min_n else np.nan
                        fixed=np.nan
                        if n>=min_n and (counts>0).all() and (ns>=min_source).all():
                            fixed=float(q.groupby('source')[col].mean().reindex(sources)@mix)
                        vals.append(dict(event=event,country=country,target=target,model=model,variant=variant,quarter=k,n=n,observed=obs,fixed=fixed,trained_before_window=cutoff<=bounds[0]))
                    v=pd.DataFrame(vals); pre=v.quarter.lt(0)&v.observed.notna(); common=pre&v.fixed.notna()
                    v['observed_delta']=v.observed-v.loc[pre,'observed'].mean() if pre.sum()>=min_pre else np.nan
                    for field in ['observed','fixed']:
                        v[field+'_matched_delta']=v[field]-v.loc[common,field].mean() if common.sum()>=min_pre else np.nan
                    v['n_pre_observed']=pre.sum(); v['n_pre_fixed']=common.sum(); rows.append(v)
    r=pd.concat(rows,ignore_index=True); r.to_csv(out/'event_sensitivity.csv',index=False); pd.DataFrame(shares).to_csv(out/'institution_shares.csv',index=False)
    r[r.quarter.eq(0)].to_csv(out/'first_quarter.csv',index=False)
    for event,g in r.groupby('event'):
        fig,axes=plt.subplots(2,3,figsize=(15,8),sharex=True)
        for j,country in enumerate(['France','UK','USA']):
            for model in MODELS:
                h=g[(g.country==country)&(g.model==model)&(g.variant=='original')].set_index('quarter').reindex(K)
                axes[0,j].plot(MID,h.observed_delta,'o-',label=model)
                axes[1,j].plot(MID,h.fixed_matched_delta,'o-',label=model)
            h=g[(g.country==country)&(g.model=='V1')&(g.variant=='original')].set_index('quarter').reindex(K)
            axes[0,j].set_title(country+' — observed'); axes[1,j].set_title(country+' — fixed mix')
            for a in axes[:,j]:
                a.axvline(0,ls='--',color='grey'); a.axhline(0,lw=.8,color='grey'); a.grid(alpha=.2); a.legend(); a.set_xticks(MID)
            axes[1,j].set_xticklabels([str(int(x)) for x in 3*K],fontsize=8)
            axes[1,j].set_xlabel('Quarter start (months); n='+','.join(str(int(x)) if pd.notna(x) else '-' for x in h.n))
        axes[0,0].set_ylabel('Change vs pre-event mean'); axes[1,0].set_ylabel('Change vs matched pre-event mean'); fig.suptitle(event+' | descriptive comparison'); fig.tight_layout(); fig.savefig(out/f'{event}_comparison.png',dpi=140); plt.close(fig)
        # Same audit panel for each model, each country.
        fig,axes=plt.subplots(3,3,figsize=(16,11),sharex=True)
        for i,model in enumerate(MODELS):
            for j,country in enumerate(['France','UK','USA']):
                a=axes[i,j]; h=g[(g.country==country)&(g.model==model)]
                for variant in VARIANTS:
                    q=h[h.variant.eq(variant)].set_index('quarter').reindex(K); a.plot(MID,q.observed_delta,'o-',ms=3,label=variant)
                q=h[h.variant.eq('original')].set_index('quarter').reindex(K); a.plot(MID,q.fixed_matched_delta,'k--',label='fixed mix')
                a.axvline(0,ls='--',color='grey'); a.axhline(0,lw=.8,color='grey'); a.set_title(f'{model} — {country}'); a.grid(alpha=.2)
        handles,labels=axes[0,0].get_legend_handles_labels(); fig.legend(handles,labels,loc='lower center',ncol=5,fontsize=9); fig.suptitle(event+' | sensitivity'); fig.tight_layout(rect=(0,.06,1,.96)); fig.savefig(out/f'{event}_audit.png',dpi=140); plt.close(fig)
    return r

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='data/x_train_final.csv'); p.add_argument('--model',default='results/aligned_pca/aligned_models.joblib'); p.add_argument('--output',default='results/three_scores'); p.add_argument('--min-n',type=int,default=100); p.add_argument('--min-source',type=int,default=20); p.add_argument('--min-pre',type=int,default=3); args=p.parse_args()
    if min(args.min_n,args.min_source,args.min_pre)<1 or args.min_pre>4: p.error('Invalid thresholds')
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True); m=joblib.load(args.model); bm=m['base_model']; cutoff=pd.Timestamp(m['cutoff'])
    d,ref,base,new=read_data(args,m); val=~ref; cols=base+new; b=len(base); wb=np.asarray(bm['weights']['constrained_pca']); anchor=np.r_[wb,np.zeros(len(new))]; anchor/=np.linalg.norm(anchor)
    expected=['nrc_V_mean','nrc_A_mean','nrc_D_mean','ctx_negative_high_arousal_fraction','en_confrontation_density','en_cooperation_density']
    if base!=expected: raise ValueError('V1 feature order does not match expected signs')
    Xb=bm['scaler'].transform(d[base]); Xnew=((d[new].fillna(m['median'])-m['mean'])/m['std']).to_numpy(); X=np.column_stack([Xb,Xnew]); del Xb,Xnew
    C=covariance(X,ref); Cv=covariance(X,val)
    W={'V1':np.r_[wb,np.zeros(len(new))],**{k:np.asarray(m['models'][f'scores_{t:g}']['weights']) for k,t in TAU.items()}}
    norms={'V1':bm['normalization']['constrained_pca_score'],**{k:m['models'][f'scores_{t:g}'] for k,t in TAU.items()}}
    res=d[['row_id','date','source','country','language']+(['id'] if 'id' in d else [])].copy(); res['split']=np.where(ref,'reference','validation')
    weights=[]; summaries=[]; diag=[]; audit=[]; transfer=[]; tails=[]; extremes=[]
    def record_weights(model,variant,w):
        weights.extend(dict(model=model,variant=variant,feature=c,weight=x) for c,x in zip(cols,w))
    for k,w in W.items():
        n=norms[k]; res[k+'_original']=(X@w-n['mean'])/n['std']; record_weights(k,'original',w)
    # Feature-wise clipping, reference quantiles only. Frozen direction and refit variants.
    lo=np.quantile(X[ref],.01,axis=0); hi=np.quantile(X[ref],.99,axis=0)
    Xc=np.clip(X,lo,hi); cm=Xc[ref].mean(axis=0); cs=Xc[ref].std(axis=0); cs[cs<1e-12]=1
    Xc-=cm; Xc/=cs
    Cc=covariance(Xc,ref); Wc=fit_all(Cc,anchor,b)
    for k,w in W.items():
        # Frozen clipping in original feature scale: undo new scaling in linear projection.
        z=Xc@(cs*w)+cm@w; res[k+'_winsorized']=normalize(z,ref)
        res[k+'_winsor_refit']=normalize(Xc@Wc[k],ref); record_weights(k,'winsor_refit',Wc[k])
        wa=w.copy(); wa[np.array([c.startswith('en_') for c in cols])]=0; res[k+'_without_en']=normalize(X@wa,ref); record_weights(k,'without_en',wa)
    del Xc
    # Language-specific feature normalization, with frozen model weights.
    for k in MODELS:
        for variant in ['language_z','institution_z','native_weights','transfer_weights']: res[k+'_'+variant]=np.nan
    for lang in ['FR','EN']:
        mask=d.language.eq(lang).to_numpy(); train=mask&ref
        if train.sum()<20: continue
        mu=X[train].mean(axis=0); sd=X[train].std(axis=0); sd[sd<1e-12]=1
        xl=(X[mask]-mu)/sd
        for k,w in W.items():
            z=xl@w; local_ref=ref[mask]; scale=z[local_ref].std(); res.loc[mask,k+'_language_z']=(z-z[local_ref].mean())/scale if scale>1e-12 else np.nan
        del xl
    # Separate refits on each language in the SAME pooled feature coordinates.
    L={}
    for lang in ['FR','EN']:
        mask=ref&d.language.eq(lang).to_numpy()
        if mask.sum()>=20: L[lang]=fit_all(covariance(X,mask),anchor,b)
    if len(L)==2:
        for k in MODELS:
            for lang in ['FR','EN']:
                other='EN' if lang=='FR' else 'FR'; mask=d.language.eq(lang).to_numpy(); tr=ref[mask]; te=val[mask]
                native=L[lang][k]; foreign=L[other][k]; zn=X[mask]@native; zf=X[mask]@foreign
                # Both score variants use target-language reference location and scale.
                res.loc[mask,k+'_native_weights']=normalize(zn,tr); res.loc[mask,k+'_transfer_weights']=normalize(zf,tr)
                transfer.append(dict(model=k,target_language=lang,n_ref=tr.sum(),n_val=te.sum(),cosine_fr_en=float(native@foreign),spearman_native_transfer=rho(zn[te],zf[te]),pearson_native_transfer=pearson(zn[te],zf[te])))
                record_weights(k,'fit_'+lang,native)
    for k in MODELS:
        orig=res[k+'_original'].to_numpy(); stats=res.loc[ref].groupby('source')[k+'_original'].agg(['mean','std']); res[k+'_institution_z']=(orig-res.source.map(stats['mean']))/res.source.map(stats['std'].replace(0,np.nan))
    Wv=fit_all(Cv,anchor,b)
    for k,w in W.items():
        orig=res[k+'_original'].to_numpy(); summaries.append(dict(model=k,n_ref=ref.sum(),n_val=val.sum(),variance_ref=w@C@w/np.trace(C),variance_val=w@Cv@w/np.trace(Cv),spearman_vs_V1=rho(orig[val],res.loc[val,'V1_original'].to_numpy()),pearson_vs_V1=pearson(orig[val],res.loc[val,'V1_original'].to_numpy()),direction_stability=float(w@Wv[k]),new_weight_mass=float(np.sum(w[b:]**2))))
        for grouping in ['country','language','source']:
            for label in ['ALL',*sorted(res[grouping].unique())]:
                mask=val if label=='ALL' else val&res[grouping].eq(label).to_numpy()
                for variant in VARIANTS:
                    z=res[k+'_'+variant].to_numpy(); ok=mask&np.isfinite(orig)&np.isfinite(z)
                    audit.append(dict(model=k,grouping=grouping,group=label,variant=variant,n=ok.sum(),spearman=rho(orig[ok],z[ok]),pearson=pearson(orig[ok],z[ok])))
                    for split,sm in [('reference',ref),('validation',val)]:
                        mm=sm if label=='ALL' else sm&res[grouping].eq(label).to_numpy(); x=z[mm&np.isfinite(z)];
                        if len(x): tails.append(dict(model=k,variant=variant,split=split,grouping=grouping,group=label,n=len(x),mean=x.mean(),std=x.std(),abs_gt_5=np.mean(np.abs(x)>5),abs_gt_10=np.mean(np.abs(x)>10),max_abs=np.max(np.abs(x))))
        ix=np.argsort(np.abs(orig))[-100:][::-1]; ex=res.iloc[ix][['row_id','date','source','country',k+'_original']].copy(); ex['model']=k; ex=ex.rename(columns={k+'_original':'score'}); extremes.append(ex)
    # Feature distribution and quality diagnostics, no semantic equivalence claim.
    for grouping in ['language','source']:
        for label in sorted(d[grouping].unique()):
            for split,sm in [('reference',ref),('validation',val)]:
                mask=sm&d[grouping].eq(label).to_numpy()
                for c in cols+[x for x in ['nrc_word_coverage','log_n_words','log_n_tokens'] if x in d and x not in cols]:
                    s=pd.to_numeric(d.loc[mask,c],errors='coerce').replace([np.inf,-np.inf],np.nan); x=s.dropna()
                    if len(x): diag.append(dict(grouping=grouping,group=label,split=split,feature=c,n=len(x),missing_fraction=s.isna().mean(),zero_fraction=x.eq(0).mean(),mean=x.mean(),std=x.std(),median=x.median(),p01=x.quantile(.01),p99=x.quantile(.99)))
    for name,rows in [('summary',summaries),('weights',weights),('agreement',audit),('language_transfer',transfer),('extreme_rates',tails),('lexicon_diagnostics',diag)]: pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    pd.concat(extremes).to_csv(out/'extreme_speeches.csv',index=False); res.to_csv(out/'scored_speeches.csv',index=False)
    print(pd.DataFrame(summaries).to_string(index=False),flush=True); print(pd.DataFrame(transfer).to_string(index=False),flush=True)
    print('Event sensitivity...',flush=True); event_audit(res,out,args.min_n,args.min_source,args.min_pre,cutoff)
    print('Saved:',out.resolve(),flush=True)

if __name__=='__main__': main()

