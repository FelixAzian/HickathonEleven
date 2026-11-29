"""Exploratory aligned PCA, with frozen baseline and temporal validation."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy.optimize import minimize
from scipy.stats import spearmanr
import matplotlib.pyplot as plt

COUNTRIES = {'assemblee':'France','senat':'France','uk_commons':'UK','us_congress':'USA'}
TAUS = [0,.3,.5,.7,.8,.9,.95,1]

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

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='data/x_train_final.csv')
    p.add_argument('--model',default='results/scores_constrained/score_model.joblib')
    p.add_argument('--output',default='results/aligned_pca')
    p.add_argument('--max-missing',type=float,default=.05)
    p.add_argument('--features',nargs='+',help='Optional explicit candidate column names')
    p.add_argument('--no-show',action='store_true')
    args=p.parse_args()
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    m=joblib.load(args.model) # only load a trusted local model
    base=list(m['features']); wb=np.asarray(m['weights']['constrained_pca'],float)
    cutoff=pd.Timestamp(m['cutoff'])
    header=pd.read_csv(args.data,nrows=0).columns.tolist()
    extra=args.features or [c for c in header if c.startswith(('nrc_V_','nrc_A_','nrc_D_','ctx_','native_','en_'))]
    # Broad exploratory pool; no automatic semantic claim for any candidate.
    extra=[c for c in extra if c not in base and not any(k in c.lower() for k in ('coverage','hit_count','token_count','word_count','length','n_tokens','n_words'))]
    cols=list(dict.fromkeys(base+extra))
    missing=set(cols+['date','source'])-set(header)
    if missing: raise ValueError(f'Missing columns: {sorted(missing)}')
    d=pd.read_csv(args.data,usecols=['date','source']+cols,low_memory=False)
    d['date']=pd.to_datetime(d.date,errors='coerce',format='mixed')
    d['country']=d.source.map(COUNTRIES)
    d=d.dropna(subset=['date','country']).reset_index(drop=True)
    d['language']=np.where(d.country.eq('France'),'FR','EN')
    for c in cols: d[c]=pd.to_numeric(d[c],errors='coerce').replace([np.inf,-np.inf],np.nan)
    ref=d.date.lt(cutoff).to_numpy(); val=~ref
    if ref.sum()<20 or val.sum()<20: raise ValueError('Insufficient temporal split')
    # Preserve the frozen anchor exactly; exclude only incomplete baseline rows.
    d=d.dropna(subset=base).reset_index(drop=True)
    ref=d.date.lt(cutoff).to_numpy(); val=~ref
    if ref.sum()<20 or val.sum()<20: raise ValueError('Insufficient complete baseline rows')
    inventory=[]; kept=base.copy()
    for c in cols:
        s=d.loc[ref,c]; miss=s.isna().mean(); sd=s.std(ddof=0)
        keep=c in base or (miss<=args.max_missing and np.isfinite(sd) and sd>1e-12)
        if keep and c not in kept: kept.append(c)
        inventory.append(dict(feature=c,kept=keep,missing_ref=miss,missing_val=d.loc[val,c].isna().mean(),zero_ref=s.eq(0).mean(),std_ref=sd))
    pd.DataFrame(inventory).to_csv(out/'feature_inventory.csv',index=False)
    # Reference median imputation for new features only; parameters frozen.
    new=[c for c in kept if c not in base]
    Xb=m['scaler'].transform(d[base])
    med=d.loc[ref,new].median(); raw=d[new].fillna(med)
    mu=raw.loc[ref].mean(); sd=raw.loc[ref].std(ddof=0)
    X=np.column_stack([Xb,((raw-mu)/sd).to_numpy()])
    a=np.r_[wb,np.zeros(len(new))]; a/=np.linalg.norm(a)
    C=np.cov(X[ref],rowvar=False); Cv=np.cov(X[val],rowvar=False)
    norm=m['normalization']['constrained_pca_score']
    original=(Xb@wb-norm['mean'])/norm['std']
    result=d[['date','source','country','language']].copy()
    result['split']=np.where(ref,'reference','validation'); result['original']=original
    rows=[]; weights=[]; agreements=[]; fitted={}
    print(f'Reference: {ref.sum()} | Validation: {val.sum()} | Features: {len(kept)}',flush=True)
    for mode in ['weights','scores']:
        for tau in TAUS:
            name=f'{mode}_{tau:g}'
            w=fit_aligned(C,a,tau,mode)
            z=X@w; mean=z[ref].mean(); scale=z[ref].std()
            if scale<=1e-12: raise ValueError(f'Constant score: {name}')
            score=(z-mean)/scale; result[name]=score
            wr=fit_aligned(Cv,a,tau,mode)
            row=dict(model=name,mode=mode,tau=tau,variance_ref=w@C@w/np.trace(C),variance_val=w@Cv@w/np.trace(Cv),cosine=w@a,pearson_ref=np.corrcoef(score[ref],original[ref])[0,1],pearson_val=np.corrcoef(score[val],original[val])[0,1],spearman_val=corr(score[val],original[val]),direction_stability=w@wr,new_weight_mass=np.sum(w[len(base):]**2))
            rows.append(row); print(row,flush=True)
            weights.extend(dict(model=name,feature=c,weight=v) for c,v in zip(kept,w))
            for group in ['country','language']:
                for label in d[group].unique():
                    mask=val & d[group].eq(label).to_numpy()
                    agreements.append(dict(model=name,grouping=group,group=label,n=mask.sum(),spearman=corr(score[mask],original[mask])))
            fitted[name]={'weights':w,'mean':mean,'std':scale}
    summary=pd.DataFrame(rows); summary.to_csv(out/'summary.csv',index=False)
    pd.DataFrame(weights).to_csv(out/'weights.csv',index=False)
    pd.DataFrame(agreements).to_csv(out/'agreement_by_group.csv',index=False)
    result.to_csv(out/'scored_speeches.csv',index=False)
    pd.DataFrame(C,index=kept,columns=kept).to_csv(out/'covariance_ref.csv')
    joblib.dump(dict(base_model=m,features=kept,new_features=new,median=med,mean=mu,std=sd,models=fitted,cutoff=cutoff),out/'aligned_models.joblib')
    fig,ax=plt.subplots(2,2,figsize=(11,8))
    for mode,g in summary.groupby('mode'):
        for axis,col,title in zip(ax.ravel(),['variance_val','spearman_val','direction_stability','new_weight_mass'],['Validation variance fraction','Agreement with original (Spearman)','Temporal direction stability','Squared weight on new features']):
            axis.plot(g.tau,g[col],marker='o',label=mode); axis.set(title=title,xlabel='tau'); axis.grid(alpha=.25); axis.legend()
    fig.tight_layout(); fig.savefig(out/'diagnostics.png',dpi=160)
    if not args.no_show: plt.show()
    plt.close(fig)
    print('Saved:',out.resolve())

if __name__=='__main__': main()
