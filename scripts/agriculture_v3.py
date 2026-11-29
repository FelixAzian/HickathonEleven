import argparse
import re
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Memes expressions que agriculture_v3.py, pour conserver la comparabilite.
AGRI = re.compile(r'\b(?:agricultur\w*|agricol\w*|agriculteur\w*|paysan\w*|éleveur\w*|élevage\w*|viticulteur\w*|viticol\w*|céréalier\w*|maraîcher\w*|fnsea|confédération paysanne|coordination rurale|exploitation\s+agricole)\b', re.I)
PROC = re.compile(r'avis (?:du|de la)|la parole est|défendu|^(?:très )?favorable|défavorable|adopté|retiré|amendement n|séance est (?:suspendue|levée|reprise)|explication de vote', re.I)
ERAS = ['2010-2019','2020-2022','2023-2026']
AI_DATE = pd.Timestamp('2022-11-30')

def load(a):
    m=joblib.load(a.model); base=m['base_model']; b=list(base['features']); new=list(m['new_features']); features=list(m['features']); fit=m['models']['scores_0.95']
    if features != b+new: raise ValueError('Ordre inattendu des features V3')
    cols=list(dict.fromkeys(['date','source','clean_text']+features))
    missing=set(cols)-set(pd.read_csv(a.data,nrows=0).columns)
    if missing: raise ValueError(f'Colonnes manquantes: {sorted(missing)}')
    w=np.asarray(fit['weights'],float); parts=[]; counts=[]
    for i,d in enumerate(pd.read_csv(a.data,usecols=cols,dtype={'date':str},chunksize=a.chunk_size,low_memory=False)):
        d=d[d.source.eq('senat')].copy()
        d['date']=pd.to_datetime(d.date,format='mixed',errors='coerce',utc=True).dt.tz_localize(None).dt.normalize()
        d=d[d.date.between('2010-01-01','2026-12-31')].copy()
        if d.empty: continue
        text=d.clean_text.fillna('').astype(str); n=text.str.split().str.len()
        agri=text.str.contains(AGRI); quality=text.str.strip().ne('') & ~(text.str.contains(PROC)&(n<30)) & (n>=a.min_words)
        d[features]=d[features].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
        valid=d[b].notna().all(axis=1)
        counts.append(pd.DataFrame({'year':d.date.dt.year,'raw':1,'quality':quality.astype(int),'quality_agri':(quality&agri).astype(int),'scoreable_quality':(quality&valid).astype(int)}).groupby('year').sum())
        d=d[quality&valid].copy()
        if d.empty: continue
        xb=base['scaler'].transform(d[b]); xn=((d[new].fillna(m['median'])-m['mean'])/m['std']).to_numpy()
        score=(np.column_stack([xb,xn])@w-fit['mean'])/fit['std']
        parts.append(pd.DataFrame({'date':d.date,'score':score,'agriculture':agri.loc[d.index],'n_words':n.loc[d.index]}))
        if i%10==0: print(f'Bloc {i}: {sum(map(len,parts)):,} discours retenus',flush=True)
    if not parts: raise ValueError('Aucun discours valide')
    return pd.concat(parts,ignore_index=True).replace([np.inf,-np.inf],np.nan).dropna(subset=['score']),pd.concat(counts).groupby(level=0).sum(),pd.Timestamp(m['cutoff'])

def stats(g,threshold):
    s=g.score; q=s.quantile([.05,.25,.5,.75,.95])
    return dict(n=len(g),days=g.date.nunique(),mean=s.mean(),sd=s.std(),variance=s.var(),q05=q.loc[.05],q25=q.loc[.25],median=q.loc[.5],q75=q.loc[.75],q95=q.loc[.95],high_share=(s>threshold).mean() if len(s) else np.nan,mean_words=g.n_words.mean())

def aggregate(d,key,threshold,min_n,min_days):
    rows=[]
    for period,g in d.groupby(key):
        for pop,h in [('global',g),('agriculture',g[g.agriculture]),('other',g[~g.agriculture])]:
            r=stats(h,threshold); r.update(period=period,population=pop,agri_share=g.agriculture.mean(),valid=r['n']>=min_n and r['days']>=min_days); rows.append(r)
    return pd.DataFrame(rows)

def annual_confidence_intervals(d, n_boot=2000, min_days=10, seed=42):
    """Pointwise 95% percentile bootstrap, resampling parliamentary dates.

    All speeches from a sampled date are retained together. Repeated dates
    contribute repeatedly. Each statistic remains speech-weighted.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for year, g in d.groupby('year'):
        for pop, h in [('global', g), ('agriculture', g[g.agriculture]),
                       ('other', g[~g.agriculture])]:
            row = dict(period=year, population=pop, mean_ci_low=np.nan,
                       mean_ci_high=np.nan, sd_ci_low=np.nan, sd_ci_high=np.nan)
            if h.date.nunique() >= min_days and len(h) >= 2:
                # Center before computing sums of squares for numerical stability.
                center = h.score.mean()
                z = h.score - center
                daily = pd.DataFrame({'date': h.date, 'z': z, 'z2': z*z})
                daily = daily.groupby('date').agg(n=('z', 'size'),
                                                 s=('z', 'sum'), q=('z2', 'sum'))
                v = daily[['n', 's', 'q']].to_numpy(dtype=float)
                k = len(v)
                # Multinomial counts are equivalent to sampling k dates with replacement.
                multiplicities = rng.multinomial(k, np.full(k, 1/k), size=n_boot)
                n, total, squares = (multiplicities @ v).T
                mean = center + total/n
                sd = np.sqrt(np.maximum(squares-total**2/n, 0)/np.maximum(n-1, 1))
                sd[n <= 1] = np.nan
                row['mean_ci_low'], row['mean_ci_high'] = np.quantile(mean, [.025,.975])
                row['sd_ci_low'], row['sd_ci_high'] = np.nanquantile(sd, [.025,.975])
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='data/x_train_final.csv'); p.add_argument('--model',default='results/aligned_pca/aligned_models.joblib'); p.add_argument('--output',default='results/agriculture_longitudinal_v3'); p.add_argument('--min-words',type=int,default=20); p.add_argument('--min-month',type=int,default=10); p.add_argument('--min-year',type=int,default=30); p.add_argument('--min-days',type=int,default=2); p.add_argument('--chunk-size',type=int,default=20000); p.add_argument('--n-bootstrap',type=int,default=2000); p.add_argument('--min-ci-days',type=int,default=10); p.add_argument('--seed',type=int,default=42); a=p.parse_args()
    if min(a.min_month,a.min_year,a.min_days,a.chunk_size)<1 or a.min_words<0: p.error('Parametres invalides')
    if a.n_bootstrap<100 or a.min_ci_days<2: p.error('Use at least 100 bootstrap replicates and 2 distinct days')
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    d,counts,cutoff=load(a); d['year']=d.date.dt.year; d['month']=d.date.dt.to_period('M'); d['era']=np.select([d.year<=2019,d.year<=2022],ERAS[:2],default=ERAS[2]); d['after_fit']=d.date>=cutoff
    ref=d[d.agriculture & (d.year<=2019)].score
    if ref.empty: raise ValueError('Aucun discours agricole de reference 2010-2019')
    threshold=ref.quantile(.95)
    annual=aggregate(d,'year',threshold,a.min_year,a.min_days); monthly=aggregate(d,'month',threshold,a.min_month,a.min_days); eras=aggregate(d,'era',threshold,a.min_year,a.min_days)
    annual=annual.merge(annual_confidence_intervals(d,a.n_bootstrap,a.min_ci_days,a.seed),on=['period','population'],validate='one_to_one')
    annual['incomplete_boundary_year']=annual.period.eq(d.date.min().year) | annual.period.eq(d.date.max().year)
    annual.to_csv(out/'annual.csv',index=False); monthly.to_csv(out/'monthly.csv',index=False); eras.to_csv(out/'eras_pooled.csv',index=False); counts.to_csv(out/'retention.csv'); d.to_csv(out/'scored_senat.csv',index=False)
    # Comparaison des mois calendaires communs (janvier-mai par ex. si 2026 est incomplet).
    # Exclut les mois de debut/fin potentiellement tronques et exige un mois valide par ere.
    m=monthly[monthly.valid].copy(); m['date']=pd.PeriodIndex(m.period,freq='M').to_timestamp(); m=m[(m.date>d.date.min().to_period('M').start_time)&(m.date<d.date.max().to_period('M').start_time)].copy(); m['year']=m.date.dt.year; m['calendar_month']=m.date.dt.month; m['era']=np.select([m.year<=2019,m.year<=2022],ERAS[:2],default=ERAS[2]); rows=[]
    for pop,g in m.groupby('population'):
        for metric in ['mean','sd','high_share','median']:
            wide=g.groupby(['calendar_month','era'])[metric].mean().unstack().reindex(columns=ERAS).dropna();
            if wide.empty: continue
            for era in ERAS: rows.append(dict(population=pop,metric=metric,era=era,value=wide[era].mean(),delta_vs_pre=wide[era].mean()-wide[ERAS[0]].mean(),common_months=','.join(map(str,wide.index))))
    pd.DataFrame(rows,columns=['population','metric','era','value','delta_vs_pre','common_months']).to_csv(out/'season_matched_eras.csv',index=False)
    # Sensibilite hors periode d'apprentissage (reference pre-LLM reduite).
    aggregate(d[d.after_fit],'era',threshold,a.min_year,a.min_days).to_csv(out/'eras_after_model_cutoff.csv',index=False)
    for metric,label in [('mean','Mean V3 score'),('sd','V3 standard deviation'),('high_share','Share above agricultural reference P95'),('median','Median V3 score')]:
        fig,ax=plt.subplots(figsize=(11,4.8))
        for pop, name, color in [('agriculture','Agriculture','tab:blue'),('other','Other speeches','tab:orange'),('global','All speeches','tab:green')]:
            g=annual[annual.population.eq(pop)].set_index('period').reindex(range(2010,2027))
            valid=g.valid.fillna(False).astype(bool)
            x=g.index.to_numpy(dtype=float); y=g[metric].where(valid).to_numpy(dtype=float)
            ax.plot(x,y,color=color,lw=1.8,label=name)
            if metric in ('mean','sd'):
                lo=g[f'{metric}_ci_low'].where(valid).to_numpy(dtype=float)
                hi=g[f'{metric}_ci_high'].where(valid).to_numpy(dtype=float)
                ok=np.isfinite(y)&np.isfinite(lo)&np.isfinite(hi)
                ax.fill_between(x,lo,hi,where=ok,color=color,alpha=.16)
                # Error bars also show isolated valid years, where a ribbon cannot be drawn.
                ax.vlines(x[ok],lo[ok],hi[ok],color=color,alpha=.65,lw=1)
                ax.scatter(x[ok],y[ok],color=color,s=12,zorder=3)
                ax.scatter(x[np.isfinite(y)&~ok],y[np.isfinite(y)&~ok],facecolors='none',edgecolors=color,s=24,zorder=3)
            else:
                ax.scatter(x[np.isfinite(y)],y[np.isfinite(y)],color=color,s=18)
        ax.axvspan(2020,2022.99,alpha=.09)
        ax.axvline(2022+11/12,color='black',ls='--',label='Public release of ChatGPT (late 2022)')
        ax.set(xlabel='Year (2026 partial)',ylabel=label,title=f'French Senate - {label}')
        ax.grid(alpha=.2); ax.legend()
        if metric in ('mean','sd'):
            fig.text(.5,.015,f'Pointwise 95% day-cluster bootstrap CIs ({a.n_bootstrap:,} replicates); open markers: fewer than {a.min_ci_days} active days.',ha='center',fontsize=8)
            fig.tight_layout(rect=(0,.045,1,1))
        else: fig.tight_layout()
        fig.savefig(out/f'annual_{metric}.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,5)); g=monthly[monthly.population.eq('agriculture')].set_index('period').reindex(pd.period_range('2010-01','2026-12',freq='M')); x=g.index.to_timestamp(); y=g['mean'].where(g.valid.fillna(False)); ax.plot(x,y,alpha=.5,label='Mois valides'); ax.plot(x,y.rolling(12,min_periods=6).mean().where(y.notna()),lw=2,label='Moyenne mobile 12 mois (>=6 valides)'); ax.axvline(AI_DATE,color='black',ls='--'); ax.set(ylabel='V3 moyen',title='Discours agricoles au Senat'); ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(out/'monthly_mean.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5)); g=annual[annual.population.eq('agriculture')]; ax.bar(g.period,g.n,label='Discours agricoles'); ax.set(ylabel='Effectif',xlabel='Annee'); ax2=ax.twinx(); ax2.plot(g.period,100*g.agri_share,color='black',marker='o',label='Part agricole'); ax2.set_ylabel('Part agricole (%)'); ax.set_title('Couverture et place de l’agriculture (2026 partielle)'); fig.tight_layout(); fig.savefig(out/'coverage.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5)); samples=[d.loc[d.agriculture&d.era.eq(e),'score'].to_numpy() for e in ERAS]; ax.boxplot(samples,label=ERAS,showfliers=False); ax.axhline(threshold,ls='--',color='gray',label='P95 reference agricole'); ax.set(ylabel='V3',title='Distribution des discours agricoles par periode'); ax.legend(); fig.tight_layout(); fig.savefig(out/'era_distributions.png',dpi=150); plt.close(fig)
    (out/'metadata.txt').write_text(f'Couverture: {d.date.min()} -> {d.date.max()}\nCutoff V3: {cutoff}\nP95 agricole 2010-2019: {threshold}\nN reference: {len(ref)}\nSeuils: {vars(a)}\nComparaison descriptive, pas identification causale.\n',encoding='utf-8')
    print(eras[eras.population.eq('agriculture')].to_string(index=False)); print('Resultats:',out.resolve())

if __name__=='__main__': main()
