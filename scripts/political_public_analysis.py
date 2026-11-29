import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COUNTRIES = ['France', 'UK', 'USA']
SOURCES = {'assemblee':'France','senat':'France','uk_commons':'UK','us_congress':'USA'}
COLORS = {'France':'tab:blue','UK':'tab:orange','USA':'tab:green','assemblee':'tab:blue','senat':'tab:red','France_fixed':'tab:purple'}


def read(path, cols=None):
    p = Path(path)
    if p.suffix.lower() in ('.xlsx','.xls'):
        return pd.read_excel(p, usecols=cols)
    return pd.read_csv(p, usecols=cols, low_memory=False)


def dates(s):
    return pd.to_datetime(s, errors='coerce').dt.normalize()


def country(s):
    mapping = {'fr':'France','france':'France','fra':'France','uk':'UK','gb':'UK','gbr':'UK','united kingdom':'UK','royaume-uni':'UK','us':'USA','usa':'USA','united states':'USA','united states of america':'USA','états-unis':'USA','etats-unis':'USA'}
    return s.astype(str).str.strip().str.lower().map(mapping)


def load_parliament(path, score):
    d=read(path,['date','source',score]).rename(columns={score:'score'})
    d['source']=d.source.astype(str).str.strip().str.lower()
    d['country']=d.source.map(SOURCES)
    d['date']=dates(d.date)
    d['score']=pd.to_numeric(d.score,errors='coerce').replace([np.inf,-np.inf],np.nan)
    n=len(d); d=d.dropna(subset=['date','country','score']).copy()
    print(f'Parliament: {len(d)}/{n} valid speeches',flush=True)
    if d.empty: raise ValueError('No valid parliamentary speeches')
    d['weight']=1.
    return d

def load_public(path, score, weight):
    d=read(path,['date','country',score]+([weight] if weight else [])).rename(columns={score:'score'})
    d['country']=country(d.country); d['date']=dates(d.date)
    d['score']=pd.to_numeric(d.score,errors='coerce').replace([np.inf,-np.inf],np.nan)
    d['weight']=pd.to_numeric(d[weight],errors='coerce') if weight else 1.
    n=len(d); d=d.dropna(subset=['country','date','score','weight']); d=d[np.isfinite(d.weight)&(d.weight>0)].copy()
    print(f'Public: {len(d)}/{n} valid rows; count is rows, not respondents',flush=True)
    if d.empty: raise ValueError('No valid public scores')
    return d


def load_events(path, before, after, bin_days):
    d=read(path)
    if not {'event','start_date'}.issubset(d): raise ValueError('Events need event,start_date; optional end_date,country,before_days,after_days,bin_days')
    d['start_date']=dates(d.start_date)
    d['end_date']=dates(d.end_date) if 'end_date' in d else d.start_date
    d['end_date']=d.end_date.fillna(d.start_date)
    raw=d['country'].fillna('ALL').astype(str) if 'country' in d else pd.Series('ALL',index=d.index)
    d['country']=country(raw).where(~raw.str.strip().str.upper().isin(['ALL','GLOBAL','INTERNATIONAL']),'ALL')
    for key,default in [('before_days',before),('after_days',after),('bin_days',bin_days)]:
        d[key]=pd.to_numeric(d[key],errors='coerce').fillna(default) if key in d else default
        if (d[key]<1).any() or (d[key]%1!=0).any(): raise ValueError(f'Invalid {key}')
        d[key]=d[key].astype(int)
    if d[['event','start_date','end_date','country']].isna().any().any() or (d.end_date<d.start_date).any(): raise ValueError('Invalid event date/country/name')
    return d


def aggregate(d, group, min_n):
    d=d.copy(); d['weighted']=d.score*d.weight
    a=d.groupby(group,observed=True).agg(n=('score','size'),weight_sum=('weight','sum'),weighted=('weighted','sum'),n_dates=('date','nunique')).reset_index()
    a['mean']=a.weighted/a.weight_sum
    a.loc[a.n<min_n,'mean']=np.nan
    return a.drop(columns='weighted')


def monthly(p,u,args,out):
    tables=[]
    for d,kind,group,threshold in [(p,'parliament','country',args.min_parliament),(p,'institution','source',args.min_source),(u,'public','country',args.min_public)]:
        if d is None: continue
        d=d.assign(month=d.date.dt.to_period('M').dt.to_timestamp())
        a=aggregate(d,['month',group],threshold).rename(columns={group:'group'}); a['series']=kind; tables.append(a)
    a=pd.concat(tables,ignore_index=True); a.to_csv(out/'monthly_scores.csv',index=False)
    fig,ax=plt.subplots(3,1,figsize=(13,10),sharex=True)
    for axis,kind in zip(ax,['parliament','public','institution']):
        q=a[a.series.eq(kind)]
        if kind=='institution': q=q[q.group.isin(['assemblee','senat'])]
        for g,h in q.groupby('group'):
            y=h.set_index('month')['mean']; y=y.reindex(pd.date_range(y.index.min(),y.index.max(),freq='MS'))
            axis.plot(y.index,y,label=g,color=COLORS.get(g))
        axis.set_title(kind); axis.set_ylabel('Score'); axis.grid(alpha=.2)
        if not q.empty: axis.legend()
    fig.tight_layout(); fig.savefig(out/'monthly_overview.png',dpi=150); plt.close(fig)
    return a


def calendar_agreement(a,args,out):
    rows=[]; matched=[]
    for c in COUNTRIES:
        q=a[(a.group==c)&a.series.isin(['parliament','public'])].pivot(index='month',columns='series',values='mean')
        if not {'parliament','public'}.issubset(q): continue
        q=q.reindex(pd.date_range(q.index.min(),q.index.max(),freq='MS')); q.index.name='month'
        q['country']=c
        if args.common_scale: q['gap']=q.parliament-q.public
        matched.append(q.reset_index())
        for transform in ['levels','monthly_changes']:
            v=q[['parliament','public']].diff() if transform=='monthly_changes' else q[['parliament','public']]
            for lag in range(-args.max_lag,args.max_lag+1):
                # lag > 0: parliament at t compared to public at t+lag
                pair=pd.concat([v.parliament,v.public.shift(-lag)],axis=1).dropna()
                rows.append(dict(country=c,transform=transform,lag_months=lag,n=len(pair),pearson=pair.corr().iloc[0,1] if len(pair)>=args.min_pairs else np.nan,spearman=pair.corr(method='spearman').iloc[0,1] if len(pair)>=args.min_pairs else np.nan))
    pd.DataFrame(rows,columns=['country','transform','lag_months','n','pearson','spearman']).to_csv(out/'monthly_lag_correlations.csv',index=False)
    if matched:
        m=pd.concat(matched,ignore_index=True); m.to_csv(out/'monthly_matched.csv',index=False)
        fig,axes=plt.subplots(3,1,figsize=(13,9),sharex=True)
        for ax,c in zip(axes,COUNTRIES):
            q=m[m.country.eq(c)];
            # Native units on separate axes unless common scale explicitly confirmed.
            ax.plot(q.month,q.parliament,label='Parliament',color='tab:blue'); ax.set_ylabel('Parliament')
            ax2=ax if args.common_scale else ax.twinx(); ax2.plot(q.month,q.public,label='Public',color='tab:orange',ls='--')
            if not args.common_scale: ax2.set_ylabel('Public (own scale)')
            ax.set_title(c); ax.grid(alpha=.2)
            handles,labels=ax.get_legend_handles_labels()
            if ax2 is not ax: h,l=ax2.get_legend_handles_labels(); handles+=h; labels+=l
            ax.legend(handles,labels,loc='upper left')
        fig.tight_layout(); fig.savefig(out/'monthly_parliament_public.png',dpi=150); plt.close(fig)


def bins(e):
    start=e.start_date; stop=e.end_date+pd.Timedelta(days=1)
    pre0=start-pd.Timedelta(days=e.before_days); post1=stop+pd.Timedelta(days=e.after_days)
    pre=[start]; post=[stop]
    while pre[-1]>pre0: pre.append(max(pre0,pre[-1]-pd.Timedelta(days=e.bin_days)))
    while post[-1]<post1: post.append(min(post1,post[-1]+pd.Timedelta(days=e.bin_days)))
    pre=pre[::-1]; edges=pre+post
    meta=[]
    for i,(l,r) in enumerate(zip(edges[:-1],edges[1:])):
        phase='pre' if r<=start else 'post' if l>=stop else 'during'
        meta.append(dict(bin=i,left=l,right_exclusive=r,phase=phase,relative_day=((l-start).total_seconds()+(r-start).total_seconds())/172800))
    return edges,pd.DataFrame(meta)

def event_data(p,u,e,args):
    edges,meta=bins(e); tables=[]
    for d,kind,group,threshold in [(p,'parliament','country',args.min_parliament),(p,'institution','source',args.min_source),(u,'public','country',args.min_public)]:
        if d is None: continue
        q=d[(d.date>=edges[0])&(d.date<edges[-1])].copy()
        q['bin']=pd.cut(q.date,edges,right=False,labels=False)
        a=aggregate(q,['bin',group],threshold).rename(columns={group:'group'}); a['series']=kind
        # Explicit missing bins: never interpolate or silently turn absence into zero.
        groups=list(SOURCES) if kind=='institution' else COUNTRIES
        a=a.set_index(['bin','group']).reindex(pd.MultiIndex.from_product([meta.bin,groups],names=['bin','group'])).reset_index()
        a['series']=kind; a[['n','n_dates','weight_sum']]=a[['n','n_dates','weight_sum']].fillna(0); tables.append(a)
    a=pd.concat(tables,ignore_index=True).merge(meta,on='bin')
    # France fixed composition: both chambers must be observed in each bin.
    q=a[(a.series=='institution')&a.group.isin(['assemblee','senat'])]
    counts=q[q.phase=='pre'].groupby('group').n.sum().reindex(['assemblee','senat'],fill_value=0)
    if (counts>0).all():
        w=counts/counts.sum(); wide=q.pivot(index='bin',columns='group',values='mean').reindex(columns=w.index)
        fixed=wide.mul(w,axis=1).sum(axis=1,min_count=2)
        n=q.groupby('bin').n.sum(); fixed=fixed.where(n>=args.min_parliament)
        f=meta.copy(); f['mean']=f.bin.map(fixed); f['n']=f.bin.map(n); f['group']='France_fixed'; f['series']='parliament_fixed'; f['weight_sum']=np.nan; f['n_dates']=np.nan
        f['assembly_weight']=w['assemblee']; f['senate_weight']=w['senat']; a=pd.concat([a,f],ignore_index=True)
    # Matched pre bins for each country's public/parliament comparison; own baselines also exported.
    a['baseline']=np.nan; a['delta']=np.nan; a['n_pre_valid']=0; a['baseline_sd']=np.nan; a['relative_z']=np.nan
    for (_,g),h in a.groupby(['series','group']):
        pre=h[h.phase.eq('pre')]['mean'].dropna(); a.loc[h.index,'n_pre_valid']=len(pre)
        if len(pre)>=args.min_pre:
            mu=pre.mean(); sd=pre.std(ddof=1); a.loc[h.index,'baseline']=mu; a.loc[h.index,'delta']=h['mean']-mu
            if np.isfinite(sd) and sd>1e-12: a.loc[h.index,'baseline_sd']=sd; a.loc[h.index,'relative_z']=(h['mean']-mu)/sd
    a['matched_delta']=np.nan; a['matched_z']=np.nan
    for c in COUNTRIES:
        q=a[(a.group==c)&a.series.isin(['parliament','public'])]
        if set(q.series)!= {'parliament','public'}: continue
        w=q[q.phase.eq('pre')].pivot(index='bin',columns='series',values='mean').dropna()
        if len(w)<args.min_pre: continue
        for k in w.columns:
            h=q[q.series.eq(k)]; sd=w[k].std(ddof=1); a.loc[h.index,'matched_delta']=h['mean']-w[k].mean()
            if sd>1e-12: a.loc[h.index,'matched_z']=(h['mean']-w[k].mean())/sd
    # Common valid pre bins for the France observed/fixed and chamber comparisons.
    a['composition_delta']=np.nan
    q=a[((a.series=='parliament')&(a.group=='France'))|((a.series=='parliament_fixed')&(a.group=='France_fixed'))|((a.series=='institution')&a.group.isin(['assemblee','senat']))]
    w=q[q.phase.eq('pre')].pivot(index='bin',columns='group',values='mean').dropna()
    if len(w)>=args.min_pre:
        for g in w.columns:
            h=q[q.group.eq(g)]; a.loc[h.index,'composition_delta']=h['mean']-w[g].mean()
    a['event']=e.event; a['event_country']=e.country; a['start_date']=e.start_date; a['end_date']=e.end_date
    return a


def plot_lines(ax,q,col,group_col='group'):
    for g,h in q.groupby(group_col):
        h=h.sort_values('bin'); ax.plot(h.relative_day,h[col],marker='o',ms=3,label=g,color=COLORS.get(g))
    if not q.empty: ax.legend(fontsize=8)


def decorate(ax,e):
    ax.axvline(0,color='black',ls='--',lw=1); ax.axvspan(0,(e.end_date-e.start_date).days+1,color='grey',alpha=.15); ax.axhline(0,color='grey',lw=.6); ax.grid(alpha=.2); ax.set_xlabel('Days relative to event start')

def event_plots(a,e,out,idx,args,has_public):
    stem=f'{idx:03d}_'+re.sub(r'[^\w-]+','_',str(e.event))[:80]
    fig,axes=plt.subplots(2,2,figsize=(14,9),sharex=True)
    plot_lines(axes[0,0],a[a.series.eq('parliament')],'delta'); axes[0,0].set_title('Parliament: countries');
    plot_lines(axes[0,1],a[a.series.eq('public')],'delta'); axes[0,1].set_title('Public: countries' if has_public else 'Public scores not supplied');
    q=a[(a.series=='institution')&a.group.isin(['assemblee','senat'])]; plot_lines(axes[1,0],q,'delta'); axes[1,0].set_title('France: Assembly vs Senate');
    q=a[((a.series=='parliament')&(a.group=='France'))|a.series.eq('parliament_fixed')]; plot_lines(axes[1,1],q,'composition_delta'); axes[1,1].set_title('France: observed vs fixed mix (matched pre bins)');
    for ax in axes.flat: decorate(ax,e); ax.set_ylabel('Change vs pre-event mean (own scale)')
    fig.suptitle(f'{e.event} | {e.start_date.date()} to {e.end_date.date()} | {e.country}'); fig.tight_layout(); fig.savefig(out/f'{stem}_overview.png',dpi=150); plt.close(fig)
    if has_public:
        fig,axes=plt.subplots(3,2,figsize=(14,12),sharex=True)
        for i,c in enumerate(COUNTRIES):
            q=a[(a.group==c)&a.series.isin(['parliament','public'])]
            for j,col in enumerate(['matched_delta','matched_z']):
                ax=axes[i,j]; ax2=ax.twinx() if j==0 and not args.common_scale else ax
                for k,axis,color in [('parliament',ax,'tab:blue'),('public',ax2,'tab:orange')]:
                    h=q[q.series.eq(k)].sort_values('bin'); axis.plot(h.relative_day,h[col],marker='o',ms=3,label=k,color=color)
                ax.set_title(c+' | '+('native score changes' if j==0 else 'changes / pre-bin SD')); decorate(ax,e)
                ax.set_ylabel('Parliament' if ax2 is not ax else 'Relative change')
                if ax2 is not ax: ax2.set_ylabel('Public')
                h,l=ax.get_legend_handles_labels()
                if ax2 is not ax: h2,l2=ax2.get_legend_handles_labels(); h+=h2;l+=l2
                ax.legend(h,l,fontsize=8)
        fig.suptitle(str(e.event)+' | paired pre-event calendar bins'); fig.tight_layout(); fig.savefig(out/f'{stem}_public_parliament.png',dpi=150); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parliament',default='results/three_scores/scored_speeches.csv'); p.add_argument('--score',default='V3_original'); p.add_argument('--public'); p.add_argument('--public-score',default='score'); p.add_argument('--public-weight'); p.add_argument('--events'); p.add_argument('--output',default='results/political_public'); p.add_argument('--before-days',type=int,default=360); p.add_argument('--after-days',type=int,default=360); p.add_argument('--bin-days',type=int,default=90); p.add_argument('--min-parliament',type=int,default=100); p.add_argument('--min-source',type=int,default=20); p.add_argument('--min-public',type=int,default=1); p.add_argument('--min-pre',type=int,default=3); p.add_argument('--max-lag',type=int,default=6); p.add_argument('--min-pairs',type=int,default=12); p.add_argument('--common-scale',action='store_true',help='Only if public and parliament are demonstrably calibrated on the same scale and direction')
    args=p.parse_args()
    if min(args.before_days,args.after_days,args.bin_days,args.min_parliament,args.min_source,args.min_public,args.min_pre,args.min_pairs)<1 or args.max_lag<0: p.error('Invalid thresholds')
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    d=load_parliament(args.parliament,args.score); u=load_public(args.public,args.public_score,args.public_weight) if args.public else None
    a=monthly(d,u,args,out); calendar_agreement(a,args,out)
    if not args.events: print('No events supplied: monthly outputs only.'); return
    ev=load_events(args.events,args.before_days,args.after_days,args.bin_days); rows=[]
    for idx,e in enumerate(ev.itertuples(index=False),1):
        print(f'Event {idx}/{len(ev)}: {e.event}',flush=True); a=event_data(d,u,e,args); a['event_id']=idx; rows.append(a); event_plots(a,e,out,idx,args,u is not None)
    if rows:
        a=pd.concat(rows,ignore_index=True); a.to_csv(out/'event_bins.csv',index=False)
        # Equal-bin means; missing bins remain missing. Report coverage explicitly.
        phase=a.groupby(['event_id','event','series','group','phase'],dropna=False).agg(mean_delta=('delta','mean'),mean_matched_delta=('matched_delta','mean'),mean_composition_delta=('composition_delta','mean'),n_rows=('n','sum'),n_bins=('bin','size'),n_valid_bins=('mean','count'),n_delta_bins=('delta','count')).reset_index(); phase.to_csv(out/'event_phases.csv',index=False)
        if u is not None and args.common_scale:
            q=a[a.series.isin(['parliament','public'])].pivot(index=['event_id','event','group','bin','phase','relative_day'],columns='series',values='matched_delta').reset_index(); q['gap_change']=q['parliament']-q['public']; q.to_csv(out/'event_gap.csv',index=False)
    print('Saved:',out.resolve())

if __name__=='__main__': main()