import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import null_space


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='results/aligned_pca/aligned_models.joblib')
    p.add_argument('--covariance', default='results/aligned_pca/covariance_ref.csv')
    p.add_argument('--output', default='results/pca_visualization')
    p.add_argument('--top', type=int, default=15)
    a = p.parse_args()
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    m = joblib.load(a.model)  # trusted local file only
    names = list(m['features'])
    C = pd.read_csv(a.covariance, index_col=0).loc[names, names].to_numpy(float)
    C = (C + C.T) / 2
    w = np.asarray(m['models']['scores_0.95']['weights'], float)
    w = w / np.linalg.norm(w)
    vals, vecs = np.linalg.eigh(C)
    pc = vecs[:, -2:][:, ::-1]
    # Maximize variance subject to uncorrelated scores with V3.
    Q = null_space((C @ w)[None, :])
    _, U = np.linalg.eigh(Q.T @ C @ Q)
    u = Q @ U[:, -1]
    # This is not generally the ordinary PC2.
    def correlations(A):
        variance = np.diag(A.T @ C @ A)
        denom = np.sqrt(np.outer(np.diag(C), variance))
        return np.divide(C @ A, denom, out=np.zeros_like(denom), where=denom>0)
    A = np.column_stack([w, u]); r = correlations(A); r_pc = correlations(pc)
    tab = pd.DataFrame({'feature': names, 'V3_weight': w, 'corr_V3': r[:,0], 'corr_complement': r[:,1], 'corr_PC1': r_pc[:,0], 'corr_PC2': r_pc[:,1]})
    tab.to_csv(out/'correlations.csv', index=False)
    def circle(ax, R, axes, title):
        ax.add_patch(plt.Circle((0,0),1,fill=False,color='0.5',lw=1))
        ax.axhline(0,color='0.7',lw=.8); ax.axvline(0,color='0.7',lw=.8)
        ax.scatter(R[:,0],R[:,1],s=9,color='0.65',alpha=.5)
        # Label strongest associations with V3 in the constrained panel,
        # best represented variables in the classical panel.
        rank = np.abs(R[:,0]) if title.startswith('V3') else np.sum(R**2,axis=1)
        for i in np.argsort(rank)[-a.top:]:
            x,y=R[i]; color='C0' if x>=0 else 'C1'
            ax.annotate('',xy=(x,y),xytext=(0,0),arrowprops=dict(arrowstyle='->',color=color,lw=1.2))
            ax.annotate(names[i],(x,y),xytext=(4 if x>=0 else -4,3),textcoords='offset points',ha='left' if x>=0 else 'right',fontsize=7,color=color)
        ax.set(xlim=(-1.28,1.28),ylim=(-1.18,1.18),xlabel=axes[0],ylabel=axes[1],title=title,aspect='equal')
        ax.grid(alpha=.12)
    frac=lambda z: 100*(z@C@z)/np.trace(C)
    fig,ax=plt.subplots(1,2,figsize=(17,8),layout='constrained')
    circle(ax[0],r_pc,[f'PC1 ({frac(pc[:,0]):.2f}% variance)',f'PC2 ({frac(pc[:,1]):.2f}% variance)'],'Classical PCA')
    circle(ax[1],r,[f'V3 Anger Score ({frac(w):.2f}% variance)',f'Uncorrelated complementary axis ({frac(u):.2f}% variance)'],'V3-aligned correlation circle')
    fig.savefig(out/'correlation_circles.png',dpi=220); plt.close(fig)
    print('Score correlation between V3 and complementary axis:', (w@C@u)/np.sqrt((w@C@w)*(u@C@u)))
    print('Saved:',out.resolve())

if __name__=='__main__': main()