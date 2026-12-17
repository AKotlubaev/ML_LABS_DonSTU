from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, FastICA

root = Path(__file__).resolve().parents[1]
out = root / 'output'
out.mkdir(exist_ok=True)
colors = ['#1565ac','#eb7525','#119579','#924794','#af922b','#4a516e']

def load(name, fields):
    sheet = pd.read_excel(root / f'data/Lab2_Dataset_{name}.xlsx', header=None)
    start = sheet.iloc[0].tolist().index('Вариант 12')
    block = sheet.iloc[1:, start:start+len(fields)].copy()
    assert list(block.iloc[0]) == list(fields)
    block.columns = list(fields)
    data = block.iloc[1:].dropna(how='all').astype(float)
    assert np.isfinite(data).all().all()
    return data.drop(columns='y'), data.y

def save(name):
    plt.tight_layout()
    plt.savefig(out/f'{name}.png', dpi=180, bbox_inches='tight')
    plt.close()

def correlation(x):
    r = x.corr()
    r.to_csv(out/'correlation.csv')
    fig, ax = plt.subplots(figsize=(6,4))
    fig.colorbar(ax.imshow(r, cmap='RdBu', vmin=-1, vmax=1), ax=ax)
    for i,j in np.ndindex(r.shape):
        ax.text(j,i,f'{r.iloc[i,j]:.3f}',ha='center',va='center',
                color='white' if i==j else 'black')
    ax.set_xticks(range(5),x.columns)
    ax.set_yticks(range(5),x.columns)
    save('correlation')
    return r.round(3).to_string()

def scatter(x):
    pd.plotting.scatter_matrix(x, figsize=(9,8), alpha=.55, diagonal='hist')
    save('scatter')
    return x.describe().loc[['mean','std','min','max']].round(2).to_string()

def reduce(x):
    z = StandardScaler().fit_transform(x)
    p = PCA(svd_solver='full').fit(z)
    u,s,vt = np.linalg.svd(z,full_matrices=False)
    assert np.allclose(p.explained_variance_ratio_,s**2/s.dot(s))
    ica = FastICA(algorithm='deflation',random_state=0,max_iter=1000)
    sources = ica.fit_transform(z)
    assert ica.n_iter_ < ica.max_iter
    # Доля энергии восстановления каждого независимого источника
    energy = (ica.mixing_**2).sum(axis=0)
    methods = {
        'PCA': (p.transform(z), p.components_.T, p.explained_variance_ratio_),
        'SVD': (u*s, vt.T, s**2/s.dot(s)),
        'ICA': (sources, ica.mixing_, energy/energy.sum())}
    return methods

def importance(methods):
    fig, axes = plt.subplots(1,3,figsize=(11,3.8),sharey=True)
    table = {}
    for ax,(name,(_,directions,w)) in zip(axes,methods.items()):
        table[name] = w*100
        bars = ax.bar(range(1,6),w*100,color=colors[0])
        ax.bar_label(bars,fmt='%.2f')
        ax.set(title=name, xlabel='Номер компоненты',ylim=(0,30))
        np.savetxt(out/f'{name}_directions.csv',directions,delimiter=',')
    axes[0].set_ylabel('Вклад, %')
    save('importance')
    df = pd.DataFrame(table,index=range(1,6))
    df.to_csv(out/'weights.csv')
    return df.round(3).to_string()

def biplot(name, method, y, fields):
    scores, loadings, weights = method
    pair = weights.argsort()[::-1][:2]
    xy = scores[:,pair]
    arrows = loadings[:,pair]
    fig, ax = plt.subplots(figsize=(7,5))
    for label in sorted(y.unique()):
        a,b = xy[y==label].T
        ax.scatter(a,b,s=17,alpha=.72,label=int(label),color=colors[int(label)])
    scale = abs(xy).max()*.78/abs(arrows).max()
    for feature,(a,b) in zip(fields,arrows*scale):
        ax.annotate('',(a,b),(0,0),arrowprops=dict(arrowstyle='->',lw=1.6))
        ax.text(a*1.08,b*1.08,feature,weight='bold',fontsize=13)
    ax.legend(title='y',ncol=4,loc='upper center',bbox_to_anchor=(.5,1.22))
    ax.set(xlabel=f'{name} {pair[0]+1}',ylabel=f'{name} {pair[1]+1}')
    ax.grid(alpha=.15)
    save(name)
    return f'{name}: {pair+1}, вклад {weights[pair].sum()*100:.3f} %'
