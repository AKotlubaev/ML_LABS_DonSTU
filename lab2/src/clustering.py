import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import cluster as cl
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from .dimensionality import colors, out, save


def candidates(x):
    for k in range(2,7):
        yield 'K-Means', cl.KMeans(k,n_init=20,random_state=42)
        yield 'Ward', cl.AgglomerativeClustering(k,linkage='ward')
        yield 'Bisecting K-Means', cl.BisectingKMeans(k,random_state=42,n_init=10)
        yield 'Gaussian Mixture', GaussianMixture(k,n_init=10,random_state=42)
        for link in ['average','complete']:
            yield 'Agglomerative', cl.AgglomerativeClustering(k,linkage=link)
        for n in [10,20]:
            yield 'Spectral', cl.SpectralClustering(k,affinity='nearest_neighbors',
                                                    n_neighbors=n,random_state=42)
        for t in [1,2]:
            yield 'BIRCH', cl.Birch(n_clusters=k,threshold=t)
    for b in [4,6,8,10]:
        yield 'Mean Shift', cl.MeanShift(bandwidth=b,bin_seeding=True)
    for pref in [-500,-1000,-2000,-4000]:
        yield 'Affinity Propagation', cl.AffinityPropagation(preference=pref,
                                                             damping=.85,random_state=42)

def density():
    for m in [4,6,10]:
        for e in [1.4,1.8,2.2,2.6,3,3.5]:
            yield 'DBSCAN', cl.DBSCAN(eps=e,min_samples=m)
            yield 'OPTICS', cl.OPTICS(min_samples=m,cluster_method='dbscan',eps=e)
        for size in [10,20,35]:
            yield 'HDBSCAN', cl.HDBSCAN(min_cluster_size=size,min_samples=m)

def evaluate(x,labels):
    keep = labels>=0
    z,g = x[keep],labels[keep]
    counts = np.unique(g,return_counts=True)[1]
    result = dict(k=len(counts),noise=int(sum(~keep)),small=min(counts,default=0))
    if 1<len(counts)<len(g):
        result.update(S=silhouette_score(z,g),DB=davies_bouldin_score(z,g),
                      CH=calinski_harabasz_score(z,g))
        result['Q'] = result['S']*keep.mean() - (1-keep.mean())
    return result

def search(x):
    rows, predictions = [], []
    for name,model in [*candidates(x),*density()]:
        labels = model.fit_predict(x)
        row = dict(method=name,params=' '.join(str(model).split()),**evaluate(x,labels))
        if name=='Gaussian Mixture':
            row['BIC'] = model.bic(x)
        rows.append(row)
        predictions.append(labels)
    df = pd.DataFrame(rows)
    df.to_csv(out/'search.csv',index=False)
    chosen = {}
    for name,group in df.groupby('method',sort=False):
        valid = group.query('small >= 10 and k >= 2')
        if valid.empty:
            valid = group
        best = valid.BIC.idxmin() if name=='Gaussian Mixture' else valid.Q.idxmax()
        chosen[name] = best if pd.notna(best) else group.index[0]
    table = df.loc[list(chosen.values())].set_index('method')
    table.to_csv(out/'best.csv')
    return table,{name:predictions[i] for name,i in chosen.items()}

def draw(ax,x,labels,name):
    for i in np.unique(labels):
        a,b = x[labels==i].T
        ax.scatter(a,b,s=12 if i>=0 else 21,marker='o' if i>=0 else 'x',
                   color=colors[int(i)%6] if i>=0 else 'crimson',
                   label=f'Группа {int(i)}' if i>=0 else 'Шум')
    ax.set_title(name)
    ax.grid(alpha=.14)

def overview(x,groups):
    fig,axes = plt.subplots(4,3,figsize=(12,13),sharex=True,sharey=True)
    for ax,(name,labels) in zip(axes.flat,groups.items()):
        draw(ax,x,labels,name)
    fig.supxlabel('a')
    fig.supylabel('b')
    save('overview')

def anomalies(x,groups):
    fig,axes = plt.subplots(1,3,figsize=(13,4),sharey=True)
    votes = np.zeros(len(x),int)
    for ax,name in zip(axes,['DBSCAN','HDBSCAN','OPTICS']):
        labels = groups[name]
        votes += labels<0
        draw(ax,x,labels,f'{name} · шум {sum(labels<0)}')
    save('density')
    return votes

def compare(x,groups,y):
    fig,axes = plt.subplots(1,2,figsize=(10,4),sharey=True)
    draw(axes[0],x,groups['Gaussian Mixture'],'Gaussian Mixture')
    draw(axes[1],x,y.to_numpy(),'Эталон y')
    save('compare')
    fig,ax = plt.subplots(figsize=(7,5))
    draw(ax,x,groups['DBSCAN'],'DBSCAN')
    ax.set(xlabel='a',ylabel='b')
    ax.legend()
    save('outliers')

