import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
import numpy as np
import pandas as pd
import joblib, torch
from pathlib import Path

out = Path('output')
g = out/'graphs'
plt.rcParams.update({'axes.grid':True,'grid.alpha':.2,'axes.spines.top':False,
                     'axes.spines.right':False,'font.size':10})
def save(name):
    plt.tight_layout()
    plt.savefig(g/(name+'.png'),dpi=155,bbox_inches='tight')
    plt.close()

data = pd.read_excel('data/Lab3_Dataset.xlsx',header=1).iloc[:,66:72]
data.columns = list('abcdey')
data.plot(figsize=(10,4),color=['#058579','#bb4411','#165390','#932277','#ca8800','#202535'])
plt.xlabel('Номер наблюдения t')
plt.ylabel('Исходные значения')
save('series')
c = pd.read_csv(out/'correlation.csv',index_col=0)
plt.figure(figsize=(7,4))
plt.imshow(c,cmap='RdBu',vmin=-1,vmax=1,aspect='auto')
plt.grid(False)
plt.xticks(range(6),c.columns)
plt.yticks(range(6),c.columns)
for i in range(6):
    for j in range(6):
        v = c.iloc[i,j]
        plt.text(j,i,f'{v:.3f}',ha='center',va='center',color='white' if abs(v)>.65 else 'black')
save('corr')
for key in pd.read_csv(out/'summary.csv').ID:
    name,h,scale = key.split('_')
    r = np.load(out/'predictions'/(key+'.npz'))
    truth,p,t,s = [r[k] for k in ('Y','p','t','split')]
    # 5.1
    fig,axes = plt.subplots(2,1,figsize=(10,5),sharex=True)
    for k in range(int(h)):
        for part,color,label in zip((1,2,3),['#117798','#ac6600','#b63254'],['Train','Validation','Test']):
            m = s==part
            u = t[m]+k+1
            if k==0 or h=='7' and k==6:
                axes[0].plot(u,truth[m,k],color='#172437',lw=1,label='Факт' if part==1 and k==0 else None)
            axes[0].plot(u,p[m,k],color=color,lw=1,alpha=.85,label=label if k==0 else None)
            axes[1].plot(u,truth[m,k]-p[m,k],color=color,lw=.9)
    for ax in axes:
        for edge in (700,850):
            ax.axvline(edge,ls='--',color='gray')
    axes[0].legend(ncol=4,loc='upper left',fontsize=8)
    axes[0].set_title(f'{name}   /   H = {h}   /   '+('стандартизация' if scale=='1' else 'исходная шкала'))
    axes[1].set(xlabel='Время прогноза',ylabel='Факт − прогноз')
    axes[1].axhline(0,color='black',lw=.6)
    save(key)
    # 5.2
    if name in ['Simple','Multiple','Curve']:
        b = data.b.values[t]
        plt.figure(figsize=(9,3.3))
        plt.scatter(b,truth[:,0],s=4,label='Данные',color='#166399')
        plt.plot(b[:699],p[:699,0],color='#b33838',label='Аппроксимация')
        plt.plot(b[699:],p[699:,0],color='#008470',label='Прогноз')
        plt.xlabel('b(t)')
        plt.ylabel('y(t+1)')
        plt.legend()
        save(key+'_fit')
    # 5.3
    if name in ['Tree','Forest','Bagging','Boost']:
        model = joblib.load(out/'models'/(key+'.joblib'))[0]
        tree = model if name=='Tree' else np.ravel(model.estimators_)[0]
        plt.figure(figsize=(12,5))
        plot_tree(tree,max_depth=2,feature_names=list('abcde'),filled=True,
                  rounded=True,fontsize=9,precision=2,impurity=False)
        save(key+'_tree')
    log = out/'logs'/(key+'.csv')
    if log.exists():
        history = pd.read_csv(log)
        fig,axes = plt.subplots(1,3,figsize=(11,3.2))
        for ax,metric in zip(axes,['loss','MAE','MSE']):
            ax.semilogy(history.epoch,history[metric],label='Train')
            ax.semilogy(history.epoch,history['val_'+metric],label='Validation')
            ax.set(title=metric,xlabel='Эпоха')
        axes[0].legend()
        save(key+'_learn')
