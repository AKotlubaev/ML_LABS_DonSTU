import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import json
from src.data4 import load,prepare
out=Path('output')
def records(t):
    return [json.loads((out/f'{t}{k}.json').read_text()) for k in range(9)]

def finish(fig,key):
    fig.tight_layout()
    fig.savefig(out/f'{key}.png',dpi=180,bbox_inches='tight')
    plt.close(fig)

def draw():
    db=load()
    for t in range(4):
        names,data=prepare(db,t)
        rows=records(t)
        x,y=data[0]
        if t>=2: y=y[:,:len(names)].argmax(1)
        fig,axes=plt.subplots(3,len(names),figsize=(7,4.2))
        for j,n in enumerate(names):
            for i,idx in enumerate(np.flatnonzero(y==j)[:3]):
                ax=axes[i,j]
                ax.imshow((x[idx].transpose(1,2,0)+1)/2)
                ax.axis('off')
                if i==0: ax.set_title(n)
        finish(fig,f'ex{t}')
        for g in range(1+(t==3)):
            fig,axes=plt.subplots(3,3,figsize=(10,10))
            labels=names if not g else ['aquatic','fish','flowers','nature']
            for ax,r in zip(axes.flat,rows):
                cm=np.array(r['matrices'][g])
                ax.imshow(cm,cmap='Blues',vmin=0)
                ax.set_title(r['method'],weight='bold')
                ax.set_xticks(range(len(labels)),labels,rotation=25,ha='right')
                ax.set_yticks(range(len(labels)),labels)
                for (i,j),n in np.ndenumerate(cm):
                    ax.text(j,i,str(n),ha='center',va='center',fontsize=13,
                            color='white' if n>cm.max()*.55 else '#142e50')
            finish(fig,f'cm{t}{g}')
        fig,axes=plt.subplots(3,2,figsize=(9,8),sharex=True)
        for i,r in enumerate(rows[6:]):
            h=np.array(r['history'])
            for j,metric in enumerate(['Потери','Accuracy']):
                ax=axes[i,j]
                ax.plot(range(1,21),h[:,2*j:2*j+2],lw=2)
                ax.axvline(r['epoch'],ls=':',color='gray')
                ax.set_title(r['method']+'  •  '+metric)
                ax.grid(alpha=.2)
                ax.set_xticks([1,5,10,15,20])
                if i==0: ax.legend(['Обучение','Валидация'],fontsize=8)
                if i==2: ax.set_xlabel('Эпоха')
        finish(fig,f'curves{t}')
        fig,ax=plt.subplots(figsize=(9,4))
        for i,key in enumerate(['acc','balanced','f1']):
            ax.bar(np.arange(9)+(i-1)*.25,[r[key] for r in rows],.25,
                   label=['Accuracy','Balanced accuracy','Macro F1'][i])
        ax.set_xticks(range(9),[r['method'] for r in rows])
        ax.set_ylim(0,1.18)
        ax.legend(ncol=3,loc='upper center')
        finish(fig,f'bars{t}')
