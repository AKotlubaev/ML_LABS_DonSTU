"""Сравнение режимов масштабирования. Исходные прогнозы остаются без изменений."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out = Path('output')
dest = out/'graphs'
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,
                     'font.size':10,'axes.grid':True,'grid.alpha':.18})
def save(stem):
    plt.savefig(dest/(stem+'.png'),dpi=185,bbox_inches='tight',pad_inches=.05)
    plt.close()

data = pd.read_excel('data/Lab3_Dataset.xlsx',header=1).iloc[:,66:72]
data.columns = list('abcdey')
z = (data-data.min())/(data.max()-data.min())
ax = z.plot(figsize=(10,3.8),lw=1.2,color=['#208168','#ca621e','#3564ae','#b85992','#9b810b','#152239'])
ax.lines[-1].set_linewidth(2.4)
ax.lines[3].set_alpha(.5)
ax.set(xlabel='Номер наблюдения',ylabel='Доля диапазона')
ax.legend(ncol=6,loc='lower center',bbox_to_anchor=(.5,1))
save('normalized')
df = pd.read_csv(out/'summary.csv')
for (name,h),group in df.groupby(['Model','H']):
    pair = f'{name}_{h}'
    for errors in (False,True):
        fig,ax = plt.subplots(figsize=(10,3.05))
        for lo,hi,c,label in [(0,700,'#eaf4fb','Обучение'),(700,850,'#fff3db','Валидация'),(850,1000,'#e2f5ee','Тест')]:
            ax.axvspan(lo,hi,color=c)
            ax.text((lo+hi)/2,1.025,label,ha='center',transform=ax.get_xaxis_transform())
        for edge in (700,850):
            ax.axvline(edge,ls=':',color='#546575')
        if errors:
            ax.axhline(0,color='#273240',lw=.8)
        else:
            ax.plot(data.y,color='#172332',lw=2,label='Факт')
        for mode,color,label in [(0,'#c44919','Без обработки'),(1,'#0065a3','Стандартизация')]:
            r = np.load(out/'predictions'/f'{pair}_{mode}.npz')
            for split in (1,2,3):
                m = r['split']==split
                for k in range(h):
                    v = r['p'][m,k]
                    if errors:
                        v = r['Y'][m,k]-v
                    ax.plot(r['t'][m]+k+1,v,color=color,lw=1.35 if k==0 else .7,
                            ls='--' if mode else '-',alpha=1 if k==0 else .4,
                            label=label if split==1 and k==0 else None)
        ax.set(xlim=(0,1000),ylabel='Факт − прогноз' if errors else 'Значение y')
        ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.11),frameon=False)
        save(pair+('_error' if errors else '_forecast'))
    if group.Params.max():
        fig,axes = plt.subplots(2,3,figsize=(11,4.6),layout='constrained')
        for mode in (0,1):
            log = pd.read_csv(out/'logs'/f'{pair}_{mode}.csv')
            epoch = group.loc[group.Scale==mode,'Epoch'].iloc[0]
            for ax,key in zip(axes[mode],['loss','MAE','MSE']):
                ax.semilogy(log.epoch,log[key],label='Обучение')
                ax.semilogy(log.epoch,log['val_'+key],label='Валидация')
                ax.axvline(epoch,ls=':',color='gray')
                if mode==0: ax.set_title(key)
                else: ax.set_xlabel('Эпоха')
            axes[mode,0].set_ylabel(['Исходная шкала','Стандартизация'][mode])
        axes[0,0].legend(fontsize=8)
        save(pair+'_curves')
