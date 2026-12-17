from .stats_analysis import plot
import numpy as np
from .config import task


def sliding_window(x, width):
    if not 1 <= width <= len(x):
        raise ValueError("Ширина вне диапазона")
    return np.lib.stride_tricks.sliding_window_view(x,width)


def moving_average(x,width):
    return sliding_window(x,width).mean(axis=1)


@task(36, "Скользящее окно",
      "Последовательные окна ширины 10 отличаются на один отсчёт. Неполные окна на границах отброшены.")
def windows(s):
    s.width = 10
    w = sliding_window(s.x,s.width)
    print(w.shape,w[:2],sep="\n")


@task(37, "Скользящее среднее",
      "Среднее каждого окна привязано к его правой границе. Сглаживание уменьшает кратковременные колебания ряда.")
def average(s):
    a = moving_average(s.x,s.width)
    print("СКО до и после:",s.x.std(),a.std())
    def draw(ax):
        ax.plot(s.x,alpha=.45,label="x1")
        ax.plot(np.arange(s.width-1,len(s.x)),a,label="Среднее за 10 отсчётов")
    plot("37_mean","Индекс","Значение",draw)
