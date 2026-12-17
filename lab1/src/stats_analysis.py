from scipy import stats, signal, interpolate
from .io_utils import *


def plot(name, xlabel, ylabel, draw):
    fig, ax = plt.subplots(figsize=(9, 3.2))
    draw(ax)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=.22)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(ncol=3)
    save_figure(fig, name)


def series(name, values, label="Значение"):
    plot(name, "Индекс наблюдения", label, lambda ax: ax.plot(values))


@task(14, "График исходных данных",
      "На общей оси показаны пять признаков до масштабирования. Сохранён порядок строк, пропуски заполнены на этапе предобработки.")
def original(s):
    def draw(ax):
        for col in FEATURES:
            ax.plot(s.df[col].to_numpy(), label=col, lw=.8)
    plot("14_series", "Индекс наблюдения", "Значение", draw)
    print("Размах:", np.ptp(s.X, axis=0))


@task(15, "Гистограмма и плотность",
      "Площадь столбцов нормирована к единице. Кривая показывает ядерную оценку плотности первого признака.")
def hist(s):
    x = s.x
    grid = np.linspace(x.min(), x.max(), 300)
    def draw(ax):
        ax.hist(x, bins=30, density=True, alpha=.65)
        ax.plot(grid, stats.gaussian_kde(x)(grid), label="Оценка плотности")
    plot("15_hist", "x1", "Плотность", draw)
    h, edges = np.histogram(x, 30, density=True)
    print("Площадь:", h @ np.diff(edges))


@task(16, "Сортировка столбцов",
      "Каждый числовой столбец отсортирован независимо. Первая и последняя строки показывают минимумы и максимумы. Полная таблица сохранена в CSV.")
def sort(s):
    table = s.df[FEATURES+["y"]]
    ordered = pd.DataFrame(np.sort(table, axis=0), columns=table.columns)
    ordered.to_csv(path("16_sorted","csv"), index=False)
    print(ordered.iloc[[0,1,-2,-1]].to_string(index=False))


@task(17, "Эмпирическая функция распределения",
      "Высота ступени равна доле значений x1, не превышающих указанную границу.")
def ecdf(s):
    x = np.sort(s.x)
    p = np.arange(1,len(x)+1)/len(x)
    plot("17_ecdf","x1","F(x)",lambda ax: ax.step(x,p,where="post"))
    print("F(0) =", np.mean(x<=0), "F(max) =", p[-1])


@task(18, "Описательные статистики",
      "Дисперсия рассчитана с делителем n. Для непрерывных признаков повторение среднего после заполнения пропусков может создать искусственную моду.")
def describe(s):
    t = s.df[FEATURES+["y"]]
    r = t.agg(["mean","median"]).T
    r["var"] = t.var(ddof=0)
    r["mode"] = stats.mode(t.to_numpy(), axis=0).mode
    r["frequency"] = stats.mode(t.to_numpy(), axis=0).count
    t.describe().to_csv(path("18_describe","csv"))
    t.mode().to_csv(path("18_modes","csv"), index=False)
    print(r.round(5).to_string())


@task(19, "Доверительные интервалы",
      "Для среднего применено распределение Стьюдента, для дисперсии — χ². Уровень доверия равен 95 %. При нарушении нормальности и независимости наблюдений эти границы следует считать ориентировочными.")
def intervals(s):
    x = s.x
    n = len(x)
    a = stats.t.interval(.95,n-1,loc=x.mean(),scale=stats.sem(x))
    b = (n-1)*x.var(ddof=1)/stats.chi2.ppf([.975,.025],n-1)
    print("Среднее:", np.array(a))
    print("Дисперсия:", b)


@task(20, "Ковариация и корреляция",
      "Ковариация зависит от масштаба признаков. Коэффициенты Пирсона безразмерны, а диагональ корреляционной матрицы равна единице.")
def covariance(s):
    cov = np.cov(s.X, rowvar=False)
    corr = np.corrcoef(s.X, rowvar=False)
    for name, matrix in [("cov",cov),("corr",corr)]:
        pd.DataFrame(matrix,index=FEATURES,columns=FEATURES).to_csv(path("20_"+name,"csv"))
    print("Ковариация x1 и x2:", cov[0,1])
    print("Корреляции x1–x5:\n",corr)


@task(21, "Значимость корреляции",
      "Проверена нулевая гипотеза об отсутствии линейной корреляции x1 и x2. Порог значимости выбран равным 0,05.")
def pearson(s):
    r,p = stats.pearsonr(s.x,s.y)
    print(f"r = {r:.6f}, p = {p:.6g}")
    print("H0 отвергается" if p < .05 else "Нет оснований отвергать H0")


@task(22, "Взаимная корреляция",
      "Перед сдвигом оба ряда центрированы. На графике показаны лаги от −50 до 50 наблюдений с нормировкой на длину полного ряда.")
def cross(s):
    x,y = s.x,s.y
    lags = np.arange(-50,51)
    c = np.correlate(x-x.mean(),y-y.mean(),"full")
    c = c[len(x)-1+lags]/(len(x)*x.std()*y.std())
    i = np.argmax(abs(c))
    print("Лаг максимума по модулю:", lags[i], "r =", c[i])
    plot("22_cross","Лаг","Взаимная корреляция",lambda ax: ax.plot(lags,c))


@task(23, "Производная и градиент",
      "Шаг по индексу равен единице. Внутри ряда применены центральные разности, на границах — односторонние.")
def gradient(s):
    dx = np.gradient(s.x)
    g = np.gradient(s.X, axis=0)
    assert np.allclose(dx,g[:,0])
    print("Градиент:",g.shape,g[:3],sep="\n")
    series("23_grad",dx,"Производная x1")


@task(24, "Свёртка",
      "Полная свёртка двух рядов длины n содержит 2n − 1 отсчётов. В отличие от взаимной корреляции здесь один из рядов отражается.")
def convolution(s):
    c = np.convolve(s.x,s.y,mode="full")
    print("Длина:",len(c),"Начало:",c[:4])
    series("24_conv",c,"Свёртка x1 и x2")


@task(25, "Скалярное и векторное произведения",
      "Скалярное произведение вычислено для полных рядов. Для векторного произведения взяты первые три значения каждого ряда.")
def products(s):
    print("Скалярное:", np.dot(s.x,s.y))
    print("Векторное:", np.cross(s.x[:3],s.y[:3]))


@task(26, "Нормы L1 и L2",
      "Первая норма равна сумме модулей элементов x1, вторая — квадратному корню из суммы квадратов.")
def norms(s):
    for order in [1,2]:
        print(f"L{order} =", np.linalg.norm(s.x,ord=order))


@task(27, "Проверка гипотез о распределении",
      "Равномерность x1 и нормальность x2 проверены при α = 0,05. Поскольку параметры оценены по выборке, значения p критерия Колмогорова — Смирнова ориентировочны. Для x2 дополнительно применён критерий Шапиро — Уилка.")
def tests(s):
    x,y = s.x,s.y
    tests = {"x1, KS uniform": stats.kstest(x,"uniform",args=(x.min(),np.ptp(x))),
             "x2, KS normal": stats.kstest((y-y.mean())/y.std(),stats.norm.cdf),
             "x2, Shapiro": stats.shapiro(y)}
    for name,(t,p) in tests.items():
        decision = "отвергается" if p < .05 else "не отвергается"
        print(f"{name}: T={t:.5f}, p={p:.4g}, H0 {decision}")


@task(28, "Спектрограмма",
      "Спектральная плотность мощности x1 показана в децибелах. Окно охватывает 64 отсчёта, соседние окна перекрываются на 48 отсчётов.")
def spectrogram(s):
    f,t,p = signal.spectrogram(s.x,fs=1,nperseg=64,noverlap=48)
    fig,ax = plt.subplots(figsize=(9,3))
    mesh = ax.pcolormesh(t,f,10*np.log10(p+1e-15),shading="auto")
    fig.colorbar(mesh,ax=ax,label="дБ")
    ax.set(xlabel="Номер отсчёта", ylabel="Циклов на отсчёт")
    print("Частоты × окна:",p.shape)
    save_figure(fig,"28_spectrum")


@task(29, "Периодограмма",
      "Периодограмма характеризует весь ряд x1. Максимум найден после удаления постоянной составляющей.")
def periodogram(s):
    f,p = signal.periodogram(s.x,fs=1)
    print("Частота максимума:", f[np.argmax(p)])
    plot("29_psd","Циклов на отсчёт","Плотность мощности",lambda ax: ax.plot(f,p))


@task(30, "Амплитудный спектр через FFT",
      "Для вещественного сигнала показана неотрицательная часть спектра. Амплитуды нормированы на число наблюдений.")
def fft(s):
    n = len(s.x)
    f = np.fft.rfftfreq(n)
    a = abs(np.fft.rfft(s.x))/n
    a[1:(n+1)//2] *= 2
    print("Нулевая частота:",a[0],"Максимум без неё:",a[1:].max())
    plot("30_fft","Циклов на отсчёт","Амплитуда",lambda ax: ax.plot(f,a))


@task(31, "Кубическая интерполяция",
      "Сетка уплотнена в десять раз. Для различимости исходных точек показан начальный фрагмент ряда.")
def cubic(s):
    s.idx = np.arange(len(s.x))
    s.grid = np.linspace(0,len(s.x)-1,10*len(s.x))
    fun = interpolate.interp1d(s.idx,s.x,kind="cubic")
    s.cubic = fun(s.grid)
    print("Узлов:",len(s.idx),"Новых отсчётов:",len(s.grid))
    def draw(ax):
        ax.plot(s.grid[:300],s.cubic[:300])
        ax.scatter(s.idx[:30],s.x[:30],s=15,color="black")
    plot("31_cubic","Индекс","x1",draw)


@task(32, "Сплайн-интерполяция",
      "Кубический сплайн построен без сглаживания. На общей сетке результат сопоставлен с интерполяцией предыдущего задания.")
def spline(s):
    spl = interpolate.UnivariateSpline(s.idx,s.x,k=3,s=0)
    y = spl(s.grid)
    print("Максимальное расхождение:", np.max(abs(y-s.cubic)))
    plot("32_spline","Индекс","Сплайн x1",lambda ax: ax.plot(s.grid[:300],y[:300]))


@task(33, "Бинарные маски",
      "Первые три маски делят ряд по знаку. Четвёртая независимо от знака выбирает значения из замкнутого интервала от −1 до 1.")
def masks(s):
    x = s.x
    masks = dict(positive=x>0, negative=x<0, zero=x==0, interval=abs(x)<=1)
    for key, mask in masks.items():
        print(key,mask.sum())
    np.savez(path("33_masks","npz"),**masks)

