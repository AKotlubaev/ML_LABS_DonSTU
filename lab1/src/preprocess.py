from .config import *


def handle_missing(df, col, action, value=None):
    df = df.copy()
    x = df[col]
    if action == "drop":
        return df.dropna(subset=[col])
    choices = {"cast": lambda: pd.to_numeric(x, errors="coerce"),
               "mean": lambda: x.fillna(x.mean()), "zero": lambda: x.fillna(0),
               "ffill": x.ffill, "bfill": x.bfill, "value": lambda: x.fillna(value)}
    df[col] = choices[action]()
    return df


class MinMaxScalerCustom:
    def __init__(self, a=0, b=1):
        if b <= a:
            raise ValueError("Неверные границы")
        self.a, self.b = a, b

    def fit(self, x):
        self.offset = x.min(axis=0)
        span = np.ptp(x, axis=0)
        self.scale = np.where(span == 0, 1, span) / (self.b-self.a)
        return self

    def transform(self, x):
        return (x-self.offset)/self.scale + self.a

    def fit_transform(self, x):
        return self.fit(x).transform(x)

    def inverse_transform(self, z):
        return (z-self.a)*self.scale + self.offset


class StandardScalerCustom(MinMaxScalerCustom):
    def fit(self, x):
        self.a = 0
        self.offset = x.mean(axis=0)
        std = x.std(axis=0, ddof=0)
        self.scale = np.where(std == 0, 1, std)
        return self


def split_train_val_test(x, ratios, percent=False):
    r = np.asarray(ratios, float) / (100 if percent else 1)
    if r.shape != (3,) or np.any(r < 0) or r.sum() <= 0:
        raise ValueError("Нужны три неотрицательные доли")
    return np.split(x, np.rint(len(x)*r.cumsum()[:2]/r.sum()).astype(int))


@task(8, "Меню обработки проблем",
      "Среднее вычислено по доступным значениям каждого признака. Такое заполнение сохраняет порядок наблюдений, но уменьшает разброс. Для ручного выбора предусмотрен параметр --menu.")
def clean(s):
    for c in FEATURES + ["y"]:
        count = s.df[c].isna().sum()
        if not count:
            continue
        action = "mean"
        if s.menu:
            action = input(f"{c}: drop/cast/mean/ffill/bfill/zero/value: ")
        value = float(input("Значение: ")) if action == "value" else None
        print(c, count, action, "среднее =", s.df[c].mean())
        s.df = handle_missing(s.df, c, action, value)
    print("Осталось пропусков:", s.df.isna().sum().sum())
    s.df.to_csv(path("08_clean","csv"), index=False)


@task(9, "Переход от DataFrame к NumPy",
      "Векторы x1 и x2 используются для парных операций. Матрица X содержит пять признаков в порядке исходной таблицы.")
def arrays(s):
    s.X = s.df[FEATURES].to_numpy(dtype=np.float64)
    s.x, s.y = s.X[:, 0], s.X[:, 1]
    assert np.isfinite(s.X).all(), "Остались пропуски"
    print(s.X.shape, s.X.dtype, s.X[:3], sep="\n")


@task(10, "Функции масштабирования",
      "Min–Max переводит каждый столбец в диапазон от нуля до единицы. Стандартизация использует среднее и стандартное отклонение с делителем n.")
def scale(s):
    s.mm = MinMaxScalerCustom()
    s.std = StandardScalerCustom()
    s.U = s.mm.fit_transform(s.X)
    s.Z = s.std.fit_transform(s.X)
    print("Min, max:", s.U.min(0), s.U.max(0))
    print("Среднее, СКО:", s.Z.mean(0), s.Z.std(0))


@task(11, "Восстановление масштаба",
      "Для каждого преобразования найдена максимальная абсолютная ошибка восстановления исходной матрицы.")
def restore(s):
    for model, z in [(s.mm, s.U), (s.std, s.Z)]:
        back = model.inverse_transform(z)
        print(type(model).__name__, np.abs(back-s.X).max())
        np.testing.assert_allclose(back, s.X, rtol=0, atol=1e-10)


@task(12, "Разбиение на три части",
      "Выбрано отношение 70, 15 и 15 процентов. Первые наблюдения отнесены к обучающей части, последние — к тестовой. Модель прогноза на этих данных не обучалась.")
def split(s):
    parts = split_train_val_test(s.X, (70,15,15), percent=True)
    for name, part in zip(["train","validation","test"], parts):
        print(name, part.shape)
        np.save(path("12_"+name,"npy"), part)
    assert np.array_equal(np.vstack(parts), s.X)


@task(13, "Фиксация начального значения",
      "Генераторы Python и NumPy инициализируются при запуске. Совпадение двух последовательностей проверено повторной инициализацией.")
def repeat(s):
    set_seeds()
    a = np.random.rand(4)
    set_seeds()
    b = np.random.rand(4)
    print("Seed:", SEED, a, b, sep="\n")
    assert np.array_equal(a,b)
