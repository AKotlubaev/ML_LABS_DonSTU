from .config import *


@task(4, "Проверка данных", "Числовые признаки проверены отдельно от даты и категории. Пропуски и строки, которые нельзя преобразовать в числа, учтены раздельно.")
def check(s):
    for col in FEATURES + ["y"]:
        x = s.raw[col]
        bad = x.notna() & pd.to_numeric(x, errors="coerce").isna()
        print(col, x.dtype, "пропусков:", x.isna().sum(),
              "ошибок:", bad.sum(), x[bad].head().to_dict())
    s.raw.dtypes.astype(str).to_csv(path("04_types","csv"))


@task(5, "Вывод таблицы", "Выведены первые десять строк в исходном порядке. Значения округлены только при отображении.")
def show(s):
    print(s.raw.head(10).to_string(index=False, float_format="{:.3f}".format))
    print("Размер:", s.raw.shape)


@task(6, "Извлечение столбцов по варианту", "Отдельная схема распределения столбцов по вариантам не указана. Для выборки из файла варианта 12 использован пример методички. Для многомерного анализа взяты все пять признаков без целевой переменной.")
def select(s):
    s.selected = s.raw[COLS].copy()
    print(s.selected.head(), "\nРазмер:", s.selected.shape)


@task(7, "Явные типы данных", "Дата приведена к типу datetime, категория — к category. Нечисловые значения при преобразовании заменены маркерами NaN.")
def cast(s):
    s.df = s.raw.copy()
    s.df["timestamp"] = pd.to_datetime(s.df.timestamp)
    s.df = s.df.astype({"category": "category", "id": "int64"})
    for c in FEATURES + ["y"]:
        s.df[c] = pd.to_numeric(s.df[c], errors="coerce").astype("float64")
    print(s.df.dtypes.to_string())
