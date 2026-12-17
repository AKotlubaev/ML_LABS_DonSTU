from scipy.io import savemat, loadmat
from .config import *


def read_table(file):
    file = Path(file)
    ext = file.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(file)
    if ext == ".xlsx":
        return pd.read_excel(file)
    if ext == ".txt":
        return pd.read_csv(file, sep="\t" if "\t" in file.open(encoding="utf8").readline() else r"\s+")
    if ext == ".mat":
        data = loadmat(file, simplify_cells=False)
        for key, a in data.items():
            if not key.startswith("__") and a.ndim == 2:
                cols = [f"col_{i}" for i in range(a.shape[1])]
                if "columns" in data and key == "data":
                    cols = [str(x.item()) for x in data["columns"].flat]
                    a = [[x.item() if x.size else np.nan for x in row] for row in a]
                return pd.DataFrame(a, columns=cols)
    raise ValueError(f"Формат или содержимое не поддерживается: {file}")


@task(1, "Чтение файлов", "Функция read_table выбирает способ чтения по расширению. Для варианта 12 исходной таблицей служит dataset_var12.csv.")
def read(s):
    s.raw = read_table(ROOT / "data/dataset_var12.csv")
    print("dataset_var12.csv | строк и столбцов:", s.raw.shape)
    print(s.raw.head(3).to_string(index=False, float_format="{:.3f}".format))


def write_table(df, name):
    files = {e: path(name, e) for e in ("xlsx", "csv", "txt", "mat")}
    df.to_excel(files["xlsx"], index=False)
    df.to_csv(files["csv"], index=False)
    df.to_csv(files["txt"], sep="\t", index=False)
    savemat(files["mat"], {"data": df.to_numpy(dtype=object),
                          "columns": np.array(df.columns, dtype=object)})
    return files


@task(2, "Запись файлов", "После экспорта исходной таблицы в четыре формата файлы прочитаны повторно. Для каждого проверены размеры и названия столбцов.")
def export(s):
    for file in write_table(s.raw, "02_data").values():
        copy = read_table(file)
        assert copy.shape == s.raw.shape and copy.columns.equals(s.raw.columns)
        print(file.name, copy.shape)


def save_figure(fig, name):
    file = path(name, "png")
    fig.savefig(file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(file.name)
    return file


@task(3, "Сохранение изображений", "Для проверки сохранения PNG подсчитано число записей каждой категории. В имя файла включены дата и время запуска.")
def example(s):
    fig, ax = plt.subplots(figsize=(8, 3))
    counts = s.raw.category.value_counts().sort_index()
    bars = ax.bar(counts.index, counts, color="#25748a")
    ax.bar_label(bars)
    ax.set(xlabel="Категория", ylabel="Количество записей", ylim=(0, counts.max()*1.15))
    print(counts.to_dict())
    save_figure(fig, "03_categories")
