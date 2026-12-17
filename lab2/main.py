import os

for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[key] = '1'

import pandas as pd
from src.dimensionality import load, correlation, scatter, reduce, importance, biplot, out
from src.clustering import search, overview, anomalies, compare


def main():
    x, y = load('PCA', 'abcdey')
    data, ref = load('Clustering', 'aby')
    points = data.to_numpy()
    print('Вариант 12. Размеры матриц признаков:', x.shape, points.shape)
    print('1.1. Корреляции Пирсона', correlation(x), sep='\n')
    print('1.2. Характеристики признаков', scatter(x), sep='\n')

    methods = reduce(x)
    print('1.3–1.4. Вклад компонент, %', importance(methods), sep='\n')
    print('1.5. Двумерные проекции')
    for name, method in methods.items():
        print(biplot(name, method, y, x.columns))

    table, groups = search(points)
    overview(points, groups)
    print('2.1–2.2. Сравнение алгоритмов')
    print(table[['k', 'noise', 'small', 'S', 'DB', 'CH']].round(3).to_string())

    votes = anomalies(points, groups)
    results = data.assign(**groups, votes=votes, excel_row=data.index + 1)
    results.to_csv(out / 'labels.csv', index=False)
    print('2.3–2.4. Число голосов за аномалию и количество точек')
    print(pd.Series(votes).value_counts().sort_index().to_string())

    compare(points, groups, ref)
    print('2.5. Gaussian Mixture')
    print(table.round(4).loc['Gaussian Mixture'].to_string())
    print('Результаты сохранены в', out)


if __name__ == '__main__':
    main()
