from .config import *
from .io_utils import save_figure
from scipy import sparse
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler


@task(46, "Разреженный массив SciPy",
      "При плотности 10⁻⁵ для хранения матрицы достаточно значений ненулевых элементов, индексов столбцов и указателей начала строк. Полная матрица в памяти не создавалась.")
def csr(s):
    a = sparse.random(100_000,100_000,density=1e-5,
                      format="csr",rng=np.random.default_rng(SEED))
    print(a.shape,"NNZ:",a.nnz)
    print("CSR, байт:",a.data.nbytes+a.indices.nbytes+a.indptr.nbytes)
    print("Плотная, байт:",a.shape[0]*a.shape[1]*8)
    sparse.save_npz(path("46_sparse","npz"),a)


@task(47, "Обратная матрица",
      "Для квадратной матрицы порядка 100 определён детерминант. Корректность обращения проверена сравнением произведения с единичной матрицей.")
def inverse_matrix(s):
    m = np.random.default_rng(SEED).random((100,100))
    det = np.linalg.det(m)
    print("Определитель:",det)
    if abs(det)>1e-10:
        inv = np.linalg.inv(m)
        err = abs(m@inv-np.eye(100)).max()
        print("Максимальная ошибка:",err)
        assert err<1e-6
    else:
        print("Матрица вырождена или плохо обусловлена")


@task(48, "Построение массива F",
      "Вдоль третьей оси объединены исходные значения, результат Min–Max и стандартизованные признаки. Три представления линейно зависимы после центрирования.")
def augment(s):
    s.F = np.stack([s.X,s.U,s.Z],axis=-1)
    print("Размер F:",s.F.shape)
    print("Первое наблюдение:",s.F[0],sep="\n")
    np.save(path("48_F","npy"),s.F)


@task(49, "Конвейер масштабирования и PCA",
      "После центрирования 15 столбцов имеют ранг 5. Чтобы избежать вырожденной ковариации, для оценки правдоподобия оставлены четыре компоненты с ненулевой остаточной дисперсией. Оценки относятся к разным шкалам и не доказывают превосходства метода для прогноза.")
def pipeline(s):
    x = s.F.reshape(len(s.F),-1)
    rank = np.linalg.matrix_rank(x-x.mean(0))
    scores = {}
    for scaler in [MinMaxScaler(),StandardScaler()]:
        pipe = Pipeline([("scale",scaler),("pca",PCA(rank-1,svd_solver="full"))])
        pipe.fit(x)
        scores[type(scaler).__name__] = float(pipe.score_samples(x).sum())
    print("Ранг:",rank,"Суммы log L:",scores)
    print("Максимум:",max(scores,key=scores.get))
    fig,ax = plt.subplots(figsize=(8,3))
    p = PCA().fit(x).explained_variance_ratio_.cumsum()
    ax.semilogy(np.arange(1,len(p)+1),p,"o-")
    ax.set(xlabel="Число компонент",ylabel="Накопленная доля дисперсии")
    print("Первые пять долей накопленной дисперсии:",p[:5])
    save_figure(fig,"49_pca")
