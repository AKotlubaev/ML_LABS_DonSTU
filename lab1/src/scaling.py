from sklearn.preprocessing import MinMaxScaler, StandardScaler
from .io_utils import *


@task(34, "Сравнение масштабирования со scikit-learn",
      "Обработаны все пять признаков. На графиках для x1 пунктирная линия библиотеки накладывается на результат собственной реализации.")
def compare(s):
    s.models = [MinMaxScaler(), StandardScaler()]
    fig, axes = plt.subplots(2,1,figsize=(9,5))
    data = {}
    for ax, model, z in zip(axes,s.models,[s.U,s.Z]):
        name = type(model).__name__
        ref = model.fit_transform(s.X)
        print(name, "max |Δ| =", np.max(abs(ref-z)))
        np.testing.assert_allclose(z,ref,rtol=0,atol=1e-10)
        data[name+"_own"],data[name+"_sk"] = z[:,0],ref[:,0]
        ax.plot(z[:80,0],label="Собственная")
        ax.plot(ref[:80,0],"--",label=name)
        ax.legend()
        ax.set_ylabel("x1")
    axes[-1].set_xlabel("Номер наблюдения")
    write_table(pd.DataFrame(data),"34_compare")
    save_figure(fig,"34_scalers")


@task(35, "Инверсия преобразований",
      "Обратное преобразование выполнено обеими реализациями. Порог абсолютной ошибки равен 10⁻¹⁰.")
def inverse(s):
    for model in [s.mm, s.std] + s.models:
        x = model.inverse_transform(model.transform(s.X))
        print(type(model).__name__,np.max(abs(x-s.X)))
        assert np.allclose(x,s.X,rtol=0,atol=1e-10)
