from .config import *


@task(38, "Тензор TensorFlow",
      "Исходная матрица признаков преобразована в тензор одинарной точности без изменения числа строк и столбцов.")
def tensorflow(s):
    import tensorflow as tf
    tf.random.set_seed(SEED)
    s.tf = tf.constant(s.X, dtype=tf.float32)
    print("TensorFlow",tf.__version__,s.tf.shape,s.tf.dtype)
    print(s.tf[:2].numpy())


@task(39, "Тензор PyTorch",
      "Проверено поэлементное совпадение тензоров обеих библиотек после приведения к float32.")
def pytorch(s):
    import torch
    torch.manual_seed(SEED)
    s.pt = torch.tensor(s.X,dtype=torch.float32)
    print("PyTorch",torch.__version__,s.pt.shape,s.pt.dtype)
    print(s.pt[:2])
    assert np.array_equal(s.pt.numpy(),s.tf.numpy())


@task(40, "Случайные тензоры",
      "Элементы A — целые числа от 0 до 9, W имеет стандартное нормальное распределение, а B — равномерное на полуинтервале от 0 до 1.")
def random_tensors(s):
    import tensorflow as tf
    n,m = s.tf.shape
    k,p = 5,4
    s.A = tf.random.uniform((k,n),0,10,dtype=tf.int32)
    s.W = tf.random.normal((m,p))
    s.B = tf.random.uniform((k,p))
    for name,z in zip("AWB",[s.A,s.W,s.B]):
        print(name,z.shape,z.dtype,z.numpy()[0,:4])


@task(41, "Вычисление AXW + B в TensorFlow",
      "Матрица A приведена к типу X. После двух матричных умножений размер результата совпадает с размером слагаемого B.")
def tf_product(s):
    import tensorflow as tf
    a = tf.cast(s.A,tf.float32)
    s.result = (a @ s.tf @ s.W + s.B).numpy()
    print(s.result)


@task(42, "Вычисление AXW + B в PyTorch",
      "В PyTorch переданы те же A, W и B. Погрешность сравнения учитывает порядок суммирования чисел одинарной точности.")
def pt_product(s):
    import torch
    a,w,b = [torch.tensor(z.numpy(),dtype=torch.float32)
             for z in [s.A,s.W,s.B]]
    res = (a @ s.pt @ w + b).numpy()
    print(res)
    print("Максимальная разность:",abs(res-s.result).max())
    np.testing.assert_allclose(res,s.result,atol=.003,rtol=1e-4)


@task(43, "Матрицы T, P, Q",
      "Для поэлементной операции подготовлены три случайные матрицы одной формы. Все подкоренные значения положительны.")
def matrices(s):
    s.triple = np.random.default_rng(SEED).random((3,3,10))
    for key,m in zip("TPQ",s.triple):
        print(key,m.shape,"min =",m.min(),"max =",m.max())
    assert s.triple[2].min()>0


@task(44, "Поэлементная операция в Keras",
      "Для каждого элемента вычислен модуль разности синуса T и произведения экспоненты P на квадратный корень из Q.")
def keras_formula(s):
    from keras import ops
    t,p,q = map(ops.convert_to_tensor,s.triple)
    v = ops.abs(ops.sin(t)-ops.exp(p)*ops.sqrt(q))
    s.v = ops.convert_to_numpy(v)
    print(s.v)


@task(45, "Проверка формулы в PyTorch",
      "Второй расчёт использует исходные матрицы без повторной генерации. Сопоставлены все 30 элементов.")
def torch_formula(s):
    import torch
    t,p,q = map(torch.from_numpy,s.triple)
    v = torch.abs(torch.sin(t)-torch.exp(p)*torch.sqrt(q)).numpy()
    print(v)
    print("Максимальная разность:",abs(v-s.v).max())
    np.testing.assert_allclose(v,s.v,atol=1e-6)
