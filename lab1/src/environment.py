from .config import task
from importlib.metadata import version
import platform


@task(0, "Подготовка рабочего места",
      "Проект выполнен в отдельном виртуальном окружении Windows. Проверены версии библиотек для обработки таблиц, численных расчётов, визуализации и работы с тензорами.")
def versions(s):
    print("Python",platform.python_version())
    for name in ["numpy","pandas","scipy","openpyxl","matplotlib",
                 "scikit-learn","tensorflow","torch","keras","Pillow"]:
        print(name, version(name))
