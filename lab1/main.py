import argparse, os
from types import SimpleNamespace
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
from src.config import *
from src import environment, io_utils, data_loader, preprocess, stats_analysis
from src import scaling, windows, tensors, matrix_ops, image_proc

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task",type=int,choices=range(1,51))
    parser.add_argument("--menu",action="store_true")
    args = parser.parse_args()
    state = SimpleNamespace(menu=args.menu)
    set_seeds()
    for i,(fn,title,_) in sorted(TASKS.items()):
        if args.task and i>args.task:
            break
        print(f"Вариант 12 | Задание {i}. {title}", flush=True)
        fn(state)


if __name__ == "__main__":
    main()
