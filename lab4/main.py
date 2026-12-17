from pathlib import Path
import subprocess
import sys
from src.plots import draw


if __name__ == '__main__':
    for folder in ['models', 'output']:
        Path(folder).mkdir(exist_ok=True)
    if '--plots' not in sys.argv:
        for module in ('src.learn', 'src.cnn'):
            subprocess.run([sys.executable, '-m', module], check=True)
    draw()
    subprocess.run([sys.executable, 'verify.py'], check=True)
