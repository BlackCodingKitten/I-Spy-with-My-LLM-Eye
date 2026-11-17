"""Continuous observer: every Mesa step is saved without omission."""
from pathlib import Path
import sys

if __name__ == '__main__' and str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_observer_src.observer_core import cli, install_listener


def install_continuous_silent_listener(model_class):
    return install_listener(model_class, mode='continuous')


if __name__ == '__main__':
    cli('continuous')
