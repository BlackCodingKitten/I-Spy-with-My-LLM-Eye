"""Block observer: 5 snapshots, one every 10 simulation steps."""
from pathlib import Path
import sys

if __name__ == '__main__' and str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_observer_src.observer_core import cli, install_listener


def install_silent_listener(model_class):
    return install_listener(model_class, mode='block')


if __name__ == '__main__':
    cli('block')
