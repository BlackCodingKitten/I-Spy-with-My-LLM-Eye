"""Qwen3.5 checkpoint selection."""
from spy.models.runner import main, run as _run

CHECKPOINTS = {'4b': 'Qwen/Qwen3.5-4B', '9b': 'Qwen/Qwen3.5-9B', '27b': 'Qwen/Qwen3.5-27B'}
MODEL_ID = CHECKPOINTS['9b']


def run(*args, **kwargs):
    kwargs.setdefault('model_id', MODEL_ID)
    return _run(*args, **kwargs)


if __name__ == '__main__':
    main(CHECKPOINTS, '9b')
