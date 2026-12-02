"""Gemma 4 checkpoint selection."""
from spy.models.runner import main, run as _run

CHECKPOINTS = {'e4b': 'google/gemma-4-E4B-it', '12b': 'google/gemma-4-12B-it', '31b': 'google/gemma-4-31B-it'}
MODEL_ID = CHECKPOINTS['e4b']


def run(*args, **kwargs):
    kwargs.setdefault('model_id', MODEL_ID)
    return _run(*args, **kwargs)


if __name__ == '__main__':
    main(CHECKPOINTS, 'e4b')
