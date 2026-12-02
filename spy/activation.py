"""Evaluator-only instrumentation: observe Mesa's existing activation order.

No new shuffling or RNG draws. Instance wrappers are restored in finally.
The order is logged outside the observation allowlist, never passed to LLMs.
"""
from contextlib import contextmanager


@contextmanager
def capture_activation_order(model):
    order = []
    originals = []
    try:
        for agent in list(model.agents):
            original = agent.step
            namespace = vars(agent)
            had_instance_step = 'step' in namespace
            saved = namespace.get('step')
            def traced(*args, _agent=agent, _original=original, **kwargs):
                order.append(int(_agent.unique_id))
                return _original(*args, **kwargs)
            agent.step = traced
            originals.append((agent, had_instance_step, saved))
        yield order
    finally:
        for agent, had_instance_step, saved in originals:
            if had_instance_step:
                agent.step = saved
            else:
                del agent.step
