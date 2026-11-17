"""One-JSON-object-per-line subprocess protocol for a future Java MultiVeStA bridge.

Launch: python -u bridge.py
Input: {"cmd":"reset","seed":42}; {"cmd":"next"};
       {"cmd":"eval","observable":"..."}; {"cmd":"state"}
Output: {"ok":true,"result":...} or {"ok":false,"error":"..."}.
No unsolicited output is written to stdout.
"""

import json
import sys

from adapter import SimulationAdapter


def serve():
    adapter = SimulationAdapter()
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            command = json.loads(line)
            name = command.get('cmd')
            if name == 'reset':
                result = adapter.reset(command.get('seed', 42))
            elif name == 'next':
                result = adapter.next()
            elif name == 'eval':
                result = adapter.eval(str(command['observable']))
            elif name == 'state':
                result = adapter.state()
            else:
                raise ValueError('Unknown command: ' + repr(name))
            response = {'ok': True, 'result': result}
        except Exception as exc:
            response = {'ok': False, 'error': str(exc)}
        print(json.dumps(response, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == '__main__':
    serve()
