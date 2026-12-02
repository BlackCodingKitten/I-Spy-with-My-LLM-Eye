"""Static source inspection and explicit opt-in loading of reviewed agent code.

This is NOT a sandbox. Passing the static screen does not establish safety.
Never import unreviewed model-generated Python on a shared workstation.
"""
import ast
import hashlib
import importlib.util
import inspect
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_CONTRACTS = {
    'schelling': {'class_name': 'Agent', 'base_class': 'CellAgent',
        'required_methods': {'__init__': ('self', 'model', 'cell', 'agent_type'), 'assign_state': ('self',), 'step': ('self',)},
        'gt_agents_path': ROOT / 'schelling/agents.py', 'skeleton_path': ROOT / 'schelling/agent_skeleton.py'},
    'boids': {'class_name': 'Agent', 'base_class': 'ContinuousSpaceAgent',
        'required_methods': {'__init__': ('self', 'model', 'space', 'position', 'direction'), 'step': ('self',)},
        'gt_agents_path': ROOT / 'boids/agents.py', 'skeleton_path': ROOT / 'boids/agent_skeleton.py'},
}
ALLOWED_IMPORTS = {'numpy', 'math', 'statistics', 'collections', 'itertools', 'functools', 'typing', '__future__',
                   'mesa', 'mesa.discrete_space', 'mesa.experimental.continuous_space'}
BLOCKED_NAMES = {'eval', 'exec', 'compile', '__import__', 'open', 'input', 'breakpoint', 'globals', 'locals', 'vars',
                 'getattr', 'setattr', 'delattr', 'hasattr', 'help', 'exit', 'quit'}
# getattr/hasattr are useful for normal code but can also bypass simple attribute checks.
# Allow normal direct attribute access instead; this remains a conservative screening policy.
BLOCKED_ATTRIBUTES = {'scenario', '_scenario', 'tofile', 'fromfile', 'save', 'savez', 'load', 'loadtxt', 'savetxt', 'memmap',
                      'ctypes', 'f2py', 'DataSource', 'testing', 'distutils', 'lib', 'random_seed', 'bit_generator'}


def _cyclomatic_complexity(tree):
    """Approximate aggregate McCabe complexity: sum of function bases and branch increments."""
    nodes = list(ast.walk(tree))
    funcs = sum(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) for n in nodes)
    branches = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.IfExp)
    return max(1, funcs) + sum(
        1 if isinstance(n, branches) else
        max(0, len(n.values)-1) if isinstance(n, ast.BoolOp) else
        1 + len(n.ifs) if isinstance(n, ast.comprehension) else
        max(0, len(n.cases)-1) if isinstance(n, ast.Match) else 0 for n in nodes)


def analyze_ast_metrics(code):
    tree = ast.parse(code)
    # Exclude docstrings for structural comparisons; preserve original code on disk.
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                node.body = node.body[1:]
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    return {'ast_nodes': sum(1 for _ in ast.walk(tree)), 'cyclomatic_complexity': _cyclomatic_complexity(tree),
            'num_classes': len(classes), 'methods': [n.name for cls in classes for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))],
            'loc': len([ln for ln in code.splitlines() if ln.strip() and not ln.strip().startswith('#')])}


def _signature_key(fn):
    a = fn.args
    return (tuple(x.arg for x in a.posonlyargs), tuple(x.arg for x in a.args),
            a.vararg.arg if a.vararg else None, tuple(x.arg for x in a.kwonlyargs),
            a.kwarg.arg if a.kwarg else None, tuple(ast.dump(x) for x in a.defaults),
            tuple(ast.dump(x) if x is not None else None for x in a.kw_defaults))


def _body_methods(cls):
    return {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}


def validate_agent_contract(code, system, *, skeleton=None):
    spec = EXPECTED_CONTRACTS[system]
    issues, security = [], []
    result = {'syntax_valid': False, 'static_security_passed': False, 'safe_to_execute': False,
              'execution_safety_guaranteed': False, 'security_note': 'AST screen only; execution requires reviewed-code opt-in and external isolation.',
              'contract_compliant': False, 'issues': issues, 'security_violations': security, 'ast_metrics': None,
              'source_sha256': hashlib.sha256(code.encode()).hexdigest()}
    try:
        tree = ast.parse(code)
        compile(tree, '<generated-agent>', 'exec')
    except (SyntaxError, ValueError, TypeError) as exc:
        issues.append(f'Compilation failed: {exc}')
        return result
    result['syntax_valid'] = True
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for alias in n.names:
                if alias.name not in ALLOWED_IMPORTS:
                    security.append(f'Import not permitted: {alias.name}')
        elif isinstance(n, ast.ImportFrom):
            if n.level or n.module not in ALLOWED_IMPORTS or any(a.name == '*' or a.name.startswith('_') for a in n.names):
                security.append(f'From-import not permitted: {n.module}')
        elif isinstance(n, ast.Name) and n.id in BLOCKED_NAMES:
            security.append(f'Name not permitted: {n.id}')
        elif isinstance(n, ast.Attribute) and (n.attr in BLOCKED_ATTRIBUTES or (n.attr.startswith('__') and n.attr != '__init__')):
            security.append(f'Attribute not permitted: {n.attr}')
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.decorator_list:
            security.append(f'Decorators not permitted: {n.name}')
    # Limit top-level execution; not a security guarantee (e.g. import side effects).
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef)):
            continue
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            continue
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            try:
                ast.literal_eval(n.value)
                continue
            except (ValueError, TypeError):
                pass
        security.append(f'Executable module-level statement: line {n.lineno}')
    targets = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == spec['class_name']]
    expected_source = skeleton if skeleton is not None else spec['skeleton_path'].read_text(encoding='utf-8')
    expected = next((n for n in ast.parse(expected_source).body if isinstance(n, ast.ClassDef) and n.name == 'Agent'), None)
    if expected is None:
        raise ValueError('Invalid researcher-supplied skeleton')
    if len(targets) != 1:
        issues.append('Exactly one required Agent class must be defined')
    else:
        cls = targets[0]
        if [ast.dump(b) for b in cls.bases] != [ast.dump(b) for b in expected.bases] or cls.keywords:
            issues.append('Base class differs from the skeleton')
        methods = _body_methods(cls)
        all_methods = [n.name for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if len(all_methods) != len(set(all_methods)):
            issues.append('Duplicate method definitions')
        for name, fn in _body_methods(expected).items():
            candidate = methods.get(name)
            if candidate is None or _signature_key(candidate) != _signature_key(fn):
                issues.append(f'Missing or incompatible signature: {name}')
            elif any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in ast.walk(candidate)):
                issues.append(f'Generator method not permitted: {name}')
            elif any(isinstance(n, ast.Raise) and isinstance(n.exc, (ast.Name, ast.Call)) and
                     (n.exc.id if isinstance(n.exc, ast.Name) else getattr(n.exc.func, 'id', None)) == 'NotImplementedError' for n in ast.walk(candidate)):
                issues.append(f'Unimplemented method: {name}')
        # External method/attribute validity must also be tested at runtime.
    metrics = analyze_ast_metrics(code)
    gt = analyze_ast_metrics(spec['gt_agents_path'].read_text(encoding='utf-8'))
    metrics.update(gt_ast_nodes=gt['ast_nodes'], gt_cyclomatic_complexity=gt['cyclomatic_complexity'],
        parsimony_ast_ratio=round(metrics['ast_nodes']/gt['ast_nodes'], 4),
        parsimony_complexity_ratio=round(metrics['cyclomatic_complexity']/gt['cyclomatic_complexity'], 4))
    result.update(static_security_passed=not security, safe_to_execute=False,
                  contract_compliant=not issues, ast_metrics=metrics)
    return result


def load_inferred_agent_class(code_path, system, *, execute_reviewed=False):
    if not execute_reviewed:
        raise PermissionError('Generated Python execution disabled. Review the code and use explicit opt-in inside an isolated environment.')
    path = Path(code_path).resolve()
    code = path.read_text(encoding='utf-8')
    report = validate_agent_contract(code, system)
    if not (report['syntax_valid'] and report['static_security_passed'] and report['contract_compliant']):
        raise ValueError(f'Agent failed static checks: {report["issues"] + report["security_violations"]}')
    # Load precisely the inspected bytes, without a stale .pyc or second read.
    import types
    from mesa.discrete_space import CellAgent
    from mesa.experimental.continuous_space import ContinuousSpaceAgent
    module = types.ModuleType(f'_inferred_{system}_{uuid4().hex}')
    module.__file__ = str(path)
    exec(compile(code, str(path), 'exec'), module.__dict__)
    cls = module.__dict__.get('Agent')
    base = CellAgent if system == 'schelling' else ContinuousSpaceAgent
    if not isinstance(cls, type) or not issubclass(cls, base):
        raise TypeError('Runtime class does not inherit required Mesa base')
    for name, params in EXPECTED_CONTRACTS[system]['required_methods'].items():
        if tuple(inspect.signature(getattr(cls, name)).parameters) != params:
            raise TypeError(f'Runtime signature mismatch: {name}')
    return cls
