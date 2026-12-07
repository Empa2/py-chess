"""Export fresh Numba code generation artifacts; not a speed benchmark.

Run in a fresh process: python -m benchmarks.inspect_codegen --name V6b
"""
from __future__ import annotations

import argparse
import hashlib
import io
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import warnings
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    try:
        return subprocess.check_output(
            ['git', *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return 'unavailable'


def metrics(ir, asm):
    # Static text counts across the entire emitted module, including wrappers.
    # These are NOT runtime instruction counts or a reliable spill count.
    patterns = {
        'IR definitions': (ir, r'^define\b'),
        'IR call sites': (ir, r'\b(?:call|invoke)\s'),
        'IR load sites': (ir, r'\bload\s'),
        'IR store sites': (ir, r'\bstore\s'),
        'IR integer extensions': (ir, r'\b(?:sext|zext)\s'),
        'IR truncations': (ir, r'\btrunc\s'),
        'IR branches': (ir, r'^\s*(?:br|switch)\s'),
        'Assembly call sites (x86)': (asm, r'^\s*callq?\s'),
        'Assembly stack-register references (x86)': (asm, r'%(?:rsp|rbp|esp|ebp)\b'),
    }
    return {name: len(re.findall(pattern, source, re.M))
            for name, (source, pattern) in patterns.items()}


def export_dispatcher(dispatcher, name, output):
    signatures = list(dispatcher.signatures)
    if not signatures:
        raise RuntimeError(f'{name}: no compiled signatures after warmup')
    summary = [f'\n{name}: {len(signatures)} signature(s)']
    for i, sig in enumerate(signatures, 1):
        stem = name if len(signatures) == 1 else f'{name}_{i:02d}'
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            ir = dispatcher.inspect_llvm(sig)
            asm = dispatcher.inspect_asm(sig)
        if (not ir or not asm or not re.search(r'^define\b', ir, re.M)
                or any('inspection disabled' in str(w.message).lower() for w in caught)):
            raise RuntimeError(f'{stem}: native code unavailable; fresh compilation required')
        types = io.StringIO()
        dispatcher.inspect_types(file=types, signature=sig)
        for suffix, content in [('ll', ir), ('asm', asm), ('_types.txt', types.getvalue())]:
            filename = stem + ('.' + suffix if suffix in ('ll', 'asm') else suffix)
            (output / filename).write_text(content, encoding='utf-8')
        summary.extend([f'  {stem}: {sig}', f'  LLVM text bytes: {len(ir.encode())}',
                        f'  Assembly text bytes: {len(asm.encode())}'])
        summary.extend(f'  {k}: {v}' for k, v in metrics(ir, asm).items())
        summary.extend(f'  Inspection warning: {w.message}' for w in caught)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True, help='Unique label, e.g. V6b')
    parser.add_argument('--depth', type=int, default=3)
    parser.add_argument('--net', type=Path, default=None)
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.name):
        parser.error('--name must contain only letters, digits, underscores or hyphens')
    if args.depth < 2:
        parser.error('--depth must be >= 2')
    output = (args.output or ROOT / 'benchmarks' / 'results' / 'codegen' / args.name).resolve()
    if output.exists():
        parser.error(f'Output already exists: {output}; choose a new name or path')
    if 'numba' in sys.modules:
        parser.error('Numba already imported; run in a fresh Python process')
    output.mkdir(parents=True)
    # Set before importing Numba or the engine. Never delete the normal cache.
    with tempfile.TemporaryDirectory(prefix='pychess-codegen-') as cache:
        os.environ['NUMBA_CACHE_DIR'] = cache
        import numpy as np
        import numba
        import llvmlite
        from llvmlite import binding as llvm
        # Import the module explicitly even if engine/__init__.py exports search().
        import importlib
        search_module = importlib.import_module('engine.search')
        if numba.config.DISABLE_JIT:
            raise RuntimeError('NUMBA_DISABLE_JIT must be off')
        if not Path(numba.config.CACHE_DIR).resolve().is_relative_to(Path(cache).resolve()):
            raise RuntimeError('Numba did not select the isolated cache directory')
        source = Path(search_module.__file__)
        lines = [f'Run: {args.name}', f'Git commit: {git("rev-parse", "HEAD")}',
                 f'Git tracked changes: {git("status", "--porcelain", "--untracked-files=no") or "none"}',
                 f'Search SHA256: {hashlib.sha256(source.read_bytes()).hexdigest()}',
                 f'Python: {sys.version}', f'Platform: {platform.platform()}',
                 f'NumPy: {np.__version__}', f'Numba: {numba.__version__}',
                 f'llvmlite: {llvmlite.__version__}', f'LLVM: {llvm.llvm_version_info}',
                 f'Host CPU: {llvm.get_host_cpu_name()}', f'Host CPU features: {llvm.get_host_cpu_features().flatten()}',
                 f'NUMBA_CPU_NAME: {numba.config.CPU_NAME}', f'NUMBA_CPU_FEATURES: {numba.config.CPU_FEATURES}',
                 f'NUMBA_OPT: {numba.config.OPT}', f'Warmup depth: {args.depth}',
                 'Warmup: start position, static LMR, 1 MiB TT',
                 'Static counts cover emitted modules (including wrappers and linked helpers).',
                 'Text size is not native machine code size; stack references are not spill counts.']
        print('Compiling search with a fresh isolated Numba cache...', flush=True)
        start = perf_counter()
        result = search_module.search(max_depth=args.depth, tt_mb=1, verbose=False,
                                      dynamic_lmr=False, net_path=args.net)
        lines.append(f'Warmup wall time (includes compilation): {perf_counter()-start:.3f} s')
        lines.append(f'Warmup result: {result["bestmove"]}, score={result["score"]}, depth={result["depth"]}')
        for name, attr in [('negamax', '_negamax_iterative'), ('quiescence', '_quiescence_iterative'), ('root', '_root')]:
            print(f'Exporting {name}...', flush=True)
            lines.extend(export_dispatcher(getattr(search_module, attr), name, output))
        (output / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Saved: {output}')


if __name__ == '__main__':
    main()
