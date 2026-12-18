#!/usr/bin/env python3
"""Generate SSB data once per size and configure an isolated Crystal source copy."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess


def run(args, cwd):
    print('+', ' '.join(map(str, args)), flush=True)
    subprocess.run(list(map(str, args)), cwd=cwd, check=True)


def prepare(source, cache, work, gib, scale_factor, variant, jobs):
    # LINEORDER has fourteen int32 columns and strings of 16, 1, 10 bytes.
    sf = scale_factor
    if sf is None:
        sf = (gib * 2**30 + 6_000_000 * 83 - 1) // (6_000_000 * 83)
    if sf >= 300:
        raise ValueError('Crystal requires SF < 300 (32-bit order keys); use a smaller size')
    cache.mkdir(parents=True, exist_ok=True)
    data = cache / 'columnar'
    manifest = cache / 'dataset.json'
    if not manifest.exists():
        # An interrupted attempt may have left files: rebuild only this owned cache.
        generator = cache / 'dbgen'
        loader = cache / 'loader'
        for src, dst in ((source / 'test/ssb/dbgen', generator),
                         (source / 'test/ssb/loader', loader)):
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        # The bundled generator predates C11, which removed gets().
        path = generator / 'bm_utils.c'
        text = path.read_text().replace('#include <malloc.h>', '#include <stdlib.h>')
        text = text.replace('gets(reply);',
                            'if (fgets(reply, sizeof(reply), stdin) == NULL) return 0;')
        path.write_text(text)
        # Keep K&R declarations/implicit int supported on modern compilers.
        path = generator / 'makefile'
        with path.open('a') as stream:
            stream.write('\nCFLAGS += -std=gnu89\n')
        # Crystal reads raw columns, but upstream inserts headers after BLOCKNUM.
        path = loader / 'load_modified.c'
        path.write_text(path.read_text().replace('writeHeader = 1;', 'writeHeader = 0;'))
        # -B also forces upstream's legacy SCCS checkout rules for source files.
        # Clean copied build artifacts instead, then rebuild from existing sources.
        run(['make', 'clean'], generator)
        run(['make', f'-j{jobs}', 'dbgen'], generator)
        run(['make', '-B', f'-j{jobs}', 'loader'], loader)
        run(['./dbgen', '-f', '-s', sf, '-T', 'a'], generator)
        run(['python3', 'convert.py', str(generator) + '/'], loader)
        data.mkdir(exist_ok=True)
        run(['./loader', '--lineorder', generator / 'lineorder.tbl',
             '--ddate', generator / 'date.tbl', '--customer', generator / 'customer.tbl.p',
             '--supplier', generator / 'supplier.tbl.p', '--part', generator / 'part.tbl.p',
             '--datadir', data], loader)
        lengths = {}
        for macro, table, filename in [('LO', 'LINEORDER', 'lineorder.tbl'),
                                      ('P', 'PART', 'part.tbl'), ('S', 'SUPPLIER', 'supplier.tbl'),
                                      ('C', 'CUSTOMER', 'customer.tbl'), ('D', 'DDATE', 'date.tbl')]:
            with (generator / filename).open('rb') as stream:
                count = sum(1 for _ in stream)
            if not 0 < count <= 2**31 - 1 or (data / (table + '0')).stat().st_size != count * 4:
                raise ValueError(f'Invalid generated {table} row count or column size')
            lengths[macro] = count
        metadata = dict(requested_gib=gib, scale_factor=sf, lengths=lengths,
                        columnar_bytes=sum(p.stat().st_size for p in data.iterdir()))
        manifest.write_text(json.dumps(metadata, indent=2) + '\n')
        for path in generator.glob('*.tbl*'):
            path.unlink()
    metadata = json.loads(manifest.read_text())
    print(json.dumps(metadata, indent=2), flush=True)
    work.mkdir(parents=True, exist_ok=True)
    for name in ('src', 'crystal', 'cub'):
        shutil.copytree(source / name, work / name)
    shutil.copy2(source / 'Makefile', work / 'Makefile')
    for name in ('bin/ssb', 'obj/ssb'):
        (work / name).mkdir(parents=True)
    header = work / 'src/ssb/ssb_utils.h'
    settings = '#define SF %d\n#define DATA_DIR %s\n' % (sf, json.dumps(str(data) + '/'))
    settings += ''.join(f'#define {key}_LEN {value}\n' for key, value in metadata['lengths'].items())
    text, count = re.subn(r'#define SF\b.*?#endif', lambda _: settings, header.read_text(), count=1, flags=re.S)
    if count != 1:
        raise ValueError('Unrecognized Crystal dataset configuration')
    header.write_text(text)
    gpu = work / 'src/ssb/gpu_utils.h'
    text = re.sub(r'^\s*#define\s+(COPY|PREF)\s*$', '', gpu.read_text(), flags=re.M)
    defines = ('#define COPY\n' if variant in ('memadvise', 'both') else '')
    defines += '#define PREF\n' if variant in ('pref', 'both') else ''
    gpu.write_text(defines + text)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'cache', 'work'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--gib', type=int)
    parser.add_argument('--scale-factor', type=int)
    parser.add_argument('--variant', choices=['none', 'memadvise', 'pref', 'both'], required=True)
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    if (args.gib is None) == (args.scale_factor is None):
        parser.error('exactly one of --gib or --scale-factor is required')
    if args.gib is not None and args.gib <= 0:
        parser.error('--gib must be positive')
    if args.scale_factor is not None and args.scale_factor <= 0:
        parser.error('--scale-factor must be positive')
    prepare(**vars(args))
