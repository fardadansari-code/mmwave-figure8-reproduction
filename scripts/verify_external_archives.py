"""Stream-check the two external ZIPs from a mounted Drive; never extract or train."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def file_sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        while block := handle.read(8 * 1024**2):
            h.update(block)
    return h.hexdigest()


def safe_child(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Unsafe archive-relative path')
    target = (root / relative).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError('Archive path escaped selected root')
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--drive-root', default='/content/drive/MyDrive/mmwave_figure8')
    parser.add_argument('--only', choices=['prepared', 'scenarios', 'all'], default='prepared')
    parser.add_argument('--copy-to', help='Optional destination for an additional verified archive copy')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    record = json.loads((repo / 'provenance/external_archives.json').read_text(encoding='utf-8'))
    source_root = Path(args.drive_root).expanduser().resolve()
    selected = [f for f in record['files']
                if args.only == 'all' or f['drive_relative_path'].startswith(args.only + '/')]
    for item in selected:
        source = safe_child(source_root, item['drive_relative_path'])
        if not source.is_file():
            raise FileNotFoundError(f'Mount the original Drive and supply its project root: {source}')
        if source.stat().st_size != item['bytes']:
            raise ValueError(f'Archive size mismatch: {source.name}')
        print(f'Checking actual bytes: {source.name} ({item["bytes"]:,} bytes)', flush=True)
        if file_sha256(source) != item['sha256']:
            raise ValueError(f'Archive SHA-256 mismatch: {source.name}')
        print('PASS source SHA-256:', item['sha256'])
        if args.copy_to:
            target = safe_child(Path(args.copy_to).expanduser().resolve(), item['drive_relative_path'])
            if target == source:
                raise ValueError('Choose a separate backup destination')
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if target.stat().st_size != item['bytes'] or file_sha256(target) != item['sha256']:
                    raise FileExistsError('Existing backup differs; nothing overwritten: ' + str(target))
                print('Existing identical backup verified:', target)
                continue
            partial = target.with_name(target.name + '.partial')
            # Exclusive creation avoids overwriting another interrupted transfer.
            with source.open('rb') as inp, partial.open('xb') as out:
                shutil.copyfileobj(inp, out, length=8 * 1024**2)
            if partial.stat().st_size != item['bytes'] or file_sha256(partial) != item['sha256']:
                raise ValueError('Backup verification failed; partial file retained for inspection')
            partial.rename(target)
            print('PASS verified backup:', target)
    print('Selected archives verified. No extraction, generation or training performed.')


if __name__ == '__main__':
    main()
