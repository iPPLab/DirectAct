"""Export reviewed, Git-tracked source files without local assets or history."""
import argparse
from pathlib import Path
import tarfile
from release_check import ROOT, audit, release_files


def export(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    files = release_files(root)
    if 'scripts/export_code.py' in files and 'scripts/release_check.py' not in files:
        raise ValueError('Review and add scripts/release_check.py to Git before exporting.')
    issues = audit(root, files)
    if issues:
        raise ValueError('Release check failed:\n' + '\n'.join(issues))
    temporary = output.with_name(output.name + '.partial')
    with temporary.open('xb') as stream:
        try:
            with tarfile.open(fileobj=stream, mode='w:gz') as archive:
                for relative in files:
                    source = root / relative
                    info = archive.gettarinfo(str(source), arcname='DirectAct/' + relative)
                    info.uid = info.gid = 0
                    info.uname = info.gname = ''
                    info.mode = 0o755 if source.stat().st_mode & 0o111 else 0o644
                    with source.open('rb') as content:
                        archive.addfile(info, content)
            temporary.rename(output)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    print(export(ROOT, args.output))


if __name__ == '__main__':
    main()
