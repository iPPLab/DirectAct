"""Heuristic release check; report file/category only, never secret values.

Review Git history and binary metadata separately. Public project/model URLs
and upstream attributions are intentionally retained.
"""
import argparse
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
TOP_FILES = {'README.md', 'README_zh.md', '.gitignore', '.gitattributes', 'CITATION.md',
             'CITATION.cff', 'project.json', 'CONTRIBUTING.md', 'THIRD_PARTY_NOTICES.md',
             'LICENSE', 'NOTICE', 'SECURITY.md', 'pyproject.toml', 'uv.lock',
             '.python-version', 'requirements.txt'}
TOP_DIRS = {'.github', 'packages', 'third_party', 'configs', 'evaluation', 'scripts',
            'envs', 'tests', 'docs', 'LICENSES', 'multiroute'}
PRIVATE_DIRS = {'.git', '.internal', '.ssh', '.aws', '.config', '.cache',
                '__pycache__', '.pytest_cache', 'checkpoints', 'runs'}
PRIVATE_SUFFIXES = {'.pyc', '.pyo', '.pem', '.key', '.safetensors', '.npz',
                    '.pt', '.pth', '.twp', '.db', '.sqlite', '.sqlite3'}
PATTERNS = {
    'personal absolute path': re.compile(r'/(?:home|Users)/[A-Za-z0-9_.-]+/|/data/[A-Za-z0-9_.-]*(?:_a100|WorkPlace)/|/mnt/nvme\d+/'),
    'HF access token': re.compile(r'hf_[A-Za-z0-9]{25,}'),
    'GitHub access token': re.compile(r'(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})'),
    'private key': re.compile(r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----'),
    'cloud access key': re.compile(r'\bAKIA[0-9A-Z]{16}\b|\bAIza[\w-]{30,}'),
    'service-account credentials': re.compile(r'"type"\s*:\s*"service_account"'),
    'credential in URL': re.compile(r'https?://[^/\s:@]+:[^/\s@]+@'),
}
PUBLIC_BUCKETS = {'openpi-assets', 'big_vision', 'vertex-model-garden-paligemma-us',
                  'YOUR_SAME_REGION_BUCKET', 'bucket', 'my-lab-models'}


def tracked_files(root):
    result = subprocess.run(['git', '-C', str(root), 'ls-files', '-z'],
                            check=True, capture_output=True)
    return sorted(set(result.stdout.decode().rstrip('\0').split('\0')) - {''})


def release_files(root):
    return [n for n in tracked_files(root)
            if n in TOP_FILES or Path(n).parts[0] in TOP_DIRS]


def audit(root, files):
    issues = []
    for name in files:
        path, relative = root / name, Path(name)
        if path.is_symlink():
            issues.append(f'{name}: symlink is not allowed in the release')
            continue
        if not path.is_file():
            issues.append(f'{name}: tracked file is missing')
            continue
        if (any(p in PRIVATE_DIRS or p.startswith('.venv') for p in relative.parts)
                or relative.suffix in PRIVATE_SUFFIXES
                or (relative.name.startswith('.env') and relative.name != '.env.example')
                or relative.name in {'token', 'stored_tokens', 'credentials.json',
                                     'application_default_credentials.json'}):
            issues.append(f'{name}: local asset or credential file')
            continue
        if path.stat().st_size > 100 * 1024**2:
            issues.append(f'{name}: exceeds source release file-size limit')
            continue
        raw = path.read_bytes()
        if b'\0' in raw[:8192]:
            continue
        try:
            text = raw.decode('utf-8')
        except UnicodeDecodeError:
            continue
        for label, pattern in PATTERNS.items():
            if pattern.search(text):
                issues.append(f'{name}: {label}')
        if any(b not in PUBLIC_BUCKETS and b != '...'
               for b in re.findall(r'gs://([\w.-]+)', text)):
            issues.append(f'{name}: review non-public or unrecognized GCS bucket')
    return issues


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    files = tracked_files(ROOT)
    issues = audit(ROOT, files)
    if issues:
        print('\n'.join(issues))
        raise SystemExit(1)
    print(f'Checked {len(files)} tracked files: no configured private-data patterns found.')


if __name__ == '__main__':
    main()
