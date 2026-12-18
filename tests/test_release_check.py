"""Release boundaries: local files, secrets and account metadata stay private."""
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from export_code import export
from release_check import audit


class ReleaseCheck(unittest.TestCase):
    def test_export_omits_untracked_and_account_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(['git', 'init', '-q', str(root)], check=True)
            (root / 'README.md').write_text('Example project\n')
            (root / 'docs').mkdir()
            (root / 'docs' / 'local.txt').write_text('not reviewed for publication')
            subprocess.run(['git', '-C', str(root), 'add', 'README.md'], check=True)
            with tarfile.open(export(root, root / 'source.tar.gz')) as archive:
                self.assertEqual(archive.getnames(), ['DirectAct/README.md'])
                item = archive.getmembers()[0]
                self.assertEqual((item.uid, item.gid, item.uname, item.gname), (0, 0, '', ''))

    def test_findings_do_not_echo_secret_values(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fake = 'hf_' + 'x' * 30
            (root / 'example.py').write_text('token = "' + fake + '"')
            issues = audit(root, ['example.py'])
            self.assertTrue(issues)
            self.assertNotIn(fake, str(issues))

    def test_private_assets_and_symlinks_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / '.env').write_text('EXAMPLE=private')
            (root / 'link').symlink_to(root / '.env')
            self.assertEqual(len(audit(root, ['.env', 'link'])), 2)

    def test_public_downloads_allowed_private_bucket_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            p = root / 'README.md'
            p.write_text('https://huggingface.co/yuanhao-guo/DirectAct\ngs://openpi-assets/model')
            self.assertFalse(audit(root, ['README.md']))
            p.write_text('gs://' + 'example-private-training-store/checkpoint')
            self.assertTrue(audit(root, ['README.md']))


if __name__ == '__main__':
    unittest.main()
