"""Exercise the publication guard with disposable local Git objects, without pushing."""
from io import BytesIO
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import check_v9_publish as guard


class PublicationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        db = Path(temp.name, "probe.git")
        env = {k:v for k,v in os.environ.items() if not k.startswith("GIT_")}
        env.update(GIT_DIR=str(db), GIT_AUTHOR_NAME="test", GIT_COMMITTER_NAME="test",
                   GIT_AUTHOR_EMAIL="test@localhost", GIT_COMMITTER_EMAIL="test@localhost")
        context = patch.dict(os.environ, env, clear=True)
        context.start()
        self.addCleanup(context.stop)
        guard.git("init", "--bare", "--quiet", "--object-format=sha1", str(db))

    def make(self, data, name="readme.md", parent=None):
        oid = guard.git("hash-object", "-w", "--stdin", data=data).strip()
        tree = guard.git("mktree", data=b"100644 blob "+oid+b"\t"+name.encode()+b"\n").decode().strip()
        args = ["-p",parent] if parent else []
        return guard.git("commit-tree", tree, *args, "-m", "test").decode().strip()

    def test_ref(self):
        parent = self.make(b"one")
        child = self.make(b"two", parent=parent)
        def push(ref=guard.REF, new=child, old=parent, dedicated=True):
            return guard.update_tips([f"HEAD {new} {ref} {old}\n"], dedicated)
        self.assertEqual(push(), [child])
        self.assertEqual(push(old="0"*40), [child])
        self.assertEqual(push(ref="refs/heads/other", dedicated=False), [])
        for ref in [guard.LEGACY,"refs/heads/mistyped","refs/tags/wrong"]:
            with self.assertRaises(ValueError):
                push(ref)
        with self.assertRaises(ValueError):
            push(new="0"*40)
        with self.assertRaises(subprocess.CalledProcessError):
            push(new=parent, old=child)

    def test_history(self):
        old = self.make(b"video", "clip.mp4")
        with self.assertRaises(ValueError):
            guard.check(self.make(b"removed", parent=old))
        clean = self.make(b"one")
        two = self.make(b"two", parent=clean)
        size = guard.check(two)
        self.assertEqual((size["tree_bytes"],size["commits"]), (3,2))
        with patch.object(guard, "LIMIT", size["reachable_bytes"]-1):
            with self.assertRaises(ValueError):
                guard.check(two)
        for bad in [b"A"*4100, (b"a"*70+b"\n")*80, b"A\x00B"]:
            with self.assertRaises(ValueError):
                guard.check(self.make(bad))

    def test_disguised_media(self):
        img = Image.new("RGB", (8,8), "green")
        stream = BytesIO()
        img.save(stream, format="PNG")
        guard.still(stream.getvalue(), "png")
        with self.assertRaises(ValueError):
            guard.still(stream.getvalue()+b"extra", "png")
        stream = BytesIO()
        img.save(stream, format="PNG", save_all=True, append_images=[Image.new("RGB", (8,8), "red")])
        with self.assertRaises(ValueError):
            guard.still(stream.getvalue(), "png")


if __name__ == "__main__":
    unittest.main()
