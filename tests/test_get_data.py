"""setup/get_data.py · setup/check.py 의 Hugging Face 길 시험 — 가짜 huggingface.co 와 가짜 저장소 호스트 (CDN) 를 이 컴퓨터에 띄운다 (네트워크 · GPU 없음).
    python3 -I -m unittest discover -s tests -v
확인하는 것: 토큰은 huggingface.co 에만 가고 다른 호스트로 넘겨질 때 떨어진다 · 이어받기 · 틀린 토큰 · 없는 조각이면 아무것도 안 받는다 ·
올려 둔 사본이 있으면 묻지 않는다 · 받은 tar 는 풀고 지운다 · 화면에 저장소 이름 · 토큰이 안 나온다 · check 의 판별 보고.
"""
import contextlib
import hashlib
import http.server
import io
import os
import sys
import tarfile
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "setup"))
import check as C  # noqa: E402
import get_data as G  # noqa: E402

REPO, TOKEN = "some-user/some-data", "hf_" + "Ab1" * 11                                    # 지어낸 값
BAD = "hf_" + "Zz9" * 11


def make_tar(names):
    """data/ 아래 작은 파일들로 된 tar (바이트)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for n in names:
            body = (n * 50).encode()
            ti = tarfile.TarInfo(n)
            ti.size = len(body)
            t.addfile(ti, io.BytesIO(body))
    return buf.getvalue()


BLOBS = {"a_00.tar": make_tar(["data/x/1.txt", "data/x/2.txt"]), "a_01.tar": make_tar(["data/y/3.txt"]),
         "rel.tar": make_tar(["data/z/4.txt"])}
BIG = bytes(range(256)) * 4096                                                                # 1 MiB — 이어받기 시험


class HubHandler(http.server.BaseHTTPRequestHandler):
    """가짜 huggingface.co: 토큰을 확인하고 다른 호스트 (CDN) 의 서명된 주소로 넘긴다. rel.tar 는 같은 호스트 안에서 한 번 더 넘긴다."""

    def log_message(self, *a):
        pass

    def do_GET(self):
        sv = self.server
        auth = self.headers.get("Authorization")
        sv.seen.append((self.path, auth, self.headers.get("Range")))
        pre = f"/datasets/{REPO}/resolve/main/"
        code, loc = 404, None
        if auth != f"Bearer {TOKEN}":
            code = 401
        elif self.path == "/same/rel.tar":
            code, loc = 302, f"{sv.cdn}/blob/rel.tar?sig=1"
        elif self.path.startswith(pre) and self.path[len(pre):] in sv.blobs:
            name = self.path[len(pre):]
            code, loc = 302, ("/same/rel.tar" if name == "rel.tar" else f"{sv.cdn}/blob/{name}?sig=1")
        self.send_response(code)
        if loc:
            self.send_header("Location", loc)
        self.send_header("Content-Length", "0")
        self.end_headers()


class CdnHandler(http.server.BaseHTTPRequestHandler):
    """가짜 저장소 호스트: 서명된 주소에 토큰이 붙어 오면 거절한다. 범위 요청에 206 으로 답한다."""

    def log_message(self, *a):
        pass

    def do_GET(self):
        sv = self.server
        sv.seen.append((self.path, self.headers.get("Authorization"), self.headers.get("Range")))
        name = self.path.split("/blob/", 1)[-1].split("?", 1)[0]
        if self.headers.get("Authorization") or name not in sv.blobs:
            self.send_response(400)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        data = sv.blobs[name]
        rng = self.headers.get("Range") or "bytes=0-"
        a, b = rng[6:].split("-")
        a, b = int(a), (int(b) if b else len(data) - 1)
        body = data[a:b + 1]
        self.send_response(206)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Range", f"bytes {a}-{b}/{len(data)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def part(name, n_files):
    d = BLOBS[name]
    return {"file": name, "size": len(d), "sha256": hashlib.sha256(d).hexdigest(), "n_files": n_files}


class Hub(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hub = http.server.ThreadingHTTPServer(("127.0.0.1", 0), HubHandler)
        cls.cdn = http.server.ThreadingHTTPServer(("127.0.0.1", 0), CdnHandler)
        cls.hub.cdn = f"http://127.0.0.1:{cls.cdn.server_address[1]}"
        cls.hub.blobs = cls.cdn.blobs = dict(BLOBS, **{"big.tar": BIG})
        cls.hub.seen, cls.cdn.seen = [], []
        for sv in (cls.hub, cls.cdn):
            threading.Thread(target=sv.serve_forever, daemon=True).start()
        cls.keep = G.HF_BASE
        G.HF_BASE = f"http://127.0.0.1:{cls.hub.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        G.HF_BASE = cls.keep
        for sv in (cls.hub, cls.cdn):
            sv.shutdown()
            sv.server_close()

    def setUp(self):
        self.hub.seen[:], self.cdn.seen[:] = [], []
        self.env = {k: os.environ.pop(k, None) for k in ("DV_HF_REPO", "DV_HF_TOKEN")}

    def tearDown(self):
        for k, v in self.env.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v

    def no_secret(self, text):
        for s in (TOKEN, REPO, BAD):
            self.assertNotIn(s, text)

    # ── 한 파일 받기 ──
    def run_dl(self, name, hf, have=0, size=None):
        with tempfile.TemporaryDirectory() as t:
            dst = os.path.join(t, "dl", name)
            if have:
                os.makedirs(os.path.dirname(dst))
                with open(dst + ".part", "wb") as fh:
                    fh.write(BIG[:have])
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                ok = G.download(name, size or len(BIG), None, dst, hf)
            got = None
            if os.path.exists(dst):
                with open(dst, "rb") as fh:
                    got = fh.read()
        self.no_secret(out.getvalue())
        return ok, got, out.getvalue()

    def test_download_and_resume(self):
        ok, got, out = self.run_dl("big.tar", (REPO, TOKEN))
        self.assertTrue(ok and got == BIG and out == "")
        self.assertEqual(self.hub.seen, [(f"/datasets/{REPO}/resolve/main/big.tar", f"Bearer {TOKEN}", "bytes=0-")])
        self.assertEqual(self.cdn.seen, [("/blob/big.tar?sig=1", None, "bytes=0-")])         # 다른 호스트에는 토큰을 안 보낸다 · 범위는 그대로 간다
        self.hub.seen[:], self.cdn.seen[:] = [], []
        ok, got, out = self.run_dl("big.tar", (REPO, TOKEN), have=1000)
        self.assertTrue(ok and got == BIG)
        self.assertEqual(self.cdn.seen[0][2], "bytes=1000-")

    def test_part_already_complete(self):
        ok, got, out = self.run_dl("big.tar", (REPO, TOKEN), have=len(BIG))                   # 앞선 시도가 끝까지 받고 끊김 — 다시 묻지 않는다
        self.assertTrue(ok and got == BIG)
        self.assertEqual(self.hub.seen, [])

    def test_same_host_redirect_keeps_token(self):
        ok, got, out = self.run_dl("rel.tar", (REPO, TOKEN), size=len(BLOBS["rel.tar"]))       # 같은 호스트 안에서 넘겨질 때는 토큰을 그대로
        self.assertTrue(ok and got == BLOBS["rel.tar"])
        self.assertEqual([x[1] for x in self.hub.seen], [f"Bearer {TOKEN}"] * 2)
        self.assertEqual(self.cdn.seen[0][1], None)

    def test_bad_token_or_name(self):
        ok, got, out = self.run_dl("big.tar", (REPO, BAD))                                      # 틀린 토큰 — 다시 해 보지 않고 바로 끝
        self.assertFalse(ok)
        self.assertEqual(len(self.hub.seen), 1)
        self.assertIn("!!! [data] big.tar: Hugging Face 에서 받지 못함 — 토큰이 틀림 (401)", out)
        ok, got, out = self.run_dl("nope.tar", (REPO, TOKEN))
        self.assertFalse(ok)
        self.assertIn("(404)", out)

    def test_missing(self):
        bad = G.hf_missing((REPO, TOKEN), {"big.tar": len(BIG), "a_00.tar": len(BLOBS["a_00.tar"]) + 1, "nope.tar": 5})
        self.assertEqual([n for n, _ in bad], ["a_00.tar", "nope.tar"])
        self.assertEqual(bad[0][1], "크기가 목록과 다름")
        self.assertIn("(404)", bad[1][1])
        self.assertEqual(G.hf_missing((REPO, TOKEN), {"big.tar": len(BIG)}), [])
        self.assertEqual([w for _, w in G.hf_missing((REPO, BAD), {"big.tar": len(BIG)})], ["토큰이 틀림 (401)"])

    def test_env(self):
        self.assertIsNone(G.hf_env())
        os.environ.update(DV_HF_REPO=REPO, DV_HF_TOKEN=TOKEN)
        self.assertEqual(G.hf_env(), (REPO, TOKEN))
        for repo, token in ((REPO, ""), ("", TOKEN), ("no-slash", TOKEN), (REPO, "token"), (REPO + "/x", TOKEN), ("../x/y", TOKEN)):
            os.environ.update(DV_HF_REPO=repo, DV_HF_TOKEN=token)
            with self.assertRaises(ValueError) as cm:
                G.hf_env()
            self.no_secret(str(cm.exception))                                                  # 값은 메시지에 안 넣는다

    # ── 판 하나 전체 (main) ──
    def run_main(self, spec, kind="run1", search=None):
        keep = G.SPEC
        G.SPEC = spec
        os.environ.update(DV_HF_REPO=REPO, DV_HF_TOKEN=TOKEN)
        try:
            with tempfile.TemporaryDirectory() as t:
                dest, dl = os.path.join(t, "home"), os.path.join(t, "dl")
                argv = ["get_data.py", "--kind", kind, "--dest", dest, "--dl", dl] + (["--search", search] if search else [])
                out, keep_argv = io.StringIO(), sys.argv
                sys.argv = argv
                try:
                    with contextlib.redirect_stdout(out):
                        rc = G.main()
                finally:
                    sys.argv = keep_argv
                files = sorted(os.path.relpath(os.path.join(d, f), dest) for d, _, fs in os.walk(dest) for f in fs)
                left = sorted(os.listdir(dl)) if os.path.isdir(dl) else []
        finally:
            G.SPEC = keep
        self.no_secret(out.getvalue())
        return rc, files, left, out.getvalue()

    def test_main_downloads_unpacks_and_removes(self):
        spec = {"pa": {"runs": ["run1"], "parts": [part("a_00.tar", 2), part("a_01.tar", 1)]},
                "pb": {"runs": ["run2"], "parts": [part("rel.tar", 1)]}}                        # 다른 판의 조각은 받지 않는다
        rc, files, left, out = self.run_main(spec)
        self.assertEqual(rc, 0, out)
        self.assertEqual(files, [".packs/a_00.tar", ".packs/a_01.tar", "data/x/1.txt", "data/x/2.txt", "data/y/3.txt"])
        self.assertEqual(left, [])                                                             # 받은 tar 는 풀고 지웠다
        self.assertIn("받을 곳: Hugging Face 비공개 데이터 저장소", out)
        self.assertEqual(sorted(p for p, _, _ in self.cdn.seen if "rel.tar" in p), [])

    def test_main_missing_part_downloads_nothing(self):
        spec = {"pa": {"runs": ["run1"], "parts": [part("a_00.tar", 2), dict(part("a_01.tar", 1), file="gone.tar")]}}
        rc, files, left, out = self.run_main(spec)
        self.assertEqual(rc, 1)
        self.assertEqual([r for _, _, r in self.cdn.seen if r != "bytes=0-0"], [])            # 첫 바이트만 물었고, 하나라도 없으면 아무것도 받지 않는다
        self.assertEqual(files, [])
        self.assertIn("받을 수 없는 조각 1 / 2 개", out)
        self.assertIn("gone.tar", out)

    def test_main_local_copy_is_not_requested(self):
        spec = {"pa": {"runs": ["run1"], "parts": [part("a_00.tar", 2), part("a_01.tar", 1)]}}
        with tempfile.TemporaryDirectory() as s:
            with open(os.path.join(s, "copy_of_a00.tar"), "wb") as fh:                          # 이름이 달라도 크기 · sha256 이 같으면 올려 둔 사본
                fh.write(BLOBS["a_00.tar"])
            rc, files, left, out = self.run_main(spec, search=s)
            self.assertTrue(os.path.exists(os.path.join(s, "copy_of_a00.tar")))                # 올려 둔 사본은 지우지 않는다
        self.assertEqual(rc, 0, out)
        self.assertEqual([p for p, _, _ in self.hub.seen if p.endswith("a_00.tar")], [])
        self.assertIn("a_00.tar 0.00 GiB — 올려 둔 사본", out)

    # ── check 의 보고 ──
    def test_check_report(self):
        need = {"pa": {"runs": ["smoke", "run1"], "parts": [part("a_00.tar", 2)]},
                "pb": {"runs": ["run2"], "parts": [part("a_01.tar", 1), dict(part("a_01.tar", 1), file="later.tar")]},
                "pc": {"runs": ["run3"], "parts": [dict(part("rel.tar", 1), size=7)]}}
        lines, good = C.hf_report(need, (REPO, TOKEN))
        text = "\n".join(lines)
        self.no_secret(text)
        self.assertIn("판 run1: 조각 1 개 모두 있음", text)
        self.assertIn("판 run2: 조각 2 개 중 1 개 못 받음 — later.tar 없음", text)              # 아직 안 올린 조각은 '없음' 으로 적기만
        self.assertIn("크기가 목록과 다름", text)
        self.assertFalse(good)                                                                 # 크기 문제는 실패
        need.pop("pc")
        lines, good = C.hf_report(need, (REPO, TOKEN))
        self.assertTrue(good)
        lines, good = C.hf_report(need, (REPO, BAD))
        self.assertFalse(good)
        self.assertIn("토큰이 틀림 (401)", "\n".join(lines))


if __name__ == "__main__":
    unittest.main()
