"""데이터 준비: 판 (--kind) 에 필요한 묶음 (tar) 을 찾거나 받아서 sha256 을 확인하고 --dest (작업 폴더의 HOME) 에 푼다. 목록 = setup/data.json.

묶음 안의 경로는 홈 기준 (data/…) 이라, HOME=<dest> 로 돌리면 코드의 ~/data/… 가 그대로 맞는다.
묶음은 이 저장소에 없고 받는 곳도 저장소에 적지 않는다 (다시 배포하면 안 되는 데이터가 섞여 있다). 묶음 조각마다 찾는 순서:
  1. --search 폴더 (H200 = /app/data) 아래 5 단계 안에서 크기가 꼭 맞고 sha256 이 같은 파일 — 올려 둔 사본
  2. 없으면 받는다. 받기 전에 받을 조각을 모두 먼저 물어 보고, 하나라도 없거나 크기가 다르면 아무것도 받지 않는다.
     환경 변수 DV_HF_REPO (<계정>/<저장소>) · DV_HF_TOKEN (읽기 전용 토큰) 이 있으면 Hugging Face 의 **비공개** 데이터 저장소에서 받는다
     (run.sh 의 DATA_REPO= · DATA_TOKEN= — 실행 명령에만 적는 값. run.sh 는 받기 · check 동안에만 이 환경 변수를 넘긴다). 파일 이름 = 조각 이름.
     토큰은 huggingface.co 에만 보낸다 (다른 호스트로 넘겨질 때는 떼어 낸다).
     없으면 --links 로 받은 목록 (JSON: {조각 파일 이름: Drive 파일 ID}) 의 Google Drive 파일에서 받는다
     (--links = 그 목록 파일의 Drive 파일 ID, run.sh 의 LINKS= 인자). 어느 쪽이든 이어받기, 3 번까지.
풀 때는 정규 파일만, 이름이 data/ 로 시작하고 '..' 이 없는 것만. 조각마다 푼 파일 수가 data.json 과 같아야 한다.
다 풀린 조각은 <dest>/.packs/<조각> 에 표시 (같은 작업 안에서 다시 부르면 건너뜀). 받은 tar 는 풀고 나서 바로 지운다.
화면에 주소 · 파일 ID · 저장소 이름 · 토큰을 찍지 않는다. 표준 라이브러리만 쓴다.

사용: python3 setup/get_data.py --kind smoke|run1|run2|run3|mixsmoke|mix0|mix --dest <HOME> --dl <받을 폴더> [--search /app/data] [--links <Drive 파일 ID>]
      python3 setup/get_data.py --kind run3 --list      # 받을 묶음 · 크기만
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = json.load(open(os.path.join(HERE, "data.json"), encoding="utf-8"))
ID_OK = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-")
UA = "depthvlm-abl-h200"


def is_id(s):
    return isinstance(s, str) and 20 <= len(s) <= 80 and set(s) <= ID_OK


def drive_url(fid):
    return f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"


def read_links(fid):
    """목록 파일 (JSON, 수 KB) → {조각 이름: 파일 ID}. 주소 · ID 는 찍지 않는다."""
    if not is_id(fid):
        raise ValueError("LINKS 값의 꼴이 Drive 파일 ID 가 아님")
    req = urllib.request.Request(drive_url(fid), headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        if "text/html" in (r.headers.get("Content-Type") or ""):
            raise ValueError("목록 파일 대신 웹 페이지가 옴 (공유가 꺼졌거나 ID 가 틀림)")
        d = json.loads(r.read(1 << 20).decode("utf-8"))
    if not isinstance(d, dict) or not all(isinstance(k, str) and is_id(v) for k, v in d.items()):
        raise ValueError("목록 파일의 꼴이 다름")
    return d


HF_BASE = "https://huggingface.co"
HF_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
HF_TOKEN = re.compile(r"^hf_[A-Za-z0-9]{20,100}$")
HF_WHY = {401: "토큰이 틀림 (401)", 403: "토큰에 이 저장소를 읽을 권한이 없음 (403)", 404: "저장소나 파일이 없음 — 또는 토큰에 권한이 없음 (404)"}


class DropAuth(urllib.request.HTTPRedirectHandler):
    """다른 호스트로 넘겨질 때 Authorization 을 떼어 낸다 — 토큰은 huggingface.co 에만 보낸다 (서명된 저장소 주소는 토큰이 붙으면 거절하기도 한다)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(new.full_url).netloc != urllib.parse.urlsplit(req.full_url).netloc:
            for d in (new.headers, new.unredirected_hdrs):
                for k in [k for k in d if k.lower() == "authorization"]:
                    del d[k]
        return new


HF_OPEN = urllib.request.build_opener(DropAuth).open


def hf_env():
    """환경 변수의 (저장소, 토큰) · 없으면 None · 꼴이 틀리면 ValueError (값은 메시지에 넣지 않는다)."""
    repo, token = os.environ.get("DV_HF_REPO", ""), os.environ.get("DV_HF_TOKEN", "")
    if not (repo or token):
        return None
    if not (HF_REPO.match(repo) and HF_TOKEN.match(token)):
        raise ValueError("DATA_REPO (<계정>/<저장소>) · DATA_TOKEN (hf_…) 의 꼴이 맞지 않음 — 둘 다 줘야 한다")
    return repo, token


def hf_request(hf, name, rng, timeout=120):
    """Hugging Face 비공개 데이터 저장소의 파일을 요청 → (열린 응답, None) 또는 (None, 까닭). hf = (저장소, 토큰)."""
    url = f"{HF_BASE}/datasets/{hf[0]}/resolve/main/{urllib.parse.quote(name)}"
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Range": rng, "Authorization": f"Bearer {hf[1]}"})
    try:
        r = HF_OPEN(req, timeout=timeout)
    except urllib.error.HTTPError as ex:
        ex.close()
        if ex.code in HF_WHY:
            return None, HF_WHY[ex.code]
        raise
    if "text/html" in (r.headers.get("Content-Type") or ""):
        r.close()
        return None, "파일 대신 웹 페이지가 옴"
    return r, None


def hf_missing(hf, sizes):
    """받기 전 확인: 저장소에 없거나 · 못 읽거나 · 크기가 다른 조각 [(이름, 까닭)]. 첫 바이트만 묻는다 (sizes = {이름: 크기})."""
    out = []
    for name, size in sizes.items():
        try:
            r, why = hf_request(hf, name, "bytes=0-0", timeout=60)
        except Exception as ex:
            out.append((name, f"접속 실패 ({type(ex).__name__})"))
            continue
        if r is None:
            out.append((name, why))
            continue
        with r:
            if not (r.headers.get("Content-Range") or "").endswith("/" + str(size)):
                out.append((name, "크기가 목록과 다름"))
    return out


def download(name, size, fid, dst, hf=None):
    """Hugging Face (hf = (저장소, 토큰)) 또는 Google Drive (fid) → dst (이어받기, 3 번까지). 받은 크기가 맞으면 True."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    part = dst + ".part"
    for t in range(3):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have == size:                                          # 앞선 시도가 끝까지 받고 끊긴 경우
            os.replace(part, dst)
            return True
        if have > size:
            os.remove(part)
            have = 0
        try:
            if hf:
                r, why = hf_request(hf, name, f"bytes={have}-")
                if r is None:                                     # 토큰 · 이름 문제는 다시 해도 같다
                    print(f"!!! [data] {name}: Hugging Face 에서 받지 못함 — {why}", flush=True)
                    return False
            else:
                r = urllib.request.urlopen(urllib.request.Request(drive_url(fid), headers={"User-Agent": UA, "Range": f"bytes={have}-"}), timeout=120)
                if "text/html" in (r.headers.get("Content-Type") or ""):
                    r.close()
                    print(f"!!! [data] {name}: Drive 가 파일 대신 웹 페이지를 줌 (받기 한도 · 공유 꺼짐)", flush=True)
                    return False
            with r:
                mode = "ab" if r.status == 206 else "wb"
                got, mark = (have if mode == "ab" else 0), time.time()
                with open(part, mode) as fh:
                    while c := r.read(16 << 20):
                        fh.write(c)
                        got += len(c)
                        if time.time() - mark > 120:              # 2 분마다 한 줄 (멈춤 감지가 진행으로 보게)
                            print(f"[data] {name} 받는 중 {got / 2**30:.2f} / {size / 2**30:.2f} GiB", flush=True)
                            mark = time.time()
        except Exception as ex:
            print(f"[data] {name} 받기 끊김 ({t + 1}/3, {type(ex).__name__}) — 30 초 뒤 이어받기", flush=True)
            time.sleep(30)
            continue
        if os.path.getsize(part) == size:
            os.replace(part, dst)
            return True
        if os.path.getsize(part) > size:
            os.remove(part)
    return False


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while c := fh.read(32 << 20):
            h.update(c)
    return h.hexdigest()


def search(roots, size, depth=5):
    for root in roots:
        if not os.path.isdir(root):
            continue
        base = root.rstrip("/").count("/")
        for d, subs, files in os.walk(root):
            if d.count("/") - base >= depth:
                subs[:] = []
            for f in files:
                p = os.path.join(d, f)
                try:
                    if os.path.getsize(p) == size:
                        yield p
                except OSError:
                    pass


def unpack(tar, dest):
    """정규 파일만, data/ 아래 상대 경로만 → 푼 개수 (어긋난 이름이 하나라도 있으면 예외)."""
    n, mark = 0, time.time()
    with tarfile.open(tar, "r:") as t:
        for m in t:
            if not m.isreg():
                continue
            name = m.name
            if os.path.isabs(name) or ".." in name.split("/") or not name.startswith("data/"):
                raise ValueError(f"묶음 안에 허용하지 않는 이름: {name[:80]}")
            p = os.path.join(dest, name)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with t.extractfile(m) as fi, open(p, "wb") as fo:
                shutil.copyfileobj(fi, fo, 4 << 20)
            n += 1
            if time.time() - mark > 120:
                print(f"[data] 푸는 중 {os.path.basename(tar)} 파일 {n:,}", flush=True)
                mark = time.time()
    return n


def needed(kind):
    return [(name, p) for name, s in SPEC.items() if kind in s["runs"] for p in s["parts"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["smoke", "run1", "run2", "run3", "mixsmoke", "mix0", "mix"], required=True)
    ap.add_argument("--dest", default="")
    ap.add_argument("--dl", default="")
    ap.add_argument("--search", nargs="*", default=[])
    ap.add_argument("--links", default="")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    parts = needed(a.kind)
    total = sum(p["size"] for _, p in parts)
    if a.list:
        for name, p in parts:
            print(f"{p['file']}\t{p['size'] / 2**30:.2f} GiB\t파일 {p['n_files']:,}")
        print(f"합 {total / 2**30:.1f} GiB · 조각 {len(parts)}")
        return 0
    mk = os.path.join(a.dest, ".packs")
    os.makedirs(mk, exist_ok=True)
    todo = [p for _, p in parts if not os.path.exists(os.path.join(mk, p["file"]))]
    print(f"[data] 판 {a.kind}: 묶음 {len({n for n, _ in parts})} 개 · 조각 {len(parts)} 개 · {total / 2**30:.1f} GiB (남은 조각 {len(todo)}) · 받는 폴더 여유 "
          f"{shutil.disk_usage(a.dest).free / 2**30:.0f} GiB", flush=True)
    try:
        hf = hf_env()
    except ValueError as ex:
        print(f"!!! [data] {ex}", flush=True)
        return 1
    found = {p["file"]: next((c for c in search(a.search, p["size"]) if sha256(c) == p["sha256"]), None) for p in todo}
    lack = [p for p in todo if found[p["file"]] is None]
    links = {}
    if lack and hf:                                               # 받기 전에 받을 조각이 모두 있는지 · 크기가 맞는지
        print(f"[data] 받을 곳: Hugging Face 비공개 데이터 저장소 — 조각 {len(lack)} 개 ({sum(p['size'] for p in lack) / 2**30:.1f} GiB) 를 먼저 물어 봄", flush=True)
        bad = hf_missing(hf, {p["file"]: p["size"] for p in lack})
        if bad:
            print(f"!!! [data] Hugging Face 저장소에서 받을 수 없는 조각 {len(bad)} / {len(lack)} 개 — 아무것도 받지 않고 끝낸다", flush=True)
            for why in dict.fromkeys(w for _, w in bad):
                print(f"!!! [data]   {why}: {', '.join(n for n, w in bad if w == why)}"[:390], flush=True)
            return 1
    elif lack:
        if not a.links:
            print(f"!!! [data] 없는 조각 {len(lack)} 개 ({lack[0]['file']} …) — 실행 명령에 DATA_REPO= · DATA_TOKEN= (또는 LINKS=) 를 주거나 묶음을 /app/data 아래에 올린다", flush=True)
            return 1
        try:
            links = read_links(a.links)
        except Exception as ex:
            print(f"!!! [data] 받을 곳 목록을 읽지 못함 ({type(ex).__name__}: {str(ex)[:80] if isinstance(ex, ValueError) else ''})", flush=True)
            return 1
        no = [p["file"] for p in lack if p["file"] not in links]
        if no:
            print(f"!!! [data] 목록에 없는 조각: {', '.join(no)}"[:390], flush=True)
            return 1
    t_all = time.time()
    for p in todo:
        t0 = time.time()
        src, how = found[p["file"]], "올려 둔 사본"
        if src is None:
            src, how = os.path.join(a.dl, p["file"]), ("Hugging Face" if hf else "Google Drive")
            if not download(p["file"], p["size"], links.get(p["file"]), src, hf):
                print(f"!!! [data] {p['file']} 을 받지 못함", flush=True)
                return 1
            if sha256(src) != p["sha256"]:
                print(f"!!! [data] {p['file']}: 받은 파일의 sha256 이 다름", flush=True)
                os.remove(src)
                return 1
        t1 = time.time()
        n = unpack(src, a.dest)
        ok = n == p["n_files"]
        print(f"[data] {p['file']} {p['size'] / 2**30:.2f} GiB — {how} {t1 - t0:.0f} 초 · 풀기 {time.time() - t1:.0f} 초 · 파일 {n:,} 개 "
              + ("(맞음)" if ok else f"!!! 기대 {p['n_files']:,}") + f" · 여유 {shutil.disk_usage(a.dest).free / 2**30:.0f} GiB", flush=True)
        if how != "올려 둔 사본":                                   # 받은 tar 는 풀고 나서 바로 지운다 (올려 둔 사본은 그대로)
            os.remove(src)
        if not ok:
            return 1
        open(os.path.join(mk, p["file"]), "w").close()
    print(f"[data] 끝 — {(time.time() - t_all) / 60:.1f} 분", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
