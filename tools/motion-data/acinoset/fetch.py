"""List AcinoSet's public Dropbox share and download only the files that match a pattern.

usage: fetch.py OUTDIR [--match REGEX] [--list-only]
The share (from the AcinoSet README, github.com/African-Robotics-Unit/AcinoSet) holds raw video, DLC 2D tracks and the
FTE 3D reconstructions in one folder tree; Dropbox only offers the whole tree as one zip, far too large here. This walks
the tree through the web client's listing call and fetches single files. OUTDIR/listing.tsv gets path, bytes, url.
"""
import argparse, json, os, re, sys, http.cookiejar, urllib.parse, urllib.request

ROOT = "https://www.dropbox.com/scl/fo/s5hvgihoqvkrieu8i9mtn/AFeSdycyN7PJFvmwj1cbxHg?rlkey=g19j1jwqv3cgsdvt9kh7nti6y&dl=0"
KEY, HASH, RLKEY = "s5hvgihoqvkrieu8i9mtn", "AFeSdycyN7PJFvmwj1cbxHg", "g19j1jwqv3cgsdvt9kh7nti6y"
UA = {"User-Agent": "Mozilla/5.0"}


def opener():
    cj = http.cookiejar.CookieJar()
    op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
    op.open(urllib.request.Request(ROOT, headers=UA)).read()
    tok = next(c.value for c in cj if c.name == "__Host-js_csrf")
    return op, tok


def listdir(op, tok, sub, h=HASH):
    out, cur = [], None
    while True:
        form = {"is_xhr": "true", "t": tok, "link_key": KEY, "link_type": "c", "secure_hash": h, "rlkey": RLKEY,
                "sub_path": sub}
        if cur:
            form["voucher"] = cur
        req = urllib.request.Request("https://www.dropbox.com/list_shared_link_folder_entries",
                                     data=urllib.parse.urlencode(form).encode(),
                                     headers={**UA, "X-CSRF-Token": tok, "Origin": "https://www.dropbox.com"})
        d = json.loads(op.open(req).read())
        out += d.get("entries", [])
        cur = d.get("next_request_voucher")
        if not d.get("has_more_entries") or not cur:
            return out


def walk(op, tok, sub="", h=HASH):
    for e in listdir(op, tok, sub, h):
        p = f"{sub}/{e['filename']}"
        if e["is_dir"]:  # every entry's link carries its own hash: .../scl/fo/KEY/HASH/path?rlkey=...
            yield from walk(op, tok, p, urllib.parse.urlparse(e["href"]).path.split("/")[4])
        else:
            yield p, e.get("bytes") or -1, e["href"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--match", default=r"fte\.pickle$"); ap.add_argument("--list-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    op, tok = opener()
    # The tree is large (one listing call per folder): rows are written as they come, and a finished listing is reused.
    lp = f"{a.out}/listing.tsv"
    if not os.path.exists(lp):
        with open(lp + ".part", "w") as f:
            for p, b, u in walk(op, tok):
                f.write(f"{p}\t{b}\t{u}\n"); f.flush()
        os.replace(lp + ".part", lp)
    rows = [l.rstrip("\n").split("\t") for l in open(lp)]
    rows = [(p, int(b), u) for p, b, u in rows]
    print(len(rows), "files,", round(sum(max(b, 0) for _, b, _ in rows) / 1e9, 1), "GB", file=sys.stderr)
    if a.list_only:
        return
    for p, b, u in rows:
        if not re.search(a.match, p):
            continue
        dst = os.path.join(a.out, p.lstrip("/"))
        if os.path.exists(dst):
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        data = op.open(urllib.request.Request(u.replace("dl=0", "dl=1"), headers=UA)).read()
        open(dst, "wb").write(data)
        print(p, len(data), file=sys.stderr)


if __name__ == "__main__":
    main()
