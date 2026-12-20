"""
Get the INCLUDE videos for the five target signs into dataset/raw/ - selectively.

INCLUDE is published as large zip archives on Zenodo (record 4010759). Instead of
downloading whole archives, the default "remote" method reads each archive's table of
contents with HTTP Range requests and downloads ONLY the needed videos. Every file is
verified with the CRC-32 stored in the zip. Already-verified files are skipped, so you can
stop and re-run at any time (resumable).

Options:
  --source-dir PATH   first copy matching videos from a folder you already have
                      (e.g. your old project's dataset/raw). Originals are never modified.
  --method full       fallback: download whole archives (resumable, MD5-verified), then
                      extract only the needed videos. Much larger download.
  --yes               do not ask for confirmation before downloading
  --dry-run           only show what would be downloaded and the size

    .venv\\Scripts\\python.exe -m ml.download_dataset --source-dir "C:\\path\\to\\old_project\\dataset\\raw"
    .venv\\Scripts\\python.exe -m ml.download_dataset
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import sys
import time
import zlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.dataset_loader import META, RAW, VIDEO_EXT, load_targets, local_path, normalise, required_videos  # noqa: E402

RECORD_ID = "4010759"
RECORD_API = f"https://zenodo.org/api/records/{RECORD_ID}"
VERIFIED_LOG = META / "verified_downloads.json"
CHUNK = 1 << 20
UA = {"User-Agent": "isl-connect-ai-dataset-downloader/1.0 (academic project)"}


# ----------------------------------------------------------------------------- HTTP helpers
def _session():
    import requests
    s = requests.Session()
    s.headers.update(UA)
    return s


def http_range(sess, url: str, start: int | None, end: int | None, retries: int = 5) -> bytes:
    """Bytes [start, end] inclusive. start=None means the last `end` bytes."""
    rng = f"bytes=-{end}" if start is None else f"bytes={start}-{end}"
    for attempt in range(retries):
        try:
            r = sess.get(url, headers={"Range": rng}, timeout=60)
            if r.status_code == 206:
                return r.content
            if r.status_code == 200:
                raise RuntimeError("server ignored the Range header (cannot read remotely) - use --method full")
            raise RuntimeError(f"HTTP {r.status_code} for {url}: {r.text[:200]}")
        except RuntimeError:
            raise
        except Exception as e:  # network hiccup -> retry with back-off
            if attempt == retries - 1:
                raise
            wait = 2 ** attempt
            print(f"   network error ({e}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError("unreachable")


# ----------------------------------------------------------------------------- remote zip reader
class RemoteZip:
    """Minimal ZIP/ZIP64 central-directory reader working over HTTP Range requests."""

    def __init__(self, sess, url: str, size: int):
        self.sess, self.url, self.size = sess, url, size
        self.entries = self._read_central_directory()

    def _read_central_directory(self):
        tail_len = min(self.size, 65536 + 22)
        tail = http_range(self.sess, self.url, self.size - tail_len, self.size - 1)
        i = tail.rfind(b"PK\x05\x06")
        if i < 0:
            raise ValueError("end-of-central-directory not found (not a single zip file?)")
        (_, _, _, n_this, n_total, cd_size, cd_off, _) = struct.unpack("<IHHHHIIH", tail[i:i + 22])
        if cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF or n_total == 0xFFFF:
            loc = tail.rfind(b"PK\x06\x07", 0, i)
            if loc < 0:
                raise ValueError("ZIP64 locator not found")
            z64_off = struct.unpack("<Q", tail[loc + 8:loc + 16])[0]
            rec = http_range(self.sess, self.url, z64_off, z64_off + 55)
            if rec[:4] != b"PK\x06\x06":
                raise ValueError("bad ZIP64 end record")
            n_total, cd_size, cd_off = struct.unpack("<QQQ", rec[32:56])
        cd = http_range(self.sess, self.url, cd_off, cd_off + cd_size - 1)
        return parse_central_directory(cd)

    def extract(self, entry: dict, dest: Path) -> None:
        """Download one member, decompress while streaming, verify CRC-32, write atomically."""
        hdr = http_range(self.sess, self.url, entry["offset"], entry["offset"] + 29)
        if hdr[:4] != b"PK\x03\x04":
            raise ValueError("bad local header")
        n, e = struct.unpack("<HH", hdr[26:30])
        start = entry["offset"] + 30 + n + e
        end = start + entry["comp_size"] - 1
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        crc = 0
        dec = zlib.decompressobj(-15) if entry["method"] == 8 else None
        if entry["method"] not in (0, 8):
            raise ValueError(f"unsupported compression method {entry['method']}")
        r = self.sess.get(self.url, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=120)
        if r.status_code != 206:
            raise RuntimeError(f"HTTP {r.status_code} while downloading member")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(CHUNK):
                data = dec.decompress(chunk) if dec else chunk
                crc = zlib.crc32(data, crc)
                f.write(data)
            if dec:
                data = dec.flush()
                crc = zlib.crc32(data, crc)
                f.write(data)
        if (crc & 0xFFFFFFFF) != entry["crc"] or tmp.stat().st_size != entry["size"]:
            tmp.unlink(missing_ok=True)
            raise ValueError(f"integrity check failed for {entry['name']}")
        tmp.replace(dest)


def parse_central_directory(cd: bytes) -> list[dict]:
    entries, p = [], 0
    while p + 46 <= len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        (flags, method, crc, comp, size, n, e, c, off) = (
            struct.unpack("<H", cd[p + 8:p + 10])[0], struct.unpack("<H", cd[p + 10:p + 12])[0],
            struct.unpack("<I", cd[p + 16:p + 20])[0], struct.unpack("<I", cd[p + 20:p + 24])[0],
            struct.unpack("<I", cd[p + 24:p + 28])[0], struct.unpack("<H", cd[p + 28:p + 30])[0],
            struct.unpack("<H", cd[p + 30:p + 32])[0], struct.unpack("<H", cd[p + 32:p + 34])[0],
            struct.unpack("<I", cd[p + 42:p + 46])[0])
        raw_name = cd[p + 46:p + 46 + n]
        name = raw_name.decode("utf-8" if flags & 0x800 else "cp437")
        extra = cd[p + 46 + n:p + 46 + n + e]
        q = 0
        while q + 4 <= len(extra):  # ZIP64 extended information
            hid, hlen = struct.unpack("<HH", extra[q:q + 4])
            if hid == 0x0001:
                vals = extra[q + 4:q + 4 + hlen]
                k = 0
                if size == 0xFFFFFFFF:
                    size = struct.unpack("<Q", vals[k:k + 8])[0]; k += 8
                if comp == 0xFFFFFFFF:
                    comp = struct.unpack("<Q", vals[k:k + 8])[0]; k += 8
                if off == 0xFFFFFFFF:
                    off = struct.unpack("<Q", vals[k:k + 8])[0]; k += 8
            q += 4 + hlen
        entries.append({"name": name, "method": method, "crc": crc, "comp_size": comp, "size": size, "offset": off})
        p += 46 + n + e + c
    return entries


# ----------------------------------------------------------------------------- helpers
def match_entry(entries, rel_path: str):
    target = normalise(rel_path)
    for en in entries:
        nm = normalise(en["name"])
        if nm == target or nm.endswith("/" + target):
            return en
    return None


def load_verified() -> dict:
    if VERIFIED_LOG.exists():
        return json.loads(VERIFIED_LOG.read_text(encoding="utf-8"))
    return {}


def save_verified(d: dict) -> None:
    VERIFIED_LOG.write_text(json.dumps(d, indent=1), encoding="utf-8")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def import_from_source(source: Path, rows, verified) -> int:
    """Copy target videos found in an existing folder (matching 'NN. label/FILE' path tails)."""
    by_tail = {}
    for f in source.rglob("*"):
        if f.is_file() and f.suffix.lower() in VIDEO_EXT:
            tail = normalise(f"{f.parent.name}/{f.name}")
            by_tail.setdefault(tail, f)
    copied = 0
    for r in rows:
        dest = local_path(r["rel_path"])
        if dest.exists():
            continue
        tail = normalise("/".join(r["rel_path"].split("/")[-2:]))
        src = by_tail.get(tail)
        if src is None:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)  # copy, never move
        verified[r["rel_path"]] = {"source": f"local copy from {src}", "sha256": sha256(dest),
                                   "bytes": dest.stat().st_size}
        copied += 1
    return copied


def fetch_record(sess) -> dict:
    r = sess.get(RECORD_API, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"Zenodo returned HTTP {r.status_code}. Open https://zenodo.org/records/{RECORD_ID} "
                           "in a browser to check it is reachable from your network.")
    rec = r.json()
    (META / f"zenodo_record_{RECORD_ID}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def file_url(f: dict) -> str:
    links = f.get("links", {})
    return links.get("self") or links.get("download") or f"https://zenodo.org/records/{RECORD_ID}/files/{f['key']}?download=1"


def ask(question: str, assume_yes: bool) -> bool:
    if assume_yes:
        return True
    try:
        return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source-dir", type=Path)
    ap.add_argument("--method", choices=["remote", "full"], default="remote")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    rows = required_videos()
    verified = load_verified()
    print(f"Target signs: {[c['display_name'] for c in load_targets()['classes']]}")
    print(f"Official INCLUDE videos for these signs: {len(rows)}")

    if args.source_dir:
        n = import_from_source(args.source_dir, rows, verified)
        save_verified(verified)
        print(f"Copied {n} videos from {args.source_dir} (originals untouched)")

    missing = [r for r in rows if not local_path(r["rel_path"]).exists()]
    print(f"Already on disk: {len(rows) - len(missing)} / {len(rows)}   Missing: {len(missing)}")
    if not missing:
        print("Nothing to download. Next: python -m ml.prepare_dataset")
        return

    sess = _session()
    rec = fetch_record(sess)
    lic = rec.get("metadata", {}).get("license")
    print(f"Zenodo record: {rec.get('metadata', {}).get('title')}  license: {lic}")
    categories = sorted({r["rel_path"].split("/")[0] for r in missing})
    zips = [f for f in rec.get("files", []) if f["key"].lower().endswith(".zip")
            and any(f["key"].lower().startswith(c.lower()) for c in categories)]
    print("Archives that may contain the missing videos:")
    for f in zips:
        print(f"   {f['key']:<40} {f['size'] / 1e9:6.2f} GB")
    if not zips:
        sys.exit("No matching archives found in the Zenodo record - check the record manually.")

    free = shutil.disk_usage(RAW).free
    if args.method == "full":
        need = sum(f["size"] for f in zips)
        print(f"FULL method downloads {need / 1e9:.2f} GB of archives. Free disk: {free / 1e9:.1f} GB")
        if need * 1.2 > free:
            sys.exit("Not enough free disk space for the full method.")
        if args.dry_run or not ask("Download the archives now?", args.yes):
            return
        full_download(sess, zips, missing, verified)
        return

    # remote: read tables of contents first (a few MB), then size the real download
    plan = []
    for f in zips:
        print(f"Reading table of contents of {f['key']} ...")
        try:
            rz = RemoteZip(sess, file_url(f), f["size"])
        except Exception as e:
            print(f"   could not read remotely ({e}). Re-run with --method full if videos stay missing.")
            continue
        for r in missing:
            en = match_entry(rz.entries, r["rel_path"])
            if en and r["rel_path"] not in {p[1]['rel_path'] for p in plan}:
                plan.append((rz, r, en))
    total = sum(en["comp_size"] for _, _, en in plan)
    print(f"Found {len(plan)} of {len(missing)} missing videos. Download size: {total / 1e6:.0f} MB. "
          f"Free disk: {free / 1e9:.1f} GB")
    not_found = [r["rel_path"] for r in missing if r["rel_path"] not in {p[1]['rel_path'] for p in plan}]
    for p in not_found:
        print(f"   NOT FOUND in archives: {p}")
    if total * 1.5 > free:
        sys.exit("Not enough free disk space.")
    if args.dry_run or not plan or not ask(f"Download {len(plan)} videos ({total / 1e6:.0f} MB) now?", args.yes):
        return
    for i, (rz, r, en) in enumerate(plan, 1):
        dest = local_path(r["rel_path"])
        print(f"[{i}/{len(plan)}] {r['rel_path']}  ({en['comp_size'] / 1e6:.1f} MB)")
        try:
            rz.extract(en, dest)
            verified[r["rel_path"]] = {"source": f"zenodo:{RECORD_ID}", "crc32": f"{en['crc']:08x}",
                                       "bytes": en["size"], "sha256": sha256(dest)}
            save_verified(verified)
        except Exception as e:
            print(f"   FAILED: {e} (re-run to retry)")
    left = [r for r in rows if not local_path(r["rel_path"]).exists()]
    print(f"Done. Videos on disk: {len(rows) - len(left)} / {len(rows)}. Next: python -m ml.prepare_dataset")


def full_download(sess, zips, missing, verified):
    import zipfile
    dl_dir = PROJECT_ROOT / "dataset" / "downloads"
    dl_dir.mkdir(parents=True, exist_ok=True)
    for f in zips:
        dest = dl_dir / f["key"]
        part = dest.with_suffix(".zip.part")
        if not dest.exists():
            have = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={have}-"} if have else {}
            with sess.get(file_url(f), headers=headers, stream=True, timeout=120) as r:
                if have and r.status_code != 206:
                    have = 0
                    part.unlink(missing_ok=True)
                with open(part, "ab" if have else "wb") as out:
                    done = have
                    for chunk in r.iter_content(CHUNK * 4):
                        out.write(chunk)
                        done += len(chunk)
                        print(f"\r   {f['key']}: {done / 1e9:.2f}/{f['size'] / 1e9:.2f} GB", end="", flush=True)
            print()
            algo, _, expected = f.get("checksum", "md5:").partition(":")
            h = hashlib.new(algo or "md5")
            with open(part, "rb") as fh:
                for b in iter(lambda: fh.read(CHUNK * 8), b""):
                    h.update(b)
            if expected and h.hexdigest() != expected:
                part.unlink()
                sys.exit(f"Checksum mismatch for {f['key']} - deleted partial file, please re-run")
            part.replace(dest)
        with zipfile.ZipFile(dest) as zf:
            entries = [{"name": i.filename} for i in zf.infolist()]
            for r in missing:
                en = match_entry(entries, r["rel_path"])
                out = local_path(r["rel_path"])
                if en and not out.exists():
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(en["name"]) as src, open(out, "wb") as dst:  # zipfile verifies CRC
                        shutil.copyfileobj(src, dst)
                    verified[r["rel_path"]] = {"source": f"zenodo:{RECORD_ID}:{f['key']}", "sha256": sha256(out),
                                               "bytes": out.stat().st_size}
        save_verified(verified)
    print("Archives kept in dataset/downloads (delete them yourself to free space).")


if __name__ == "__main__":
    main()
