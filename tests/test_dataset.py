"""Dataset tooling: official class list, manifest helpers and the selective remote-zip downloader
(tested against a local HTTP server that supports Range requests)."""
import http.server
import threading
import zipfile
import zlib
from functools import partial

import pytest

from ml.dataset_loader import load_targets, official_split_lists, required_videos
from ml.download_dataset import RemoteZip, _session, match_entry
from ml.prepare_dataset import hamming


def test_official_class_folders_exist_in_split_lists():
    rows = required_videos()
    assert len(rows) == 105                          # 21 per sign in INCLUDE
    per = {}
    for r in rows:
        per[r["class_id"]] = per.get(r["class_id"], 0) + 1
    assert per == {c["id"]: 21 for c in load_targets()["classes"]}


def test_official_splits_have_no_overlap():
    s = official_split_lists()
    assert not (set(s["train"]) & set(s["test"])) and not (set(s["train"]) & set(s["validation"]))
    assert not (set(s["validation"]) & set(s["test"]))


def test_reference_videos_are_official_files():
    t = load_targets()
    all_paths = {p for v in official_split_lists().values() for p in v}
    for c in t["classes"]:
        assert f"{c['category']}/{c['official_label']}/{t['reference_videos'][c['id']]}" in all_paths


def test_hamming():
    assert hamming(0b1010, 0b0110) == 2


class RangeHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        path = self.translate_path(self.path)
        data = open(path, "rb").read()
        rng = self.headers.get("Range")
        if not rng:
            self.send_response(200); self.end_headers(); self.wfile.write(data); return
        spec = rng.split("=")[1]
        a, b = spec.split("-")
        if a == "":
            start, end = len(data) - int(b), len(data) - 1
        else:
            start, end = int(a), (int(b) if b else len(data) - 1)
        chunk = data[start:end + 1]
        self.send_response(206)
        self.send_header("Content-Length", str(len(chunk)))
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
        self.end_headers()
        self.wfile.write(chunk)


@pytest.fixture
def zip_server(tmp_path):
    z = tmp_path / "Greetings_1of2.zip"
    payload = (b"video-bytes-" * 5000)
    with zipfile.ZipFile(z, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("Greetings/48. Hello/MVI_0001.MOV", payload)
        with zf.open("Greetings/51. Good Morning/MVI_0002.MOV", "w", force_zip64=True) as f:
            f.write(payload[:777])
        zf.writestr("Greetings/55. Thank you/MVI_0003.MOV", b"stored", compress_type=zipfile.ZIP_STORED)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), partial(RangeHandler, directory=str(tmp_path)))
    t = threading.Thread(target=srv.serve_forever, daemon=True); t.start()
    yield f"http://127.0.0.1:{srv.server_port}/{z.name}", z.stat().st_size, payload
    srv.shutdown()


def test_remote_zip_selective_extract(zip_server, tmp_path, monkeypatch):
    monkeypatch.delenv("HTTPS_PROXY", raising=False); monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("https_proxy", raising=False); monkeypatch.delenv("http_proxy", raising=False)
    url, size, payload = zip_server
    rz = RemoteZip(_session(), url, size)
    assert len(rz.entries) == 3
    en = match_entry(rz.entries, "Greetings/48. Hello/MVI_0001.MOV")
    out = tmp_path / "out" / "a.MOV"
    rz.extract(en, out)
    assert out.read_bytes() == payload
    en2 = match_entry(rz.entries, "Greetings/51. Good Morning/MVI_0002.MOV")   # ZIP64 extra field
    rz.extract(en2, tmp_path / "b.MOV")
    assert (tmp_path / "b.MOV").read_bytes() == payload[:777]
    en3 = match_entry(rz.entries, "greetings/55. thank you/mvi_0003.mov")      # case-insensitive, stored
    rz.extract(en3, tmp_path / "c.MOV")
    assert (tmp_path / "c.MOV").read_bytes() == b"stored"


def test_remote_zip_detects_corruption(zip_server, tmp_path, monkeypatch):
    for k in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy"):
        monkeypatch.delenv(k, raising=False)
    url, size, _ = zip_server
    rz = RemoteZip(_session(), url, size)
    en = dict(match_entry(rz.entries, "Greetings/48. Hello/MVI_0001.MOV"))
    en["crc"] ^= 1
    with pytest.raises(ValueError, match="integrity"):
        rz.extract(en, tmp_path / "x.MOV")
    assert not (tmp_path / "x.MOV").exists()
