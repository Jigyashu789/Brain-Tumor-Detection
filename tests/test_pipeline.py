import os
import sys

import numpy as np
import pytest
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import config  # noqa: E402
from src.machine_learning.train import locate_dataset, read_labels, stratified_split  # noqa: E402


@pytest.fixture
def kaggle_like(tmp_path):
    img_dir = tmp_path / "Brain Tumor" / "Brain Tumor"
    img_dir.mkdir(parents=True)
    rows = ["Image,Class,Mean"]
    for i in range(1, 101):
        label = 1 if i % 5 < 2 else 0  # 40% tumor
        if i != 50:  # one row whose image is missing
            Image.new("L", (32, 32)).save(img_dir / f"Image{i}.jpg")
        rows.append(f"Image{i},{label},0.1")
    (tmp_path / "Brain Tumor.csv").write_text("\n".join(rows))
    return tmp_path


def test_locate_and_read_labels(kaggle_like):
    csv_path, image_dir = locate_dataset(str(kaggle_like))
    items = read_labels(csv_path, image_dir)
    assert len(items) == 99  # missing image skipped
    assert sum(y for _, y in items) == 39  # Image50 (tumor) has no file


def test_locate_dataset_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        locate_dataset(str(tmp_path))


def test_stratified_split_is_disjoint_balanced_and_reproducible(kaggle_like):
    items = read_labels(*locate_dataset(str(kaggle_like)))
    s1, s2 = stratified_split(items), stratified_split(items)
    assert s1 == s2
    sets = [set(p for p, _ in s1[k]) for k in ("train", "validation", "test")]
    assert sum(map(len, sets)) == len(items) and not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    for split in s1.values():
        frac = np.mean([y for _, y in split])
        assert 0.3 < frac < 0.5  # tumor share preserved (~40%)


def test_active_version_prefers_own_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BTD_MODEL_VERSION", raising=False)
    monkeypatch.setattr(config, "_release_checked", True)  # no network in this test
    (tmp_path / "outputs" / "v4").mkdir(parents=True)
    assert config.active_version() == "v4"
    (tmp_path / "outputs" / "v5").mkdir(exist_ok=True)
    (tmp_path / "outputs" / "v5" / "evaluation.pkl").write_bytes(b"x")
    assert config.active_version() == "v5"
    monkeypatch.setenv("BTD_MODEL_VERSION", "v4")
    assert config.active_version() == "v4"


def test_pixel_scaling_depends_on_model_format(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "outputs" / "v4").mkdir(parents=True)
    (tmp_path / "outputs" / "v4" / "brain_tumor_detect_model.h5").write_bytes(b"x")
    assert config.expects_raw_pixels("v4") is False
    assert config.expects_raw_pixels("v5") is True  # .keras (own model, preprocessing built in)


def test_repo_v4_artifacts_exist():
    os.chdir(ROOT)
    assert config.model_path("v4").name == "brain_tumor_detect_model.h5"


def test_offline_release_sync_keeps_v4(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BTD_MODEL_VERSION", raising=False)
    monkeypatch.setattr(config, "MODEL_URL", "http://127.0.0.1:9/x/brain_tumor_detect_model.keras")
    monkeypatch.setattr(config, "_release_checked", False)
    (tmp_path / "outputs" / "v4").mkdir(parents=True)
    assert config.active_version() == "v4"
    assert not (tmp_path / "outputs" / "v5" / "evaluation.pkl").exists()


def test_release_sync_downloads_all_then_activates(tmp_path, monkeypatch):
    import threading
    from functools import partial
    from http.server import HTTPServer, SimpleHTTPRequestHandler

    served = tmp_path / "release"; served.mkdir()
    for name in config.RELEASE_FILES:
        (served / name).write_bytes(b"data")
    handler = partial(SimpleHTTPRequestHandler, directory=str(served))
    handler.log_message = lambda *a: None
    server = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        work = tmp_path / "app"; work.mkdir(); monkeypatch.chdir(work)
        monkeypatch.delenv("BTD_MODEL_VERSION", raising=False)
        monkeypatch.setattr(config, "MODEL_URL", f"http://127.0.0.1:{server.server_port}/brain_tumor_detect_model.keras")
        monkeypatch.setattr(config, "_release_checked", False)
        assert config.active_version() == "v5"
        assert sorted(p.name for p in (work / "outputs" / "v5").iterdir()) == sorted(config.RELEASE_FILES)
    finally:
        server.shutdown()
