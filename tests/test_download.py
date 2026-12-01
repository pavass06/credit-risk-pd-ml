"""Téléchargement automatique, testé sans réseau (sources simulées)."""

import zipfile

import numpy as np
import pandas as pd
import pytest

from pdbench.cli import _expand, main
from pdbench.data import DataNotFoundError
from pdbench.data import download as dl
from pdbench.data.loaders import load_hmeq, load_taiwan

rng = np.random.default_rng(0)


def _taiwan_csv(path):
    df = pd.DataFrame(rng.normal(size=(300, 4)), columns=[" ROA", " Debt ratio %", " a", " b"])
    df.insert(0, "Bankrupt?", rng.binomial(1, 0.1, 300))
    df.to_csv(path, index=False)


def test_uci_zip_downloaded_on_first_load(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    _taiwan_csv(src / "data.csv")
    archive = src / "taiwan.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.write(src / "data.csv", "data.csv")
    monkeypatch.setitem(dl.SOURCES["taiwan"], "url", archive.as_uri())

    data_dir = tmp_path / "data"
    ds = load_taiwan(data_dir)  # rien en local -> téléchargement automatique
    assert (data_dir / "taiwan" / "data.csv").exists()
    assert ds.segment == "B2B" and len(ds.df) == 300
    load_taiwan(data_dir)  # 2e appel : lu depuis le cache, sans téléchargement


def test_kaggle_download_uses_kagglehub(tmp_path, monkeypatch):
    calls = []

    def fake_download(handle, path=None, force_download=False, output_dir=None):
        calls.append((handle, path))
        out = tmp_path / "cache" / path
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"BAD": rng.binomial(1, 0.2, 200), "LOAN": rng.integers(1e3, 9e4, 200),
                      "REASON": rng.choice(["DebtCon", "HomeImp"], 200),
                      "JOB": rng.choice(["Mgr", "Office"], 200)}).to_csv(out, index=False)
        return str(out)

    import kagglehub
    monkeypatch.setattr(kagglehub, "dataset_download", fake_download)
    ds = load_hmeq(tmp_path / "data")
    assert calls == [("ajay1735/hmeq-data", "hmeq.csv")]
    assert (tmp_path / "data" / "hmeq" / "hmeq.csv").exists()
    assert len(ds.df) == 200


def test_kaggle_failure_gives_instructions(tmp_path, monkeypatch):
    import kagglehub

    def boom(*a, **k):
        raise RuntimeError("401 Unauthorized")

    monkeypatch.setattr(kagglehub, "dataset_download", boom)
    with pytest.raises(DataNotFoundError, match="KAGGLE_API_TOKEN"):
        load_hmeq(tmp_path)


def test_auto_download_can_be_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("PDBENCH_AUTO_DOWNLOAD", "0")
    with pytest.raises(DataNotFoundError, match="pdbench download"):
        load_taiwan(tmp_path)


def test_every_real_dataset_has_a_source():
    from pdbench.data import DATASETS
    assert set(DATASETS) - {"synthetic"} == set(dl.SOURCES)


def test_cli_expand_all_and_multi(tmp_path, monkeypatch):
    assert "synthetic" not in _expand(["all"])
    assert _expand(["german", "taiwan", "german"]) == ["german", "taiwan"]
    monkeypatch.setenv("PDBENCH_RESULTS", str(tmp_path))
    import pdbench.runner as runner
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path)
    assert main(["run", "-d", "synthetic", "-m", "logit_l2", "--n-boot", "0"]) == 0
    assert (tmp_path / "synthetic" / "logit_l2.json").exists()
