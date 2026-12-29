"""Offline checks for the hosted Gradio demo in demo/hf_space/app.py.

The Hub download and ONNX Runtime are replaced with small fakes and the tokenizer has a
tiny made-up vocabulary, so the test needs no network and no trained model. It catches
Gradio API changes (the app is built for real) and checks the input guards, the padding
and cutting of reviews, and the real-file-size column.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

gr = pytest.importorskip("gradio")
hub = pytest.importorskip("huggingface_hub")
ort = pytest.importorskip("onnxruntime")
tokenizers = pytest.importorskip("tokenizers")

APP = Path(__file__).resolve().parents[1] / "demo" / "hf_space" / "app.py"
MB = 1024**2


def _save_tiny_tokenizer(path):
    """Write a real tokenizer file that maps every word to [UNK]."""
    vocab = {"[UNK]": 0, "[PAD]": 7}
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tok.save(str(path))


class _FakeSession:
    def __init__(self, path, sess_options=None, providers=None):
        self.path = path

    def get_inputs(self):
        return [type("I", (), {"name": n})() for n in ("input_ids", "attention_mask")]

    def run(self, _outputs, feed):
        assert all(v.dtype == np.int64 and v.shape == (1, 128) for v in feed.values())
        return [np.array([[0.1, 2.0]], dtype=np.float32)]


@pytest.fixture
def app(monkeypatch, tmp_path):
    def fake_download(repo_id, filename, **_):
        path = tmp_path / filename
        if filename == "tokenizer.json":
            _save_tiny_tokenizer(path)
        else:
            path.write_bytes(b"\0" * (4 * MB if "fp32" in filename else MB))
        return str(path)

    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    monkeypatch.setattr(hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(ort, "InferenceSession", _FakeSession)
    spec = importlib.util.spec_from_file_location("hf_space_app", APP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_app_builds(app):
    assert isinstance(app.demo, gr.Blocks)
    names = [d.get("api_name") for d in app.demo.get_config_file()["dependencies"]]
    assert "classify" in names


def test_sizes_come_from_the_downloaded_files(app):
    rows, summary = app.classify(app.EXAMPLES[0])
    assert [r[-1] for r in rows] == ["4.0 MB", "1.0 MB"]
    assert "4.0 times smaller" in summary


@pytest.mark.parametrize("text", ["", "   \n ", None])
def test_empty_review_is_rejected(app, text):
    with pytest.raises(gr.Error):
        app.classify(text)


def test_short_review_is_padded(app):
    enc = app.tokenizer.encode("a moving film")
    assert enc.ids == [0] * 3 + [7] * 125
    assert enc.attention_mask == [1] * 3 + [0] * 125
    _, summary = app.classify("a moving film")
    assert "first 100 words" not in summary


def test_long_review_is_flagged_as_cut(app):
    _, summary = app.classify("a moving and beautiful film " * 400)
    assert "first 100 words" in summary
