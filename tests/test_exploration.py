"""Settings for a PC with a small GPU."""

from __future__ import annotations

import dataclasses

import pytest

from rona_outlets.config import REPO_ROOT, ConfigError, load_settings


def test_small_gpu_settings():
    s = load_settings(REPO_ROOT / "config" / "pc.toml")
    assert s.embeddings.precision == "float16" and s.embeddings.batch_size < 64
    t = s.transformer
    assert t.batch_size % t.micro_batch_size == 0 and t.micro_batch_size < t.batch_size
    assert t.models == ("dumitrescustefan/bert-base-romanian-cased-v1", "readerbench/RoBERT-base")  # XLM-R: fep
    assert t.early_stopping and t.epochs == 5  # the same procedure as on fep
    with pytest.raises(ConfigError, match="divide"):
        dataclasses.replace(t, micro_batch_size=5)
    with pytest.raises(ConfigError, match="precision"):
        dataclasses.replace(s.embeddings, precision="int8")
