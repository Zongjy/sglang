"""Cover reading only the public target's remote-drafter vocabulary weights."""

import json

import pytest
import torch
from safetensors.torch import save_file

from sglang.srt.speculative.psd_tbo.model import load_checkpoint_tensor
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.mark.parametrize("model_type", ["qwen3", "qwen3_5", "qwen3_5_moe"])
def test_remote_drafter_target_weights(tmp_path, model_type):
    hybrid = model_type != "qwen3"
    config = {"model_type": model_type}
    if hybrid:
        config["text_config"] = {"tie_word_embeddings": False}
    else:
        config["tie_word_embeddings"] = True
    (tmp_path / "config.json").write_text(json.dumps(config))
    embedding_key = (
        "model.language_model.embed_tokens.weight"
        if hybrid else "model.embed_tokens.weight"
    )
    embedding = torch.arange(12).reshape(3, 4).bfloat16()
    weight_map = {embedding_key: "embedding.safetensors"}
    save_file({embedding_key: embedding}, tmp_path / "embedding.safetensors")
    if hybrid:
        head = embedding + 16
        save_file({"lm_head.weight": head}, tmp_path / "output.safetensors")
        weight_map["lm_head.weight"] = "output.safetensors"
    else:
        head = embedding
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    actual_embedding = load_checkpoint_tensor(
        tmp_path, "model.embed_tokens.weight", device="cpu"
    )
    actual_head = load_checkpoint_tensor(tmp_path, "lm_head.weight", device="cpu")
    torch.testing.assert_close(actual_embedding, embedding)
    torch.testing.assert_close(actual_head, head)
