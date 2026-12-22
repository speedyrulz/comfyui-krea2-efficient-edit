"""Each sampling run of the Qwen node gives back its GPU state before the node goes on. ComfyUI is
stubbed: this checks what is called and when, not the memory itself."""
import importlib.util
import pathlib
import sys
import types

import pytest
import torch

ROOT = pathlib.Path(__file__).parents[1]


@pytest.fixture
def qwen21(monkeypatch):
    calls = []
    modules = {name: types.ModuleType(name) for name in (
        "comfy", "comfy.memory_management", "comfy.model_management", "comfy.model_prefetch", "comfy.sample",
        "comfy.samplers", "comfy.utils", "latent_preview")}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
        if name.startswith("comfy."):
            setattr(modules["comfy"], name.split(".")[1], module)
    modules["comfy.memory_management"].aimdo_enabled = True
    modules["comfy.model_prefetch"].cleanup_prefetch_queues = lambda: calls.append("graph")
    modules["comfy.model_management"].reset_cast_buffers = lambda: calls.append("buffers")
    modules["comfy.model_management"].cleanup_ephemeral_models = lambda: calls.append("caches")
    modules["comfy.sample"].prepare_noise = lambda latent, seed: latent
    modules["comfy.sample"].sample = lambda *args, **kwargs: calls.append("sample") or "result"

    package = types.ModuleType("efficient_edit")
    package.__path__ = [str(ROOT)]
    monkeypatch.setitem(sys.modules, "efficient_edit", package)
    for name in ("region", "nodes", "qwen21"):
        spec = importlib.util.spec_from_file_location(f"efficient_edit.{name}", ROOT / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
    module.calls = calls
    return module


def sample(qwen21):
    run = object.__new__(qwen21.QwenRun)
    run.__dict__.update(model=None, seed=0, steps=2, cfg=1.0, sampler_name="euler", scheduler="simple", sigmas=None,
                        progress=types.SimpleNamespace(callback=lambda *args: None))
    return run.sample([], [], torch.zeros(1), 0, 1, True)


def test_a_sampling_run_is_released_when_it_ends(qwen21):
    assert sample(qwen21) == "result"
    assert qwen21.calls == ["sample", "graph", "buffers", "caches"]


def test_without_dynamic_vram_there_is_no_graph_to_release(qwen21):
    sys.modules["comfy.memory_management"].aimdo_enabled = False
    sample(qwen21)
    assert qwen21.calls == ["sample", "caches"]


def test_a_comfyui_without_ephemeral_models_still_works(qwen21):
    del sys.modules["comfy.model_management"].cleanup_ephemeral_models
    sample(qwen21)
    assert qwen21.calls == ["sample", "graph", "buffers"]
