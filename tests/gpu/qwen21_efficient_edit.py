"""Qwen Image 2.1 Efficient Edit against a plain whole-frame edit, in ComfyUI without its server.

    COMFYUI=/path/to/ComfyUI MODELS=/path/to/weights OUT=out python tests/gpu/qwen21_efficient_edit.py

MODELS holds Comfy-Org/Qwen-Image-2.1's qwen_image_2.1_turbo_bf16, qwen3vl_8b_bf16 and
qwen_image_2.1_vae_bf16 (and qwen_image_2.1_bf16 for the base model cases, if present). Writes
<case>.png (source | whole frame | crop | crop mask) and results.json: seconds for each, the
decision and box, and whether the crop result is the source outside its box. A case in MASKS also
runs with that rough painted mask (<case>_mask.png). CASES=a,b runs only those cases.
"""
import gc
import importlib
import json
import os
import pathlib
import sys
import time

COMFY = pathlib.Path(os.environ["COMFYUI"])
MODELS = pathlib.Path(os.environ["MODELS"])
OUT = pathlib.Path(os.environ.get("OUT", "qwen21_efficient_out"))
CROP_ENCODE = os.environ.get("CROP_ENCODE", "reuse")
CASES = [case for case in os.environ.get("CASES", "").split(",") if case]
sys.path.insert(0, str(COMFY))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2].parent))

import torch  # noqa: E402
from PIL import Image  # noqa: E402

import comfy.model_management  # noqa: E402
import comfy.sample  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402

package = importlib.import_module(pathlib.Path(__file__).resolve().parents[2].name)
qwen21 = importlib.import_module(package.__name__ + ".qwen21")

TURBO_SIGMAS = torch.tensor([1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0])
SCENES = {
    "cafe": ((1024, 768), "A photograph of a wooden cafe table by a window in daylight: a white ceramic mug of coffee on "
                          "a saucer, a croissant on a small plate, a folded newspaper and a potted succulent. Realistic."),
    "desk": ((1024, 768), "A photograph of a tidy home office desk against a pale blue wall: a laptop, a desk lamp, a "
                          "stack of books, a green plant and a framed picture on the wall. Soft window light, realistic."),
    "market": ((2048, 1536), "A wide photograph of a busy outdoor fruit market on a sunny morning: stalls with striped "
                             "awnings, crates of oranges and apples, a vendor in a green apron, shoppers with baskets, "
                             "a red bicycle leaning on a lamp post. Realistic, 35 mm."),
}
EDITS = [  # scene, case, prompt
    ("cafe", "mug_red", "Change the white mug to a glossy red mug. Keep everything else exactly the same."),
    ("cafe", "remove_croissant", "Remove the croissant and its plate. Keep everything else exactly the same."),
    ("desk", "plant_to_tulips", "Replace the green plant with a glass vase of yellow tulips. Keep everything else "
                                "exactly the same."),
    ("desk", "night", "Make it night, the room lit only by the desk lamp. Keep the layout the same."),
    ("market", "bicycle_blue", "Make the red bicycle blue. Keep everything else exactly the same."),
    ("market", "apron_hat", "Give the vendor in the green apron a straw hat. Keep everything else exactly the same."),
]
MASKS = {  # case: a rough rectangle (x0, y0, x1, y1) over what the edit changes, as a user would paint it
    "bicycle_blue": (1180, 1060, 1650, 1490),
}


def painted(case, source):
    x0, y0, x1, y1 = MASKS[case]
    mask = torch.zeros(1, *source.shape[1:3])
    mask[:, y0:y1, x0:x1] = 1
    return mask


def load(name, kind):
    path = MODELS / name
    if kind == "model":
        return comfy.sd.load_diffusion_model(str(path))
    if kind == "clip":
        return comfy.sd.load_clip([str(path)], clip_type=comfy.sd.CLIPType.QWEN_IMAGE)
    sd, metadata = comfy.utils.load_torch_file(str(path), return_metadata=True)
    return comfy.sd.VAE(sd=sd, metadata=metadata)


def generate(model, clip, vae, prompt, size, seed):
    positive, negative = qwen21.encode(clip, vae, prompt, "", [])
    latent = torch.zeros([1, 64, size[1] // 16, size[0] // 16])
    noise = comfy.sample.prepare_noise(latent, seed)
    out = comfy.sample.sample(model, noise, 8, 1.0, "euler", "simple", positive, negative, latent,
                              sigmas=TURBO_SIGMAS.clone(), seed=seed)
    image = vae.decode(out)
    return image.reshape(-1, *image.shape[-3:])[:1, ..., :3].float().cpu()


def to_png(tensor, path):
    Image.fromarray((tensor[0].clamp(0, 1) * 255).round().byte().numpy()).save(path)


def run(node, model, clip, vae, source, prompt, mode, sigmas, steps, crop_after, seed=11, mask=None):
    comfy.model_management.soft_empty_cache()
    torch.cuda.synchronize()
    started = time.perf_counter()
    image, mask = node.edit(model, clip, vae, source, prompt, "", seed, steps, 1.0, "euler", "simple", mode,
                            crop_after, 0.7, 1, crop_encode=CROP_ENCODE, sigmas=sigmas, mask=mask)
    torch.cuda.synchronize()
    return image, mask, round(time.perf_counter() - started, 2)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    node = qwen21.QwenImage21EfficientEdit()
    clip = load("qwen3vl_8b_bf16.safetensors", "clip")
    vae = load("qwen_image_2.1_vae_bf16.safetensors", "vae")
    turbo = load("qwen_image_2.1_turbo_bf16.safetensors", "model")
    edits = [edit for edit in EDITS if not CASES or edit[1] in CASES]
    sources = {}
    for name, (size, prompt) in SCENES.items():
        if not any(scene == name for scene, _, _ in edits):
            continue
        sources[name] = generate(turbo, clip, vae, prompt, size, 7)
        to_png(sources[name], OUT / f"source_{name}.png")
        print(f"source {name} {tuple(sources[name].shape)}", flush=True)

    configs = [("turbo", TURBO_SIGMAS, 8, 0.25), ("turbo", TURBO_SIGMAS, 8, 0.5)]
    if (MODELS / "qwen_image_2.1_bf16.safetensors").exists():
        configs.append(("base", None, 25, 0.25))
    models = {"turbo": turbo}
    del turbo
    results = []
    # warm-up so the first timed run does not pay for loading
    warm_source, warm_prompt = sources[edits[0][0]], edits[0][2]
    run(node, models["turbo"], clip, vae, warm_source, warm_prompt, "whole frame", TURBO_SIGMAS, 8, 0.25)
    for label, sigmas, steps, crop_after in configs:
        if label not in models:
            models.clear()
            gc.collect()
            comfy.model_management.unload_all_models()
            comfy.model_management.soft_empty_cache()
            models[label] = load("qwen_image_2.1_bf16.safetensors", "model")
            run(node, models[label], clip, vae, warm_source, warm_prompt, "whole frame", None, steps, crop_after)
        model = models[label]
        for scene, case, prompt in edits:
            if label == "base" and scene == "market" and case != "bicycle_blue":
                continue
            source = sources[scene]
            whole, _, whole_seconds = run(node, model, clip, vae, source, prompt, "whole frame", sigmas, steps, crop_after)
            for painted_mask in [None, painted(case, source)] if case in MASKS else [None]:
                crop, mask, crop_seconds = run(node, model, clip, vae, source, prompt, "crop", sigmas, steps,
                                               crop_after, mask=painted_mask)
                outside = mask[0] == 0
                record = {
                    "model": label, "crop_encode": CROP_ENCODE, "crop_after": crop_after, "case": case,
                    "mask": painted_mask is not None, "size": list(source.shape[1:3]),
                    "whole_seconds": whole_seconds, "crop_seconds": crop_seconds,
                    "speedup": round(whole_seconds / crop_seconds, 2), "pasted": bool(mask.any()),
                    "box_fraction": round(float((mask[0] > 0).float().mean()), 3),
                    "outside_is_source": bool(torch.equal(crop[0][outside], source[0][outside])) if mask.any() else None,
                }
                print(json.dumps(record), flush=True)
                results.append(record)
                sheet = torch.cat([source, whole, crop, mask[..., None].expand(-1, -1, -1, 3)], dim=2)
                suffix = "_mask" if painted_mask is not None else ""
                to_png(sheet, OUT / f"{label}_{crop_after}_{case}{suffix}.png")
                (OUT / "results.json").write_text(json.dumps(results, indent=1))
    (OUT / "DONE").write_text("ok")


if __name__ == "__main__":
    # as ComfyUI runs every node: without it autograd keeps activations, VAE decodes run out of memory
    # and fall back to tiles, and a tiled encode fails on ComfyUI's inference tensors
    with torch.inference_mode():
        main()
