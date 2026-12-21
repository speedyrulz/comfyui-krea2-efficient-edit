"""Edit Paste Back on real Qwen Image 2.1 edits (GPU, about 40 GB of VRAM with Turbo in bf16).

Makes a few source pictures with Qwen Image 2.1 Turbo, edits each, and pastes every edit back into
its source with region.kept_outside. Writes into OUT (default ./qwen21_out):
  <case>.png      source | edit | paste-back | where the edit differs from the source (x4)
  results.json    per case: decision, shift, box, how far the raw edit and the paste-back are from
                  the source outside the box

    pip install "transformers>=5.17" git+https://github.com/huggingface/diffusers accelerate pillow
    python tests/gpu/qwen21_paste_back.py
"""
import importlib.util
import json
import os
import pathlib
import time

import torch
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("region", ROOT / "region.py")
region = importlib.util.module_from_spec(spec)
spec.loader.exec_module(region)

OUT = pathlib.Path(os.environ.get("OUT", "qwen21_out"))
MODEL = os.environ.get("QWEN_MODEL", "Qwen/Qwen-Image-2.1-Turbo")
WIDTH, HEIGHT = 1024, 768

SCENES = {
    "cafe": "A photograph of a wooden cafe table by a window in daylight: a white ceramic mug of coffee on a saucer, "
            "a croissant on a small plate, a folded newspaper and a potted succulent. Shallow depth of field, natural "
            "light, realistic.",
    "street": "A photograph of a quiet European street on an overcast afternoon: a woman in a beige coat walking a dog "
              "on the pavement, parked bicycles, shop fronts with awnings, wet cobblestones. Realistic, 35 mm.",
    "desk": "A photograph of a tidy home office desk against a pale blue wall: a laptop, a desk lamp, a stack of books, "
            "a green plant and a framed picture on the wall. Soft window light, realistic.",
}
EDITS = [
    ("cafe", "mug_red", "Change the white mug to a glossy red mug. Keep everything else exactly the same."),
    ("cafe", "remove_croissant", "Remove the croissant and its plate from the table. Keep everything else exactly "
                                 "the same."),
    ("street", "hat", "Give the woman a black wide-brimmed hat. Keep everything else exactly the same."),
    ("desk", "plant_to_vase", "Replace the green plant with a glass vase of yellow tulips. Keep everything else exactly "
                              "the same."),
    ("desk", "night", "Make it night: the room lit only by the desk lamp, dark window light. Keep the layout the "
                      "same."),
]


def to_tensor(image):
    return torch.frombuffer(bytearray(image.convert("RGB").tobytes()), dtype=torch.uint8).view(
        image.height, image.width, 3).permute(2, 0, 1)[None].float() / 255


def to_image(tensor):
    return Image.fromarray((tensor[0].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy())


def sheet(*tensors):
    return torch.cat([t.cpu() for t in tensors], dim=-1)


def outside_difference(a, b, box):
    """Mean and max |a - b| in 0..255 outside `box` (everywhere when there is no box; None when the
    box is the whole frame)."""
    keep = torch.ones(a.shape[-2:], dtype=torch.bool)
    if box:
        x0, y0, x1, y1 = box
        keep[y0:y1, x0:x1] = False
    d = (a - b).abs().amax(1)[0][keep.to(a.device)] * 255
    if not d.numel():
        return None
    return round(float(d.mean()), 3), round(float(d.max()), 3)


def main():
    from diffusers import QwenImage21Pipeline

    OUT.mkdir(parents=True, exist_ok=True)
    pipe = QwenImage21Pipeline.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda")
    sources = {}
    for name, prompt in SCENES.items():
        image = pipe(prompt=prompt, width=WIDTH, height=HEIGHT, use_kv_cache=True,
                     generator=torch.Generator("cpu").manual_seed(7)).images[0].convert("RGB")
        image.save(OUT / f"source_{name}.png")
        sources[name] = image
        print(f"source {name} {image.size}", flush=True)

    results = []
    for scene, case, prompt in EDITS:
        source_image = sources[scene]
        started = time.perf_counter()
        edited_image = pipe(prompt=prompt, image=source_image.convert("RGBA"), width=WIDTH, height=HEIGHT,
                            use_kv_cache=True, generator=torch.Generator("cpu").manual_seed(11)).images[0]
        edit_seconds = time.perf_counter() - started
        edited_image = edited_image.convert("RGB")
        edited_image.save(OUT / f"edit_{case}.png")
        source = to_tensor(source_image).cuda()
        edited = to_tensor(edited_image).cuda()
        if edited.shape != source.shape:
            edited = torch.nn.functional.interpolate(edited, size=source.shape[-2:], mode="bicubic",
                                                     antialias=True).clamp(0, 1)
        started = time.perf_counter()
        pasted, alpha, record = region.kept_outside(source, edited)
        torch.cuda.synchronize()
        record.update({
            "case": case, "prompt": prompt, "edit_size": list(edited_image.size),
            "edit_seconds": round(edit_seconds, 1), "paste_seconds": round(time.perf_counter() - started, 2),
            "raw_edit_vs_source_outside_box_mean_max": outside_difference(edited, source, record["box"]),
            "paste_back_vs_source_outside_box_mean_max": outside_difference(pasted, source, record["box"]),
            "raw_edit_vs_source_whole_mean": round(float((edited - source).abs().mean() * 255), 3),
        })
        print(json.dumps(record), flush=True)
        results.append(record)
        to_image(pasted).save(OUT / f"paste_{case}.png")
        difference = ((edited - source).abs() * 4).clamp(0, 1)
        to_image(sheet(source, edited, pasted, difference)).save(OUT / f"{case}.png")
        (OUT / "results.json").write_text(json.dumps(results, indent=1))
    (OUT / "DONE").write_text("ok")


if __name__ == "__main__":
    main()
