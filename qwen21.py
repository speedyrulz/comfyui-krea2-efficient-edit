"""Qwen Image 2.1 edit that runs most of its steps on the part of the picture the edit changes.

The same idea as the Krea 2 node: the first steps run on the whole frame, the model's clean-image
prediction shows where the edit is going (or a painted mask says so), and the remaining steps
run on that region's box, with the reference latent cut to the box. The result is pasted back
into the untouched source.

Qwen Image 2.1 specifics: 64-channel latents at 1/16 size, one token per latent pixel, and
reference images at multiples of 32 px, so the picture and every box are on a 32 px grid. The
prefix (text and reference) K/V cache is built per sampling run, so the crop run builds its own.
"""
import json
import time

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.sample
import comfy.samplers

from .nodes import LOG, MODES, Progress, as_chw, crop_step, decode
from .region import GLOBAL_FRACTION, box_fraction, find_region, masked_region, on_grid as box_on_grid, paste

SPATIAL = 16
GRID = 32
CROP_ENCODE = ["reuse", "re-encode"]


def encode(clip, vae, prompt, negative_prompt, images):
    """Positive and negative conditioning for an edit of images[0], as Text Encode Qwen Image 2.1
    makes them, each image kept at its own size (they are on the 32 px grid already)."""
    try:
        from comfy_extras.nodes_qwen import TextEncodeQwenImage21
    except ImportError as error:
        raise RuntimeError("Qwen Image 2.1 Efficient Edit needs a ComfyUI with Qwen Image 2.1 support "
                           "(Text Encode Qwen Image 2.1)") from error
    named = {f"image_{index}": image for index, image in enumerate(images, 1) if image is not None}
    positive, negative, _ = TextEncodeQwenImage21.execute(clip, prompt, negative_prompt, vae=vae, resolution=0,
                                                          images=named).args
    return positive, negative


def release_run():
    """Free what a finished sampling run leaves on the GPU, as ComfyUI does when a node ends.

    ComfyUI keeps a run's allocation graph (its whole VRAM workspace) and prefix K/V cache until the
    node returns. This node samples more than once, so without this they stay through the VAE decodes
    and add up over the runs. Imported here: the Krea node also loads on a ComfyUI without them."""
    import comfy.memory_management
    if getattr(comfy.memory_management, "aimdo_enabled", False):
        import comfy.model_prefetch
        comfy.model_prefetch.cleanup_prefetch_queues()
        comfy.model_management.reset_cast_buffers()
    cleanup_ephemeral_models = getattr(comfy.model_management, "cleanup_ephemeral_models", None)  # ComfyUI 0.48+
    if cleanup_ephemeral_models is not None:
        cleanup_ephemeral_models()


def cropped_reference(conditioning, box):
    """`conditioning` with its first reference latent (the picture being edited) cut to `box`. The
    text part is kept: it was encoded with the whole picture, which the prompt was written about."""
    x0, y0, x1, y1 = box
    out = []
    for embedding, values in conditioning:
        values = dict(values)
        references = list(values.get("reference_latents") or [])
        if references:
            references[0] = references[0][..., y0 // SPATIAL:y1 // SPATIAL, x0 // SPATIAL:x1 // SPATIAL].contiguous()
            values["reference_latents"] = references
        out.append([embedding, values])
    return out


def on_grid(image):
    """The picture cut (not scaled) to a multiple of GRID px, so pixels line up with the source."""
    height, width = image.shape[1] // GRID * GRID, image.shape[2] // GRID * GRID
    if not height or not width:
        raise ValueError(f"Qwen Image 2.1 Efficient Edit: the image must be at least {GRID}x{GRID} px")
    return image[:1, :height, :width, :3]


def painted_mask(mask, index, image, source):
    """The batch's `index`th painted mask as (1, 1, H, W) over `source`: scaled to the input image's
    size, then cut to the grid as the image was. None without a mask."""
    if mask is None:
        return None
    masks = mask.reshape(-1, *mask.shape[-2:])
    painted = masks[min(index, masks.shape[0] - 1)][None, None].float()
    painted = F.interpolate(painted, size=tuple(image.shape[1:3]), mode="bilinear")
    return painted[..., :source.shape[1], :source.shape[2]]


class QwenImage21EfficientEdit:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Qwen Image 2.1 (or Turbo), with Qwen Image 2.1 Cache if you use it"}),
                "clip": ("CLIP", {"tooltip": "the Qwen3-VL 8B text encoder: the node encodes the prompt itself "
                                             "(again for the crop only with crop_encode re-encode)"}),
                "vae": ("VAE",),
                "image": ("IMAGE", {"tooltip": "the picture to edit (image_1), at the output size; cut to a "
                                               "multiple of 32 px"}),
                "prompt": ("STRING", {"multiline": True, "dynamic_prompts": True}),
                "negative_prompt": ("STRING", {"multiline": True, "dynamic_prompts": True}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
                "steps": ("INT", {"default": 25, "min": 1, "max": 200, "tooltip": (
                    "ignored when sigmas are connected (Turbo's fixed schedule)")}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1, "round": 0.01}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS, {"default": "euler"}),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "simple"}),
                "mode": (MODES, {"default": MODES[0], "tooltip": (
                    "crop: find the edited region after the first steps and run the rest on it. "
                    "whole frame: a plain edit, for comparison")}),
                "crop_after": ("FLOAT", {"default": 0.25, "min": 0.05, "max": 0.9, "step": 0.05, "tooltip": (
                    "share of the steps run on the whole frame before the region is read. Too early and the "
                    "region is not visible yet")}),
                "max_crop": ("FLOAT", {"default": GLOBAL_FRACTION, "min": 0.1, "max": 1.0, "step": 0.05, "tooltip": (
                    "a box larger than this share of the frame runs on the whole frame")}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 64, "tooltip": (
                    "images with seeds seed, seed+1, ...; each finds its own region")}),
                "crop_encode": (CROP_ENCODE, {"default": CROP_ENCODE[0], "tooltip": (
                    "reuse: the crop run keeps the whole picture's text encoding and cuts the reference latent "
                    "to the box (fast). re-encode: the text encoder and VAE see the cropped picture again "
                    "(about 1-2 s more)")}),
            },
            "optional": {
                "image_2": ("IMAGE", {"tooltip": "further reference, as image_2 on Text Encode Qwen Image 2.1; "
                                                 "kept whole in the crop run"}),
                "image_3": ("IMAGE", {"tooltip": "further reference, kept whole in the crop run"}),
                "sigmas": ("SIGMAS", {"tooltip": "a fixed schedule, e.g. Turbo's from Manual Sigmas; replaces steps "
                                                 "and scheduler"}),
                "mask": ("MASK", {"tooltip": (
                    "where the edit is, painted roughly: the crop is that region's box (padded, on the 32 px grid) "
                    "instead of searching, and max_crop does not apply. For edits the node cannot find, such as a "
                    "thin or small change. Empty: it searches. Ignored in whole frame mode")}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "crop_mask")
    OUTPUT_TOOLTIPS = ("the edited images", "where each result was pasted (all 0 when it ran on the whole frame)")
    FUNCTION = "edit"
    CATEGORY = "image/edit"
    DESCRIPTION = ("Qwen Image 2.1 edit that reads where the edit is going from the first steps and runs the rest "
                   "on that region only, pasted back into the untouched source.")

    def edit(self, model, clip, vae, image, prompt, negative_prompt, seed, steps, cfg, sampler_name, scheduler, mode,
             crop_after, max_crop, batch_size, crop_encode=CROP_ENCODE[0], image_2=None, image_3=None, sigmas=None, mask=None):
        source = on_grid(image)
        references = [image_2, image_3]
        positive, negative = encode(clip, vae, prompt, negative_prompt, [source] + references)
        height, width = source.shape[1:3]
        latent = comfy.sample.fix_empty_latent_channels(model, torch.zeros([1, 64, height // SPATIAL,
                                                                            width // SPATIAL]))
        if sigmas is not None:
            steps = len(sigmas) - 1
        images, masks = [], []
        for index in range(batch_size):
            run = QwenRun(model, clip, vae, prompt, negative_prompt, source, references, positive, negative,
                          seed + index, steps, cfg, sampler_name, scheduler, sigmas, latent, crop_encode)
            started = time.perf_counter()
            if mode == "whole frame" or steps < 2:
                result, mask_out, record = run.whole_frame()
            else:
                result, mask_out, record = run.early_crop(crop_step(steps, crop_after), max_crop,
                                                          painted_mask(mask, index, image, source))
            record.update({"model": "qwen image 2.1", "seed": seed + index,
                           "seconds": round(time.perf_counter() - started, 2)})
            print(f"{LOG} {json.dumps(record)}", flush=True)
            images.append(result.cpu())
            masks.append(mask_out.cpu())
        return torch.cat(images), torch.cat(masks)


class QwenRun:
    def __init__(self, model, clip, vae, prompt, negative_prompt, source, references, positive, negative, seed, steps,
                 cfg, sampler_name, scheduler, sigmas, latent, crop_encode=CROP_ENCODE[0]):
        self.model, self.clip, self.vae = model, clip, vae
        self.prompt, self.negative_prompt = prompt, negative_prompt
        self.source, self.references, self.positive, self.negative = source, references, positive, negative
        self.seed, self.steps, self.cfg, self.sampler_name, self.scheduler = seed, steps, cfg, sampler_name, scheduler
        self.sigmas, self.latent, self.crop_encode = sigmas, latent, crop_encode
        self.height, self.width = source.shape[1:3]
        self.progress = Progress(model, steps, SPATIAL)

    def sample(self, positive, negative, latent, start, last, add_noise, capture=None, frame=None, box=None):
        """Steps start..last. `capture` keeps the last clean-image prediction. With `frame` and `box`
        the run is on a crop: its preview is shown in place in `frame` (a whole-frame prediction)."""
        callback = self.progress.callback(start, capture, frame, box)
        noise = comfy.sample.prepare_noise(latent, self.seed) if add_noise else \
            comfy.sample.prepare_empty_noise(latent)
        # a copy: KSampler.sample can write into the schedule it is given
        sigmas = None if self.sigmas is None else self.sigmas.clone()
        result = comfy.sample.sample(
            self.model, noise, self.steps, self.cfg, self.sampler_name, self.scheduler, positive, negative, latent,
            denoise=1.0, disable_noise=not add_noise, start_step=start, last_step=last, force_full_denoise=last is None,
            sigmas=sigmas, callback=callback, disable_pbar=False, seed=self.seed)
        release_run()
        return result

    def no_mask(self):
        return torch.zeros(1, self.height, self.width)

    def whole_frame(self):
        result = self.sample(self.positive, self.negative, self.latent, None, None, True)
        return decode(self.vae, result), self.no_mask(), {"decision": "whole frame"}

    def early_crop(self, first_steps, max_crop, painted=None):
        device = comfy.model_management.get_torch_device()
        source = as_chw(self.source, device).float()
        core, box, scale = None, None, 1
        if painted is not None:
            core, box, scale = masked_region(painted.to(device))
            box = box_on_grid(box, GRID, self.height, self.width)
        region = "mask" if box is not None else "found"
        # with a painted region there is nothing to read from the early steps: no preview decode
        capture = {}
        leftover = self.sample(self.positive, self.negative, self.latent, 0, first_steps, True, capture)
        if box is None:
            prediction = decode(self.vae, self.model.model.process_latent_out(capture["x0"].float().cpu()))
            core, box, scale = find_region(as_chw(prediction, device).clamp(0, 1), source, GRID)
        fraction = box_fraction(box, self.height, self.width)
        record = {"region": region, "box": box, "box_fraction": round(fraction, 3), "crop_after_step": first_steps}
        if box is None or (fraction > max_crop and region == "found"):
            record["decision"] = "no region, whole frame" if box is None else "box too large, whole frame"
            result = self.sample(self.positive, self.negative, leftover, first_steps, None, False)
            return decode(self.vae, result), self.no_mask(), record

        record["decision"] = "crop"
        x0, y0, x1, y1 = box
        started = time.perf_counter()
        if self.crop_encode == "reuse":
            positive, negative = cropped_reference(self.positive, box), cropped_reference(self.negative, box)
        else:
            positive, negative = encode(self.clip, self.vae, self.prompt, self.negative_prompt,
                                        [self.source[:, y0:y1, x0:x1]] + self.references)
        record.update({"crop_encode": self.crop_encode,
                       "crop_encode_seconds": round(time.perf_counter() - started, 2)})
        crop_latent = leftover[..., y0 // SPATIAL:y1 // SPATIAL, x0 // SPATIAL:x1 // SPATIAL].contiguous()
        result = self.sample(positive, negative, crop_latent, first_steps, None, False, frame=capture["x0"], box=box)
        crop = as_chw(decode(self.vae, result), device).clamp(0, 1)
        image, alpha = paste(source, crop, box, core, scale)
        return image.movedim(1, -1), alpha[0], record


NODE_CLASS_MAPPINGS = {"QwenImage21EfficientEdit": QwenImage21EfficientEdit}
NODE_DISPLAY_NAME_MAPPINGS = {"QwenImage21EfficientEdit": "Qwen Image 2.1 Efficient Edit"}
