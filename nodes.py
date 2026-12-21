"""Krea 2 Edit that runs most of its steps on the part of the picture the edit changes.

The first steps run on the whole frame. The model's clean-image prediction at that point
already shows where the edit is going; the remaining steps run on that region's box only,
and the result is pasted back into the untouched source, tone-matched, with a feathered
border. When no region shows, or its box covers more than `max_crop` of the frame, the
remaining steps run on the whole frame instead.
"""
import json
import time

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.sample
import comfy.samplers
import comfy.utils
import latent_preview

from .region import GLOBAL_FRACTION, box_fraction, find_region, kept_outside, paste

SPATIAL = 8
LOG = "[krea2-efficient-edit]"
MODES = ["crop", "whole frame"]
EDIT_PACK = "https://github.com/lbouaraba/comfyui-krea2edit"


def edit_patch(model, latent, image, image_b, vae, ref_boost, ref_boost_a):
    import nodes
    patch = nodes.NODE_CLASS_MAPPINGS.get("Krea2EditModelPatch")
    if patch is None:
        raise RuntimeError(f"Krea 2 Efficient Edit needs the Krea2Edit node pack (Krea2EditModelPatch): {EDIT_PACK}")
    return patch().patch(model, {"samples": latent}, ref_boost=ref_boost, ref_boost_a=ref_boost_a, vae=vae,
                         source_image=image, source_image_b=image_b, fit_mode="fit",
                         target_latent={"samples": latent})[0]


def decode(vae, latent):
    image = vae.decode(latent)
    if image.ndim == 5:
        image = image.reshape(-1, *image.shape[-3:])
    return image[:1, ..., :3].float()


def as_chw(image, device):
    return image.to(device).movedim(-1, 1)


def crop_step(steps, crop_after):
    return max(1, min(steps - 1, round(steps * crop_after)))


class Krea2EfficientEdit:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Krea 2 with the Identity Edit LoRA applied, NOT patched by "
                                               "Krea2EditModelPatch: this node patches it itself"}),
                "positive": ("CONDITIONING", {"tooltip": "from Krea2EditGroundedEncode"}),
                "negative": ("CONDITIONING",),
                "vae": ("VAE",),
                "image": ("IMAGE", {"tooltip": "the picture to edit, at the output size"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 200}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1, "round": 0.01}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS, {"default": "euler"}),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "simple"}),
                "ref_boost": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1000.0, "step": 0.01, "round": 0.001,
                                        "tooltip": "as on Krea2EditModelPatch"}),
                "ref_boost_a": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1000.0, "step": 0.01, "round": 0.001,
                                          "tooltip": "as on Krea2EditModelPatch"}),
                "mode": (MODES, {"default": MODES[0], "tooltip": (
                    "crop: find the edited region after the first steps and run the rest on it. "
                    "whole frame: a plain edit, for comparison")}),
                "crop_after": ("FLOAT", {"default": 0.25, "min": 0.05, "max": 0.9, "step": 0.05, "tooltip": (
                    "share of the steps run on the whole frame before the region is read (2 of 8 by default). "
                    "Too early and the region is not visible yet")}),
                "max_crop": ("FLOAT", {"default": GLOBAL_FRACTION, "min": 0.1, "max": 1.0, "step": 0.05, "tooltip": (
                    "a box larger than this share of the frame runs on the whole frame: the saving would be "
                    "small and the edit loses the scene around it")}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 64, "tooltip": (
                    "images to make, with seeds seed, seed+1, ...; each finds its own region")}),
            },
            "optional": {
                "image_b": ("IMAGE", {"tooltip": "second reference, as source_image_b on Krea2EditModelPatch"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "crop_mask")
    OUTPUT_TOOLTIPS = ("the edited images", "where each result was pasted (all 0 when it ran on the whole frame)")
    FUNCTION = "edit"
    CATEGORY = "krea2edit"
    DESCRIPTION = ("Krea 2 Edit that reads where the edit is going from the first steps and runs the rest on "
                   "that region only: 1.6-3.5x faster on local edits, pixels outside the box untouched.")

    def edit(self, model, positive, negative, vae, image, seed, steps, cfg, sampler_name, scheduler, ref_boost,
             ref_boost_a, mode, crop_after, max_crop, batch_size, image_b=None):
        height, width = image.shape[1] // SPATIAL * SPATIAL, image.shape[2] // SPATIAL * SPATIAL
        source = image[:1, :height, :width, :3]
        latent = comfy.sample.fix_empty_latent_channels(model, torch.zeros([1, 16, height // SPATIAL,
                                                                            width // SPATIAL]))
        whole = edit_patch(model, latent, source, image_b, vae, ref_boost, ref_boost_a)
        images, masks = [], []
        for index in range(batch_size):
            run = Run(model, whole, positive, negative, vae, source, image_b, seed + index, steps, cfg, sampler_name,
                      scheduler, ref_boost, ref_boost_a, latent)
            started = time.perf_counter()
            if mode == "whole frame" or steps < 2:
                result, mask, record = run.whole_frame()
            else:
                result, mask, record = run.early_crop(crop_step(steps, crop_after), max_crop)
            record.update({"seed": seed + index, "seconds": round(time.perf_counter() - started, 2)})
            print(f"{LOG} {json.dumps(record)}", flush=True)
            images.append(result.cpu())
            masks.append(mask.cpu())
        return torch.cat(images), torch.cat(masks)


class Progress:
    """Live previews and step progress in the UI, as KSampler gives them, over sampling runs that
    each do part of the steps. A run on a crop is shown in place in a whole-frame prediction."""

    def __init__(self, model, steps, spatial=None):
        self.steps = steps
        self.spatial = spatial or model.model.latent_format.spacial_downscale_ratio
        self.previewer = latent_preview.get_previewer(model.load_device, model.model.latent_format)
        self.bar = comfy.utils.ProgressBar(steps)

    def callback(self, start, capture=None, frame=None, box=None):
        """A sampler callback for steps from `start`. `capture` keeps the last clean-image prediction;
        with `frame` (a whole-frame latent) and `box` (px) the run is on that box."""
        offset = start or 0

        def callback(step, x0, x, total):
            if capture is not None:
                capture["x0"] = x0.detach().clone()
            image = None
            if self.previewer is not None:
                shown = x0
                if frame is not None:
                    bx0, by0, bx1, by1 = (edge // self.spatial for edge in box)
                    shown = frame.to(x0.device, x0.dtype).clone()
                    shown[..., by0:by1, bx0:bx1] = x0
                image = self.previewer.decode_latent_to_preview_image("JPEG", shown)
            self.bar.update_absolute(offset + step + 1, self.steps, image)
        return callback


class Run:
    def __init__(self, model, whole, positive, negative, vae, source, image_b, seed, steps, cfg, sampler_name,
                 scheduler, ref_boost, ref_boost_a, latent):
        self.model, self.whole, self.vae, self.source, self.image_b = model, whole, vae, source, image_b
        self.positive, self.negative, self.seed, self.steps, self.cfg = positive, negative, seed, steps, cfg
        self.sampler_name, self.scheduler = sampler_name, scheduler
        self.ref_boost, self.ref_boost_a, self.latent = ref_boost, ref_boost_a, latent
        self.height, self.width = source.shape[1:3]
        self.progress = Progress(model, steps, SPATIAL)

    def sample(self, patched, latent, start, last, add_noise, capture=None, frame=None, box=None):
        callback = self.progress.callback(start, capture, frame, box)
        noise = comfy.sample.prepare_noise(latent, self.seed) if add_noise else \
            comfy.sample.prepare_empty_noise(latent)
        return comfy.sample.sample(
            patched, noise, self.steps, self.cfg, self.sampler_name, self.scheduler, self.positive, self.negative,
            latent, denoise=1.0, disable_noise=not add_noise, start_step=start, last_step=last,
            force_full_denoise=last is None, callback=callback, disable_pbar=False, seed=self.seed)

    def no_mask(self):
        return torch.zeros(1, self.height, self.width)

    def whole_frame(self):
        result = self.sample(self.whole, self.latent, None, None, True)
        return decode(self.vae, result), self.no_mask(), {"decision": "whole frame"}

    def early_crop(self, first_steps, max_crop):
        device = comfy.model_management.get_torch_device()
        capture = {}
        leftover = self.sample(self.whole, self.latent, 0, first_steps, True, capture)
        prediction = decode(self.vae, self.model.model.process_latent_out(capture["x0"].float().cpu()))
        source = as_chw(self.source, device).float()
        core, box, scale = find_region(as_chw(prediction, device).clamp(0, 1), source)
        fraction = box_fraction(box, self.height, self.width)
        record = {"box": box, "box_fraction": round(fraction, 3), "crop_after_step": first_steps}
        if box is None or fraction > max_crop:
            record["decision"] = "no region, whole frame" if box is None else "box too large, whole frame"
            result = self.sample(self.whole, leftover, first_steps, None, False)
            return decode(self.vae, result), self.no_mask(), record

        record["decision"] = "crop"
        x0, y0, x1, y1 = box
        crop_latent = leftover[..., y0 // SPATIAL:y1 // SPATIAL, x0 // SPATIAL:x1 // SPATIAL].contiguous()
        patched = edit_patch(self.model, crop_latent, self.source[:, y0:y1, x0:x1], self.image_b, self.vae,
                             self.ref_boost, self.ref_boost_a)
        result = self.sample(patched, crop_latent, first_steps, None, False, frame=capture["x0"], box=box)
        crop = as_chw(decode(self.vae, result), device).clamp(0, 1)
        image, alpha = paste(source, crop, box, core, scale)
        return image.movedim(1, -1), alpha[0], record


ASPECT_TOLERANCE = 0.03


def at_size(edited, height, width):
    """`edited` (1, C, h, w) brought to the source's size; the shapes must match."""
    if edited.shape[-2:] == (height, width):
        return edited
    edited_height, edited_width = edited.shape[-2:]
    if abs(edited_width / edited_height - width / height) > ASPECT_TOLERANCE * width / height:
        raise ValueError(
            f"Edit Paste Back: the edit is {edited_width}x{edited_height} and the source {width}x{height}, a "
            f"different shape. Make the edit at the source's size (on Qwen Image 2.1, custom_size off, so the "
            f"canvas comes from image_1) and give this node the same picture you gave the edit.")
    return F.interpolate(edited, size=(height, width), mode="bicubic", antialias=True).clamp(0, 1)


class EditPasteBack:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source": ("IMAGE", {"tooltip": "the picture that went into the edit (image_1 on Qwen Image 2.1)"}),
                "edited": ("IMAGE", {"tooltip": "the finished edit, from any model; a batch is fine"}),
                "max_crop": ("FLOAT", {"default": GLOBAL_FRACTION, "min": 0.1, "max": 1.0, "step": 0.05, "tooltip": (
                    "a changed box larger than this share of the frame is a whole-picture edit (a relight, a new "
                    "background): the edit comes back as it is")}),
                "align": ("BOOLEAN", {"default": True, "tooltip": (
                    "undo a slight zoom (up to 2%) or shift (up to about 16 px at 1 megapixel) of the whole picture "
                    "before comparing, so a model that nudges the frame does not mark everything as changed")}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": (
                    "where the edit is, painted roughly: pasted (padded, feathered) instead of searching. For edits "
                    "the node cannot find, such as a small change on a distant subject. Empty: it searches")}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "paste_mask")
    OUTPUT_TOOLTIPS = ("the source with only the edited region taken from the edit",
                       "where the edit was pasted (all 0 when the edit came back as it is)")
    FUNCTION = "paste_back"
    CATEGORY = "image/edit"
    DESCRIPTION = ("Pastes a finished edit back into its source where it changed it, tone-matched with a feathered "
                   "border, so every pixel outside the edited box is the original. Works with any edit model, "
                   "e.g. Qwen Image 2.1.")

    def paste_back(self, source, edited, max_crop, align, mask=None):
        device = comfy.model_management.get_torch_device()
        height, width = source.shape[1:3]
        images, masks = [], []
        for index in range(edited.shape[0]):
            original = as_chw(source[min(index, source.shape[0] - 1):][:1, ..., :3], device).float()
            result = at_size(as_chw(edited[index:index + 1, ..., :3], device).float(), height, width)
            started = time.perf_counter()
            painted = None
            if mask is not None:
                masks_in = mask.reshape(-1, *mask.shape[-2:])
                painted = masks_in[min(index, masks_in.shape[0] - 1)][None, None].to(device).float()
                painted = F.interpolate(painted, size=(height, width), mode="bilinear")
            image, alpha, record = kept_outside(original, result, max_crop, align, painted)
            record.update({"index": index, "seconds": round(time.perf_counter() - started, 2)})
            if tuple(edited.shape[1:3]) != (height, width):
                record["resized_from"] = [edited.shape[2], edited.shape[1]]
            print(f"{LOG} paste back {json.dumps(record)}", flush=True)
            images.append(image.clamp(0, 1).movedim(1, -1).cpu())
            masks.append(alpha[0].cpu())
        return torch.cat(images), torch.cat(masks)


NODE_CLASS_MAPPINGS = {"Krea2EfficientEdit": Krea2EfficientEdit, "EditPasteBack": EditPasteBack}
NODE_DISPLAY_NAME_MAPPINGS = {"Krea2EfficientEdit": "Krea 2 Efficient Edit", "EditPasteBack": "Edit Paste Back"}
