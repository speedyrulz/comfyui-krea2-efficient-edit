# Krea 2 Efficient Edit

A ComfyUI node that makes Krea 2 Identity Edit faster on local edits: change a mug, add a hat,
recolour a coat, remove an object. It runs the first steps on the whole picture, reads where the
edit is going from the model's own prediction, and runs the remaining steps on that region only.
The result is pasted back into your source, so every pixel outside the edited box is the original.

Built on [comfyui-krea2edit](https://github.com/lbouaraba/comfyui-krea2edit) by Conrad Locke,
which it needs installed.

https://github.com/user-attachments/assets/4080cfcc-536c-4def-80f3-e3ccf98a5578

## How it works

1. **Whole frame, first steps.** The edit starts as normal: the source goes in as reference
   tokens, the target is noise. By about a quarter of the steps (2 of 8 on Turbo) the model's
   clean-image prediction already shows where the edit is heading, even if the details are a blur.
2. **Read the region.** The prediction is compared with the source. The threshold is set
   relative to how much the whole frame moved, so a global colour shift does not mark everything.
   Small, strong changes (glasses, a smile) count too. The region is padded and snapped to the
   model's 16 px token grid.
3. **Finish on the crop.** The partly denoised latent is cut to the box. The edit is set up again
   on the cropped source, and the remaining steps run on that crop alone.
4. **Paste back.** Finishing on a crop can shift its colour by a few levels. The crop is moved
   back by its median colour difference from the source, measured where the edit left the picture
   alone. Near the sides that meet the source, the local difference left over is removed too,
   fading out before it reaches the edit, so flat areas like sky meet the source without a step.
   Then the crop is pasted with a feathered border. There's no seam, and nothing outside the box changes.

If nothing changed, or the box would cover more than `max_crop` of the frame (a relight, a new
background, two edits far apart), the remaining steps run on the whole frame. That costs only
0.1-0.2 s over a plain edit, because the first steps are kept rather than rerun.

## Speed

Krea 2 Turbo fp8, 8 steps, cfg 1, euler / simple, RTX 4090, end to end per image (mean of two seeds):

| edit | size | plain edit | this node | speed-up |
|---|---|---|---|---|
| hat on a woman at a market stall | 2368x1776 | 107.5 s | 35.0 s | 3.1x |
| colour of a distant umbrella | 2368x1776 | 106.6 s | 30.8 s | 3.5x |
| coat on a second shopper | 2368x1776 | 102.4 s | 37.1 s | 2.8x |
| insert a walking man | 2368x1776 | 166.5 s | 72.2 s | 2.3x |
| remove a saucer | 1168x896 | 13.9 s | 5.1 s | 2.7x |
| mug colour | 1168x896 | 14.2 s | 5.4 s | 2.6x |
| add glasses | 1168x896 | 13.9 s | 5.4 s | 2.6x |
| hair colour and curls | 1168x896 | 14.0 s | 5.8 s | 2.4x |
| boat on a lake, with its reflection | 1168x896 | 13.9 s | 7.0 s | 2.0x |
| sweater colour | 896x1168 | 14.1 s | 8.0 s | 1.8x |
| wall behind a person | 896x1168 | 14.3 s | 8.7 s | 1.6x |
| person on a bench (box 2/3 of the frame) | 1168x896 | 21.1 s | 16.5 s | 1.3x |
| relight the whole scene | 1168x896 | 14.3 s | 14.5 s | falls back |

The bigger the picture and the smaller the edit, the bigger the saving.

Krea 2 Raw fp8, 30 steps, cfg 4, euler / simple (the region is read after step 8), one seed:

| edit | size | plain edit | this node | speed-up |
|---|---|---|---|---|
| remove a saucer | 1168x896 | 102.6 s | 37.0 s | 2.8x |
| mug colour | 1168x896 | 103.8 s | 39.7 s | 2.6x |
| add glasses | 1168x896 | 102.6 s | 43.2 s | 2.4x |
| hair colour and curls | 1168x896 | 102.8 s | 49.7 s | 2.1x |
| person on a bench | 1168x896 | 154.0 s | 96.9 s | 1.6x |

## Install

Install [comfyui-krea2edit](https://github.com/lbouaraba/comfyui-krea2edit) (1.2.5 or newer)
and its models first. Then clone this repository into `ComfyUI/custom_nodes`:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/BenDLH/comfyui-krea2-efficient-edit
```

Or install it from ComfyUI-Manager. No extra Python dependencies.

## Use

Open `example_workflows/krea2_efficient_edit.json`. Compared with the Krea2Edit example, one node
replaces four (`Krea2EditModelPatch`, `EmptySD3LatentImage`, `KSampler`, `VAEDecode`): wire the
model with the LoRA applied, both `Krea2EditGroundedEncode` outputs, the VAE and your scaled image
into **Krea 2 Efficient Edit**.

| input | what it does |
|---|---|
| `model` | Krea 2 with the Identity Edit LoRA applied. Not patched: the node patches it itself. |
| `image` | the picture to edit, at the output size (around 1 MP, or larger for single-subject edits) |
| `image_b` | optional second reference, e.g. a person to place in the scene |
| `ref_boost`, `ref_boost_a` | as on `Krea2EditModelPatch` (4 is the recommended `ref_boost`) |
| `mode` | `crop`, or `whole frame` for a plain edit to compare against |
| `crop_after` | share of the steps run on the whole frame before the region is read (0.25 = 2 of 8) |
| `max_crop` | a box larger than this share of the frame runs on the whole frame (0.7) |
| `batch_size` | images with seeds `seed`, `seed+1`, ...; each finds its own region |

The second output, `crop_mask`, shows where each result was pasted (all zero when it ran on the
whole frame). The console logs the decision and box for every image.

The output is the input size rounded down to a multiple of 8 pixels, as with a plain
KSampler + VAEDecode.

## Limits

- Tested on Krea 2 Turbo at cfg 1 (euler, euler_ancestral and dpmpp_2m with the simple
  scheduler, euler with beta, 8 and 12 steps) and on Krea 2 Raw at 30 steps, cfg 4, euler /
  simple. Other samplers and settings are untested.
- The beta scheduler's early steps are noisier, so it finds bigger boxes and saves less.
- An ancestral sampler adds fresh noise each step, which can hide a very small edit at the
  early step; that edit then runs on the whole frame.
- A person inserted into a small region can look into the camera more often than in a
  whole-frame edit: in the crop they are the main subject rather than a passer-by.
- The same seed gives a different picture from a whole-frame edit, because the last steps see a
  different canvas.
- Edits whose first steps show nothing (very subtle changes) run on the whole frame.

Both nodes show live previews and step progress the way KSampler does, using ComfyUI's preview
method setting. During the crop steps the preview is the whole frame, with the crop's progress
in its box.

## Qwen Image 2.1 Efficient Edit

The same as Krea 2 Efficient Edit, for Qwen Image 2.1 and Qwen Image 2.1 Turbo in ComfyUI's own
Qwen Image 2.1 support (no other node pack needed). It replaces Text Encode Qwen Image 2.1,
the sampler and VAE Decode: wire the model (after Qwen Image 2.1 Cache if you use it), the
Qwen3-VL text encoder, the VAE and your picture into it, and write the prompt on the node.

Example: `example_workflows/qwen21_efficient_edit.json`, for Turbo. It loads the same weights as
ComfyUI's Qwen Image 2.1 Turbo edit template (`qwen_image_2.1_turbo_int8_convrot`,
`qwen3vl_8b_int8_convrot`, `qwen_image_2.1_vae_bf16`), with links to download them. It scales your
picture to 1 megapixel on the 32 px grid, and takes Turbo's schedule from Manual Sigmas. The Load
Image mask goes to the node's `mask`: open the picture in the Mask Editor and paint roughly over
what should change, or leave it unpainted to let the node find the region. A preview shows where
the edit was pasted. For the base model, delete Manual Sigmas and set 25 steps.

The prompt is encoded once, with the whole picture. If the edit is local, the remaining steps run
on the crop with its own prefix cache, and the reference latent is cut to the same box
(`crop_encode` = `reuse`): Text Encode Qwen Image 2.1 drops the vision tokens once a reference
latent is given, so the prompt's encoding does not depend on the picture. `re-encode` runs the
text encoder and VAE again on the cropped picture instead, which costs one to two seconds more.

| input | what it does |
|---|---|
| `model`, `clip`, `vae` | Qwen Image 2.1 or Turbo, the Qwen3-VL 8B text encoder (type `qwen_image`), the Qwen Image 2.1 VAE |
| `image` | the picture to edit (`image_1`), at the output size; cut (not scaled) to a multiple of 32 px |
| `prompt`, `negative_prompt` | as on Text Encode Qwen Image 2.1 |
| `steps`, `cfg`, `sampler_name`, `scheduler` | as on KSampler: 25 steps, cfg 1, euler / simple for the base model |
| `sigmas` | optional: a fixed schedule, for Turbo the template's Manual Sigmas (`1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0`); replaces `steps` and `scheduler` |
| `image_2`, `image_3` | optional further references; they stay whole in the crop run |
| `mode`, `crop_after`, `max_crop`, `batch_size` | as on Krea 2 Efficient Edit |
| `crop_encode` | `reuse` (default) cuts the reference latent to the box; `re-encode` encodes the cropped picture again |
| `mask` | optional: where the edit is, painted roughly (e.g. with the Load Image mask editor, at the image's size). The crop is that region's box, padded and on the 32 px grid, instead of searching; `max_crop` does not apply. Empty: it searches. Ignored in `whole frame` mode |

The search misses thin or very small edits, such as recolouring a bicycle's frame at 3 MP: those
run on the whole frame. Paint a `mask` over them instead. With a mask the node also skips the
preview decode after the first steps.

Previews work as on the Krea node; for TAESD previews put `taeqi2_1_decoder` in
`models/vae_approx`.

Every box is on a 32 px grid, as Qwen's reference images are. The output is the input cut to a
multiple of 32 px. Transparent (RGBA) edits are not supported: the result is RGB.

## Edit Paste Back (any edit model, e.g. Qwen Image 2.1)

A second node that does only the last step, for a finished edit from any model. It finds where
the edit changed the picture, then pastes that region back into your source the same way as
above: tone-matched, feathered border. Every pixel outside the box is exactly the original. It
makes nothing faster, but it stops colour drift and small changes outside the edit. It does not need
comfyui-krea2edit.

Wire your source picture (the one you gave the edit, `image_1` on Qwen Image 2.1) into `source`
and the edit's decoded output into `edited`.

| input | what it does |
|---|---|
| `source` | the picture that went into the edit |
| `edited` | the finished edit; a batch is fine, each image finds its own region |
| `max_crop` | a changed box larger than this share of the frame is a whole-picture edit and comes back as it is (0.7) |
| `align` | undo a slight zoom (up to 2%) or shift (up to about 16 px at 1 megapixel) of the whole picture before comparing |
| `mask` | optional: where the edit is, painted roughly (e.g. in the Mask Editor on the source's Load Image). That area is pasted, padded and feathered, instead of searching, whatever its size. Empty: it searches |

The second output, `paste_mask`, shows where the edit was pasted (all zero when it came back as it
is). The console logs the zoom, the shift, whether the region was painted or found, the box and the
decision for every image.

- The edit must line up with the source. On Qwen Image 2.1, leave `custom_size` off so the canvas
  comes from `image_1`; the docs warn that a canvas of another size can shift the edit. A slight
  zoom or shift of the whole picture is undone by `align` (the edit is resampled only when that
  clearly lines it up better); a stretch or a rotation is not.
- An edit of another size but the same shape (e.g. rounded to a multiple of 32) is resized to the
  source first, so you can also paste an edit made at a lower resolution into the full-size
  original. A different shape is refused.
- Edits too subtle to find (a slight smile) come back as they are. So do small edits on a small
  subject: a hat on a distant passer-by is under the size the region finder looks for. Paint a
  `mask` over such an edit and it is pasted.
- Qwen Image 2.1 often zooms the whole picture very slightly. On a test with Turbo at 1024x768,
  three of four local edits were zoomed by 0.25-0.75% and shifted 1-3 px, which `align` undoes.
  The same test's hat on a distant passer-by was still not found: Qwen re-renders the whole street
  a little, and that changes the picture more than the hat does. With a `mask` painted over her
  head, it was pasted in place.

## Licence

Apache-2.0, the same as comfyui-krea2edit.
