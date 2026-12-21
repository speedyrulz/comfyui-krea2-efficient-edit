"""Where an edit is going, read from the model's early prediction or from a finished edit, and the
paste-back (alignment, feather, tone match). (1, C, H, W) tensors in 0..1; torch only, no ComfyUI
imports."""
import math

import torch
import torch.nn.functional as F

# All px at 1 megapixel; a larger frame finds its region on a downscaled copy.
REGION_SIGMA, REGION_FLOOR, REGION_MULTIPLE, REGION_SEED, REGION_SPECK = 6, 20, 2.5, 41, 5
STRONG_FLOOR, STRONG_MULTIPLE, REGION_STRONG_SEED = 50, 8, 15
BOX_PAD, BOX_GRID, BOX_MIN_SIDE, FEATHER = 96, 16, 256, 32
GLOBAL_FRACTION = 0.7
ALIGN_REACH, ALIGN_GAIN = 16, 0.9
ALIGN_ZOOM, ALIGN_ZOOM_STEP, ZOOM_GAIN = 0.02, 0.0025, 0.95


def gaussian(x, sigma):
    radius = max(1, int(math.ceil(3 * sigma)))
    k = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32)
    k = torch.exp(-(k ** 2) / (2 * sigma * sigma))
    k = (k / k.sum()).to(x.dtype)
    channels = x.shape[1]
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(channels, 1, 1, 1),
                 groups=channels)
    return F.conv2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), k.view(1, 1, -1, 1).repeat(channels, 1, 1, 1),
                    groups=channels)


def dilate(mask, size):
    return F.max_pool2d(mask, size, stride=1, padding=size // 2)


def opened(mask, size):
    return dilate(-F.max_pool2d(-mask, size, stride=1, padding=size // 2), size)


def attached(seeds, allowed):
    """Everything in `allowed` connected to a seed, worked out at quarter size."""
    height, width = allowed.shape[-2:]
    small = (max(1, height // 4), max(1, width // 4))
    allowed_small = (F.interpolate(allowed, size=small, mode="bilinear", antialias=True) > 100 / 255).float()
    current = (F.interpolate(seeds, size=small, mode="bilinear", antialias=True) > 100 / 255).float() * allowed_small
    for _ in range(600):
        wider = dilate(current, 3) * allowed_small
        if torch.equal(wider, current):
            break
        current = wider
    return F.interpolate(current, size=(height, width), mode="nearest") > 0.5


def changed(image, source, background=None):
    """The region an early prediction has moved away from the source.

    On a whole frame the threshold is set against the frame's median change, and a frame more than
    half changed is all region. A crop is mostly edit by design, so with `background` (where the
    picture is known to be left alone) the threshold is set against the change there instead."""
    level = (gaussian(image, REGION_SIGMA) - gaussian(source, REGION_SIGMA)).abs().mean(1, keepdim=True) * 255
    if background is None:
        if float((level >= REGION_FLOOR).float().mean()) > 0.5:
            return torch.ones_like(level, dtype=torch.bool)
        median = float(level.median())
    else:
        median = float(level[background].median()) if bool(background.any()) else 0.0
    over = (level >= max(REGION_FLOOR, REGION_MULTIPLE * median)).float()
    seeds = opened(over, REGION_SEED)
    strong = (level >= max(STRONG_FLOOR, STRONG_MULTIPLE * median)).float()
    seeds = torch.maximum(seeds, opened(strong, REGION_STRONG_SEED))
    return attached(seeds, torch.maximum(opened(over, REGION_SPECK), seeds))


def box_of(core):
    ys, xs = torch.nonzero(core[0, 0], as_tuple=True)
    if not len(xs):
        return None
    height, width = core.shape[-2:]

    def span(low, high, limit):
        low, high = low - BOX_PAD, high + 1 + BOX_PAD
        short = BOX_MIN_SIDE - (high - low)
        if short > 0:
            low, high = low - short // 2, high + (short + 1) // 2
        return int(max(0, low // BOX_GRID * BOX_GRID)), int(min(limit, -(-high // BOX_GRID) * BOX_GRID))

    x0, x1 = span(int(xs.min()), int(xs.max()), width)
    y0, y1 = span(int(ys.min()), int(ys.max()), height)
    return [x0, y0, x1, y1]


def region_scale(height, width):
    return max(1, round(math.sqrt(height * width / (1024 * 1024))))


def find_region(prediction, source, grid=BOX_GRID):
    """Region and box at full size, found on a copy of about 1 megapixel. The box's edges are on
    `grid` px at full size."""
    height, width = source.shape[-2:]
    scale = region_scale(height, width)
    if scale > 1:
        size = (height // scale, width // scale)
        prediction = F.interpolate(prediction, size=size, mode="bicubic", antialias=True).clamp(0, 1)
        source = F.interpolate(source, size=size, mode="bicubic", antialias=True).clamp(0, 1)
    core = changed(prediction, source)
    box = box_of(core)
    if scale > 1:
        box = full_size_box(box, core.shape[-2:], scale, height, width)
        core = F.interpolate(core.float(), size=(height, width), mode="nearest") > 0.5
    return core, on_grid(box, grid, height, width), scale


def on_grid(box, grid, height, width):
    """`box` widened so its edges are on `grid` px; an edge on the frame's edge stays there."""
    if not box:
        return box
    x0, y0, x1, y1 = box
    return [x0 // grid * grid, y0 // grid * grid, width if x1 == width else min(width, -(-x1 // grid) * grid),
            height if y1 == height else min(height, -(-y1 // grid) * grid)]


def full_size_box(box, small_size, scale, height, width):
    """A box found on the copy `scale` times smaller, at full size."""
    if not box:
        return box
    # An edge on the small copy's own edge is the frame's edge. Scaled up, it can fall a few px
    # short of it (the frame need not divide by the scale) and off the 8 px latent grid.
    x0, y0, x1, y1 = box
    return [x0 * scale, y0 * scale, width if x1 == small_size[1] else x1 * scale,
            height if y1 == small_size[0] else y1 * scale]


def masked_region(mask):
    """Region and box from a painted mask (1, 1, H, W): the region is where the mask is over 0.5, the
    box padded and on the grid as find_region's. The box is None when nothing is painted."""
    height, width = mask.shape[-2:]
    scale = region_scale(height, width)
    core = mask > 0.5
    if scale == 1:
        return core, box_of(core), scale
    small = F.interpolate(core.float(), size=(height // scale, width // scale), mode="area") > 0
    return core, full_size_box(box_of(small), small.shape[-2:], scale, height, width), scale


def box_fraction(box, height, width):
    return 0.0 if box is None else (box[2] - box[0]) * (box[3] - box[1]) / (width * height)


def edited(crop, source_crop, scale, background):
    """What the finished crop changed, read the way find_region reads the early prediction, with
    the threshold set where `background` says the edit left the picture alone."""
    height, width = crop.shape[-2:]
    if scale > 1:
        size = (height // scale, width // scale)
        crop = F.interpolate(crop, size=size, mode="bicubic", antialias=True).clamp(0, 1)
        source_crop = F.interpolate(source_crop, size=size, mode="bicubic", antialias=True).clamp(0, 1)
        background = F.interpolate(background.float(), size=size, mode="area") > 0.99
    core = changed(crop, source_crop, background)
    return F.interpolate(core.float(), size=(height, width), mode="nearest") > 0.5 if scale > 1 else core


def border_ramp(height, width, open_sides, reach, device=None):
    """1 on each open side of the crop (left, top, right, bottom), falling to 0 at `reach` px in."""
    left, top, right, bottom = open_sides
    xs = torch.arange(width, device=device, dtype=torch.float32).view(1, -1)
    ys = torch.arange(height, device=device, dtype=torch.float32).view(-1, 1)
    distance = torch.full((height, width), float("inf"), device=device)
    for is_open, d in ((left, xs), (right, width - 1 - xs), (top, ys), (bottom, height - 1 - ys)):
        if is_open:
            distance = torch.minimum(distance, d.expand(height, width))
    ramp = (1 - distance / reach).clamp(0, 1)
    return (0.5 - 0.5 * torch.cos(math.pi * ramp)).view(1, 1, height, width)


def tone_matched(crop, source_crop, core_crop, scale, open_sides=(True, True, True, True)):
    """The crop brought back to the source's tone, measured where the edit left the picture alone.
    First one median offset per channel for the whole crop. Then, near the sides that are pasted
    into the source, the local drift that is left, so a flat area (sky, a wall) meets the source
    without a step; that correction fades out BOX_PAD px in, before it reaches what the edit drew.
    A correction spread over the whole crop smears the edit's own light (shadows, bounce) across it.
    The early region can miss part of what the finished crop drew, so that counts as edited too."""
    core_crop = core_crop | edited(crop, source_crop, scale, ~core_crop)
    kept = ~(gaussian(core_crop.float() * 255, 12 * scale) > 8)
    if float(kept.float().mean()) < 0.05:
        return crop
    drift = (crop - source_crop).clamp(-60 / 255, 60 / 255)
    offset = drift[0][:, kept[0, 0]].median(dim=1).values.view(1, -1, 1, 1)
    crop = crop - offset
    if not any(open_sides):
        return crop
    weight = kept.float()
    sigma = 24 * scale
    support = gaussian(weight, sigma)
    local = gaussian((drift - offset) * weight, sigma) / support.clamp_min(1e-3)
    confidence = (support / 0.3).clamp(0, 1)
    ramp = border_ramp(*crop.shape[-2:], open_sides, BOX_PAD * scale, crop.device)
    return crop - local * ramp * confidence


def feather(box, height, width, scale, device=None):
    """1 inside the box, fading over its outer FEATHER px; an edge on the picture's
    own edge does not fade. Exactly 0 outside the box, so nothing there changes."""
    span = FEATHER * scale
    inset = span // 2
    x0, y0, x1, y1 = box
    window = torch.zeros(1, 1, height, width, device=device)
    window[..., y0 + inset if y0 > 0 else 0:y1 - inset if y1 < height else height,
           x0 + inset if x0 > 0 else 0:x1 - inset if x1 < width else width] = 1
    inside = torch.zeros_like(window)
    inside[..., y0:y1, x0:x1] = 1
    return (gaussian(window, span / 5) * inside).clamp(0, 1)


def paste(source, crop, box, core, scale):
    """`crop`, finished for `box`, tone-matched to `source` and pasted into it with a feathered
    border: (image, alpha). Outside the box the image is `source`."""
    height, width = source.shape[-2:]
    x0, y0, x1, y1 = box
    open_sides = (x0 > 0, y0 > 0, x1 < width, y1 < height)
    crop = tone_matched(crop, source[..., y0:y1, x0:x1], core[..., y0:y1, x0:x1].to(crop.device), scale, open_sides)
    pasted = source.clone()
    pasted[..., y0:y1, x0:x1] = crop
    alpha = feather(box, height, width, scale, source.device)
    return (pasted * alpha + source * (1 - alpha)).clamp(0, 1), alpha


def shift_score(edited, source, dy, dx, margin):
    """How far apart the two are once `edited` is moved by (dy, dx): the median difference, so an
    edit covering less than half the frame does not count."""
    height, width = source.shape[-2:]
    target = source[..., margin:height - margin, margin:width - margin]
    moved = edited[..., margin + dy:height - margin + dy, margin + dx:width - margin + dx]
    return float((moved - target).abs().median())


def best_shift(edited, source, reach, around=(0, 0), border=0):
    """The (dy, dx) within `reach` px of `around` that lines `edited` up best with `source`,
    leaving out `border` px more at the edges."""
    height, width = source.shape[-2:]
    margin = reach + max(abs(around[0]), abs(around[1])) + border
    if min(height, width) <= 2 * margin + 8:
        return around
    candidates = [(dy, dx) for dy in range(around[0] - reach, around[0] + reach + 1)
                  for dx in range(around[1] - reach, around[1] + reach + 1)]
    return min(candidates, key=lambda d: (shift_score(edited, source, *d, margin), abs(d[0]) + abs(d[1])))


def zoomed(image, zoom, dy=0.0, dx=0.0, fill=None):
    """`image` resampled so that out[p] = image[zoom * (p - centre) + centre + (dy, dx)], in px.
    Where that falls outside the picture, `fill` (or the nearest edge pixel)."""
    height, width = image.shape[-2:]
    theta = torch.tensor([[zoom, 0, 2 * dx / width], [0, zoom, 2 * dy / height]], dtype=image.dtype,
                         device=image.device)[None].expand(image.shape[0], 2, 3)
    grid = F.affine_grid(theta, list(image.shape), align_corners=False)
    out = F.grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=False)
    if fill is not None:
        out = torch.where((grid.abs() <= 1).all(-1)[:, None], out, fill)
    return out


def alignment_of(edited, source):
    """How the edit moved and scaled the whole picture: (zoom, dy, dx), dy and dx in px at full size,
    such that zoomed(edited, zoom, dy, dx) lines up with source. Searched on a grey copy of about
    1 megapixel: zooms within ALIGN_ZOOM and shifts within ALIGN_REACH px at a quarter of that,
    then refined around the best. (1, 0, 0) unless the match is clearly better; with zoom 1 the
    shift is whole px."""
    height, width = source.shape[-2:]
    scale = region_scale(height, width)
    size = (max(1, height // scale), max(1, width // scale))
    grey_edited = F.interpolate(edited.mean(1, keepdim=True), size=size, mode="area")
    grey_source = F.interpolate(source.mean(1, keepdim=True), size=size, mode="area")
    small_source = F.avg_pool2d(grey_source, 4)
    border = math.ceil(ALIGN_ZOOM * max(size) / 2)
    margin = ALIGN_REACH + 4 + border
    if min(size) <= 2 * margin + 8:
        return 1.0, 0, 0

    def warped(zoom):
        return grey_edited if zoom == 1 else zoomed(grey_edited, zoom)

    steps = round(ALIGN_ZOOM / ALIGN_ZOOM_STEP)
    coarse = []
    for zoom in (1 + ALIGN_ZOOM_STEP * k for k in range(-steps, steps + 1)):
        small = F.avg_pool2d(warped(zoom), 4)
        dy, dx = best_shift(small, small_source, ALIGN_REACH // 4, border=border // 4 + 1)
        coarse.append((shift_score(small, small_source, dy, dx, (ALIGN_REACH + border) // 4 + 1), zoom, dy, dx))
    _, coarse_zoom, coarse_dy, coarse_dx = min(coarse, key=lambda c: (c[0], abs(c[1] - 1)))

    def refined(zoom, around):
        image = warped(zoom)
        dy, dx = best_shift(image, grey_source, 3, (around[0] * 4, around[1] * 4), border=border)
        return shift_score(image, grey_source, dy, dx, margin), zoom, dy, dx

    plain = refined(1.0, next(c for c in coarse if c[1] == 1)[2:])
    fine = [refined(zoom, (coarse_dy, coarse_dx)) for zoom in
            (coarse_zoom + ALIGN_ZOOM_STEP / 2 * k for k in range(-2, 3)) if abs(zoom - 1) > 1e-9]
    best = min(fine, key=lambda f: f[0], default=plain)
    # resampling blurs a little, which alone makes a match look better: a zoom has to beat the
    # best plain shift clearly
    score, zoom, dy, dx = best if best[0] < ZOOM_GAIN * plain[0] else plain
    if (zoom, dy, dx) == (1.0, 0, 0) or score > ALIGN_GAIN * shift_score(grey_edited, grey_source, 0, 0, margin):
        return 1.0, 0, 0
    if zoom == 1.0:
        return 1.0, dy * scale, dx * scale
    # a shift found after zooming is a shift of zoom times as many px in the edit
    return zoom, zoom * dy * height / size[0], zoom * dx * width / size[1]


def aligned(edited, source, zoom, dy, dx):
    """`edited` moved and scaled onto `source`; what that uncovers comes from `source`."""
    if zoom == 1.0 and float(dy).is_integer() and float(dx).is_integer():
        return shifted(edited, int(dy), int(dx), source)
    return zoomed(edited, zoom, dy, dx, source)


def shifted(image, dy, dx, fill):
    """`image` moved so that out[y, x] = image[y + dy, x + dx]; the strip it leaves comes from `fill`."""
    if not dy and not dx:
        return image
    height, width = image.shape[-2:]
    out = fill.clone()
    out[..., max(0, -dy):height - max(0, dy), max(0, -dx):width - max(0, dx)] = \
        image[..., max(0, dy):height + min(0, dy), max(0, dx):width + min(0, dx)]
    return out


def kept_outside(source, edited, max_crop=GLOBAL_FRACTION, align=True, mask=None):
    """A finished edit pasted back into its source where it changed it, so everything outside the
    edited box is the source: (image, alpha, record). Both (1, C, H, W) at the same size.

    With `align`, a slight zoom or shift of the whole picture the edit made is undone first. When
    nothing changed, or the box covers more than `max_crop` of the frame, `edited` comes back as it
    is and alpha is 0. A `mask` (1, 1, H, W) with anything painted on it gives the region instead,
    whatever its size."""
    height, width = source.shape[-2:]
    record = {}
    if align:
        zoom, dy, dx = alignment_of(edited, source)
        edited_aligned = aligned(edited, source, zoom, dy, dx)
        record.update({"zoom": round(zoom, 5), "shift_xy": [round(dx, 1), round(dy, 1)]})
    else:
        edited_aligned = edited
    core, box, scale = masked_region(mask) if mask is not None else (None, None, 1)
    record["region"] = "mask" if box is not None else "found"
    if box is None:
        core, box, scale = find_region(edited_aligned, source)
    fraction = box_fraction(box, height, width)
    record.update({"box": box, "box_fraction": round(fraction, 3)})
    if box is None or (fraction > max_crop and record["region"] == "found"):
        record["decision"] = "no change found, edit kept as it is" if box is None else \
            "box too large, edit kept as it is"
        return edited, torch.zeros(1, 1, height, width, device=source.device), record
    record["decision"] = "paste"
    x0, y0, x1, y1 = box
    image, alpha = paste(source, edited_aligned[..., y0:y1, x0:x1], box, core, scale)
    return image, alpha, record
