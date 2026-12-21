import importlib.util
import pathlib

import torch

spec = importlib.util.spec_from_file_location("region", pathlib.Path(__file__).parents[1] / "region.py")
region = importlib.util.module_from_spec(spec)
spec.loader.exec_module(region)


def scene(height=768, width=1024, seed=0):
    torch.manual_seed(seed)
    base = torch.rand(1, 3, height // 32, width // 32)
    return torch.nn.functional.interpolate(base, size=(height, width), mode="bicubic").clamp(0, 1)


def with_square(source, y0, x0, size, colour=(0.9, 0.1, 0.1)):
    edited = source.clone()
    edited[:, :, y0:y0 + size, x0:x0 + size] = torch.tensor(colour).view(1, 3, 1, 1)
    return edited


def test_local_edit_gets_a_padded_box_on_the_grid():
    source = scene()
    core, box, scale = region.find_region(with_square(source, 300, 400, 120), source)
    x0, y0, x1, y1 = box
    assert scale == 1
    assert x0 <= 400 - 64 and y0 <= 300 - 64 and x1 >= 520 + 64 and y1 >= 420 + 64
    assert all(edge % region.BOX_GRID == 0 for edge in box)
    assert region.box_fraction(box, 768, 1024) < 0.3
    assert core[0, 0, 360, 460] and not core[0, 0, 20, 20]


def test_small_edit_box_has_the_minimum_side():
    source = scene()
    _, box, _ = region.find_region(with_square(source, 100, 100, 48), source)
    assert box[2] - box[0] >= region.BOX_MIN_SIDE and box[3] - box[1] >= region.BOX_MIN_SIDE


def test_no_change_finds_no_region():
    source = scene()
    _, box, _ = region.find_region(source.clone(), source)
    assert box is None


def test_global_change_covers_the_frame():
    source = scene()
    _, box, _ = region.find_region(scene(seed=1), source)
    assert region.box_fraction(box, 768, 1024) > region.GLOBAL_FRACTION


def test_large_frame_is_read_at_one_megapixel():
    source = scene(1536, 2048)
    core, box, scale = region.find_region(with_square(source, 600, 800, 240), source)
    assert scale == 2
    assert core.shape[-2:] == (1536, 2048)
    assert box[0] <= 800 and box[2] >= 1040 and box[2] <= 2048


def test_box_reaches_the_edge_of_a_frame_the_scale_does_not_divide():
    height, width = 2400, 3208  # read at a third; 3208 is not a multiple of 3
    source = scene(height, width)
    _, box, scale = region.find_region(with_square(source, height - 300, width - 300, 300), source)
    assert scale == 3
    assert box[2] == width and box[3] == height
    assert all(edge % 8 == 0 for edge in box)


def test_feather_is_solid_inside_and_open_at_the_picture_edge():
    alpha = region.feather([0, 256, 512, 768], 768, 1024, 1)
    assert alpha[0, 0, 500, 2] > 0.99
    assert alpha[0, 0, 500, 256] > 0.99
    assert alpha[0, 0, 500, 600] < 0.01
    assert alpha[0, 0, 200, 256] < 0.5


def test_tone_match_removes_drift_outside_the_edit():
    source = scene()
    crop = with_square(source, 200, 200, 100) + 0.05
    core = torch.zeros(1, 1, 768, 1024, dtype=torch.bool)
    core[:, :, 200:300, 200:300] = True
    matched = region.tone_matched(crop, source, core, 1)
    assert (matched - source)[:, :, 600:700, 800:900].abs().mean() < 0.01
    assert (matched - source)[:, :, 230:270, 230:270].abs().mean() > 0.2


def test_tone_match_with_an_edit_filling_most_of_the_crop():
    source = scene(800, 800)
    crop = with_square(source, 100, 100, 600) + 0.04
    core = torch.zeros(1, 1, 800, 800, dtype=torch.bool)
    core[:, :, 100:700, 100:700] = True
    matched = region.tone_matched(crop, source, core, 1)
    assert (matched - source)[:, :, :40, :].abs().mean() < 0.01
    assert (matched - source)[:, :, 300:500, 300:500].abs().mean() > 0.2


def test_shadow_beside_the_edit_does_not_tint_it():
    source = scene()
    crop = with_square(source, 200, 200, 100)
    crop[:, :, 300:360, 180:320] -= 0.08
    core = torch.zeros(1, 1, 768, 1024, dtype=torch.bool)
    core[:, :, 200:300, 200:300] = True
    matched = region.tone_matched(crop, source, core, 1)
    assert (matched - crop)[:, :, 230:270, 230:270].abs().max() < 0.01


def moved_scene(dy, dx, height=768, width=1024):
    """A source and the same scene moved, so that moved[y + dy, x + dx] == source[y, x]."""
    big = scene(height + 64, width + 64, seed=3)
    source = big[..., 32:32 + height, 32:32 + width]
    moved = big[..., 32 - dy:32 - dy + height, 32 - dx:32 - dx + width]
    return source.contiguous(), moved.contiguous()


def test_alignment_finds_a_moved_picture():
    source, moved = moved_scene(6, -10)
    assert region.alignment_of(with_square(moved, 300, 400, 120), source) == (1.0, 6, -10)


def test_alignment_of_an_unmoved_picture_is_none():
    source = scene()
    assert region.alignment_of(with_square(source, 300, 400, 120) + 0.02, source) == (1.0, 0, 0)


def zoomed_scene(zoom, dy=0.0, dx=0.0):
    """A source and the same scene scaled by 1/zoom and moved, cut from a larger picture so its
    edges are real: zoomed(edited, zoom, dy, dx) lines up with the source."""
    big = scene(768 + 128, 1024 + 128, seed=4)
    source = big[..., 64:64 + 768, 64:64 + 1024].contiguous()
    # edited[q] = source[(q - c - (dy, dx) * ...)]: build it by resampling the big picture
    height, width = 768, 1024
    theta = torch.tensor([[[1 / zoom * width / (width + 128), 0, -dx / zoom * 2 / (width + 128)],
                           [0, 1 / zoom * height / (height + 128), -dy / zoom * 2 / (height + 128)]]])
    grid = torch.nn.functional.affine_grid(theta, [1, 3, height, width], align_corners=False)
    edited = torch.nn.functional.grid_sample(big, grid, mode="bicubic", padding_mode="border", align_corners=False)
    return source, edited.clamp(0, 1)


def test_alignment_finds_a_slight_zoom():
    source, edited = zoomed_scene(1.01, 3, -2)
    zoom, dy, dx = region.alignment_of(edited, source)
    assert abs(zoom - 1.01) <= region.ALIGN_ZOOM_STEP and abs(dy - 3) <= 1.5 and abs(dx + 2) <= 1.5
    back = region.aligned(edited, source, zoom, dy, dx)
    assert (back - source)[..., 40:-40, 40:-40].abs().mean() < (edited - source)[..., 40:-40, 40:-40].abs().mean() / 4


def test_shifted_lines_the_picture_up_and_fills_the_strip():
    source, moved = moved_scene(6, -10)
    back = region.shifted(moved, 6, -10, source)
    assert torch.equal(back, source)


def test_paste_back_keeps_the_source_outside_the_box():
    source = scene()
    edited = (with_square(source, 300, 400, 120) + 0.03).clamp(0, 1)
    image, alpha, record = region.kept_outside(source, edited)
    assert record["decision"] == "paste" and record["shift_xy"] == [0, 0]
    x0, y0, x1, y1 = record["box"]
    outside = torch.ones_like(alpha, dtype=torch.bool)
    outside[..., y0:y1, x0:x1] = False
    assert torch.equal(image.expand_as(source)[outside.expand_as(source)], source[outside.expand_as(source)])
    # the edit's own +0.03 drift is taken out with the rest of the crop's
    assert (image - torch.tensor([0.9, 0.1, 0.1]).view(1, 3, 1, 1))[:, :, 330:390, 430:490].abs().max() < 0.01
    assert (image - source)[:, :, y0 + 2:y0 + 20, x0 + 40:x1 - 40].abs().mean() < 0.01


def test_paste_back_undoes_a_shift_of_the_whole_picture():
    source, moved = moved_scene(8, 8)
    edited = with_square(moved, 308, 408, 120)
    _, _, unaligned = region.kept_outside(source, edited, align=False)
    image, _, record = region.kept_outside(source, edited)
    assert unaligned["decision"] != "paste"
    assert record["decision"] == "paste" and record["shift_xy"] == [8, 8] and record["box_fraction"] < 0.3
    assert (image - source)[:, :, 600:700, 800:900].abs().max() == 0
    assert (image - torch.tensor([0.9, 0.1, 0.1]).view(1, 3, 1, 1))[:, :, 330:390, 430:490].abs().max() < 0.02


def test_paste_back_undoes_a_slight_zoom():
    source, edited = zoomed_scene(0.995, -2, -2)
    edited = with_square(edited, 300, 400, 120)
    image, _, record = region.kept_outside(source, edited)
    assert record["decision"] == "paste" and record["box_fraction"] < 0.3 and record["zoom"] != 1
    x0, y0, x1, y1 = record["box"]
    assert torch.equal(image[..., :, :x0], source[..., :, :x0])
    assert (image - torch.tensor([0.9, 0.1, 0.1]).view(1, 3, 1, 1))[:, :, 330:390, 430:490].abs().max() < 0.02


def test_paste_back_keeps_a_whole_picture_edit_as_it_is():
    source = scene()
    edited = scene(seed=1)
    image, alpha, record = region.kept_outside(source, edited)
    assert record["decision"] == "box too large, edit kept as it is"
    assert torch.equal(image, edited) and not alpha.any()


def test_mask_pastes_an_edit_too_faint_to_find():
    source = scene()
    edited = source.clone()
    edited[..., 300:340, 400:440] = (source[..., 300:340, 400:440] + 0.04).clamp(0, 1)  # a faint, small change
    _, _, searched = region.kept_outside(source, edited)
    mask = torch.zeros(1, 1, 768, 1024)
    mask[..., 290:350, 390:450] = 1
    image, alpha, record = region.kept_outside(source, edited, mask=mask)
    assert searched["decision"] != "paste"
    assert record["decision"] == "paste" and record["region"] == "mask"
    x0, y0, x1, y1 = record["box"]
    assert x0 <= 390 and y0 <= 290 and x1 >= 450 and y1 >= 350 and all(edge % region.BOX_GRID == 0 for edge in record["box"])
    outside = torch.ones(768, 1024, dtype=torch.bool)
    outside[y0:y1, x0:x1] = False
    assert torch.equal(image[..., outside], source[..., outside])
    assert (image - edited)[..., 310:330, 410:430].abs().max() < 0.01


def test_mask_larger_than_max_crop_is_still_pasted():
    source = scene()
    edited = with_square(source, 100, 100, 500)
    mask = torch.ones(1, 1, 768, 1024)
    mask[..., :, 900:] = 0
    _, _, record = region.kept_outside(source, edited, mask=mask)
    assert record["decision"] == "paste" and record["box_fraction"] > region.GLOBAL_FRACTION


def test_empty_mask_searches():
    source = scene()
    _, _, record = region.kept_outside(source, with_square(source, 300, 400, 120), mask=torch.zeros(1, 1, 768, 1024))
    assert record["region"] == "found" and record["decision"] == "paste"


def test_mask_box_on_a_large_frame_reaches_the_edge():
    mask = torch.zeros(1, 1, 2400, 3208)
    mask[..., 2200:, 3000:] = 1
    _, box, scale = region.masked_region(mask)
    assert scale == 3 and box[2] == 3208 and box[3] == 2400


def test_box_on_a_coarser_grid():
    for height, width in ((768, 1024), (2400, 3200)):
        source = scene(height, width)
        _, box16, _ = region.find_region(with_square(source, height // 3, width // 3, 200), source)
        _, box32, _ = region.find_region(with_square(source, height // 3, width // 3, 200), source, grid=32)
        assert all(edge % 32 == 0 for edge in box32)
        assert box32[0] <= box16[0] and box32[1] <= box16[1] and box32[2] >= box16[2] and box32[3] >= box16[3]
