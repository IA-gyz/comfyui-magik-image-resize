"""Unit tests for comfyui-magik-image-resize (MagikImageResize + ImagePad).

Run in the isolated dev environment only (never against production):

    .dev-comfyui/dev-venv/bin/python comfyui-magik-image-resize/tests/test_magik_image_resize.py

Environment notes:
- The dev torch build is CPU-only and there is no running ComfyUI server, so
  ``comfy.model_management``, ``nodes`` and ``server`` are stubbed before the
  pack import (the pack only uses ``get_torch_device`` from model_management;
  ``MAX_RESOLUTION`` and ``PromptServer`` both have verified fallbacks).
  The real ``comfy_api.latest`` and ``comfy.utils`` are used.
- When run inside a real ComfyUI checkout the dev path is simply absent and
  the ambient modules are used instead (stubs remain process-local).

Coverage:
- Schema structure and registration (``comfy_entrypoint`` / extension API).
- Pure logic: ``_compute_target_size``, ``_compute_padding``,
  ``_axis_placement``, ``ImagePad`` (all pad modes + color parsing),
  ``_normalize_mask``, mask batch broadcasting, ``_process_in_chunks``,
  device resolution.
- End-to-end ``execute()`` on CPU for stretch/resize/pad/crop/outpaint modes,
  mask synchronization, chunked batches, and the divisible_by rounding
  contract (including regressions for the pad-mode overshoot).
- VSR setup-level behavior with a fake nvvfx module: output-size rounding,
  channel guard, CUDA-device guard/resolution, ImportError path. The fake
  mirrors the public API shape of the production reference
  ComfyUI_Nvidia_VFX_Nodes (top-level ``nvvfx.QualityLevel``, keyword
  constructor args) so the SDK-usage alignment is asserted.
- ``_upscale`` VSR branch against a fake effect that doubles each frame on
  CPU: RGBA device-mismatch regression, RGB shape contract, and mask
  resync to the 8-rounded VSR output size.

Not covered here: the ``nvidia_rtx_vsr`` frame loop end-to-end on real
hardware (requires a CUDA GPU + the real nvvfx runtime), including the
native ``torch.cuda.device`` context behavior on a CUDA-only build and
deterministic effect cleanup on exceptions in the real SDK. The fake-effect
tests below run the same code path with a CPU-resolved device.
"""

import asyncio
import contextlib
import importlib
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
PACK_DIR = TESTS_DIR.parent
WORKSPACE = PACK_DIR.parent

DEV_COMFY = WORKSPACE / ".dev-comfyui" / "ComfyUI"
for _p in (str(WORKSPACE), str(DEV_COMFY)):
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402  (real torch from the dev venv)

# --- stubs (must be installed before the pack import) ----------------------

_mm = types.ModuleType("comfy.model_management")
_mm.get_torch_device = lambda: torch.device("cpu")
sys.modules["comfy.model_management"] = _mm

_nodes = types.ModuleType("nodes")
_nodes.MAX_RESOLUTION = 16384  # verified value in dev (0.47.1) and prod (0.48.2) nodes.py
sys.modules["nodes"] = _nodes

# Empty server module -> the pack's `from server import PromptServer` fails
# with ImportError and falls back to PromptServer = None (logged progress).
sys.modules["server"] = types.ModuleType("server")

# --- import the real pack (hyphenated name requires importlib) --------------

pkg = importlib.import_module("comfyui-magik-image-resize")
mrs = sys.modules["comfyui-magik-image-resize.magik_image_resize"]
ipkg = sys.modules["comfyui-magik-image-resize.image_pad"]
N = mrs.MagikImageResize
ImagePad = ipkg.ImagePad

from comfy_api.latest import io  # noqa: E402  (real module)

# The executor normally fills this in; execute() only reads unique_id from it.
N.hidden = types.SimpleNamespace(unique_id=None)


# --- fake nvvfx for VSR setup-level tests -----------------------------------

# QualityLevel mirrors the real nvvfx enum: members accessible both as
# attributes and by name (nvvfx.QualityLevel["ULTRA"]), like the production
# reference does (ComfyUI_Nvidia_VFX_Nodes/__init__.py).
class _FakeQualityLevel:
    ULTRA = "ULTRA"
    HIGH = "HIGH"

    @classmethod
    def __members__(cls):
        return {"ULTRA": cls.ULTRA, "HIGH": cls.HIGH}

    @classmethod
    def __getitem__(cls, key):
        return getattr(cls, key)


def _install_fake_nvvfx(with_run=False):
    """Install a fake nvvfx module.

    ``with_run=True`` adds a deterministic ``run()`` that doubles each frame
    (H, W, C) -> (2H, 2W, C), enough to exercise the _upscale VSR branch
    (RGB/RGBA device contracts, mask resync) without a GPU.
    """
    nvvfx = types.ModuleType("nvvfx")
    nvvfx.QualityLevel = _FakeQualityLevel

    class FakeRunResult:
        """Mimics the SDK result: .image is dlpack-exportable (consumed once,
        like a real capsule — the pack clones immediately after from_dlpack).
        """

        def __init__(self, tensor):
            self._tensor = tensor
            self._consumed = False

        @property
        def image(self):
            return self

        def __dlpack__(self, *args, **kwargs):
            if self._consumed:
                raise RuntimeError("dlpack capsule already consumed")
            self._consumed = True
            return self._tensor.__dlpack__(*args, **kwargs)

        def __dlpack_device__(self):
            return self._tensor.__dlpack_device__()

    class FakeVideoSuperRes:
        def __init__(self, quality=None, **kwargs):
            self.quality = quality
            self.kwargs = kwargs
            self.output_width = None
            self.output_height = None
            self.loaded = False

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def load(self):
            self.loaded = True

        def run(self, frame_chw):
            if not with_run:
                raise RuntimeError("fake nvvfx installed without run()")
            c, h, w = frame_chw.shape
            doubled = torch.zeros((c, h * 2, w * 2), dtype=frame_chw.dtype)
            doubled[:, ::2, ::2] = frame_chw
            # per-frame layout matches the real SDK dlpack export: (C, H, W)
            # (the reference node moves axis 0 -> -1 per frame; the pack
            # stacks then moves axis 1 -> -1).
            return FakeRunResult(doubled.contiguous())

    nvvfx.VideoSuperRes = FakeVideoSuperRes
    sys.modules["nvvfx"] = nvvfx


def _remove_fake_nvvfx():
    sys.modules.pop("nvvfx", None)


# --- test cases --------------------------------------------------------------

class RegistrationTests(unittest.TestCase):
    def test_comfy_entrypoint_returns_extension(self):
        ext = asyncio.run(pkg.comfy_entrypoint())
        self.assertIsInstance(ext, pkg.MagikImageResizeExtension)

    def test_node_list_contains_resize_node(self):
        ext = asyncio.run(pkg.comfy_entrypoint())
        nodes = asyncio.run(ext.get_node_list())
        self.assertEqual(nodes, [N])


class SchemaTests(unittest.TestCase):
    def test_schema_structure(self):
        s = N.define_schema()
        self.assertEqual(s.node_id, "Magik.ImageResize")
        self.assertEqual([i.id for i in s.inputs], [
            "image", "width", "height", "upscale_method", "keep_proportion",
            "target_megapixels", "edge_direction", "pad_color", "crop_position",
            "divisible_by", "mask", "device", "per_batch",
        ])
        self.assertEqual([o.id for o in s.outputs], ["IMAGE", "width", "height", "mask"])
        self.assertEqual(s.hidden, [io.Hidden.unique_id])

    def test_megapixel_options_match_internal_budgets(self):
        # Square source -> exact sqrt; catches drift between the combo list
        # and the internal map (unknown keys silently fall back to 1 MP).
        expected = {
            "0.25 MP (~512x512)": 512 * 512,
            "0.5 MP (~768x768)": 768 * 768,
            "1.0 MP (~1024x1024)": 1024 * 1024,
            "1.5 MP (~1280x1280)": 1280 * 1280,
            "2.0 MP (~1440x1440)": 1440 * 1440,
            "4.0 MP (~2048x2048)": 2048 * 2048,
        }
        self.assertEqual(set(expected), set(N.MEGAPIXEL_OPTIONS))
        for option, pixels in expected.items():
            w, h = N._compute_target_size(1024, 1024, 0, 0, N.MEGAPIXEL_MODE, option)
            self.assertEqual(w * h, pixels, option)


class TargetSizeTests(unittest.TestCase):
    CASES = [
        # (W, H, width, height, mode, expected)
        (100, 50, 200, 200, "stretch", (200, 200)),
        (100, 50, 0, 200, "stretch", (100, 200)),  # stretch: 0 keeps source dim
        (100, 50, 200, 200, "resize", (200, 100)),
        (100, 50, 0, 100, "resize", (200, 100)),
        (100, 50, 100, 0, "resize", (100, 50)),
        (100, 50, 60, 60, "resize", (60, 30)),
        (100, 50, 0, 0, "resize", (100, 50)),
        (100, 50, 512, 512, N.LONGEST_EDGE_MODE, (512, 256)),
        (100, 50, 512, 512, N.SHORTEST_EDGE_MODE, (1024, 512)),
        (100, 50, 0, 256, N.LONGEST_EDGE_MODE, (256, 128)),
        (100, 50, 256, 0, N.LONGEST_EDGE_MODE, (256, 128)),
        (100, 50, 50, 50, N.LONGEST_EDGE_MODE, (50, 25)),
        (100, 50, 40, 40, N.LONGEST_EDGE_MODE, (40, 20)),
        (100, 50, 0, 0, N.LONGEST_EDGE_MODE, (100, 50)),  # no requested edge -> unchanged
    ]

    def test_table(self):
        for W, H, w, h, mode, exp in self.CASES:
            with self.subTest(mode=mode, target=(w, h)):
                self.assertEqual(N._compute_target_size(W, H, w, h, mode), exp)

    def test_edge_direction_gating(self):
        # downscale only: skips growth, applies shrink
        self.assertEqual(N._compute_target_size(100, 50, 200, 200, N.LONGEST_EDGE_MODE, edge_direction="downscale only"), (100, 50))
        self.assertEqual(N._compute_target_size(100, 50, 40, 40, N.LONGEST_EDGE_MODE, edge_direction="downscale only"), (40, 20))
        # upscale only: allows growth, skips scale == 1
        self.assertEqual(N._compute_target_size(100, 50, 200, 200, N.LONGEST_EDGE_MODE, edge_direction="upscale only"), (200, 100))
        self.assertEqual(N._compute_target_size(100, 50, 100, 100, N.LONGEST_EDGE_MODE, edge_direction="upscale only"), (100, 50))
        # resize all: always applies
        self.assertEqual(N._compute_target_size(100, 50, 100, 100, N.LONGEST_EDGE_MODE, edge_direction="resize all"), (100, 50))

    def test_megapixel_preserves_aspect(self):
        w, h = N._compute_target_size(1920, 1080, 0, 0, N.MEGAPIXEL_MODE, "1.0 MP (~1024x1024)")
        self.assertLess(abs(w * h - 1024 * 1024), 1024 * 1024 * 0.01)
        self.assertAlmostEqual(w / h, 1920 / 1080, delta=0.01)


class PaddingTests(unittest.TestCase):
    def test_all_positions(self):
        self.assertEqual(N._compute_padding(512, 512, 400, 300, "center"), (56, 56, 106, 106))
        self.assertEqual(N._compute_padding(512, 512, 400, 300, "top"), (56, 56, 0, 212))
        self.assertEqual(N._compute_padding(512, 512, 400, 300, "bottom"), (56, 56, 212, 0))
        self.assertEqual(N._compute_padding(512, 512, 400, 300, "left"), (0, 112, 106, 106))
        self.assertEqual(N._compute_padding(512, 512, 400, 300, "right"), (112, 0, 106, 106))

    def test_odd_remainder_goes_to_low_side(self):
        # center split of an odd extra puts the extra pixel on left/top
        self.assertEqual(N._compute_padding(513, 513, 400, 300, "center"), (56, 57, 106, 107))


class AxisPlacementTests(unittest.TestCase):
    def test_pad(self):
        self.assertEqual(N._axis_placement(56, 56, 512, 400), (56, 0, 400))

    def test_centered_crop(self):
        self.assertEqual(N._axis_placement(-128, -128, 256, 512), (0, 128, 256))

    def test_asymmetric_crop(self):
        self.assertEqual(N._axis_placement(-5, 0, 256, 261), (0, 5, 256))


class ImagePadTests(unittest.TestCase):
    def setUp(self):
        self.img = torch.rand(2, 8, 8, 3)
        self.mask = torch.rand(2, 8, 8)

    def test_color_mode(self):
        out, om = ImagePad.pad(self.img, 2, 2, 1, 1, "255, 0, 0", "color", mask=self.mask)
        self.assertEqual(out.shape, (2, 10, 12, 3))
        self.assertEqual(om.shape, (2, 10, 12))
        self.assertTrue(torch.allclose(out[0, 0, 0], torch.tensor([1.0, 0.0, 0.0])))
        self.assertTrue(torch.allclose(out[0, 1:9, 2:10], self.img[0]))
        # padded mask area is zero-filled
        self.assertEqual(om[0, 0, 0].item(), 0.0)
        self.assertTrue(torch.allclose(om[0, 1:9, 2:10], self.mask[0]))

    def test_edge_and_edge_pixel_replicate(self):
        out_edge, _ = ImagePad.pad(self.img, 2, 2, 1, 1, "0,0,0", "edge")
        out_pixel, _ = ImagePad.pad(self.img, 2, 2, 1, 1, "0,0,0", "edge_pixel")
        self.assertTrue(torch.allclose(out_edge[0, 0, 0], self.img[0, 0, 0]))
        self.assertTrue(torch.allclose(out_edge, out_pixel))

    def test_unknown_mode_falls_back_to_color(self):
        out, _ = ImagePad.pad(self.img, 1, 1, 1, 1, "0, 255, 0", "nonsense")
        self.assertTrue(torch.allclose(out[0, 0, 0], torch.tensor([0.0, 1.0, 0.0])))

    def test_pillarbox_blur_preserves_center(self):
        out, _ = ImagePad.pad(self.img, 2, 2, 1, 1, "0,0,0", "pillarbox_blur")
        self.assertEqual(out.shape, (2, 10, 12, 3))
        self.assertTrue(torch.allclose(out[0, 1:9, 2:10], self.img[0]))

    def test_noop_returns_same_objects(self):
        out, om = ImagePad.pad(self.img, 0, 0, 0, 0, "0,0,0", "color", mask=self.mask)
        self.assertIs(out, self.img)
        self.assertIs(om, self.mask)

    def test_mask_none_stays_none(self):
        self.assertIsNone(ImagePad.pad(self.img, 1, 1, 0, 0, mask=None)[1])

    def test_parse_color(self):
        self.assertEqual(ImagePad.parse_color("10, 20", 4), [10 / 255, 20 / 255, 20 / 255, 1.0])
        self.assertEqual(ImagePad.parse_color("zzz", 3), [0.0, 0.0, 0.0])
        self.assertEqual(ImagePad.parse_color("", 3), [0.0, 0.0, 0.0])
        self.assertEqual(ImagePad.parse_color("1, 2, 3, 4, 5", 3), [1 / 255, 2 / 255, 3 / 255])
        self.assertEqual(ImagePad.parse_color("300, -5, 128", 3), [1.0, 0.0, 128 / 255])

    def test_box_blur_radius_zero_is_identity(self):
        x = torch.rand(1, 3, 4, 4)
        self.assertIs(ImagePad._box_blur(x, 0), x)

    def test_box_blur_preserves_constant_image(self):
        # zero-padding would darken the borders; replicate padding must not
        x = torch.full((1, 3, 8, 8), 0.5)
        self.assertTrue(torch.allclose(ImagePad._box_blur(x, 2), x))


class MaskNormalizeTests(unittest.TestCase):
    def test_placeholder_dropped_for_other_sizes(self):
        self.assertIsNone(N._normalize_mask(torch.zeros(3, 64, 64), 512, 512))

    def test_placeholder_kept_on_64x64_image(self):
        m = torch.zeros(3, 64, 64)
        self.assertIs(N._normalize_mask(m, 64, 64), m)

    def test_none_passthrough(self):
        self.assertIsNone(N._normalize_mask(None, 8, 8))

    def test_real_mask_resized_to_image(self):
        out = N._normalize_mask(torch.rand(2, 10, 10), 20, 20)
        self.assertEqual(out.shape, (2, 20, 20))


class ChunkingTests(unittest.TestCase):
    def _fn(self, i, m):
        return i, m

    def test_image_and_mask_concatenation(self):
        big = torch.rand(5, 8, 8, 3)
        bmask = torch.rand(5, 8, 8)
        oi, om = N._process_in_chunks(big, bmask, 2, self._fn, None)
        self.assertEqual(oi.shape, (5, 8, 8, 3))
        self.assertIsNotNone(om)
        self.assertEqual(om.shape, (5, 8, 8))

    def test_no_mask(self):
        big = torch.rand(5, 8, 8, 3)
        oi, om = N._process_in_chunks(big, None, 2, self._fn, None)
        self.assertEqual(oi.shape, (5, 8, 8, 3))
        self.assertIsNone(om)

    def test_uneven_last_chunk(self):
        big = torch.rand(5, 4, 4, 3)
        oi, _ = N._process_in_chunks(big, None, 2, self._fn, None)
        self.assertEqual(oi.shape[0], 5)


class DeviceTests(unittest.TestCase):
    def test_lanczos_on_gpu_raises_with_actionable_message(self):
        with self.assertRaises(ValueError) as cm:
            N._resolve_device("gpu", "lanczos")
        self.assertIn("device=cpu", str(cm.exception))

    def test_cpu_paths(self):
        self.assertEqual(N._resolve_device("cpu", "lanczos"), torch.device("cpu"))
        self.assertEqual(N._resolve_device("cpu", "bilinear"), torch.device("cpu"))

    def test_gpu_non_lanczos_returns_a_device(self):
        # dev stub returns cpu; the point is that it does not raise
        self.assertEqual(N._resolve_device("gpu", "bilinear").type, "cpu")


class VsrSetupTests(unittest.TestCase):
    def setUp(self):
        _install_fake_nvvfx()
        # Pretend ComfyUI resolved an active CUDA device (dev torch is CPU-only).
        self._device_patch = mock.patch.object(_mm, "get_torch_device", lambda: torch.device("cuda", 0))
        self._device_patch.start()

    def tearDown(self):
        self._device_patch.stop()
        _remove_fake_nvvfx()

    def test_output_size_rounds_to_multiple_of_8(self):
        sr, ctx, dev = N._setup_rtx_vsr("nvidia_rtx_vsr", 510, 62, 3)
        self.assertEqual((sr.output_width, sr.output_height), (512, 64))
        self.assertTrue(sr.loaded)
        self.assertEqual(dev.type, "cuda")
        self.assertEqual(sr.kwargs.get("device"), 0)  # --cuda-device plumbing
        # SDK usage aligned with the production reference: QualityLevel from
        # the top-level nvvfx namespace, passed as a keyword argument.
        self.assertIs(sr.quality, sys.modules["nvvfx"].QualityLevel.ULTRA)
        self.assertFalse(ctx.__exit__(None, None, None))

    def test_minimum_output_size(self):
        sr, ctx, _ = N._setup_rtx_vsr("nvidia_rtx_vsr", 3, 5, 3)
        self.assertEqual((sr.output_width, sr.output_height), (8, 8))
        ctx.__exit__(None, None, None)

    def test_channel_guard(self):
        for bad in (1, 2, 5):
            with self.subTest(channels=bad), self.assertRaises(ValueError) as cm:
                N._setup_rtx_vsr("nvidia_rtx_vsr", 64, 64, bad)
            self.assertIn("3 or 4", str(cm.exception))
        # valid channel counts pass the guard (fake nvvfx accepts them)
        for good in (3, 4):
            sr, ctx, _ = N._setup_rtx_vsr("nvidia_rtx_vsr", 64, 64, good)
            self.assertIsNotNone(sr)
            ctx.__exit__(None, None, None)

    def test_no_cuda_device_raises_clear_error(self):
        with mock.patch.object(_mm, "get_torch_device", lambda: torch.device("cpu")):
            with self.assertRaises(RuntimeError) as cm:
                N._setup_rtx_vsr("nvidia_rtx_vsr", 64, 64, 3)
        self.assertIn("CUDA", str(cm.exception))

    def test_import_error_when_nvvfx_missing(self):
        with mock.patch.dict(sys.modules, {"nvvfx": None}):
            with self.assertRaises(ImportError) as cm:
                N._setup_rtx_vsr("nvidia_rtx_vsr", 64, 64, 3)
        self.assertIn("not available", str(cm.exception))

    def test_non_vsr_method_returns_none(self):
        self.assertEqual(N._setup_rtx_vsr("bilinear", 8, 8, 3), (None, None, None))


class VsrUpscaleTests(unittest.TestCase):
    """_upscale VSR branch against a deterministic fake effect (CPU-only).

    _setup_rtx_vsr legitimately requires a CUDA device (VsrSetupTests
    covers that guard), so these tests build the fake effect/context the
    same way and resolve the "effect device" to CPU (mocking
    torch.cuda.device), exercising the real _upscale code path — including
    the RGBA device-mismatch regression — without a GPU.
    """

    def setUp(self):
        _install_fake_nvvfx(with_run=True)
        self._patch = mock.patch.object(torch.cuda, "device", lambda d: contextlib.nullcontext())
        self._patch.start()

    def tearDown(self):
        self._patch.stop()
        _remove_fake_nvvfx()

    def _run(self, image, in_mask=None):
        import nvvfx
        vsr_device = torch.device("cpu")
        nvvfx_ctx = nvvfx.VideoSuperRes(quality=nvvfx.QualityLevel.ULTRA, device=0)
        stack = contextlib.ExitStack()
        stack.enter_context(torch.cuda.device(vsr_device))
        sr = stack.enter_context(nvvfx_ctx)
        try:
            return N._upscale(image, in_mask, image.shape[2], image.shape[1], "nvidia_rtx_vsr", sr, vsr_device)
        finally:
            stack.close()

    def test_rgba_upscales_without_device_mismatch(self):
        # Regression: out_image was moved to CPU but the alpha interpolation
        # ran on the (CUDA) effect device, and torch.cat raised a mismatch.
        # On this CPU-resolved fake the same code path must not raise and
        # must return 4 channels at double resolution.
        img = torch.rand(1, 16, 24, 4)
        out, _ = self._run(img)
        self.assertEqual(out.shape, (1, 32, 48, 4))
        self.assertEqual(out.device.type, "cpu")

    def test_rgb_shape_contract(self):
        img = torch.rand(2, 16, 24, 3)
        out, out_mask = self._run(img)
        self.assertEqual(out.shape, (2, 32, 48, 3))
        self.assertIsNone(out_mask)

    def test_mask_resynced_to_8_rounded_output(self):
        img = torch.rand(1, 16, 24, 3)
        in_mask = torch.full((1, 16, 24), 0.5)
        out, out_mask = self._run(img, in_mask)
        # mask follows the VSR output size (32x48), not the requested 2x dims
        self.assertEqual(out_mask.shape, (1, 32, 48))
        self.assertTrue(torch.allclose(out_mask, torch.full((1, 32, 48), 0.5), atol=1e-6))


class ExecuteTests(unittest.TestCase):
    """End-to-end execute() on CPU."""

    def run_node(self, image, **overrides):
        kwargs = dict(
            width=512, height=512, keep_proportion="stretch", upscale_method="bilinear",
            divisible_by=2, pad_color="0, 0, 0", crop_position="center",
        )
        kwargs.update(overrides)
        return N.execute(image, **kwargs).args

    def test_stretch_shape_and_int_outputs(self):
        img = torch.rand(2, 64, 96, 3)
        out, w, h, mask = self.run_node(img, width=128, height=64)
        self.assertEqual(out.shape, (2, 64, 128, 3))
        self.assertEqual((w, h), (128, 64))
        # no input mask -> 64x64 zero placeholder
        self.assertEqual(mask.shape, (1, 64, 64))
        self.assertEqual(torch.count_nonzero(mask).item(), 0)

    def test_rounds_down_to_multiple(self):
        img = torch.rand(1, 50, 100, 3)
        out, w, h, _ = self.run_node(img, width=198, height=198, divisible_by=8)
        self.assertEqual((out.shape[1], out.shape[2]), (192, 192))
        self.assertEqual((w, h), (192, 192))

    def test_degenerate_target_bumped_to_one_step(self):
        # target smaller than divisible_by must not collapse to 0
        img = torch.rand(1, 32, 32, 3)
        out, w, h, _ = self.run_node(img, width=4, height=4, divisible_by=8)
        self.assertEqual((w, h), (8, 8))
        self.assertEqual(out.shape[1:3], (8, 8))

    def test_pad_mode_lands_exactly_on_rounded_target(self):
        # Regression: the old code padded against the unrounded target and then
        # rounded the canvas UP, overshooting the request (192x200 here).
        img = torch.rand(1, 50, 100, 3)
        out, w, h, _ = self.run_node(img, keep_proportion="pad", width=198, height=198, divisible_by=8)
        self.assertEqual((w, h), (192, 192))
        self.assertEqual(out.shape, (1, 192, 192, 3))

    def test_pad_edge_replicates_border(self):
        img = torch.rand(1, 50, 100, 3)
        out, _, _, _ = self.run_node(img, keep_proportion="pad_edge", width=198, height=198, divisible_by=8)
        self.assertEqual(out.shape, (1, 192, 192, 3))
        # content occupies rows 48:144; the top pad band replicates its first row
        self.assertTrue(torch.allclose(out[0, 0], out[0, 48]))

    def test_crop_mode(self):
        img = torch.rand(1, 96, 64, 3)
        out, _, _, _ = self.run_node(img, keep_proportion="crop", width=64, height=64, divisible_by=2)
        self.assertEqual(out.shape, (1, 64, 64, 3))
        # center vertical crop of the source, resized 1:1
        self.assertTrue(torch.allclose(out[0], img[0, 16:80], atol=1e-6))

    def test_outpaint_canvas_and_mask(self):
        img = torch.rand(1, 32, 48, 3)
        out, w, h, mask = self.run_node(img, keep_proportion=N.OUTPAINT_MODE, width=64, height=64, divisible_by=2)
        self.assertEqual((w, h), (64, 64))
        self.assertEqual(out.shape, (1, 64, 64, 3))
        # image anchored center: rows 16:48, cols 8:56
        self.assertTrue(torch.allclose(out[0, 16:48, 8:56], img[0]))
        # corners are pad color (black) with mask 1.0; covered area has mask 0.0
        self.assertEqual(out[0, 0, 0].tolist(), [0.0, 0.0, 0.0])
        self.assertEqual(mask.shape, (1, 64, 64))
        self.assertEqual(mask[0, 0, 0].item(), 1.0)
        self.assertEqual(mask[0, 32, 32].item(), 0.0)

    def test_outpaint_preserves_input_mask_values(self):
        img = torch.rand(1, 32, 48, 3)
        in_mask = torch.full((1, 32, 48), 0.25)
        _, _, _, mask = self.run_node(img, keep_proportion=N.OUTPAINT_MODE, width=64, height=64,
                                      divisible_by=2, mask=in_mask)
        self.assertTrue(torch.allclose(mask[0, 16:48, 8:56], torch.full((32, 48), 0.25)))
        self.assertEqual(mask[0, 0, 0].item(), 1.0)

    def test_outpaint_crops_when_canvas_smaller(self):
        img = torch.rand(1, 96, 96, 3)
        out, _, _, mask = self.run_node(img, keep_proportion=N.OUTPAINT_MODE, width=64, height=64, divisible_by=2)
        self.assertEqual(out.shape, (1, 64, 64, 3))
        self.assertTrue(torch.allclose(out[0], img[0, 16:80, 16:80]))
        # fully covered canvas -> nothing left to outpaint
        self.assertEqual(mask.max().item(), 0.0)

    def test_outpaint_degenerate_target_stays_aligned(self):
        img = torch.rand(1, 32, 48, 3)
        out, w, h, _ = self.run_node(img, keep_proportion=N.OUTPAINT_MODE, width=4, height=4, divisible_by=8)
        self.assertEqual((w, h), (8, 8))
        self.assertEqual(out.shape, (1, 8, 8, 3))
        self.assertTrue(torch.allclose(out[0], img[0, 12:20, 20:28]))

    def test_real_mask_synced_to_output(self):
        img = torch.rand(2, 64, 96, 3)
        in_mask = torch.ones(2, 64, 96)
        out, _, _, mask = self.run_node(img, width=128, height=64, divisible_by=2, mask=in_mask)
        self.assertEqual(out.shape, (2, 64, 128, 3))
        self.assertEqual(mask.shape, (2, 64, 128))
        self.assertTrue(torch.allclose(mask, torch.ones(2, 64, 128)))

    def test_placeholder_mask_dropped(self):
        img = torch.rand(2, 128, 128, 3)
        _, _, _, mask = self.run_node(img, width=256, height=256, divisible_by=2,
                                      mask=torch.zeros(2, 64, 64))
        self.assertEqual(mask.shape, (1, 64, 64))
        self.assertEqual(torch.count_nonzero(mask).item(), 0)

    def test_single_image_mask_broadcast_across_batch(self):
        img = torch.rand(3, 32, 32, 3)
        _, _, _, mask = self.run_node(img, width=64, height=64, divisible_by=2,
                                      mask=torch.ones(1, 32, 32))
        self.assertEqual(mask.shape, (3, 64, 64))
        self.assertTrue(torch.allclose(mask, torch.ones(3, 64, 64)))

    def test_mask_batch_mismatch_raises(self):
        img = torch.rand(3, 32, 32, 3)
        with self.assertRaises(ValueError):
            self.run_node(img, width=64, height=64, divisible_by=2, mask=torch.ones(2, 32, 32))

    def test_chunked_matches_unchunked(self):
        img = torch.rand(5, 32, 32, 3)
        in_mask = torch.ones(5, 32, 32)
        ref_img, _, _, ref_mask = self.run_node(img, width=64, height=64, divisible_by=2,
                                                mask=in_mask, per_batch=0)
        got_img, _, _, got_mask = self.run_node(img, width=64, height=64, divisible_by=2,
                                                mask=in_mask, per_batch=2)
        self.assertTrue(torch.allclose(ref_img, got_img))
        self.assertTrue(torch.allclose(ref_mask, got_mask))

    def test_lanczos_on_cpu(self):
        img = torch.rand(1, 32, 32, 3)
        out, w, h, _ = self.run_node(img, upscale_method="lanczos", width=64, height=64, divisible_by=2)
        self.assertEqual(out.shape, (1, 64, 64, 3))
        self.assertEqual((w, h), (64, 64))


if __name__ == "__main__":
    unittest.main(verbosity=2)
