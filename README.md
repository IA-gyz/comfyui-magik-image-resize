# Magik Image Resize

Extract this folder into ComfyUI/custom_nodes/, restart ComfyUI, then refresh the browser.
Find the node under **Magik/Image/Process** as **Magik Image Resize**.

Resizes an IMAGE (and an optional MASK, kept in sync) to an exact width and
height, with several aspect-ratio strategies, edge/padding options and an
outpaint-canvas mode. Typical use: wire the `width`/`height` outputs of an
orientation or size node into `width`/`height`, or set the widgets directly.
The node also outputs the actual `width`/`height` and a `mask`.

- `upscale_method`: nearest-exact, bilinear, area, bicubic, lanczos, or
  `nvidia_rtx_vsr`.
- `keep_proportion`: stretch, resize, `longest edge` / `shortest edge`
  (scale that edge to the requested size, whichever of width/height is
  non-zero), pad, pad_edge, pad_edge_pixel, pad for outpaint, crop,
  pillarbox_blur, and Target Pixel Budget (Megapixels).
- Target Pixel Budget scales to a total pixel budget from the
  `target_megapixels` dropdown (0.25–4 MP), preserving aspect ratio.
  A `width`/`height` of 0 keeps that dimension in fit modes.
- `edge_direction` (resize all / upscale only / downscale only) only gates
  the longest/shortest-edge modes.
- Padding: `pad_color` is "r, g, b" on 0–255 (default black); pad_edge
  replicates border pixels; pillarbox_blur blurs the replicated border and
  pastes the sharp original back. `crop_position` (center/top/bottom/left/
  right) anchors padding and crop.
- "pad for outpaint" never scales: the image is placed on a canvas at the
  requested size (cropped if the canvas is smaller) and the mask marks the
  new canvas area 1.0, ready for an inpaint/outpaint sampler.
- `divisible_by` (default 2) rounds output dimensions down to a multiple of it
  (never below one step; in pad modes the canvas lands exactly on the rounded
  target); an optional MASK is normalized (ComfyUI's 64x64 placeholder is dropped,
  a real mask is resized/cropped to match, and a single-image mask is broadcast
  across the image batch); masks are resampled with the selected upscale method
  (bilinear when matching the source size or for VSR); output defaults to a
  64x64 zero mask.
- `per_batch` (default 64, 0 = off) processes large batches in chunks with
  progress text in the node; `device` cpu/gpu — lanczos requires device=cpu
  (ComfyUI runs it on the CPU internally, so gpu would only add a roundtrip).
- Optional: selecting `nvidia_rtx_vsr` lazily imports the NVIDIA Video
  Super Resolution library (`nvvfx`, nvidia-vfx) only when that method is
  used, and raises a clear error if it is missing or no CUDA device is
  available; it runs on ComfyUI's active CUDA device (honours `--cuda-device`).
  Output sizes are rounded to a multiple of 8 (an SDK requirement) and the mask
  is matched to the actual output size. 4-channel images keep their alpha
  channel (upscaled alongside the RGB); other channel counts raise a clear
  error. The other methods need nothing beyond core ComfyUI.
