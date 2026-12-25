# Local batch image optimization

The Python tool builds web copies from the original image files. It uses Pillow,
libwebp and libimagequant locally; no website, API key or network upload is needed.
It preserves pixel dimensions and the alpha channel exactly. Smaller existing
images are kept or converted losslessly. For large images it selects the highest
tested quality within the 500 KiB budget, subject to visual-similarity checks.
The budget is soft: an image remains larger if the quality threshold requires it.

Most copies use WebP. Delicate artwork that exceeds the budget can use AVIF with
full 4:4:4 color and lossless alpha, while retaining a WebP fallback for browsers
that cannot decode AVIF. The viewer applies these fallbacks automatically. Use
`--no-avif` to restrict formats. An optional local `cwebp` executable improves color
conversion on fine artwork; the script still works without it. No images are uploaded.

```sh
python3 -m venv .venv-images
.venv-images/bin/python -m pip install -r scripts/requirements-images.txt
.venv-images/bin/python scripts/optimize_images.py \
  --target-kb 500 --jobs 4 \
  --report ../../03_Analyses/image-optimization/result.json
```

Review the output and then apply that report without encoding the images again:

```sh
.venv-images/bin/python scripts/optimize_images.py \
  --report ../../03_Analyses/image-optimization/result.json --apply-existing
```

For a combined batch and apply, use `--apply`. Before changing HTML or catalogue
references, the tool makes a timestamped backup in the project container's
`_Backups`. Original raster files are never overwritten. The generated
`scripts/image-sources.json` keeps the link to each original, so subsequent runs
do not repeatedly compress already optimized copies. New output filenames include
a content hash for browser caching.

Quality checks use 8x8 luminance SSIM at native and web display sizes, PSNR and an
exact alpha comparison. Perceptual compression changes RGB pixels; it should not
be described as pixel-exact. Use `--lossless` when all original pixels must be
retained. The numerical checks are followed by a visual check of labels, outlines,
shadows and the actual desktop/mobile catalogue.

The report includes source/output sizes and hashes, selected quality, similarity
metrics and the backup path. Keep reports outside the code directory.
