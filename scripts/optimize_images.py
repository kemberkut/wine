#!/usr/bin/env python3
"""Create web copies locally; preserve dimensions and alpha, validate each candidate.

Run from the website root with .venv-images/bin/python. Originals are never changed.
The quality-controlled mode is perceptual compression; --lossless is pixel-exact.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import math
import re
import shutil
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import imagequant
from PIL import Image


def read_catalog(root):
    return json.loads((root / 'catalog.js').read_text().split(' = ', 1)[1].rstrip(';\n'))


def discover(root):
    refs = set(re.findall(r'(?:src|href)="([^"#]+)"', (root / 'index.html').read_text()))
    for product in read_catalog(root)['products'].values():
        # `image` is legacy data; the viewer uses these three image fields.
        refs.update(product[key] for key in ('figmaImage', 'detailImage', 'packagingImage') if product.get(key))
    manifest = root / 'scripts/image-sources.json'
    aliases = {}
    if manifest.exists():
        aliases = {item['asset']: item['source'] for item in json.loads(manifest.read_text())['images']}
    originals = set()
    for path in refs:
        if path.startswith('assets/web-optimized/') and path not in aliases:
            raise ValueError('Missing original-image mapping: ' + path)
        originals.add(aliases.get(path, path))
    return sorted(p for p in originals if (root / p).is_file() and Path(p).suffix.lower() in {'.png', '.webp', '.jpg', '.jpeg', '.avif'})


def visible(image):
    rgba = image.convert('RGBA')
    bg = Image.new('RGBA', rgba.size, (241, 241, 241, 255))
    return Image.alpha_composite(bg, rgba).convert('RGB')


def gray(array):
    return array[..., 0] * .299 + array[..., 1] * .587 + array[..., 2] * .114


def block_ssim(original, candidate, alpha):
    """Non-overlapping 8x8 luminance SSIM, including only visible subject blocks."""
    h, w = original.shape[:2]
    h, w = h // 8 * 8, w // 8 * 8
    if min(h, w) < 8:
        return 1.0, 1.0
    def blocks(a):
        return a[:h, :w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    a, b = blocks(gray(original)), blocks(gray(candidate))
    mask = blocks(alpha.astype(np.float32)).mean(axis=1) > 8
    if not mask.any():
        return 1.0, 1.0
    a, b = a[mask], b[mask]
    ma, mb = a.mean(axis=1), b.mean(axis=1)
    da, db = a - ma[:, None], b - mb[:, None]
    va, vb, cov = (da * da).mean(axis=1), (db * db).mean(axis=1), (da * db).mean(axis=1)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    score = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
    return float(score.mean()), float(np.quantile(score, .1))


def quality_metrics(source_visible, source_alpha, decoded):
    target_visible = visible(decoded)
    src = np.asarray(source_visible, dtype=np.float32)
    dst = np.asarray(target_visible, dtype=np.float32)
    native_ssim, _ = block_ssim(src, dst, source_alpha)
    size = source_visible.copy()
    size.thumbnail((1600, 1000), Image.Resampling.LANCZOS)
    if size.size != source_visible.size:
        target_visible = target_visible.resize(size.size, Image.Resampling.LANCZOS)
        alpha_image = Image.fromarray(source_alpha).resize(size.size, Image.Resampling.LANCZOS)
        src, dst, alpha = np.asarray(size, dtype=np.float32), np.asarray(target_visible, dtype=np.float32), np.asarray(alpha_image)
    else:
        alpha = source_alpha
    ssim, ssim_p10 = block_ssim(src, dst, alpha)
    mask = alpha > 8
    mse = float(np.mean((src[mask] - dst[mask]) ** 2)) if mask.any() else 0.0
    psnr = 99.0 if mse == 0 else 10 * math.log10(255 ** 2 / mse)
    return {'native_ssim': native_ssim, 'display_ssim': ssim, 'display_ssim_p10': ssim_p10, 'display_psnr_db': psnr}


def sharp_candidate(image, source_visible, alpha, icc, args):
    """Optional libwebp CLI path for delicate colored edges; still entirely local."""
    executable = shutil.which('cwebp')
    if not executable:
        return None
    best = None
    with tempfile.TemporaryDirectory(prefix='wine-webp-') as temp:
        source = Path(temp) / 'source.png'
        target = Path(temp) / 'candidate.webp'
        image.save(source, 'PNG', icc_profile=icc or b'')
        for quality in args.qualities:
            subprocess.run([executable, '-quiet', '-q', str(quality), '-m', '4', '-sharp_yuv',
                            '-alpha_q', '100', '-exact', '-metadata', 'icc', str(source), '-o', str(target)],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            data = target.read_bytes()
            with Image.open(target) as decoded:
                decoded.load()
                if not np.array_equal(alpha, np.asarray(decoded.convert('RGBA').getchannel('A'))):
                    continue
                measured = quality_metrics(source_visible, alpha, decoded)
            if (measured['native_ssim'] >= args.native_ssim and measured['display_ssim'] >= args.display_ssim
                    and measured['display_ssim_p10'] >= .97 and measured['display_psnr_db'] >= args.psnr):
                if best is None or len(data) < len(best[0]):
                    best = (data, quality, measured)
                if len(data) <= args.target_kb * 1024:
                    return data, quality, measured
    return best


def avif_candidate(image, source_visible, alpha, icc, args):
    """Full chroma for artwork which cannot meet the WebP budget without blur."""
    best = None
    for quality in (95, 90, 85, 80):
        buffer = io.BytesIO()
        try:
            image.save(buffer, 'AVIF', quality=quality, subsampling='4:4:4', speed=6,
                       codec='aom', max_threads=2, advanced={'a:lossless': '1'}, icc_profile=icc or b'')
        except (OSError, ValueError):
            return best
        data = buffer.getvalue()
        with Image.open(io.BytesIO(data)) as decoded:
            decoded.load()
            if not np.array_equal(alpha, np.asarray(decoded.convert('RGBA').getchannel('A'))):
                continue
            measured = quality_metrics(source_visible, alpha, decoded)
        if (measured['native_ssim'] >= args.native_ssim and measured['display_ssim'] >= args.display_ssim
                and measured['display_ssim_p10'] >= .97 and measured['display_psnr_db'] >= args.psnr):
            if best is None or len(data) < len(best[0]):
                best = data, quality, measured
            if len(data) <= args.target_kb * 1024:
                return data, quality, measured
    return best


def optimize_one(root, relative, output, args):
    start = time.monotonic()
    source = root / relative
    original = source.read_bytes()
    with Image.open(io.BytesIO(original)) as loaded:
        loaded.load()
        image = loaded.convert('RGBA')
        icc = loaded.info.get('icc_profile')
    alpha = np.asarray(image.getchannel('A'))
    source_visible = visible(image)
    metrics = {'native_ssim': 1.0, 'display_ssim': 1.0, 'display_ssim_p10': 1.0, 'display_psnr_db': 99.0}
    chosen, extension, selected_quality, mode = original, source.suffix.lower(), None, 'original_already_small'
    fallback_asset = None
    target_bytes = args.target_kb * 1024
    if len(original) >= 10000 and (len(original) > target_bytes or (args.optimize_small and source.suffix.lower() != '.webp')):
        # Files already within the requested budget need no perceptual reduction.
        qualities = [] if args.lossless or len(original) <= target_bytes else args.qualities
        candidates = {}
        def evaluate(quality):
            buffer = io.BytesIO()
            image.save(buffer, 'WEBP', quality=quality, alpha_quality=100, method=6, exact=True, icc_profile=icc or b'')
            candidate = buffer.getvalue()
            with Image.open(io.BytesIO(candidate)) as decoded:
                decoded.load()
                if decoded.size != image.size or not np.array_equal(alpha, np.asarray(decoded.convert('RGBA').getchannel('A'))):
                    return False
                measured = quality_metrics(source_visible, alpha, decoded)
            good = (measured['native_ssim'] >= args.native_ssim
                    and measured['display_ssim'] >= args.display_ssim
                    and measured['display_ssim_p10'] >= .97
                    and measured['display_psnr_db'] >= args.psnr)
            candidates[quality] = (candidate, measured, good)
            return good
        if qualities:
            for quality in qualities:
                good = evaluate(quality)
                if good and len(candidates[quality][0]) <= target_bytes:
                    break
            accepted = [(len(data), quality, data, measured) for quality, (data, measured, good) in candidates.items() if good and len(data) < len(original)]
            if accepted:
                within_budget = [item for item in accepted if item[0] <= target_bytes]
                _, selected_quality, chosen, metrics = max(within_budget, key=lambda item: item[1]) if within_budget else min(accepted)
                extension, mode = '.webp', 'perceptual_webp'
            if len(chosen) > target_bytes:
                sharp = sharp_candidate(image, source_visible, alpha, icc, args)
                if sharp is not None and len(sharp[0]) < len(chosen):
                    chosen, selected_quality, metrics = sharp
                    extension, mode = '.webp', 'sharp_webp'
            if len(chosen) > target_bytes:
                # Palette reduction avoids chroma subsampling on delicate artwork.
                palette = imagequant.quantize_pil_image(image, dithering_level=1.0, max_colors=256,
                                                       min_quality=0, max_quality=100).convert('RGBA')
                palette.putalpha(image.getchannel('A'))
                measured = quality_metrics(source_visible, alpha, palette)
                if (measured['native_ssim'] >= args.native_ssim and measured['display_ssim'] >= args.display_ssim
                        and measured['display_ssim_p10'] >= .97 and measured['display_psnr_db'] >= args.psnr):
                    buffer = io.BytesIO()
                    palette.save(buffer, 'WEBP', lossless=True, quality=100, method=6, exact=True, icc_profile=icc or b'')
                    if buffer.tell() < len(chosen):
                        chosen, extension, selected_quality, metrics, mode = buffer.getvalue(), '.webp', None, measured, 'palette_webp'
        if mode == 'original_already_small':
            buffer = io.BytesIO()
            image.save(buffer, 'WEBP', lossless=True, quality=100, method=6, exact=True, icc_profile=icc or b'')
            if buffer.tell() < len(original):
                chosen, extension, mode = buffer.getvalue(), '.webp', 'lossless_webp'
        if not args.lossless and len(chosen) > target_bytes and not args.no_avif:
            candidate = avif_candidate(image, source_visible, alpha, icc, args)
            if candidate is not None and len(candidate[0]) < len(chosen):
                if mode == 'original_already_small':
                    fallback_asset = relative
                else:
                    fallback_path = output / ('image-' + hashlib.sha256(chosen).hexdigest()[:20] + extension)
                    fallback_path.write_bytes(chosen)
                    fallback_asset = fallback_path.relative_to(root).as_posix()
                chosen, selected_quality, metrics = candidate
                extension, mode = '.avif', 'avif_444'
    digest = hashlib.sha256(chosen).hexdigest()
    target = source if mode == 'original_already_small' else output / ('image-' + digest[:20] + extension)
    if target != source:
        target.write_bytes(chosen)
    with Image.open(target) as check:
        check.load()
        assert check.size == image.size
        assert np.array_equal(alpha, np.asarray(check.convert('RGBA').getchannel('A')))
    record = {'source': relative, 'asset': target.relative_to(root).as_posix(), 'before_bytes': len(original),
            'after_bytes': len(chosen), 'saving_percent': round(100 * (1 - len(chosen) / len(original)), 2),
            'width': image.width, 'height': image.height, 'alpha_exact': True, 'mode': mode,
            'quality': selected_quality, 'metrics': metrics, 'source_sha256': hashlib.sha256(original).hexdigest(),
            'output_sha256': digest, 'seconds': round(time.monotonic() - start, 2)}
    if fallback_asset:
        record['fallback_asset'] = fallback_asset
    return record


def apply(root, records):
    mapping = {r['source']: r['asset'] for r in records}
    manifest = root / 'scripts/image-sources.json'
    previous = json.loads(manifest.read_text())['images'] if manifest.exists() else []
    record_lookup = {r['source']: r for r in records}
    for item in previous:
        if item['source'] in record_lookup:
            record_lookup[item['asset']] = record_lookup[item['source']]
    replacements = {item['asset']: mapping[item['source']] for item in previous if item['source'] in mapping}
    replacements.update(mapping)
    backup = root.parent.parent / '_Backups' / datetime.now().strftime('%Y-%m-%d_%H%M%S')
    names = ['index.html', 'catalog.js'] + (['scripts/image-sources.json'] if manifest.exists() else [])
    for name in names:
        src = root / name
        dest = backup / src.relative_to(root.parent.parent)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
    html = (root / 'index.html').read_text()
    def replace_image(match):
        tag = match.group(0)
        src = re.search(r'(?<![\w-])src="([^"]+)"', tag)
        if not src or src[1] not in replacements:
            return tag
        record = record_lookup[src[1]]
        tag = tag.replace('src="' + src[1] + '"', 'src="' + replacements[src[1]] + '"')
        tag = re.sub(r'\sdata-fallback-image="[^"]*"', '', tag)
        if record.get('fallback_asset'):
            tag = tag[:-1] + ' data-fallback-image="' + record['fallback_asset'] + '">'
        return tag
    html = re.sub(r'<img\b[^>]*>', replace_image, html)
    (root / 'index.html').write_text(html)
    data = read_catalog(root)
    for product in data['products'].values():
        primary = product.get('detailImage') or product.get('figmaImage')
        primary_record = record_lookup.get(primary)
        for key in ('figmaImage', 'detailImage', 'packagingImage'):
            if product.get(key) in replacements:
                product[key] = replacements[product[key]]
        if primary_record:
            if primary_record.get('fallback_asset'):
                product['detailFallbackImage'] = primary_record['fallback_asset']
            else:
                product.pop('detailFallbackImage', None)
    (root / 'catalog.js').write_text('window.LADOGA_CATALOG = ' + json.dumps(data, ensure_ascii=False, indent=2) + ';\n')
    merged = {item['source']: item['asset'] for item in previous}
    merged.update(mapping)
    manifest_images = []
    for source, asset in sorted(merged.items()):
        item = {'source': source, 'asset': asset}
        if record_lookup.get(source, {}).get('fallback_asset'):
            item['fallback_asset'] = record_lookup[source]['fallback_asset']
        manifest_images.append(item)
    manifest.write_text(json.dumps({'version': 1, 'images': manifest_images}, ensure_ascii=False, indent=2) + '\n')
    return str(backup)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--output', default='assets/web-optimized')
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--only', action='append', help='Process a selected source path; repeat for multiple images.')
    parser.add_argument('--qualities', nargs='+', type=int, default=[97, 95, 93, 90, 86])
    parser.add_argument('--target-kb', type=int, default=500, help='Soft size budget in KiB; prefer higher quality within this size.')
    parser.add_argument('--native-ssim', type=float, default=.96)
    parser.add_argument('--display-ssim', type=float, default=.99)
    parser.add_argument('--psnr', type=float, default=37)
    parser.add_argument('--lossless', action='store_true', help='Pixel-exact compression only; usually larger files.')
    parser.add_argument('--optimize-small', action='store_true', default=True, help='Try lossless reduction of small PNGs (default).')
    parser.add_argument('--keep-small', action='store_false', dest='optimize_small', help='Leave all images already within budget unchanged.')
    parser.add_argument('--apply', action='store_true', help='Back up and update website image references after all checks pass.')
    parser.add_argument('--apply-existing', action='store_true', help='Apply a complete checked report without recompressing images.')
    parser.add_argument('--refine-existing', action='store_true', help='Try sharp color conversion on report entries over the size budget.')
    parser.add_argument('--avif-only', action='store_true', help='Skip repeated WebP refinement and try AVIF on remaining large images.')
    parser.add_argument('--no-avif', action='store_true', help='Use only WebP and original formats.')
    args = parser.parse_args()
    if args.lossless and args.refine_existing:
        parser.error('--refine-existing is perceptual; use a fresh --lossless batch for pixel-exact output.')
    root = args.root.resolve()
    if args.refine_existing:
        report = json.loads(args.report.read_text())
        output = root / args.output
        def refine(record):
            record = dict(record)
            if record['mode'] == 'original_already_small' or (record['before_bytes'] <= args.target_kb * 1024 and not args.optimize_small):
                record.update(asset=record['source'], after_bytes=record['before_bytes'], saving_percent=0,
                              mode='original_already_small', quality=None, output_sha256=record['source_sha256'],
                              metrics={'native_ssim': 1.0, 'display_ssim': 1.0, 'display_ssim_p10': 1.0, 'display_psnr_db': 99.0})
                return record
            if record['after_bytes'] <= args.target_kb * 1024:
                return record
            with Image.open(root / record['source']) as loaded:
                loaded.load()
                image, icc = loaded.convert('RGBA'), loaded.info.get('icc_profile')
            candidate = None if args.avif_only else sharp_candidate(image, visible(image), np.asarray(image.getchannel('A')), icc, args)
            if candidate is not None and len(candidate[0]) < record['after_bytes']:
                data, quality, measured = candidate
                digest = hashlib.sha256(data).hexdigest()
                target = output / ('image-' + digest[:20] + '.webp')
                target.write_bytes(data)
                record.update(asset=target.relative_to(root).as_posix(), after_bytes=len(data), mode='sharp_webp',
                              quality=quality, metrics=measured, output_sha256=digest,
                              saving_percent=round(100 * (1 - len(data) / record['before_bytes']), 2))
                print('REFINED', record['source'], '->', record['after_bytes'], flush=True)
            if record['after_bytes'] > args.target_kb * 1024 and not args.no_avif:
                candidate = avif_candidate(image, visible(image), np.asarray(image.getchannel('A')), icc, args)
                if candidate is not None and len(candidate[0]) < record['after_bytes']:
                    data, quality, measured = candidate
                    digest = hashlib.sha256(data).hexdigest()
                    target = output / ('image-' + digest[:20] + '.avif')
                    target.write_bytes(data)
                    record.update(fallback_asset=record['asset'], asset=target.relative_to(root).as_posix(),
                                  after_bytes=len(data), mode='avif_444', quality=quality, metrics=measured,
                                  output_sha256=digest, saving_percent=round(100 * (1 - len(data) / record['before_bytes']), 2))
                    print('AVIF', record['source'], '->', record['after_bytes'], flush=True)
            return record
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            report['images'] = list(pool.map(refine, report['images']))
        report['after_bytes'] = sum(r['after_bytes'] for r in report['images'])
        report['thresholds']['display_psnr_db'] = args.psnr
        report['refined'] = datetime.now().astimezone().isoformat()
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        print('REFINEMENT COMPLETE', report['before_bytes'], '->', report['after_bytes'])
        return
    if args.apply_existing:
        report = json.loads(args.report.read_text())
        if args.lossless and not report.get('lossless_only'):
            parser.error('This report contains perceptual compression; it is not a --lossless report.')
        for record in report['images']:
            assert hashlib.sha256((root / record['source']).read_bytes()).hexdigest() == record['source_sha256']
            assert hashlib.sha256((root / record['asset']).read_bytes()).hexdigest() == record['output_sha256']
        report['backup'] = apply(root, report['images'])
        report['applied'] = datetime.now().astimezone().isoformat()
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        print('APPLIED', report['count'], 'validated images; backup:', report['backup'])
        return
    output = root / args.output
    output.mkdir(parents=True, exist_ok=True)
    paths = args.only or discover(root)
    results = []
    start = time.monotonic()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    progress = args.report.with_suffix('.progress.jsonl')
    progress.write_text('')
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        tasks = {pool.submit(optimize_one, root, path, output, args): path for path in paths}
        for task in concurrent.futures.as_completed(tasks):
            record = task.result()
            results.append(record)
            with progress.open('a') as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            print(f"{len(results)}/{len(paths)} {record['source']}: {record['before_bytes']} -> {record['after_bytes']} ({record['mode']}, q={record['quality']})", flush=True)
    results.sort(key=lambda r: r['source'])
    report = {'created': datetime.now().astimezone().isoformat(), 'method': 'local Python/Pillow/libwebp',
              'lossless_only': args.lossless, 'target_kb': args.target_kb, 'thresholds': {'native_ssim': args.native_ssim,
              'display_ssim': args.display_ssim, 'display_psnr_db': args.psnr, 'alpha_exact': True},
              'count': len(results), 'before_bytes': sum(r['before_bytes'] for r in results),
              'after_bytes': sum(r['after_bytes'] for r in results),
              'seconds': round(time.monotonic() - start, 1), 'images': results}
    if args.apply:
        report['backup'] = apply(root, results)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(f"DONE {report['count']} images: {report['before_bytes']} -> {report['after_bytes']} bytes in {report['seconds']}s", flush=True)


if __name__ == '__main__':
    main()
