"""Make the D12 texture atlas (4x3 cells, digits 0-3 three times each) used by render_blender.py.

The real Root dice are white with thin serif digits (see data/work/synthetic_simulation/assets_vs_real.jpg), so the
digits are drawn with a regular-weight serif TrueType font (Liberation Serif / FreeSerif), not OpenCV's Hershey fonts.
Usage: python ml/synthetic/die_atlas.py <out.png>
"""
import os
import sys

from PIL import Image, ImageDraw, ImageFont

FONTS = ['/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf', '/usr/share/fonts/truetype/freefont/FreeSerif.ttf',
         '/usr/share/fonts/truetype/dejavu/DejaVuSerifCondensed.ttf']


def main(out, cell=256):
    font = ImageFont.truetype(next(f for f in FONTS if os.path.exists(f)), int(cell * 0.5))
    im = Image.new('RGB', (4 * cell, 3 * cell), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    for i, d in enumerate([0, 1, 2, 3] * 3):
        cx, cy = (i % 4) * cell + cell // 2, (i // 4) * cell + cell // 2
        dr.text((cx, cy), str(d), fill=(20, 20, 20), font=font, anchor='mm')
    im.save(out)


if __name__ == '__main__':
    main(sys.argv[1])
