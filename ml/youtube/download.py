"""Download the kept videos (batch mode; for all 140 use the streaming driver stream.py) of the catalogue (video only, <= 1080p, no AV1, prefer <= 30 fps and VP9).

Usage (from the repository root):
    python3 -m ml.youtube.download [--ids ID ...] [--budget-gb 60]

Reads data/sources/youtube_root/catalog.json (decision == 'keep' and download == true, in `priority` order), downloads each into
data/sources/youtube_root/<id>/<id>.<ext> with the yt-dlp info json and a source.md. Stops before the total size of
all downloaded videos would exceed --budget-gb (the size estimate comes from yt-dlp's filesize / filesize_approx).
"""
import argparse, datetime, json, subprocess
from pathlib import Path
from ml.youtube.common import YTDLP, YT_ARGS, SRC

# OpenCV/ffmpeg 4.4 here cannot decode AV1; HLS formats stream badly -> https DASH avc1/vp9 only
FMT = 'bv*[height<=1080][protocol=https][vcodec!^=av01]/b[height<=1080][protocol=https][vcodec!^=av01]'
SORT = 'res:1080,fps:30,vcodec:vp9'  # vp9 is ~40 % smaller than avc1 at the same resolution


def size_gb(p):
    return sum(f.stat().st_size for f in p.rglob('*') if f.is_file()) / 1e9


def video_file(vid):
    d = SRC / vid
    for ext in ('mp4', 'webm', 'mkv'):
        if (d / f'{vid}.{ext}').exists():
            return d / f'{vid}.{ext}'
    return None


def download_one(c, quiet=True):
    """download one catalogue entry into SRC/<id>/ (+ info json, source.md) -> video path or None"""
    vid = c['id']; d = SRC / vid; d.mkdir(exist_ok=True)
    if video_file(vid):
        return video_file(vid)
    r = subprocess.run([YTDLP, *YT_ARGS, '-q', *([] if quiet else ['--progress', '--newline']), '-f', FMT, '-S', SORT,
                        '--write-info-json', '--no-write-comments', '--concurrent-fragments', '4',
                        '-o', str(d / f'{vid}.%(ext)s'), c['url']], text=True, capture_output=quiet)
    if r.returncode or not video_file(vid):
        print(vid, 'download FAILED', (r.stderr or '').strip()[-300:] if quiet else '', flush=True)
        return None
    info = json.loads((d / f'{vid}.info.json').read_text())
    (d / 'source.md').write_text(
        f'# {info.get("title")}\n\n- url: {c["url"]}\n- channel: {info.get("channel")} ({info.get("channel_url")})\n'
        f'- uploaded: {info.get("upload_date")}\n- licence: {info.get("license") or "standard YouTube licence"}\n'
        f'- format: {info.get("format")} ({info.get("width")}x{info.get("height")}, {info.get("fps")} fps)\n'
        f'- downloaded: {datetime.date.today()} with yt-dlp\n\n'
        f'© the channel; internal research use only. Never re-upload or publish this video or frames from it.\n')
    return video_file(vid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ids', nargs='*')
    ap.add_argument('--budget-gb', type=float, default=60)
    a = ap.parse_args()
    cat = json.loads((SRC / 'catalog.json').read_text())
    keep = sorted([c for c in cat if c['decision'] == 'keep' and c.get('download')], key=lambda c: c.get('priority', 99))
    if a.ids:
        keep = [c for c in keep if c['id'] in a.ids]
    for c in keep:
        vid = c['id']
        if video_file(vid):
            print(vid, 'already there'); continue
        used = sum(size_gb(p) for p in SRC.iterdir() if p.is_dir() and p.name != 'probe')
        if used + 2.0 > a.budget_gb:
            print(f'{vid}: budget reached ({used:.1f} GB)'); continue
        print(f'{vid}: downloading (used {used:.1f} GB) {c["title"][:60]}', flush=True)
        if download_one(c, quiet=False):
            print(f'{vid}: done, {size_gb(SRC / vid):.2f} GB', flush=True)


if __name__ == '__main__':
    main()
