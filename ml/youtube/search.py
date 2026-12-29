"""Search YouTube for gameplay videos of the physical board game Root -> candidate list.

Usage (from the repository root):
    python3 -m ml.youtube.search [--n 25] [--out data/sources/youtube_root/candidates_raw.json]

Runs many `ytsearchN:` queries (flat, metadata only, nothing is downloaded), merges them by video id and drops
obvious non-candidates by title (digital app, Tabletop Simulator, Tabletopia, < 15 min). Re-running merges into the
existing file. The yt-dlp binary is ml/youtube/common.py YTDLP.
"""
import argparse, json, re, subprocess
from pathlib import Path
from ml.youtube.common import YTDLP, YT_ARGS

QUERIES = [
    'Root board game playthrough', 'Root full game', 'Root board game let\'s play', 'Root 4 player playthrough',
    'Root riverfolk playthrough', 'Root underworld expansion playthrough', 'Root marauder expansion playthrough',
    'Root homeland expansion playthrough', 'Root board game overhead', 'Root leder games gameplay',
    'Root board game 2 player', 'Root board game 3 player playthrough', 'Root board game live play',
    'Root board game tutorial play', 'Root vagabond playthrough board game', 'Root eyrie marquise alliance game',
    'Root board game stream', 'Root boardgame top down', 'Root board game game night', 'Root board game battle report',
    'Root jeu de société partie', 'Root brettspiel partie', 'Root brettspiel let\'s play', 'Root juego de mesa partida',
    'Root gioco da tavolo partita', 'Root gra planszowa rozgrywka', 'Root настольная игра партия',
    'Root настільна гра партія', 'Root jogo de tabuleiro partida', 'Root bordspel spelen',
    'Root ボードゲーム プレイ', 'Root 보드게임 플레이', 'Root桌游 实况', 'Root board game solo clockwork',
    'Root lizard cult playthrough', 'Root corvid conspiracy playthrough', 'Root woodland alliance playthrough',
    'Root board game tournament', 'Root a game of woodland might and right playthrough',
]
BAD_TITLE = re.compile(r'digital|steam|tabletop simulator|\btts\b|tabletopia|\bapp\b|\bios\b|android|switch|'
                       r'unboxing|review only|top 10|top ten|rules explained in|minecraft|fortnite', re.I)


def search(q, n):
    out = subprocess.run([YTDLP, *YT_ARGS, '--flat-playlist', '-j', f'ytsearch{n}:{q}'],
                         capture_output=True, text=True, timeout=300).stdout
    res = []
    for line in out.splitlines():
        try:
            res.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=25)
    ap.add_argument('--out', default='data/sources/youtube_root/candidates_raw.json')
    ap.add_argument('--query', nargs='*', help='extra queries (default: the built-in list)')
    a = ap.parse_args()
    out = Path(a.out); cand = json.loads(out.read_text()) if out.exists() else {}
    for q in (a.query or QUERIES):
        hits = search(q, a.n); new = 0
        for d in hits:
            vid = d.get('id')
            if not vid or vid in cand:
                if vid in cand: cand[vid]['queries'] = sorted(set(cand[vid]['queries']) | {q})
                continue
            title, dur = d.get('title') or '', d.get('duration') or 0
            pre = 'reject' if BAD_TITLE.search(title) else 'reject' if dur < 15 * 60 else 'root?' if 'root' not in title.lower() else 'probe'
            why = ('title: digital/TTS/other' if BAD_TITLE.search(title) else 'shorter than 15 min' if dur < 15 * 60
                   else 'title does not mention Root' if pre == 'root?' else '')
            cand[vid] = dict(id=vid, url=f'https://www.youtube.com/watch?v={vid}', title=title,
                             channel=d.get('channel') or d.get('uploader'), duration=dur, pre=pre, pre_why=why, queries=[q])
            new += 1
        print(f'{q!r}: {len(hits)} hits, {new} new, total {len(cand)}', flush=True)
        out.write_text(json.dumps(cand, indent=1, ensure_ascii=False))
    print({k: sum(c['pre'] == k for c in cand.values()) for k in ('probe', 'root?', 'reject')})


if __name__ == '__main__':
    main()
