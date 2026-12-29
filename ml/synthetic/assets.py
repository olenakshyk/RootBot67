"""Which Tabletop Simulator asset is which piece: file ids in data/sources/tabletop_simulator_root/assets/ (see catalog*.json there for the nicknames).

Imported by render_blender.py (inside Blender) and by the sheets; plain data, no dependencies.
Sizes are real-world metres (estimated from the score track: 31 cells of ~1.8 cm -> board 0.58 m wide).
Sources: mod 1297678386 "Root + Expansions" (Mr McChew) = m1, mod 2516434159 "Root - Ultimate Collection" = m2.
"""

BOARD_W = 0.58  # autumn map image is 3479x3189
MAPS = {  # file id -> weight; only the autumn map (the real games are played on it)
    '6338f1d3ca32': 1.0,  # m2 Custom_Token 12.98: official Autumn map (suits on clearings)
}
# clearing centres on the autumn map, normalised (x right, y down) - read off the map image
CLEARINGS = [(0.11, 0.12), (0.54, 0.10), (0.87, 0.23), (0.12, 0.36), (0.09, 0.46), (0.41, 0.30), (0.63, 0.48),
             (0.88, 0.51), (0.31, 0.55), (0.56, 0.76), (0.11, 0.80), (0.37, 0.87), (0.80, 0.85)]
CLEARING_R = 0.055  # of board width
TRACK = dict(x0=0.039, dx=0.0307, y=0.954)  # score cell k centre = (x0 + k*dx, y)
ITEM_ROW = [(0.22 + 0.04 * i, y) for i in range(6) for y in (0.035, 0.072)]  # ruin-item slots, top left

# meshes (Custom_Model): obj, texture, Tabletop Simulator scale (x, y, z in OBJ axes), tint
MESHES = {
    'marquise_warrior': [('e604201d6f5e', 'f820ddab034a', (2.34, 2.34, 2.93), (1.0, 0.68, 0.55))],  # m1 "Marquise Warrior"
    'eyrie_warrior': [('85c2f3cd1a79', '88ed8f78e21d', (2.34, 2.34, 2.80), (1, 1, 1))],  # m1 "Eyrie Warrior"
    'alliance_warrior': [('1db0a5ae1d2a', 'd37912d3a945', (2.34, 2.34, 2.93), (0.42, 0.62, 0.38)),
                         ('1db0a5ae1d2a', 'd37912d3a945', (2.34, 2.34, 2.93), (0.8, 0.95, 0.6))],  # m1 "Alliance Warrior"
    # m1 "Vagabond -Thief" (white pawn); m2's Thief texture is brown/grey, unlike the real white pawn -> not used
    'vagabond': [('b92648691de5', 'e4cec71fa107', (1.95, 2.34, 2.93), (1, 1, 1))],
}
MESH_WIDTH = {'marquise_warrior': 0.0165, 'eyrie_warrior': 0.0165, 'alliance_warrior': 0.0165, 'vagabond': 0.017}

# flat pieces: shape, size (m), height (m) of the template, hr = per-instance thickness range, top textures (id or (id, tint)), back texture, side colour (None = from texture)
# Measured on the autumn map image: building slot 0.0295 W (1.71 cm), score cell 0.031 W (1.8 cm) -> tiles 1.6 cm.
# Real buildings / tokens / score markers are thin cardboard-like tiles, 1.5-2.0 mm (user review 2026-11-09).
CARD = (0.0015, 0.0020)
TILES = {
    'eyrie_building': dict(shape='rsq', size=0.016, h=0.0018, hr=CARD, top=['25da95b015b3', '98877078f6ef'], back='d0302f4eed2a'),  # Roost
    'alliance_building': dict(shape='rsq', size=0.016, h=0.0018, hr=CARD, top=['99a23460a10d', 'e6d08e3d7f86', 'ed7ab5d1f57f']),  # Mouse/Rabbit/Fox Base
    'alliance_token': dict(shape='circle', size=0.016, h=0.0018, hr=CARD, top=['b48d66ae0a72', 'c9a4eef956c2'], back='fea77fcfda13'),  # Sympathy
    'marquise_score': dict(shape='rsq', size=0.016, h=0.0018, hr=CARD, top=['c26e1858e973']),  # m2 "Marquise VP"
    'eyrie_score': dict(shape='rsq', size=0.016, h=0.0018, hr=CARD, top=['2266fa3ad051', ('776a912b1f1e', (0.45, 0.4, 0.75))]),  # m2 / m1 "Eyrie VP"
    'alliance_score': dict(shape='rsq', size=0.016, h=0.0018, hr=CARD, top=['47e70d90fb96']),  # m2 "Alliance VP"
    'vagabond_score': dict(shape='rsq', size=0.016, h=0.0018, hr=CARD, top=['42235d64b46d']),  # m2 white "Vagabond VP"
    # distractors (no box)
    'marquise_building': dict(shape='rsq', size=0.016, h=0.0018, hr=CARD, top=['741b91a28b6a', '718c2d6650e9', 'd67946174361']),  # Saw Mill / Workshop / Recruiter
    'marquise_wood': dict(shape='circle', size=0.014, h=0.0018, hr=CARD, top=['acf7dcba8fc7']),  # Wood
    'marquise_keep_token': dict(shape='circle', size=0.017, h=0.0018, hr=CARD, top=['5905390e19c2']),  # Keep
    'ruins_building': dict(shape='rsq', size=0.017, h=0.0018, hr=CARD, top=['c416bbec5012'], side=(0.55, 0.52, 0.45)),  # Ruins
    'vagabond_item': dict(shape='rsq', size=0.016, h=0.0018, hr=CARD, top=['73627c', 'b76b06', 'bf6556', 'bd2291', 'dbf200', '140c70',
                                                                 'f51ac5', '23df3e', '3a04dc', '81af3c', '361ed0', '529d45']),
}
# player boards / cards lying on the table (distractors with printed pieces)
FLATS = ['96e7e2', '08cb49', '2ce260', '5b9a90', 'b0178a', 'db6299', '99d0aa', '7a6fba', 'e1ed08', 'b7d230', 'ad0983', '74e630',
         '301aaf', 'e6df7a']
