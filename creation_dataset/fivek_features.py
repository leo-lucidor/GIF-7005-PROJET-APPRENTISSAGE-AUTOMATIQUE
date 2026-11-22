"""Mesures candidates calculées sur le développement DNG en CIELAB."""

import numpy as np

from fivek_images import _normalized_lightness


LIGHTNESS_PERCENTILES = (5, 25, 50, 75, 95)
CHROMA_PERCENTILES = (10, 50, 90, 95)
HUE_EDGES = tuple(range(0, 361, 60))
NEUTRAL_CHROMA = 5
STRONG_CHROMA = 40
TEXTURE_LONG_EDGE = 512
EDGE_LIGHTNESS_DIFFERENCE = 0.05

FEATURE_COLUMNS = (
    *(f"clarte_p{percentile:02d}" for percentile in LIGHTNESS_PERCENTILES),
    "clarte_ecart_type", "part_clarte_inf_05", "part_clarte_inf_10",
    "part_clarte_sup_90", "part_clarte_sup_95",
    "clarte_centre", "clarte_bords", "clarte_haut", "clarte_bas",
    "contraste_local_4x4", "contraste_local_16x16", "dispersion_contraste_local_16x16",
    "part_contours_marques",
    *(f"chroma_p{percentile:02d}" for percentile in CHROMA_PERCENTILES),
    "chroma_ecart_type", "part_pixels_neutres", "part_pixels_fortement_colores",
    "lab_a_moyenne", "lab_b_moyenne", "lab_a_ecart_type", "lab_b_ecart_type",
    *(f"part_teinte_{start:03d}_{end:03d}" for start, end in zip(HUE_EDGES, HUE_EDGES[1:])),
)


def _spatial_lightness(lightness):
    height, width = lightness.shape
    inset_y, inset_x = height // 4, width // 4
    centre = lightness[inset_y:height - inset_y, inset_x:width - inset_x]
    centre_mean = centre.mean(dtype=np.float64)
    border_size = lightness.size - centre.size
    border_mean = centre_mean
    if border_size:
        border_sum = lightness.sum(dtype=np.float64) - centre.sum(dtype=np.float64)
        border_mean = border_sum / border_size
    middle = height // 2
    top_mean = lightness[:max(1, middle)].mean(dtype=np.float64)
    bottom_mean = lightness[middle:].mean(dtype=np.float64)
    return centre_mean, border_mean, top_mean, bottom_mean


def _reduce_lightness(lightness):
    longest = max(lightness.shape)
    if longest <= TEXTURE_LONG_EDGE:
        return lightness

    height, width = lightness.shape
    scale = TEXTURE_LONG_EDGE / longest
    rows = np.linspace(0, height, max(1, round(height * scale)) + 1, dtype=int)
    cols = np.linspace(0, width, max(1, round(width * scale)) + 1, dtype=int)
    row_sums = np.add.reduceat(lightness, rows[:-1], axis=0)
    block_sums = np.add.reduceat(row_sums, cols[:-1], axis=1)
    return block_sums / (np.diff(rows)[:, None] * np.diff(cols))


def _tile_contrasts(lightness, grid_size):
    row_splits, col_splits = (min(grid_size, extent) for extent in lightness.shape)
    return np.array([
        tile.std(dtype=np.float64)
        for row in np.array_split(lightness, row_splits, axis=0)
        for tile in np.array_split(row, col_splits, axis=1)
    ])


def _measure_texture(lightness):
    reduced = _reduce_lightness(lightness)
    coarse = _tile_contrasts(reduced, 4)
    fine = _tile_contrasts(reduced, 16)
    horizontal = np.abs(np.diff(reduced, axis=1))
    vertical = np.abs(np.diff(reduced, axis=0))
    marked = np.count_nonzero(horizontal >= EDGE_LIGHTNESS_DIFFERENCE)
    marked += np.count_nonzero(vertical >= EDGE_LIGHTNESS_DIFFERENCE)
    return coarse.mean(), fine.mean(), fine.std(), marked / max(1, horizontal.size + vertical.size)


def _hue_fractions(lab_a, lab_b, chroma):
    counts = np.zeros(len(HUE_EDGES) - 1, dtype=np.int64)
    for start in range(0, chroma.shape[0], 128):
        rows = slice(start, start + 128)
        colored = chroma[rows] >= NEUTRAL_CHROMA
        hue = np.degrees(np.arctan2(lab_b[rows][colored], lab_a[rows][colored]))
        counts += np.histogram(hue.astype(np.float64) % 360, bins=HUE_EDGES)[0]
    return counts / max(1, counts.sum())


def measure_features(lab):
    """Retourne les caractéristiques du DNG dans l'ordre de FEATURE_COLUMNS."""
    lightness = _normalized_lightness(lab)
    lab_a, lab_b = lab[..., 1], lab[..., 2]
    chroma = np.hypot(lab_a, lab_b)
    return tuple(float(value) for value in (
        *np.percentile(lightness, LIGHTNESS_PERCENTILES),
        lightness.std(dtype=np.float64),
        (lightness < 0.05).mean(), (lightness < 0.10).mean(),
        (lightness > 0.90).mean(), (lightness > 0.95).mean(),
        *_spatial_lightness(lightness), *_measure_texture(lightness),
        *np.percentile(chroma, CHROMA_PERCENTILES), chroma.std(dtype=np.float64),
        (chroma < NEUTRAL_CHROMA).mean(), (chroma >= STRONG_CHROMA).mean(),
        lab_a.mean(dtype=np.float64), lab_b.mean(dtype=np.float64),
        lab_a.std(dtype=np.float64), lab_b.std(dtype=np.float64),
        *_hue_fractions(lab_a, lab_b, chroma),
    ))
