"""Experiments the validator runs itself, for the purposes whose target it cannot observe.

Each re-runs the model behind an answer while varying what the answer had to assume, and
reports whether the answer's conclusion survives. Projection varies the anchor's position
within its uncertainty, retrojection varies the objective's radii and weights, and
prediction backtests the same extrapolation from earlier origins. Each function returns
plain numbers and lists, so a check can test them and the platform can plot them.
"""

import itertools

import numpy as np
import pandas as pd

from snapshot import EARTH_RADIUS_M, haversine_m

# Positional uncertainty of a place's map point, as the median offset between the same place's
# points in different data.gov.sg snapshots (tourist attractions against monuments, parks and agencies).
# shortcut: measured on 9 matched pairs, re-measure when more places are matched across snapshots.
UNCERTAINTY_M = {"building": 28.0,  # 4 pairs, 12-54 m
                 "area": 100.0}     # 5 park and nature-reserve pairs, 67-186 m
ROBUST_SHARE = 0.9  # a conclusion counts as robust when it holds at 90% of the plausible inputs


def _disc(lon: float, lat: float, radius_m: float, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """n points uniform on a disc of `radius_m` around (lon, lat). Returns lon (n,), lat (n,)."""
    g = np.random.default_rng(seed)
    ang, rad = g.uniform(0, 2 * np.pi, n), radius_m * np.sqrt(g.uniform(0, 1, n))
    m_per_deg = np.pi * EARTH_RADIUS_M / 180
    return lon + rad * np.cos(ang) / (m_per_deg * np.cos(np.radians(lat))), lat + rad * np.sin(ang) / m_per_deg


def anchor_jitter(anchor_lon: float, anchor_lat: float, targets_lon: np.ndarray, targets_lat: np.ndarray,
                  k: int, radius_m: float, n: int = 2000, seed: int = 0) -> dict:
    """Share of anchor positions within `radius_m` that keep the pin's k+1 nearest targets in the same order.

    The nearest-exit answer (k = 0) and the next-nearest answer under removal (k = 1) both
    depend on that order, so the share is the probability that the answer would be the same
    for a point of the place drawn uniformly from its uncertainty disc.

    Returns:
        share, the radius, and up to 400 samples as (east_m, north_m, holds) for plotting.
    """
    lon, lat = _disc(anchor_lon, anchor_lat, radius_m, n, seed)
    dist = _distances(lon, lat, targets_lon, targets_lat)
    base = np.argsort(haversine_m(anchor_lon, anchor_lat, targets_lon, targets_lat), kind="stable")[: k + 1]
    holds = (np.argsort(dist, axis=1, kind="stable")[:, : k + 1] == base).all(axis=1)  # (n,)
    return {"share": float(holds.mean()), "radius_m": radius_m} | _samples(anchor_lon, anchor_lat, lon, lat, holds)


def count_jitter(anchor_lon: float, anchor_lat: float, targets_lon: np.ndarray, targets_lat: np.ndarray,
                 within_m: float, radius_m: float, n: int = 2000, seed: int = 0) -> dict:
    """Share of anchor positions within `radius_m` that count as many targets within `within_m` as the pin does.

    Returns:
        share, the radius, the pin's count, the count at each sampled position as {count: share},
        and up to 400 samples as (east_m, north_m, holds) for plotting.
    """
    base_d = haversine_m(anchor_lon, anchor_lat, targets_lon, targets_lat)
    near = base_d <= within_m + radius_m + 1.0  # a target farther than this stays outside from any sampled position
    lon, lat = _disc(anchor_lon, anchor_lat, radius_m, n, seed)
    counts = (_distances(lon, lat, targets_lon[near], targets_lat[near]) <= within_m).sum(axis=1)  # (n,)
    base = int((base_d <= within_m).sum())
    holds = counts == base
    spread = pd.Series(counts).value_counts(normalize=True).sort_index()
    return {"share": float(holds.mean()), "radius_m": radius_m, "count": base,
            "counts": {int(c): round(float(s), 3) for c, s in spread.items()}} | _samples(anchor_lon, anchor_lat, lon, lat, holds)


def _distances(lon: np.ndarray, lat: np.ndarray, targets_lon: np.ndarray, targets_lat: np.ndarray) -> np.ndarray:
    """Haversine metres from every position (n,) to every target (T,). Returns (n, T)."""
    lat0, lon0 = np.radians(lat)[:, None], np.radians(lon)[:, None]
    tl, tn = np.radians(targets_lat)[None, :], np.radians(targets_lon)[None, :]
    a = np.sin((tl - lat0) / 2) ** 2 + np.cos(lat0) * np.cos(tl) * np.sin((tn - lon0) / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


def _samples(anchor_lon: float, anchor_lat: float, lon: np.ndarray, lat: np.ndarray, holds: np.ndarray) -> dict:
    """Up to 400 sampled positions as metres east and north of the pin, with whether the answer held there."""
    m_per_deg = np.pi * EARTH_RADIUS_M / 180
    east = (lon - anchor_lon) * m_per_deg * np.cos(np.radians(anchor_lat))
    north = (lat - anchor_lat) * m_per_deg
    return {"samples": [[round(x, 1), round(y, 1), bool(h)] for x, y, h in zip(east[:400], north[:400], holds[:400])]}


def nearby(anchor_lon: float, anchor_lat: float, targets: pd.DataFrame, label, within_m: float) -> list:
    """Targets within `within_m` of the anchor as (east_m, north_m, label, distance_m), nearest first."""
    d = haversine_m(anchor_lon, anchor_lat, targets["lon"].to_numpy(), targets["lat"].to_numpy())
    m_per_deg = np.pi * EARTH_RADIUS_M / 180
    rows = targets.assign(d=d).query(f"d <= {within_m}").sort_values("d")
    return [[round((r.lon - anchor_lon) * m_per_deg * np.cos(np.radians(anchor_lat)), 1),
             round((r.lat - anchor_lat) * m_per_deg, 1), label(r), round(r.d, 1)] for r in rows.itertuples()]


def argmax_stability(score, grid: dict[str, list], stated: dict) -> dict:
    """How often the winner of `score(params) -> {site: value}` stays the same over a parameter grid.

    Args:
        score: maps one parameter assignment to a score per candidate site.
        grid: parameter name -> values to try; the first two names form the plotted plane.
        stated: the question's own parameter values, which fix the plotted plane's other parameters.

    Returns:
        winners as {"site | site": share} over the whole grid, the stated winner and its share, and
        `plane`: the winner over the first two parameters with the others at their stated values.
    """
    names = list(grid)
    top = lambda s: " | ".join(k for k, v in s.items() if v == max(s.values()))  # noqa: E731, ties joined
    winners = [top(score(dict(zip(names, values)))) for values in itertools.product(*grid.values())]
    shares = pd.Series(winners).value_counts(normalize=True)
    win = top(score(stated))
    a, b = names[:2]
    plane = [[top(score(stated | {a: x, b: y})) for x in grid[a]] for y in grid[b]]
    return {"winners": {k: round(float(v), 3) for k, v in shares.items()}, "stated_winner": win,
            "share": float(shares.get(win, 0.0)), "axes": [a, b], "x": grid[a], "y": grid[b], "plane": plane,
            "n": len(winners)}


def radius_curve(distances: dict[str, np.ndarray], radii: list[float], stated_radius: float) -> dict:
    """Count of targets within each radius per site, the sites tied at the minimum, and how stable that is.

    Args:
        distances: site -> (T,) distances in metres from the site to every target.
        radii: radii to try, in metres.
        stated_radius: the question's radius; stability is judged on [stated / 2, stated x 2].
    """
    counts = {s: [int((d <= r).sum()) for r in radii] for s, d in distances.items()}
    fewest = [[s for s in counts if counts[s][i] == min(c[i] for c in counts.values())] for i in range(len(radii))]
    at = radii.index(stated_radius)
    band = [i for i, r in enumerate(radii) if stated_radius / 2 <= r <= stated_radius * 2]
    same = [fewest[i] == fewest[at] and len(fewest[i]) == 1 for i in band]
    return {"radii": radii, "counts": counts, "fewest": fewest, "stated_radius": stated_radius,
            "share": float(np.mean(same))}


def backtest(series: pd.Series, window: int, horizon: int, origins: list[int]) -> dict:
    """Relative error of the same OLS extrapolation made from earlier origins, against what was then observed.

    For each origin t the line is fitted to years t-window+1..t and evaluated at t+horizon;
    the error is forecast / observed - 1. A naive forecast, the value at t, is scored alongside.

    Args:
        series: annual values indexed by year.
    """
    rows = []
    for t in origins:
        fit = series.loc[t - window + 1: t]
        f = float(np.polyval(np.polyfit(fit.index, fit.to_numpy(float), 1), t + horizon))
        obs = float(series.loc[t + horizon])
        rows.append({"origin": t, "linear": f / obs - 1, "naive": float(series.loc[t]) / obs - 1})
    e = pd.DataFrame(rows)
    lo, hi = np.quantile(e["linear"], [0.1, 0.9])
    return {"window": window, "horizon": horizon, "errors": e.round(4).to_dict("records"),
            "p10": float(lo), "p90": float(hi), "spread": float(hi - lo),
            "mae_linear": float(e["linear"].abs().mean()), "mae_naive": float(e["naive"].abs().mean())}


def closure_scenario(anchor_lon: float, anchor_lat: float, exits: pd.DataFrame) -> dict:
    """The nearest exit when the whole station of the pin's nearest exit closes, not only that exit.

    Args:
        exits: rows with `STATION_NA`, `EXIT_CODE`, `lon`, `lat`.
    """
    d = haversine_m(anchor_lon, anchor_lat, exits["lon"].to_numpy(), exits["lat"].to_numpy())
    first = int(np.argmin(d))
    other = exits["STATION_NA"].to_numpy() != exits["STATION_NA"].iloc[first]
    i = int(np.flatnonzero(other)[np.argmin(d[other])])
    return {"station": exits["STATION_NA"].iloc[first], "nearest": f"{exits['STATION_NA'].iloc[i]} {exits['EXIT_CODE'].iloc[i]}",
            "distance_m": float(d[i])}


def _self_check() -> None:
    """The vectorised jitter agrees with a per-sample loop on a small input."""
    g = np.random.default_rng(1)
    tl, tt = 103.85 + g.uniform(-0.01, 0.01, 30), 1.29 + g.uniform(-0.01, 0.01, 30)
    r = anchor_jitter(103.85, 1.29, tl, tt, 1, 200, n=50, seed=3)
    lon, lat = _disc(103.85, 1.29, 200, 50, 3)
    base = np.argsort(haversine_m(103.85, 1.29, tl, tt), kind="stable")[:2]
    loop = np.mean([(np.argsort(haversine_m(x, y, tl, tt), kind="stable")[:2] == base).all() for x, y in zip(lon, lat)])
    assert abs(r["share"] - loop) < 1e-12, (r["share"], loop)
    c = count_jitter(103.85, 1.29, tl, tt, 600, 200, n=50, seed=3)
    loop = np.mean([(haversine_m(x, y, tl, tt) <= 600).sum() == c["count"] for x, y in zip(lon, lat)])
    assert abs(c["share"] - loop) < 1e-12, (c["share"], loop)


_self_check()
