"""T2: single-fusion feasibility from releases and physical receive deadlines."""
from dataclasses import asdict, dataclass
import math

import numpy as np

from .timing_model import C, EPS, INPUTS, SOURCE, VERIFIERS, distance


@dataclass(frozen=True)
class Threat:
    speed_m_s: float = C
    processing_ns: float = 0.
    protected_radius_m: float = 10.
    bounds_m: tuple = (-1500., 1500., -500., 2000.)
    pitch_m: float = 25.

    def __post_init__(self):
        if not 0 < self.speed_m_s <= C:
            raise ValueError("invalid adversarial propagation speed")
        if any(not math.isfinite(v) or v < 0 for v in (self.processing_ns, self.protected_radius_m)):
            raise ValueError("invalid threat duration or protected radius")
        if not math.isfinite(self.pitch_m) or self.pitch_m <= 0:
            raise ValueError("grid pitch must be positive")
        if len(self.bounds_m) != 4 or not all(math.isfinite(v) for v in self.bounds_m):
            raise ValueError("invalid grid bounds")
        a, b, c, d = self.bounds_m
        if a >= b or c >= d:
            raise ValueError("empty grid")


def margin_ns(position, row, config, threat=Threat()):
    delays = {v: distance(position, config.positions_m[v])/threat.speed_m_s*1e9 for v in VERIFIERS}
    ready = max(row["sends_ns"][m] + delays[SOURCE[m]] for m in INPUTS)
    latest = min(row["deadlines_ns"][v] - delays[v] for v in VERIFIERS)
    return latest - ready - threat.processing_ns


def analyze(result, config, threat=Threat()):
    left, right, bottom, top = threat.bounds_m
    nx = math.ceil((right-left)/threat.pitch_m)
    ny = math.ceil((top-bottom)/threat.pitch_m)
    dx, dy = (right-left)/nx, (top-bottom)/ny
    x, y = np.meshgrid(left+(np.arange(nx)+.5)*dx, bottom+(np.arange(ny)+.5)*dy)
    delay = {v: np.hypot(x-config.positions_m[v][0], y-config.positions_m[v][1])/threat.speed_m_s*1e9
             for v in VERIFIERS}
    outside = np.hypot(x-config.positions_m["P"][0], y-config.positions_m["P"][1]) > threat.protected_radius_m
    frequency = np.zeros_like(x)
    rows = []
    for row in result["rounds"]:
        if any(m not in row["sends_ns"] for m in INPUTS):
            raise ValueError("geometry requires every actual release; missing input is not a safe round")
        ready = np.maximum.reduce([row["sends_ns"][m]+delay[SOURCE[m]] for m in INPUTS])
        latest = np.minimum.reduce([row["deadlines_ns"][v]-delay[v] for v in VERIFIERS])
        margin = latest-ready-threat.processing_ns
        feasible = (margin >= -EPS) & outside
        frequency += feasible
        boundary = bool(np.any(feasible[0]) or np.any(feasible[-1]) or np.any(feasible[:, 0]) or np.any(feasible[:, -1]))
        rows.append(dict(round_id=row["round_id"], area_m2=float(feasible.sum()*dx*dy),
                         grid_max_margin_ns=float(np.max(margin[outside])) if np.any(outside) else None,
                         boundary_touched=boundary,
                         claim_margin_ns=margin_ns(config.positions_m["P"], row, config, threat)))
    return dict(model="single-fusion, straight lossless paths, ideal parallel storage, no preshared entanglement",
                threat=asdict(threat), area_method="cell-center quadrature outside protected disk; finite bounding box",
                mean_area_m2=sum(r["area_m2"] for r in rows)/len(rows),
                boundary_touched=any(r["boundary_touched"] for r in rows), rounds=rows,
                grid=dict(x_m=x[0].tolist(), y_m=y[:, 0].tolist(), cell_area_m2=dx*dy,
                          feasibility_frequency=(frequency/len(rows)).tolist()))
