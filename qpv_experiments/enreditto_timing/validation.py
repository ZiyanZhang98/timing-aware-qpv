"""Independent acceptance witnesses around a T2 boundary and grid refinement."""
from dataclasses import replace
import math

from .geometry import Threat, analyze, margin_ns
from .timing_model import TimingConfig
from .simulation import run


def validate(backend="netsquid", config=None):
    config, threat = config or TimingConfig(rounds=1), Threat()
    honest = run(config, backend)
    row = honest["rounds"][0]
    origin = config.positions_m["P"]
    witnesses = []
    for angle in (0., math.pi/4, math.pi/2, math.pi):
        def point(radius):
            return (origin[0]+radius*math.cos(angle), origin[1]+radius*math.sin(angle))
        lo, hi = 0., 5000.
        if margin_ns(point(lo), row, config, threat) < 0 or margin_ns(point(hi), row, config, threat) >= 0:
            raise AssertionError("boundary not bracketed")
        for _ in range(60):
            mid = (lo+hi)/2
            if margin_ns(point(mid), row, config, threat) >= 0:
                lo = mid
            else:
                hi = mid
        for shift in (-.01, .01):
            location = point((lo+hi)/2+shift)
            predicted_margin = margin_ns(location, row, config, threat)
            attack = run(config, backend, replay=honest["plans"], attack_position=location)
            accepted = attack["rounds"][0]["accepted"]
            assert accepted == (predicted_margin >= -1e-7)
            witnesses.append(dict(position_m=location, displacement_from_boundary_m=shift,
                                  margin_ns=predicted_margin, actual_attack_accepted=accepted))
    refinement = []
    for pitch in (50., 25., 12.5, 6.25):
        geometry = analyze(honest, config, replace(threat, pitch_m=pitch))
        refinement.append(dict(pitch_m=pitch, area_m2=geometry["mean_area_m2"],
                               boundary_touched=geometry["boundary_touched"]))
    relative_difference = abs(refinement[1]["area_m2"]-refinement[-1]["area_m2"])/refinement[-1]["area_m2"]
    return dict(backend=backend, config=config.to_dict(), threat=threat.__dict__,
                boundary_witnesses=witnesses, grid_refinement=refinement,
                default_vs_finest_relative_area_difference=relative_difference,
                limitation="Witnesses validate this single-fusion model, not general distributed attacks; grid refinement is empirical.")
