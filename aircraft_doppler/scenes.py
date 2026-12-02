"""Lightweight public benchmark case definitions, shared by the CLI and renderer."""
from dataclasses import dataclass

# Coordinates and clock offsets are reserved for the renderer and evaluator.
# Nothing here is read by the inference implementation.
@dataclass(frozen=True)
class Scene:
    slug: str
    xy: tuple
    clock_s: float
    seed: int
    render_c: float = 343.0
    mode: str = "positive"
    split: str = "pilot"
    track_seed: int | None = None


HOLDOUTS = (
    Scene("holdout-nw", (-4431., 4592.), -74.375, 5117, 342.8, split="holdout", track_seed=887),
    Scene("holdout-se", (4657., -3769.), 73.125, 1364, 343.1, split="holdout", track_seed=612),
    Scene("holdout-ne", (4309., 2833.), -51.500, 5706, 342.5, split="holdout", track_seed=442),
    Scene("holdout-sw", (-2254., -4461.), 42.375, 6972, 343.45, split="holdout", track_seed=932),
)
PILOTS_AND_CONTROLS = (
    Scene("west", (-4473.0, 1938.0), -63.375, 4317, 342.7),
    Scene("southeast", (4587.0, -4362.0), 71.625, 2753, 343.4),
    Scene("northeast", (3742.0, 4213.0), -46.250, 8627, 342.4),
    Scene("interior", (-1372.0, -2371.0), 28.875, 3079, 343.3),
    Scene("ambiguous", (-1937.0, 1743.0), -27.750, 6527, 343.0, "ambiguous", "control"),
    Scene("wrong-tracks", (717.0, -1363.0), 34.625, 8893, 343.0, "wrong_tracks", "control"),
    Scene("no-flyovers", (903.0, 1143.0), -54.375, 4051, 343.0, "no_flyovers", "control"),
)


SCENES = (*HOLDOUTS, *PILOTS_AND_CONTROLS)
