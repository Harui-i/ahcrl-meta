from __future__ import annotations

import torch

BOARD_SIZE = 10
MAX_PLAYERS = 8
MAX_LEVEL = 5
BASE_PLANES = 24
ORACLE_PARAMS_PER_PLAYER = 5
ORACLE_PARAM_PLANES = MAX_PLAYERS * ORACLE_PARAMS_PER_PLAYER
CRITIC_FEATURE_SHAPE = (MAX_PLAYERS, ORACLE_PARAMS_PER_PLAYER)
CRITIC_FEATURE_SIZE = MAX_PLAYERS * ORACLE_PARAMS_PER_PLAYER
EXTRA_PLANES = MAX_PLAYERS + MAX_PLAYERS + MAX_PLAYERS + MAX_PLAYERS + MAX_PLAYERS + 1
PLAYER_AGG_FEATURES = 4
ADDED_PLANES = 2 + 2 + MAX_PLAYERS * PLAYER_AGG_FEATURES
NUM_PLANES = (
    BASE_PLANES + 2 + 2 + 1 + MAX_PLAYERS + ORACLE_PARAM_PLANES + EXTRA_PLANES + ADDED_PLANES
)
OWNER_PLANE_START = 1
OWNER_PLANE_COUNT = 9
LEVEL_PLANE_START = OWNER_PLANE_START + OWNER_PLANE_COUNT
LEVEL_PLANE_COUNT = 5
POSITION_PLANE_START = LEVEL_PLANE_START + LEVEL_PLANE_COUNT
POSITION_PLANE_COUNT = 8
TYPED_NUM_PLANES = NUM_PLANES + 2
CATEGORICAL_EXCLUDED_CHANNELS = tuple(
    range(OWNER_PLANE_START, POSITION_PLANE_START + POSITION_PLANE_COUNT)
)
PLANE_M = 24
PLANE_U = 25
PLANE_SCORE_RATIO = 26
PLANE_SCORE_DIFF = 27
PLANE_LEGAL_MASK = 28
PLANE_PLAYER_SCORE_START = 29
PLANE_ORACLE_PARAM_START = PLANE_PLAYER_SCORE_START + MAX_PLAYERS
PLANE_COMP_START = PLANE_ORACLE_PARAM_START + ORACLE_PARAM_PLANES
PLANE_REACH_START = PLANE_COMP_START + MAX_PLAYERS
PLANE_NEXT_GREEDY_START = PLANE_REACH_START + MAX_PLAYERS
PLANE_DIST_OWNER_START = PLANE_NEXT_GREEDY_START + MAX_PLAYERS
PLANE_DIST_COMP_START = PLANE_DIST_OWNER_START + MAX_PLAYERS
PLANE_DIST_CENTER = PLANE_DIST_COMP_START + MAX_PLAYERS
PLANE_X_NORM = PLANE_DIST_CENTER + 1
PLANE_Y_NORM = PLANE_X_NORM + 1
PLANE_POS0_X_NORM = PLANE_Y_NORM + 1
PLANE_POS0_Y_NORM = PLANE_POS0_X_NORM + 1
PLANE_PLAYER_AGG_START = PLANE_POS0_Y_NORM + 1
PLAYER_AGG_OWNER_LEVEL_SUM = 0
PLAYER_AGG_OWNER_LEVEL_VALUE_SUM = 1
PLAYER_AGG_COMP_LEVEL_SUM = 2
PLAYER_AGG_COMP_LEVEL_VALUE_SUM = 3

NUM_SPATIAL_PLANES = 64
NUM_SCALARS = 87
ACTION_FEATURE_DIM = 17

_STATIC_COORD_CACHE: dict[tuple[str, str], torch.Tensor] = {}


def static_coord_planes(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return cached (1, 3, 10, 10) static coordinate planes (dist_center, x_norm, y_norm)."""
    key = (str(device), str(dtype))
    cached = _STATIC_COORD_CACHE.get(key)
    if cached is not None:
        return cached
    coords = torch.arange(BOARD_SIZE, dtype=torch.float32)
    x_grid, y_grid = torch.meshgrid(coords, coords, indexing="ij")
    inv_span = 1.0 / float(BOARD_SIZE - 1)
    dist_center = ((x_grid - 4.5).abs() + (y_grid - 4.5).abs()) / 9.0
    x_norm = x_grid * inv_span
    y_norm = y_grid * inv_span
    # Round through float16 to match the Rust f16 wire format bit-for-bit.
    stacked = (
        torch.stack((dist_center, x_norm, y_norm), dim=0)
        .unsqueeze(0)
        .to(dtype=torch.float16)
        .to(device=device, dtype=dtype)
        .contiguous()
    )
    _STATIC_COORD_CACHE[key] = stacked
    return stacked


def reconstruct_planes(
    spatial_planes: torch.Tensor,
    scalars: torch.Tensor,
    *,
    static_coords: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reconstruct (B, NUM_PLANES, 10, 10) from compact spatial (64) and scalar (87) tensors."""
    batch_size = spatial_planes.shape[0]
    height = spatial_planes.shape[2]
    width = spatial_planes.shape[3]
    coords = (
        static_coord_planes(spatial_planes.device, spatial_planes.dtype)
        if static_coords is None
        else static_coords
    )
    scalars_4d = scalars.unsqueeze(-1).unsqueeze(-1)
    return torch.cat(
        (
            spatial_planes[:, :23],
            scalars_4d[:, :5].expand(batch_size, 5, height, width),
            spatial_planes[:, 23:24],
            scalars_4d[:, 5:53].expand(batch_size, 48, height, width),
            spatial_planes[:, 24:64],
            coords.expand(batch_size, 3, height, width),
            scalars_4d[:, 53:87].expand(batch_size, 34, height, width),
        ),
        dim=1,
    )


def split_planes(planes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split (B, NUM_PLANES, 10, 10) into compact (spatial, scalars, static_coords[0:1])."""
    spatial = torch.cat((planes[:, :23], planes[:, 28:29], planes[:, 77:117]), dim=1)
    scalars = torch.cat(
        (planes[:, 23:28, 0, 0], planes[:, 29:77, 0, 0], planes[:, 120:154, 0, 0]), dim=1
    )
    static_coords = planes[:1, 117:120].contiguous()
    return spatial, scalars, static_coords
