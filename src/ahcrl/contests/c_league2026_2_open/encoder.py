"""C-League A の固定shape観測定義。"""

BOARD_SIZE = 30
ACTION_COUNT = 4 * BOARD_SIZE + 1
ACTION_FEATURE_COUNT = 3

OBSERVATION_KEYS = ("target", "occupied", "action_mask")
