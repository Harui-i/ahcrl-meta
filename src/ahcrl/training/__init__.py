"""共通の学習実行基盤。"""

from .checkpoint import (
    FORMAT_VERSION,
    LoadedTrainingCheckpoint,
    TrainingProgress,
    load_initial_model,
    load_latest_training_checkpoint,
    save_training_checkpoint,
)
from .config import config_for_save, load_toml_config, resolve_config
from .entropy import (
    ENTROPY_CONFIG_DEFAULTS,
    ENTROPY_FLOAT_OPTIONAL_KEYS,
    ENTROPY_RESUME_OVERRIDE_KEYS,
    AdaptiveEntropyController,
    NormalizedEntropyAccumulator,
    build_entropy_controller,
    entropy_metrics,
    masked_normalized_entropy,
    mean_normalized_entropy,
    normalized_entropy,
)
from .evaluation import (
    EVALUATIONS_FILE_NAME,
    FixedSeedEvaluation,
    append_evaluation_record,
    build_evaluation_metrics,
    evaluate_fixed_seeds,
    write_visualizer_artifacts,
)
from .ewma import PolicyEWMA
from .metrics import (
    build_completed_episode_score_metrics,
    build_standard_ppo_metrics,
    calculate_explained_variance,
)
from .optimizer import (
    FP32MasterWeights,
    HybridModularOptimizer,
    OptimizerLike,
    build_optimizer,
    optimizer_metrics,
)
from .ppo import PolicySurrogateResult, PolicyUpdateMetrics, compute_gae, policy_surrogate
from .reward_scaling import RunningRewardScaler
from .rollout import RolloutBuffer, RolloutFieldSpec, numpy_dtype_to_torch
from .run import get_wandb_run_id, prepare_run_dir, update_run_state, write_config
from .seed_cursor import TrainingSeedCursor
from .trainer import (
    BEST_CHECKPOINT_NAME,
    DEFAULT_PPO_CONFIG,
    DEFAULT_RESUME_OVERRIDE_KEYS,
    load_init_weights,
    parse_ppo_args,
    run_ppo,
)
from .wandb import WandbConfig, finish_wandb, init_wandb

__all__ = [
    "AdaptiveEntropyController",
    "BEST_CHECKPOINT_NAME",
    "DEFAULT_PPO_CONFIG",
    "DEFAULT_RESUME_OVERRIDE_KEYS",
    "ENTROPY_CONFIG_DEFAULTS",
    "ENTROPY_FLOAT_OPTIONAL_KEYS",
    "ENTROPY_RESUME_OVERRIDE_KEYS",
    "FORMAT_VERSION",
    "EVALUATIONS_FILE_NAME",
    "FixedSeedEvaluation",
    "FP32MasterWeights",
    "HybridModularOptimizer",
    "LoadedTrainingCheckpoint",
    "NormalizedEntropyAccumulator",
    "OptimizerLike",
    "PolicyEWMA",
    "PolicySurrogateResult",
    "PolicyUpdateMetrics",
    "TrainingProgress",
    "TrainingSeedCursor",
    "WandbConfig",
    "append_evaluation_record",
    "build_completed_episode_score_metrics",
    "build_entropy_controller",
    "build_evaluation_metrics",
    "build_standard_ppo_metrics",
    "build_optimizer",
    "calculate_explained_variance",
    "compute_gae",
    "config_for_save",
    "entropy_metrics",
    "evaluate_fixed_seeds",
    "finish_wandb",
    "get_wandb_run_id",
    "init_wandb",
    "load_init_weights",
    "load_initial_model",
    "load_latest_training_checkpoint",
    "load_toml_config",
    "masked_normalized_entropy",
    "mean_normalized_entropy",
    "normalized_entropy",
    "numpy_dtype_to_torch",
    "optimizer_metrics",
    "parse_ppo_args",
    "policy_surrogate",
    "prepare_run_dir",
    "resolve_config",
    "RolloutBuffer",
    "RolloutFieldSpec",
    "run_ppo",
    "RunningRewardScaler",
    "save_training_checkpoint",
    "update_run_state",
    "write_config",
    "write_visualizer_artifacts",
]
