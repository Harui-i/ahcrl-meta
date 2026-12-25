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
from .reward_scaling import RunningRewardScaler
from .rollout import RolloutBuffer, RolloutFieldSpec
from .run import get_wandb_run_id, prepare_run_dir, update_run_state, write_config
from .seed_cursor import TrainingSeedCursor
from .wandb import WandbConfig, finish_wandb, init_wandb

__all__ = [
    "AdaptiveEntropyController",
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
    "config_for_save",
    "entropy_metrics",
    "evaluate_fixed_seeds",
    "finish_wandb",
    "get_wandb_run_id",
    "init_wandb",
    "load_initial_model",
    "load_latest_training_checkpoint",
    "load_toml_config",
    "masked_normalized_entropy",
    "mean_normalized_entropy",
    "normalized_entropy",
    "optimizer_metrics",
    "prepare_run_dir",
    "resolve_config",
    "RolloutBuffer",
    "RolloutFieldSpec",
    "RunningRewardScaler",
    "save_training_checkpoint",
    "update_run_state",
    "write_config",
    "write_visualizer_artifacts",
]
