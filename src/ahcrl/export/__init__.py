"""Generic TorchScript / Q4 submission export and verification utilities."""

from ahcrl.export.parity import ParityResult, check_score_parity
from ahcrl.export.preflight import PreflightReport, run_preflight
from ahcrl.export.torchscript import (
    ATCODER_SOURCE_LIMIT_BYTES,
    BASE91_ALPHABET,
    CPP_RUNTIME_SNIPPET,
    Q4_GROUP_SIZE,
    Q4_MAGIC,
    Q4_MIN_VALUES,
    base91_encode,
    c_string_chunks,
    dequantize_q4_tensor,
    export_q4_torchscript,
    export_torchscript,
    find_latest_checkpoint,
    load_policy_from_checkpoint,
    pack_q4_tensor,
    quantize_policy_q4,
    render_submission,
)

__all__ = [
    "ATCODER_SOURCE_LIMIT_BYTES",
    "BASE91_ALPHABET",
    "CPP_RUNTIME_SNIPPET",
    "ParityResult",
    "PreflightReport",
    "Q4_GROUP_SIZE",
    "Q4_MAGIC",
    "Q4_MIN_VALUES",
    "base91_encode",
    "c_string_chunks",
    "check_score_parity",
    "dequantize_q4_tensor",
    "export_q4_torchscript",
    "export_torchscript",
    "find_latest_checkpoint",
    "load_policy_from_checkpoint",
    "pack_q4_tensor",
    "quantize_policy_q4",
    "render_submission",
    "run_preflight",
]
