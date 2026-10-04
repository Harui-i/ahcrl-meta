"""Contest-specific completion metrics from official scores and outputs."""

from ahcrl.training import FixedSeedEvaluation


def completion_metrics(result: FixedSeedEvaluation) -> dict[str, float | int]:
    outputs = {seed: output for seed, _, output in result.seed_visualizer_data}
    remaining = []
    completed_operations = []
    for seed, score in result.seed_scores:
        if seed not in outputs:
            raise ValueError("completion metrics require visualizer outputs for every seed")
        operations = sum(bool(line.strip()) for line in outputs[seed].splitlines())
        penalty = score - operations
        if penalty < 0 or penalty % 100_000:
            raise ValueError("score and operation count disagree")
        remaining.append(penalty // 100_000)
        if penalty == 0:
            completed_operations.append(operations)
    if not remaining:
        raise ValueError("completion metrics require at least one seed")
    metrics: dict[str, float | int] = {
        "eval/unfinished_count": len(remaining) - len(completed_operations),
        "eval/completion_rate": len(completed_operations) / len(remaining),
        "eval/remaining_mean": sum(remaining) / len(remaining),
    }
    if completed_operations:
        metrics["eval/completed_operations_mean"] = sum(completed_operations) / len(
            completed_operations
        )
    return metrics
