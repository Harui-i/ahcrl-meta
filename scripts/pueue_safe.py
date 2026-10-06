#!/usr/bin/env python3
"""Local pueue wrapper: exclude secret env vars and redact JSON environment values."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

SECRET_NAME = re.compile(
    r"api.?key|token|secret|password|passwd|credential|cookie|authorization|private.?key|access.?key",
    re.IGNORECASE,
)


def sanitized_environment(environment: dict[str, str]) -> dict[str, str]:
    return {key: value for key, value in environment.items() if not SECRET_NAME.search(key)}


def redact_environments(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: {name: "<redacted>" for name in item}
            if key == "envs" and isinstance(item, dict)
            else redact_environments(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_environments(item) for item in value]
    return value


def is_json_read(args: list[str]) -> bool:
    # Skip global flags before identifying the subcommand. A task's own --json is irrelevant.
    index = 0
    while index < len(args):
        arg = args[index]
        if arg in ("-c", "--config", "-p", "--profile", "--color"):
            index += 2
        elif arg.startswith("-"):
            index += 1
        else:
            return arg in ("status", "log") and any(
                item == "--json"
                or (item.startswith("-") and not item.startswith("--") and "j" in item)
                for item in args[index + 1 :]
            )
    return False


def main() -> int:
    binary = Path.home() / ".cargo/bin/pueue"
    args = sys.argv[1:]
    environment = sanitized_environment(dict(os.environ))
    command = [str(binary), *args]
    if not is_json_read(args):
        os.execve(binary, command, environment)
    result = subprocess.run(command, env=environment, stdout=subprocess.PIPE, check=False)
    if result.returncode:
        # Never print unparsed JSON or captured raw output on failure.
        return result.returncode
    try:
        state = json.loads(result.stdout)
    except (ValueError, UnicodeDecodeError):
        print(
            "pueue: JSON output could not be safely parsed; raw output suppressed", file=sys.stderr
        )
        return 1
    print(json.dumps(redact_environments(state), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
