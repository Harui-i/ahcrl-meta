from scripts.pueue_safe import is_json_read, redact_environments, sanitized_environment


def test_secret_environment_is_removed_without_losing_runtime_settings() -> None:
    env = {
        "HOME": "/home/test",
        "PATH": "/bin",
        "CUDA_VISIBLE_DEVICES": "0",
        "OMP_NUM_THREADS": "4",
        "PYTHONPATH": "src",
        "SSH_AUTH_SOCK": "/tmp/socket",
        "PIXIE_OPENAI_API_KEY": "sensitive",
        "YUKICODER_TOKEN": "sensitive",
        "AWS_SECRET_ACCESS_KEY": "sensitive",
        "database_password": "sensitive",
    }
    clean = sanitized_environment(env)
    assert clean == {key: value for key, value in env.items() if value != "sensitive"}


def test_nested_task_environment_is_redacted_but_task_state_is_preserved() -> None:
    state = {
        "tasks": {
            "1": {
                "envs": {"HOME": "/home/test", "TOKEN": "sensitive"},
                "status": "Running",
                "output": "normal log",
            }
        },
        "groups": [],
    }
    redacted = redact_environments(state)
    assert redacted["tasks"]["1"]["envs"] == {"HOME": "<redacted>", "TOKEN": "<redacted>"}
    assert redacted["tasks"]["1"]["status"] == "Running"
    assert redacted["tasks"]["1"]["output"] == "normal log"
    assert state["tasks"]["1"]["envs"]["TOKEN"] == "sensitive"


def test_json_detection_preserves_add_commands_and_global_options() -> None:
    assert is_json_read(["status", "--json"])
    assert is_json_read(["-c", "settings.yml", "log", "-j", "42"])
    assert is_json_read(["--profile=remote", "status", "-j"])
    assert not is_json_read(["add", "example", "--json"])
    assert not is_json_read(["status"])
