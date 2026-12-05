import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path


STATE_ENV = "UAP_ARMOR_TUNER_STATE"


def config_revision(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_bytes(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as pending:
        try:
            pending.write(data)
            pending.flush()
            os.fsync(pending.fileno())
            os.replace(pending.name, path)
        finally:
            Path(pending.name).unlink(missing_ok=True)


def write_json(path, data):
    write_bytes(path, json.dumps(data, ensure_ascii=False).encode("utf-8"))


def revision_path(state_dir, revision):
    if not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{64}", revision):
        raise ValueError("配置版本无效")
    return state_dir / "revisions" / f"{revision}.yaml"


def prepare_child_environment(environment):
    if STATE_ENV not in environment:
        return environment

    state_dir = Path(environment.pop(STATE_ENV))
    request = read_json(state_dir / "requested.json")
    config = revision_path(state_dir, request["revision"])
    if config_revision(config.read_bytes()) != request["revision"]:
        raise ValueError("待启动的配置文件内容与版本不符")

    ready_dir = Path(tempfile.mkdtemp(prefix="launch-", dir=state_dir / "runs"))
    write_json(state_dir / "launch.json", {
        "operation": request["operation"],
        "revision": request["revision"],
        "ready_directory": ready_dir.name,
        "started_at": time.monotonic(),
    })
    environment["UAP_TUNING_CONFIG"] = str(config)
    environment["UAP_TUNING_READY_DIR"] = str(ready_dir)
    return environment
