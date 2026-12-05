#!/usr/bin/env python3
"""本机 Armor 参数编辑器。"""

import argparse
import fcntl
import json
import math
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

from tuning_launch import STATE_ENV, config_revision, read_json, revision_path, write_bytes, write_json


ROOT = Path(__file__).resolve().parents[1]
WEB = Path(__file__).resolve().with_name("armor_tuner_web")
CHECKER = ROOT / "bin/check_robot_config"
EXECUTABLES = {
    "main": ROOT / "bin/unified_auto_aim",
    "armor": ROOT / "bin/armor_infer_process",
    "power_rune": ROOT / "bin/power_rune_infer_process",
}
STARTUP_TIMEOUT = 150
MAX_VERSION_NAME_LENGTH = 60
READ_ONLY = {"armor.inference.shm_key"}
INITIAL_COLOR = "mcu_telemetry.color.initial"

sys.path.insert(0, str(ROOT / "python"))
from path_resolver import resolve_machine_config_path


def armor_fields(config, path=("armor",)):
    for key, value in config.items():
        field = (*path, key)
        if isinstance(value, dict) and value and all(isinstance(key, str) for key in value):
            yield from armor_fields(value, field)
        else:
            yield ".".join(field), value


def tuner_fields(config):
    yield INITIAL_COLOR, config["mcu_telemetry"]["color"]["initial"]
    yield from armor_fields(config["armor"])


def valid_value(old, new):
    if type(old) is float:
        return type(new) in (float, int) and abs(new) <= sys.float_info.max
    if type(old) is list:
        return type(new) is list and all(
            type(value) in (int, bool, str) or type(value) is float and math.isfinite(value)
            for value in new
        )
    if type(old) is dict:
        return type(new) is dict and all(
            key.isascii() and key.isdecimal() and type(value) is int for key, value in new.items()
        )
    return type(old) is type(new) and type(new) in (bool, int, str)


class ArmorTuner:
    def __init__(self, base_config, launch_config, state_dir):
        self.base_config = base_config
        self.launch_config = launch_config
        self.state_dir = state_dir
        self.state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.file_lock = (self.state_dir / "editor.lock").open("w")
        fcntl.flock(self.file_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in ("revisions", "runs"):
            (self.state_dir / name).mkdir(mode=0o700, exist_ok=True)
        self.mutex = threading.Lock()
        self.process = None
        self.request = None
        self.confirmed = None
        self.history_file = self.state_dir / "history.json"
        self.history = read_json(self.history_file) if self.history_file.exists() else []
        self.version_names_file = self.state_dir / "version_names.json"
        self.version_names = read_json(self.version_names_file) if self.version_names_file.exists() else {}
        self.editor_revision = self.store(base_config.read_bytes())
        request_file = self.state_dir / "requested.json"
        if request_file.exists():
            saved = read_json(request_file)
            if saved.get("machine") == str(self.base_config):
                saved_path = revision_path(self.state_dir, saved["revision"])
                if config_revision(saved_path.read_bytes()) != saved["revision"]:
                    raise ValueError("上一次保存的配置版本内容不符")
                self.editor_revision = saved["revision"]
        self.watchdog_log = self.state_dir / "watchdog.log"

    def store(self, data):
        revision = config_revision(data)
        path = revision_path(self.state_dir, revision)
        if not path.exists():
            write_bytes(path, data)
            path.chmod(0o400)
        if config_revision(path.read_bytes()) != revision:
            raise ValueError("本地配置版本内容不符")
        return revision

    def read_config(self, revision):
        return yaml.safe_load(revision_path(self.state_dir, revision).read_bytes())

    def config(self):
        with self.mutex:
            config = self.read_config(self.editor_revision)
            fields = [{
                "key": key,
                "type": type(value).__name__,
                "value": value,
                "editable": key not in READ_ONLY,
            } for key, value in tuner_fields(config)]
            return {
                "machine": self.base_config.stem,
                "revision": self.editor_revision,
                "fields": fields,
                "status": self.status(),
            }

    def launch_receipts(self):
        launch_path = self.state_dir / "launch.json"
        if not launch_path.exists():
            return None, {}
        launch = read_json(launch_path)
        if launch["operation"] != self.request["operation"]:
            return None, {}

        ready = self.state_dir / "runs" / launch["ready_directory"]
        receipts = {}
        for role in self.request["roles"]:
            receipt = ready / role
            if not receipt.exists():
                continue
            raw_pid, _, data = receipt.read_bytes().partition(b"\n")
            if not raw_pid.isdigit() or config_revision(data) != self.request["revision"]:
                raise ValueError(f"{role} 报告的加载版本与保存版本不符")
            pid = int(raw_pid)
            try:
                executable = Path(f"/proc/{pid}/exe").resolve(strict=True)
            except FileNotFoundError:
                continue
            if executable == EXECUTABLES[role].resolve():
                receipts[role] = pid
        return launch, receipts

    def recent_history(self):
        return [dict(item, name=self.version_names.get(item["revision"], ""))
                for item in self.history[-6:][::-1]]

    def status(self):
        state = {"phase": "idle", "active": None, "pids": {}, "error": "",
                 "pending": None, "history": self.recent_history()}
        if self.request is None:
            return state

        state["pending"] = self.request["revision"]
        if self.process is None or self.process.poll() is not None:
            state.update(phase="failed", error="看门狗已退出。请查看最近启动错误。")
        else:
            try:
                launch, receipts = self.launch_receipts()
            except ValueError as error:
                state.update(phase="failed", error=str(error))
            else:
                if len(receipts) == len(self.request["roles"]):
                    revision = self.request["revision"]
                    state.update(phase="ready", active=revision, pids=receipts, pending=None)
                    if self.confirmed != self.request["operation"]:
                        self.confirmed = self.request["operation"]
                        self.history.append({"revision": revision, "time": time.time()})
                        write_json(self.history_file, self.history)
                        state["history"] = self.recent_history()
                elif time.monotonic() - self.wait_started(launch) > STARTUP_TIMEOUT:
                    state.update(phase="failed", error="等待新进程确认配置超时。")
                else:
                    state.update(phase="starting", pids=receipts)
        if state["phase"] == "failed" and self.watchdog_log.exists():
            with self.watchdog_log.open("rb") as stream:
                stream.seek(max(0, self.watchdog_log.stat().st_size - 4096))
                state["log"] = "\n".join(stream.read().decode("utf-8", errors="replace").splitlines()[-9:])
        return state

    def wait_started(self, launch):
        if self.confirmed == self.request["operation"] and launch is not None:
            return launch["started_at"]
        return self.request["started_at"]

    def assert_available(self, payload):
        if self.status()["phase"] == "starting":
            raise ValueError("上一次重启仍在进行")
        if payload.get("base_revision") != self.editor_revision:
            raise ValueError("当前编辑版本已变化，请刷新页面后重新编辑")

    def apply(self, payload):
        with self.mutex:
            self.assert_available(payload)
            config = self.read_config(self.editor_revision)
            fields = dict(tuner_fields(config))
            changes = payload.get("changes")
            if not isinstance(changes, dict):
                raise ValueError("改动列表格式无效")
            for field, value in changes.items():
                if field not in fields or field in READ_ONLY:
                    raise ValueError(f"字段不可编辑：{field}")
                if not valid_value(fields[field], value):
                    raise ValueError(f"字段类型或数值无效：{field}")
                parents = field.split(".")
                container = config
                for key in parents[:-1]:
                    container = container[key]
                if type(fields[field]) is float:
                    value = float(value)
                elif type(fields[field]) is dict:
                    value = {int(key): item for key, item in value.items()}
                container[parents[-1]] = value
            data = yaml.safe_dump(config, allow_unicode=True, sort_keys=False).encode("utf-8")
            revision = self.editor_revision if not changes else self.store(data)
            return self.restart(revision)

    def restore(self, payload):
        with self.mutex:
            self.assert_available(payload)
            revision = payload.get("revision")
            if not any(item["revision"] == revision for item in self.history):
                raise ValueError("请选择曾经成功加载的配置版本")
            return self.restart(revision)

    def rename_version(self, payload):
        with self.mutex:
            revision = payload.get("revision")
            if not any(item["revision"] == revision for item in self.history):
                raise ValueError("请选择版本记录中的配置")
            name = payload.get("name")
            if not isinstance(name, str):
                raise ValueError("版本名称必须是文本")
            name = name.strip()
            if len(name) > MAX_VERSION_NAME_LENGTH or (name and not name.isprintable()):
                raise ValueError("版本名称最多 60 个字符，请使用单行文本")
            names = self.version_names.copy()
            if name:
                names[revision] = name
            else:
                names.pop(revision, None)
            write_json(self.version_names_file, names)
            self.version_names = names
            return {"history": self.recent_history()}

    def restart(self, revision):
        candidate = revision_path(self.state_dir, revision)
        if config_revision(candidate.read_bytes()) != revision:
            raise ValueError("待校验配置与版本不符")
        for executable in (CHECKER, *EXECUTABLES.values()):
            if not os.access(executable, os.X_OK):
                raise ValueError(f"找不到可执行文件：{executable.name}")
        try:
            result = subprocess.run([CHECKER, candidate], capture_output=True, text=True, timeout=10)
        except subprocess.TimeoutExpired as error:
            raise ValueError("C++ 配置校验超时") from error
        if result.returncode:
            raise ValueError(result.stderr.strip() or "C++ 配置校验失败")

        config = self.read_config(revision)
        roles = ["main", "armor"]
        if not config["common"]["infer_process_lazy"]:
            roles.append("power_rune")
        self.request = {
            "revision": revision, "operation": secrets.token_hex(12),
            "started_at": time.monotonic(), "roles": roles, "machine": str(self.base_config),
        }
        write_json(self.state_dir / "requested.json", self.request)
        self.editor_revision = revision
        if self.process is None or self.process.poll() is not None:
            env = dict(os.environ, **{STATE_ENV: str(self.state_dir)})
            with self.watchdog_log.open("ab") as log:
                self.process = subprocess.Popen(
                    [sys.executable, ROOT / "auto_launch/watchdog.py", "--config", self.launch_config],
                    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env,
                )
        else:
            self.process.send_signal(signal.SIGHUP)
        return {"revision": revision, "status": self.status()}

    def close(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            self.process.wait()
        self.file_lock.close()


class Handler(BaseHTTPRequestHandler):
    def log_request(self, code="-", size="-"):
        if self.path != "/api/status" or code != HTTPStatus.OK:
            super().log_request(code, size)

    def send_data(self, status, content_type, data):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if status != HTTPStatus.NO_CONTENT:
            self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        if data:
            self.wfile.write(data)

    def send_json(self, status, data):
        self.send_data(status, "application/json", json.dumps(data, ensure_ascii=False).encode("utf-8"))

    def allowed_host(self):
        return self.headers.get("Host") == self.server.authority

    def do_GET(self):
        if not self.allowed_host():
            self.send_json(HTTPStatus.FORBIDDEN, {"error": "请使用本机地址"})
            return
        if self.path == "/api/config":
            self.send_json(HTTPStatus.OK, dict(self.server.tuner.config(), token=self.server.token))
        elif self.path == "/api/status":
            with self.server.tuner.mutex:
                status = self.server.tuner.status()
            self.send_json(HTTPStatus.OK, status)
        elif self.path == "/favicon.ico":
            self.send_data(HTTPStatus.NO_CONTENT, "image/x-icon", b"")
        else:
            assets = {
                "/": ("index.html", "text/html; charset=utf-8"),
                "/style.css": ("style.css", "text/css; charset=utf-8"),
                "/app.js": ("app.js", "text/javascript; charset=utf-8"),
            }
            asset = assets.get(self.path)
            if asset is None:
                self.send_json(HTTPStatus.NOT_FOUND, {"error": "页面不存在"})
            else:
                name, content_type = asset
                self.send_data(HTTPStatus.OK, content_type, (WEB / name).read_bytes())

    def do_POST(self):
        if (not self.allowed_host()
                or self.headers.get("Origin") != "http://" + self.server.authority
                or self.headers.get("X-Tuner-Token") != self.server.token):
            self.send_json(HTTPStatus.FORBIDDEN, {"error": "请求来源或会话无效"})
            return
        action = {
            "/api/apply": self.server.tuner.apply,
            "/api/restore": self.server.tuner.restore,
            "/api/rename-version": self.server.tuner.rename_version,
        }.get(self.path)
        if action is None:
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "操作不存在"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 65536 or self.headers.get_content_type() != "application/json":
                raise ValueError("请求格式有误")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("请求内容必须是对象")
            self.send_json(HTTPStatus.OK, action(payload))
        except (ValueError, OSError) as error:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--machine-config", type=Path, help="指定作为编辑基线的机型 YAML")
    parser.add_argument("--launch-config", type=Path, default=ROOT / "auto_launch/auto_launch.conf")
    parser.add_argument("--state-dir", type=Path, help="版本和启动记录目录，默认按机型独立保存")
    args = parser.parse_args()
    base = args.machine_config or Path(resolve_machine_config_path())
    state_dir = args.state_dir or ROOT / "build/armor-tuner" / base.stem
    tuner = ArmorTuner(base.resolve(strict=True), args.launch_config.resolve(strict=True), state_dir.resolve())

    def stop(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
            server.authority = f"127.0.0.1:{server.server_port}"
            server.token = secrets.token_urlsafe(24)
            server.tuner = tuner
            print(f"Armor 调参页  http://{server.authority}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        tuner.close()


if __name__ == "__main__":
    main()
