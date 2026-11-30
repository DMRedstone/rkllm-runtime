"""supervisor：worker 子进程生命周期 + 帧客户端（改造设计 §6.1，DoD：
kill -9 worker 后 HTTP 存活并在飞请求 503，120 s 内恢复）。

- 启动：spawn `python -m rkllm.worker.main --engine ...`，等 ready 帧；
- 崩溃：检测到连接断 → 状态 error → 在飞请求拿到 503；指数退避重启
  （restart_backoff_s 起，封顶 restart_backoff_max_s），每小时超过
  restart_max_per_hour 次停止自愈；
- engine=fake 时同样走子进程（与生产同一条帧协议路径，测试更有意义）；
- Windows 无 AF_UNIX：transport 参数化（板端 unix，开发/测试 tcp）。
"""

from __future__ import annotations

import collections
import logging
import os
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Iterator

from ..worker.frames import (OP_ABORT, OP_END, OP_ERROR, OP_HEARTBEAT,
                             OP_READY, OP_RUN, OP_TOKEN, PROTOCOL_VERSION,
                             FrameError, normalize_images, read_frame,
                             write_frame)

SRC_DIR = str(Path(__file__).resolve().parents[2])
log = logging.getLogger("rkllm.server.supervisor")


class WorkerDown(Exception):
    """worker 不可用（崩溃 / 加载中）：调用方应回 503 + Retry-After。"""


class RequestFailed(WorkerDown):
    """单次请求失败（op:"error" 帧 / 请求超时），worker 进程本身仍然健康。

    必须与 WorkerDown 区分：execute() 只在连接失效时重启 worker。把请求级
    错误也当连接死亡，代价是一次 rkllm_run -1 就触发 14 s 模型重载，还烧掉
    restart_max_per_hour 配额（2026-10-22 审计 P1-2）。
    """


class RequestAborted(WorkerDown):
    """本请求被 abort 打断（worker 的 `op:"end"` 帧带 `aborted: true`）。

    F-3（2026-10-27 审核 P1）：此前 `WorkerClient.run` 收到 aborted end 帧时
    与正常结束一样直接 return——被 `/v1/reset` 或别的请求误杀（P1-1）的响应
    会伪装成 HTTP 200 + `finish_reason="stop"` 的"完整答案"。现在显式抛本
    异常：路由的 `except WorkerDown` / 流式错误帧能区分"被打断"与"正常结束"。
    继承 WorkerDown 以沿用既有 503 + Retry-After 契约，且不触发 worker 重启。
    """


class WorkerClient:
    """与单个 worker 连接的帧客户端：run 请求逐 token 产出。"""

    def __init__(self, conn):
        self.conn = conn
        self._rfile = conn.makefile("rb")
        self._wfile = conn.makefile("wb")
        self._write_lock = threading.Lock()
        # 心跳：仅在本次 run 进行期间要求 worker 上报（空闲时没有读者，
        # worker 也不会发帧，避免 socket 缓冲区堆积）。
        self.active = False
        self.last_heartbeat = time.monotonic()
        # F-3：最近一次 run 的请求 id。abort 帧带上它，供 worker 侧按 id
        # 匹配（worker/main.py 的匹配属另一人的心跳/取消改造范围，本侧先按
        # 协议带字段；worker 当前忽略未知字段，向后兼容）。
        # 不随 run 结束清空：abort 可能发生在"生成器已关闭、worker 仍在算"
        # 的窗口（背压截断/断连），此时仍需要把 abort 发给最后一个 run。
        self._run_id: str | None = None

    def run(self, prompt: str, *, role: str = "user",
            enable_thinking: bool = False, max_new_tokens: int | None = None,
            sampling: dict | None = None, cache_hint: bool = True,
            request_timeout_s: int = 900, lora: str | None = None,
            images: list[str] | None = None) -> Iterator[str]:
        req_id = uuid.uuid4().hex[:10]
        self._run_id = req_id
        self.active = True
        self.last_heartbeat = time.monotonic()
        # 多模态（A5）：run 帧只带图片**路径**（embedding 在 worker 内产生，
        # 不穿帧）；normalize_images 校验数量/长度，超限在写帧前就抛
        # FrameError，避免把畸形请求发给 worker。
        image_paths = normalize_images(images)
        params = {"role": role,
                  "enable_thinking": enable_thinking,
                  "max_new_tokens": max_new_tokens,
                  "sampling": sampling,
                  "cache_hint": cache_hint,
                  "lora": lora}
        if image_paths:
            params["images"] = image_paths
        try:
            try:
                with self._write_lock:
                    write_frame(self._wfile, {"op": OP_RUN, "id": req_id,
                                              "prompt": prompt,
                                              "params": params})
            except OSError as exc:
                # worker 被 kill -9 后第一次写帧是 BrokenPipeError，不是 EOF：
                # 不转成 WorkerDown 的话，自愈逻辑不会触发，路由层还会把它当 500。
                raise WorkerDown("worker write failed: %s" % exc)
            deadline = time.monotonic() + request_timeout_s
            while True:
                if time.monotonic() > deadline:
                    self.abort()
                    raise RequestFailed("request timeout")
                try:
                    frame = read_frame(self._rfile)
                except (FrameError, OSError) as exc:
                    raise WorkerDown("worker connection lost: %s" % exc)
                if not frame:
                    raise WorkerDown("worker closed connection")
                op = frame.get("op")
                fid = frame.get("id")
                # P1-9：单 socket FIFO 上可能残留上一请求的帧；只处理本请求的帧，
                # 否则会把残留 end 当成当前请求完成而立即返回空响应。
                if fid is not None and fid != req_id:
                    continue
                if op == OP_HEARTBEAT:
                    self.last_heartbeat = time.monotonic()
                    continue
                if op == OP_TOKEN:
                    yield frame["text"]
                elif op == OP_END:
                    # F-3：aborted end 帧不能当正常结束（此前伪装 200+stop）。
                    if frame.get("aborted"):
                        raise RequestAborted(
                            "inference aborted before completion "
                            "(cancelled or reset)")
                    # end 帧带 perf（prefill/generate tokens）——此前直接 return
                    # 把它丢了，usage 的 exact counts 从未生效（永远估算值），
                    # finish_reason 的 length 判定也没有依据。作为管线元数据
                    # dict 产出（与 tool_calls/parse_error 同一条路）。
                    perf = frame.get("perf")
                    if perf:
                        yield {"perf": perf}
                    return
                elif op == OP_ERROR:
                    # worker 明确报告本次请求失败：进程活着，绝不走重启路径
                    raise RequestFailed(frame.get("message", "worker error"))
        finally:
            self.active = False

    def abort(self, run_id: str | None = None) -> bool:
        """给 worker 发 abort；`run_id` 给定时只作用于该请求。

        P2.2：worker 侧已按 id 匹配；本侧对**非当前 run** 的迟到 abort 直接
        不发帧（返回 False），不把旧请求的取消打到下一条在飞请求上。
        """
        if run_id is not None and run_id != self._run_id:
            return False
        target = run_id if run_id is not None else self._run_id
        frame: dict = {"op": OP_ABORT}
        if target:
            frame["id"] = target
        with self._write_lock:
            try:
                write_frame(self._wfile, frame)
            except OSError:
                return False
        return True

    def close(self) -> None:
        try:
            self.conn.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self.conn.close()
        except OSError:
            pass


class Supervisor:
    def __init__(self, worker_args: list[str], *, transport: str = "auto",
                 load_timeout_s: int = 300, restart_backoff_s: int = 5,
                 restart_backoff_max_s: int = 120, restart_max_per_hour: int = 3,
                 health_interval_s: int = 10, request_timeout_s: int = 900,
                 heartbeat_timeout_s: int = 20):
        self.worker_args = worker_args
        self.transport = transport        # auto | unix | tcp
        self.load_timeout_s = load_timeout_s
        # P1-10：推理期 socket 读超时与加载超时解耦（加载 300s，请求 900s）
        self.request_timeout_s = request_timeout_s
        self.backoff_s = restart_backoff_s
        self.backoff_max_s = restart_backoff_max_s
        self.restart_max_per_hour = restart_max_per_hour
        self.health_interval_s = health_interval_s
        self.heartbeat_timeout_s = heartbeat_timeout_s
        self._health_stop = threading.Event()
        self.state = "loading"            # loading / ready / error / stopped
        self.restarts: list[float] = []
        self.metrics = {"worker_restarts_total": 0,
                        "worker_heartbeat_timeouts_total": 0}
        self._proc: subprocess.Popen | None = None
        self._client: WorkerClient | None = None
        self._lock = threading.Lock()
        self._current_backoff = self.backoff_s
        # P2.2 自愈：健康线程不再只是把 state 置 error 等下一个请求，而是主动
        # 拉起后台重启线程；`_recovering` 让请求路径知道「已有恢复在跑」，
        # 等它而不是再 spawn 一次；`_restart_guard` 串行化所有重启入口。
        self._recovering = threading.Event()
        self._restart_guard = threading.Lock()
        self._recover_thread: threading.Thread | None = None
        # D10：worker 在 ready 帧里报回真正 dlopen 的库指纹（server 不重复加载）
        self.lib_fingerprint: dict | None = None
        # 多模态（A5/A6）：worker 加载视觉编码器后报回探测尺寸
        # （n_image_tokens/embed_size/model_width/height），供 /v1/capabilities
        # 与 /health 暴露；未配置视觉模型时为 None。
        self.vision_info: dict | None = None

    # -- 状态 ---------------------------------------------------------------

    def is_ready(self) -> bool:
        return self.state == "ready"

    # -- 子进程管理 -----------------------------------------------------------

    def _make_address(self) -> tuple[str, bool]:
        if self.transport == "unix" or (
                self.transport == "auto" and hasattr(socket, "AF_UNIX")):
            path = "/tmp/rkllm-worker-%d.sock" % id(self)
            return path, False
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        addr = "127.0.0.1:%d" % srv.getsockname()[1]
        srv.close()
        return addr, True

    def _spawn(self) -> None:
        """启动 worker 子进程；失败路径统一回收，不留占 NPU 的孤儿（P2-2）。

        此前加载超时/ready 帧失败直接 raise，`_proc` 仍存活：`serve` 退出后
        systemd 重试会一轮轮累积正在加载/已占 NPU 的 worker。
        """
        try:
            self._spawn_worker()
        except WorkerDown:
            self._kill_proc()
            self._client = None
            raise

    def _spawn_worker(self) -> None:
        address, tcp = self._make_address()
        cmd = [sys.executable, "-m", "rkllm.worker.main",
               "--address", address, "--engine"] + self.worker_args
        if tcp:
            cmd.insert(cmd.index("--address") + 2, "--tcp")
        self._proc = subprocess.Popen(cmd, cwd=SRC_DIR,
                                      stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE,
                                      # 禁止 worker 在包目录写 __pycache__：
                                      # 字节码不在 dpkg 清单里，卸载会留残留
                                      env=dict(os.environ,
                                               PYTHONDONTWRITEBYTECODE="1"))
        # stdout/stderr 都只承载 librkllmrt 的 C 库日志，起排水线程持续排空：
        # 管道缓冲仅 64KB，没人读的话 worker 会卡死在日志 write 上。
        # ready 帧不再走 stdout——真机首测中 C 库日志把 stdout 帧流污染，
        # 帧头被解析成 1.2 GB 的假长度后 supervisor 永久阻塞（FakeEngine
        # 日志少，pytest 全绿测不到）。ready 改走 UDS 连接本身，见下。
        self._drain("stdout")
        self._drain("stderr")
        # 轮询 connect worker 的 socket：连接成功即模型加载完成（worker 在
        # bind+listen 之后、accept 首连接时发 ready）。
        deadline = time.monotonic() + self.load_timeout_s
        conn = None
        while conn is None:
            if self._proc.poll() is not None:
                raise WorkerDown("worker exited during load: %s"
                                 % self._stderr_tail(4000))
            if time.monotonic() > deadline:
                raise WorkerDown("worker not ready within %ss"
                                 % self.load_timeout_s)
            try:
                if tcp:
                    host, _, port = address.rpartition(":")
                    conn = socket.create_connection((host, int(port)),
                                                    timeout=5)
                else:
                    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    conn.settimeout(5)
                    conn.connect(address)
            except OSError:
                if conn is not None:
                    conn.close()
                    conn = None
                time.sleep(0.5)
        conn.settimeout(self.load_timeout_s)
        self._client = WorkerClient(conn)
        # ready 帧从 UDS 连接收：read_frame 自带帧长上限校验，C 库日志再也无法
        # 伪装成协议帧。
        try:
            ready = read_frame(self._client._rfile)
        except (FrameError, OSError, ValueError) as exc:
            # P2：就绪帧失败路径必须关闭连接，否则 fd 泄漏、重试时放大
            self._client.close()
            self._client = None
            raise WorkerDown("worker ready frame failed: %s" % exc)
        if ready.get("op") != OP_READY:
            self._client.close()
            self._client = None
            raise WorkerDown("worker sent %r instead of ready" % ready)
        # A-8：帧协议版本必须一致（灰度/回滚时 worker 与 server 可能错配）。
        # 缺字段视为旧 worker，按兼容放行。
        worker_proto = ready.get("v")
        if worker_proto is not None and worker_proto != PROTOCOL_VERSION:
            self._client.close()
            self._client = None
            raise WorkerDown("worker frame protocol v%s != server v%s"
                             % (worker_proto, PROTOCOL_VERSION))
        if ready.get("lib_sha256"):
            self.lib_fingerprint = {
                "sha256": ready.get("lib_sha256"),
                "size": ready.get("lib_size"),
                "path": ready.get("lib_path"),
            }
        self.vision_info = ready.get("vision") or None
        self.state = "ready"
        # P1-10：加载完成，把读超时从 load_timeout 提升到请求超时，避免长 prefill
        # （>300s 但 <900s 的合法请求）被误判 WorkerDown 而触发重启 + 503。
        conn.settimeout(self.request_timeout_s)

    def _drain(self, which: str) -> None:
        """后台线程持续排空 worker 的 stdout/stderr（C 库日志），防管道死锁。

        stderr 尾部片段存内存，WorkerDown 时作为诊断输出；stdout 的 C 库日志
        无协议价值，读后直接丢弃。"""
        if which == "stderr":
            self._stderr_tail_buf = collections.deque(maxlen=32)   # ~8KB 尾部
        proc = self._proc
        stream = proc.stdout if which == "stdout" else proc.stderr

        def _pump():
            try:
                for raw in iter(lambda: stream.read(256), b""):
                    if which == "stderr":
                        self._stderr_tail_buf.append(
                            raw.decode("utf-8", "replace"))
            except (ValueError, OSError):
                pass   # 进程退出 / 管道关闭：正常结束

        threading.Thread(target=_pump, daemon=True,
                         name="rkllm-worker-%s-drain" % which).start()

    def _stderr_tail(self, limit: int = 4000) -> str:
        """WorkerDown 时替代原来的 stderr.read()（那个会再次死锁）。"""
        return "".join(getattr(self, "_stderr_tail_buf", []))[-limit:]

    def _kill_proc(self, *, grace_s: float = 10) -> None:
        """terminate → wait → kill → wait 回收子进程（幂等；restart/shutdown/
        加载失败共用）。P1-8：terminate 后必须 wait，否则旧 worker 在 C 调用里
        会与新 worker 并存争抢 NPU，且进程变僵尸。"""
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.poll() is not None:
                return
            proc.terminate()
            try:
                proc.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        except OSError:
            pass

    def _heartbeat_expired(self, now: float | None = None) -> bool:
        """推理中超过 heartbeat_timeout_s 没有心跳 → 认为 NPU 卡死。"""
        client = self._client
        if not (self.state == "ready" and client is not None
                and getattr(client, "active", False)):
            return False
        now = time.monotonic() if now is None else now
        return (now - getattr(client, "last_heartbeat", now)
                > self.heartbeat_timeout_s)

    def _start_health(self) -> None:
        """P2：健康监测线程——消费 health_interval_s / _health_stop。

        定期检查 worker 进程是否已死；发现后置 state=error，让下一次请求触发
        自愈重启。另检查推理期心跳：C 调用卡死时进程仍活着（poll 为 None），
        只能靠心跳缺失判定；发现后杀掉 worker 释放 NPU，下一次请求自动重启。
        """
        if getattr(self, "_health_thread", None) is not None:
            return

        def _loop() -> None:
            while not self._health_stop.wait(max(1, self.health_interval_s)):
                try:
                    proc = self._proc
                    if (self.state == "ready" and proc is not None
                            and proc.poll() is not None):
                        # P2.2：进程已死不再只是置 error 等请求——主动后台重启，
                        # 让下一个请求通常直接命中已恢复的 worker，而不是自己
                        # 同步等一次完整模型加载（最长 load_timeout）。
                        self.state = "error"
                        self._start_background_recovery()
                        continue
                    if self.state == "error" and not self._recovering.is_set():
                        self._start_background_recovery()
                        continue
                    if self._heartbeat_expired():
                        self.metrics["worker_heartbeat_timeouts_total"] += 1
                        log.error("worker heartbeat timeout after %ss "
                                  "(inference stuck); killing worker",
                                  self.heartbeat_timeout_s)
                        self.state = "error"
                        if proc is not None and proc.poll() is None:
                            proc.kill()
                            try:
                                proc.wait(timeout=5)
                            except subprocess.TimeoutExpired:
                                pass
                        if self._client is not None:
                            self._client.close()
                            self._client = None
                        self._start_background_recovery()
                except Exception as exc:
                    # M-6：心跳循环内的次级失败不能静默——留日志并计数，
                    # 让「NPU 卡死但杀进程失败」与「一切正常」可区分。
                    log.warning("health loop error: %r", exc)
                    self.metrics["health_loop_errors_total"] = \
                        self.metrics.get("health_loop_errors_total", 0) + 1

        self._health_thread = threading.Thread(
            target=_loop, daemon=True, name="rkllm-health")
        self._health_thread.start()

    def start(self) -> None:
        with self._lock:
            try:
                self._spawn()
            except WorkerDown:
                self.state = "error"
                raise
            self._start_health()

    def restart(self) -> None:
        """指数退避重启；所有重启入口（请求路径/健康线程/显式调用）串行化。"""
        with self._restart_guard:
            self._recovering.set()
            try:
                self._restart_locked()
            finally:
                self._recovering.clear()

    def _start_background_recovery(self) -> None:
        """健康线程用：非阻塞拉起后台重启线程（已有恢复在跑则跳过）。

        P2.2：崩溃恢复从「等下一个请求同步重载」改成「健康线程主动后台重启」，
        下一个请求通常直接命中已恢复的 worker，而不是自己等一次完整
        `load_timeout`；若请求恰好撞上恢复，`_client_for_request` 等它完成。
        """
        if self._recovering.is_set():
            return
        now = time.monotonic()
        # 配额用尽时保持 error，避免每个 health tick 都拉一个注定失败的线程；
        # 过了一小时窗口后自然恢复重试。
        if len([t for t in self.restarts if now - t < 3600]) >= \
                self.restart_max_per_hour:
            return
        if not self._restart_guard.acquire(blocking=False):
            return

        def _run() -> None:
            self._recovering.set()
            try:
                self._restart_locked()
            except WorkerDown as exc:
                log.error("后台 worker 恢复失败：%s", exc)
                self.state = "error"
            finally:
                self._recovering.clear()
                self._restart_guard.release()

        self._recover_thread = threading.Thread(
            target=_run, daemon=True, name="rkllm-recover")
        self._recover_thread.start()

    def _restart_locked(self) -> None:
        """真正重启（调用方须持有 `_restart_guard` 且已置 `_recovering`）。"""
        if self._health_stop.is_set():      # 已 shutdown：后台恢复不得再拉起 worker
            self.state = "stopped"
            raise WorkerDown("supervisor is shutting down")
        now = time.monotonic()
        self.restarts = [t for t in self.restarts if now - t < 3600]
        # 另一个入口刚恢复成功：不要重复 spawn（会白杀健康 worker 再等一次加载）。
        if (self.state == "ready" and self._proc is not None
                and self._proc.poll() is None and self._client is not None):
            return
        if len(self.restarts) >= self.restart_max_per_hour:
            self.state = "error"
            raise WorkerDown("restart limit reached (%d/h)" % self.restart_max_per_hour)
        self.metrics["worker_restarts_total"] += 1
        self.state = "loading"
        if self._client:
            self._client.close()
            self._client = None
        self._kill_proc()
        delay = self._current_backoff
        self._current_backoff = min(self._current_backoff * 2, self.backoff_max_s)
        time.sleep(delay)
        if self._health_stop.is_set():      # 退避期间被 shutdown：不得再 spawn
            self.state = "stopped"
            raise WorkerDown("supervisor is shutting down")
        try:
            with self._lock:
                self._spawn()
        except WorkerDown:
            self.state = "error"
            raise
        if self._health_stop.is_set():      # spawn 期间被 shutdown：回收新 worker
            self._kill_proc()
            self._client = None
            self.state = "stopped"
            raise WorkerDown("supervisor is shutting down")
        self.restarts.append(time.monotonic())
        # 恢复成功后退避复位（审计：此前成功恢复不退避，短时间再崩首次等待会
        # 继承已翻倍的值）。
        self._current_backoff = self.backoff_s

    def _wait_recovery(self) -> None:
        """等后台恢复结束（有上限）；超时则视为恢复失败。"""
        deadline = (time.monotonic() + self.load_timeout_s
                    + self.backoff_max_s + 30)
        while self._recovering.is_set() and time.monotonic() < deadline:
            time.sleep(0.05)

    def _client_for_request(self):
        """请求路径取可用 client：健康线程正在恢复时等它，避免重复加载。"""
        if self._recovering.is_set():
            self._wait_recovery()
            client = self._client
            if client is not None and self.state == "ready":
                return client
            raise WorkerDown("worker recovery failed or timed out")
        self.restart()
        client = self._client
        if client is None or self.state != "ready":
            raise WorkerDown("worker not ready after restart")
        return client

    def execute(self, prompt: str, *, request_timeout_s: int | None = None,
                **kwargs) -> Iterator[str]:
        """带自愈的执行入口：连接失效时重启一次再抛（由路由转 503）。

        kwargs 原样透传（role / enable_thinking / max_new_tokens / sampling /
        lora / images）——采样参数与图片路径由 Pipeline 合成后经这里下发到
        worker（多模态 A5：images 是本地图片路径列表）。

        P2.2：`request_timeout_s`（= `queue.request_timeout_s`）此前只进了
        `WorkerClient.run` 的逐帧 deadline，socket 读超时仍是构造时的默认
        900s——配置更小值时「卡死请求」仍要等 900s 才被 WorkerDown。这里把
        每请求超时同步落到 supervisor 与连接读超时上。
        """
        client = self._client
        if client is None or self.state != "ready":
            client = self._client_for_request()
        timeout = int(request_timeout_s or self.request_timeout_s or 900)
        if timeout != self.request_timeout_s:
            self.request_timeout_s = timeout
        conn = getattr(client, "conn", None)
        if conn is not None:
            try:
                conn.settimeout(timeout)
            except OSError:
                pass
        kwargs["request_timeout_s"] = timeout
        try:
            yield from client.run(prompt, **kwargs)
        except (RequestFailed, RequestAborted):
            # 请求级失败/被打断：worker 本身健康，绝不走重启路径
            # （RequestAborted 继承 WorkerDown，必须在这里先拦下）。
            raise
        except WorkerDown:
            if self._health_stop.is_set():      # 已 shutdown：不要重启/覆盖 stopped
                raise
            self.state = "loading"
            try:
                if self._recovering.is_set():
                    # 健康线程已在后台重载：等它，不重复 spawn
                    self._wait_recovery()
                    if self.state != "ready":
                        raise WorkerDown("worker recovery failed")
                else:
                    self.restart()
            except WorkerDown:
                self.state = "error"
            raise

    def abort(self, run_id: str | None = None) -> None:
        if self._client:
            self._client.abort(run_id)

    def shutdown(self) -> None:
        self._health_stop.set()
        self.state = "stopped"
        if self._client:
            self._client.close()
            self._client = None
        self._kill_proc()


class LocalSupervisor:
    """`engine.mode=in_process`：进程内推理（S1 回滚开关 / 排障用）。

    与 Supervisor 同接口，但**不隔离崩溃**——NPU/库段错误会带走整个 HTTP
    进程。设计把 in_process 定位为回滚与排障通道，生产默认仍是 subprocess：

      engine.mode = "subprocess"（默认，崩溃隔离）
      engine.mode = "in_process"（回滚：省掉 IPC，换掉隔离性）

    abort() 从非推理线程调用 rkllm_abort，与 worker 内部的做法一致。
    """

    def __init__(self, engine, *, load_timeout_s: int = 300):
        self.engine = engine
        self.load_timeout_s = load_timeout_s
        # P1-12：与 Supervisor 接口对齐，避免 shutdown() 引用不存在的属性而
        # 在 engine.destroy() 之前 AttributeError 崩溃。
        self._health_stop = threading.Event()
        self.state = "ready"          # 引擎在构造时就已加载完成
        self.metrics = {"worker_restarts_total": 0}
        self.lib_fingerprint = getattr(engine, "lib_fingerprint", None)
        # 多模态：进程内模式的视觉探测信息直接问引擎（子进程模式走 ready 帧）
        self.vision_info = (engine.vision_info()
                            if hasattr(engine, "vision_info") else None)

    def is_ready(self) -> bool:
        return self.state == "ready"

    def start(self) -> None:
        self.state = "ready"

    def restart(self) -> None:        # 语义对齐：进程内无子进程可重启
        raise WorkerDown("in_process mode has no worker to restart")

    def execute(self, prompt: str, *, role: str = "user",
                enable_thinking: bool = False,
                max_new_tokens: int | None = None,
                sampling: dict | None = None,
                cache_hint: bool = True,
                request_timeout_s: int = 900,
                lora: str | None = None,
                images: list[str] | None = None) -> Iterator[str]:
        """与 `Supervisor.execute` 同语义：超过 `request_timeout_s` 中止推理。

        P2：此前该参数被完全忽略（进程内模式没有 socket 超时），长 prefill
        在 in_process 模式下没有任何上限。这里用定时器调 `abort()` 对齐
        supervisor 的「请求超时 → 打断推理」行为。
        """
        if self.state != "ready":
            raise WorkerDown("engine not ready")
        timer = None
        if request_timeout_s and request_timeout_s > 0:
            def _expire() -> None:
                # 从定时器线程打断：等价于 subprocess 模式的读超时
                try:
                    self.engine.abort()
                except Exception as exc:
                    log.warning("engine.abort failed (timeout timer): %r", exc)
            timer = threading.Timer(request_timeout_s, _expire)
            timer.daemon = True
            timer.start()
        try:
            yield from self.engine.stream(
                prompt, role=role, enable_thinking=enable_thinking,
                sampling=sampling, max_new_tokens=max_new_tokens,
                cache_hint=cache_hint, lora=lora, images=images)
            # 对齐 worker 的 end 帧：产出 perf 元数据（usage exact counts 与
            # finish_reason 的 length 判定的依据）。此前进程内模式没有这段，
            # 与 subprocess 路径行为不一致。
            perf = self.engine.last_perf()
            if perf:
                yield {"perf": {"prefill_tokens": perf[0],
                                "generate_tokens": perf[1]}}
        except WorkerDown:
            raise
        except Exception as exc:      # 与 worker 路径的错误语义对齐：结构 503；
            # 引擎进程仍在，按请求级失败处理，不把 supervisor 打进 error
            raise RequestFailed("engine failure: %s" % exc)
        finally:
            if timer is not None:
                timer.cancel()

    def abort(self) -> None:
        try:
            self.engine.abort()
        except Exception as exc:
            log.warning("engine.abort failed (cancel): %r", exc)

    def shutdown(self) -> None:
        self._health_stop.set()
        self.state = "stopped"
        try:
            self.engine.destroy()
        except Exception:
            pass

