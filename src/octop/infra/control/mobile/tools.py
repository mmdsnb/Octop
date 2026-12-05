"""Built-in LangChain tool for Remote Android automation (backed by ``mobilecli``)."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import shlex
import shutil
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

from langchain_core.tools import StructuredTool
from langgraph.config import get_config
from pydantic import Field

from octop.config import OctopConfig
from octop.i18n import tr
from octop.infra.control.mobile.adb import find_adb, list_devices
from octop.infra.control.mobile.setup import mobile_status
from octop.infra.users.permissions import user_has_permission
from octop.infra.utils.ulid import new_short_id

MOBILE_USE = "mobile_use"

_DEFAULT_TIMEOUT_SECONDS = 60.0
_MAX_OUTPUT_CHARS = 64_000
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_DISALLOWED_SUBCOMMANDS = frozenset({"server", "screencapture"})
_DEVICELESS_SUBCOMMANDS = frozenset({"devices", "help", "version", "--version", "completion"})


def _tool_ctx() -> dict[str, Any]:
    return get_config().get("configurable") or {}


def _find_mobilecli() -> str | None:
    """Locate the ``mobilecli`` executable."""
    override = os.environ.get("OCTOP_MOBILECLI_BIN", "").strip()
    if override:
        return override if os.path.isfile(override) else shutil.which(override)
    return shutil.which("mobilecli")


def _command_timeout() -> float:
    raw = os.environ.get("OCTOP_MOBILECLI_TIMEOUT", "").strip()
    if raw:
        try:
            val = float(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return _DEFAULT_TIMEOUT_SECONDS


def _strip_ansi(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", text)


def _truncate_output(text: str) -> str:
    if len(text) <= _MAX_OUTPUT_CHARS:
        return text
    return text[:_MAX_OUTPUT_CHARS] + f"\n...[truncated {len(text) - _MAX_OUTPUT_CHARS} chars]"


def _require_mobile_access(config: OctopConfig, ctx: dict[str, Any], user_repo: Any) -> None:
    if not config.capabilities.mobile.enabled:
        raise ValueError("Remote Phone is not enabled on this host")
    user_raw = ctx.get("user")
    if user_raw is None:
        raise ValueError("missing configurable.user")
    if ctx.get("user_is_admin"):
        return
    row = user_repo.get(int(user_raw))
    if row is None or not user_has_permission(row, "mobile"):
        raise ValueError("mobile permission required")


def _require_ready(config: OctopConfig, *, locale: str) -> None:
    status = mobile_status(config, locale=locale)
    if status.setup_state != "ready" or not status.ok:
        reason = status.reason or status.setup_state
        raise ValueError(f"mobile not ready: {reason}")


async def _resolve_device(device: str | None) -> str:
    """Resolve the target Android device serial.

    If a Remote Phone stream session is actively bound, honor that binding;
    otherwise auto-select the explicitly requested device or the sole
    connected adb device so the agent can operate even when the web preview
    page is closed.
    """
    from octop.infra.control.mobile.agent_control import get_mobile_agent_control

    picked = (device or "").strip()
    devices = await asyncio.to_thread(list_devices)
    control = get_mobile_agent_control()

    if control.enabled and control.device:
        if control.device not in devices:
            raise ValueError(f"bound adb device is no longer connected: {control.device}")
        if picked and picked != control.device:
            raise ValueError(
                f"agent is bound to {control.device}; cannot use {picked} until rebound"
            )
        return control.device

    if picked:
        if picked not in devices:
            avail = ", ".join(devices) if devices else "none"
            raise ValueError(f"adb device not found: {picked} (connected: {avail})")
        return picked

    if len(devices) == 1:
        return devices[0]
    if not devices:
        raise ValueError("No Android device connected via adb.")
    raise ValueError(
        f"Multiple adb devices connected ({', '.join(devices)}); specify the `device` parameter."
    )


def _parse_command(command: str) -> list[str]:
    raw = (command or "").strip()
    if not raw:
        raise ValueError("command must not be empty (e.g. 'snapshot', 'io tap @e5', 'screenshot').")
    try:
        args = shlex.split(raw, posix=True)
    except ValueError as exc:
        raise ValueError(f"invalid command quoting: {exc}") from exc
    if args and args[0] == "mobilecli":
        args = args[1:]
    if not args:
        raise ValueError("command must include a mobilecli subcommand (e.g. 'snapshot').")
    subcmd = args[0].lower()
    if subcmd in _DISALLOWED_SUBCOMMANDS:
        raise ValueError(f"subcommand '{subcmd}' is not allowed inside mobile_use.")
    return args


def _has_device_flag(args: list[str]) -> bool:
    return any(tok == "--device" or tok.startswith("--device=") for tok in args)


def _extract_output_flag(args: list[str]) -> str | None:
    for i, tok in enumerate(args):
        if tok in {"-o", "--output"} and i + 1 < len(args):
            return args[i + 1]
        if tok.startswith("--output="):
            return tok.split("=", 1)[1]
    return None


async def _exec_mobilecli(
    binary: str,
    args: list[str],
    *,
    timeout: float,
) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        binary,
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except TimeoutError:
        proc.kill()
        await proc.communicate()
        return 124, "", f"mobilecli timed out after {timeout:.0f}s"
    stdout = _strip_ansi(stdout_b.decode("utf-8", errors="replace"))
    stderr = _strip_ansi(stderr_b.decode("utf-8", errors="replace"))
    return proc.returncode or 0, stdout, stderr


async def _handle_screenshot(
    *,
    binary: str,
    serial: str,
    cli_args: list[str],
    workspace: Any | None,
    timeout: float,
) -> str:
    explicit_out = _extract_output_flag(cli_args)
    if explicit_out and ".." in Path(explicit_out).parts:
        return json.dumps(
            {"ok": False, "error": "screenshot path must not contain '..'"}, ensure_ascii=False
        )

    final_args = list(cli_args)
    if not _has_device_flag(final_args):
        final_args.extend(["--device", serial])

    if explicit_out:
        rc, stdout, stderr = await _exec_mobilecli(binary, final_args, timeout=timeout)
        if rc != 0:
            err = _truncate_output(
                stderr.strip() or stdout.strip() or f"mobilecli exited with code {rc}"
            )
            return json.dumps(
                {
                    "ok": False,
                    "device": serial,
                    "command": "screenshot",
                    "returncode": rc,
                    "error": err,
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {"ok": True, "device": serial, "path": explicit_out, "output": stdout.strip()},
            ensure_ascii=False,
        )

    with tempfile.TemporaryDirectory(prefix="octop-mobile-") as tmpdir:
        tmp_png = Path(tmpdir) / "screen.png"
        rc, stdout, stderr = await _exec_mobilecli(
            binary, [*final_args, "-o", str(tmp_png)], timeout=timeout
        )
        if rc != 0 or not tmp_png.is_file():
            err = _truncate_output(
                stderr.strip() or stdout.strip() or f"screenshot failed (exit {rc})"
            )
            return json.dumps(
                {
                    "ok": False,
                    "device": serial,
                    "command": "screenshot",
                    "returncode": rc,
                    "error": err,
                },
                ensure_ascii=False,
            )
        png = tmp_png.read_bytes()

    if workspace is None:
        b64 = base64.b64encode(png).decode("ascii")
        return json.dumps(
            {"ok": True, "device": serial, "image_base64": b64, "format": "png"},
            ensure_ascii=False,
        )

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    rel = f"mobile-screenshots/mobile_{stamp}_{new_short_id(6)}.png"
    await asyncio.to_thread(workspace.upload_bytes, rel, png)
    return json.dumps(
        {
            "ok": True,
            "device": serial,
            "path": rel,
            "format": "png",
            "hint": "Use analyze_image on this path whenever you need visual inspection.",
        },
        ensure_ascii=False,
    )


def build_mobile_tools(
    config: OctopConfig,
    *,
    user_repo: Any,
    workspace_for: Callable[[str], Any] | None = None,
) -> list[StructuredTool]:
    """Return the unified ``mobile_use`` tool when ``capabilities.mobile.enabled``.

    ``workspace_for(agent_id)`` resolves the agent's harness
    ``BackendWorkspace`` so screenshots land in the agent's real workspace
    (scoped root, docker sandbox, or remote backend). Without it — or when it
    returns ``None`` — the PNG is returned inline as base64 instead of
    writing a file.
    """
    if not config.capabilities.mobile.enabled:
        return []
    if not find_adb() and not _find_mobilecli():
        return []

    async def mobile_use(
        command: Annotated[
            str,
            Field(
                description=(
                    "mobilecli command (without leading 'mobilecli'), e.g. "
                    "'snapshot', 'snapshot --full', 'io tap @e5', 'io tap 500,800', "
                    "'io text \"hello\"', 'io fill \"hello\"', 'io button BACK', "
                    "'io button HOME', 'io swipe 500,1800 500,600', "
                    "'apps foreground', 'apps launch com.xingin.xhs', 'apps list', "
                    "'screenshot', 'devices', or 'handoff <reason>' to ask the human "
                    "user to complete login/captcha manually."
                )
            ),
        ],
        device: Annotated[
            str | None,
            Field(
                default=None,
                description="Optional device serial (auto-selected when one device is connected or bound).",
            ),
        ] = None,
    ) -> str:
        try:
            ctx = _tool_ctx()
            locale = str(ctx.get("locale") or "en")
            _require_mobile_access(config, ctx, user_repo)
            cli_args = _parse_command(command)
            subcmd = cli_args[0].lower()

            if subcmd in {"handoff", "handoff_to_user"}:
                reason = " ".join(cli_args[1:]).strip() or tr("mobile.handoff_default", locale)
                msg = tr("mobile.handoff_message", locale, reason=reason)
                return json.dumps(
                    {
                        "handoff": True,
                        "reason": reason,
                        "message": msg,
                    },
                    ensure_ascii=False,
                )

            binary = _find_mobilecli()
            if not binary:
                return json.dumps(
                    {
                        "ok": False,
                        "error": (
                            "mobilecli binary not found in PATH. "
                            "Install mobilecli or set OCTOP_MOBILECLI_BIN."
                        ),
                    },
                    ensure_ascii=False,
                )

            timeout = _command_timeout()
            if subcmd in _DEVICELESS_SUBCOMMANDS:
                rc, stdout, stderr = await _exec_mobilecli(binary, cli_args, timeout=timeout)
                if rc != 0:
                    err = _truncate_output(stderr.strip() or stdout.strip() or f"exit {rc}")
                    return json.dumps(
                        {"ok": False, "command": subcmd, "returncode": rc, "error": err},
                        ensure_ascii=False,
                    )
                return json.dumps(
                    {"ok": True, "command": subcmd, "output": _truncate_output(stdout.strip())},
                    ensure_ascii=False,
                )

            _require_ready(config, locale=locale)
            serial = await _resolve_device(device)

            if subcmd == "screenshot":
                agent_id = str(ctx.get("agent_id") or "").strip()
                workspace = workspace_for(agent_id) if agent_id and workspace_for else None
                return await _handle_screenshot(
                    binary=binary,
                    serial=serial,
                    cli_args=cli_args,
                    workspace=workspace,
                    timeout=timeout,
                )

            final_args = list(cli_args)
            if not _has_device_flag(final_args):
                final_args.extend(["--device", serial])
            rc, stdout, stderr = await _exec_mobilecli(binary, final_args, timeout=timeout)
            if rc != 0:
                err = _truncate_output(
                    stderr.strip() or stdout.strip() or f"mobilecli exited with code {rc}"
                )
                return json.dumps(
                    {
                        "ok": False,
                        "device": serial,
                        "command": subcmd,
                        "returncode": rc,
                        "error": err,
                    },
                    ensure_ascii=False,
                )
            return json.dumps(
                {
                    "ok": True,
                    "device": serial,
                    "command": subcmd,
                    "output": _truncate_output(stdout.strip() or stderr.strip()),
                },
                ensure_ascii=False,
            )
        except Exception as exc:  # noqa: BLE001
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)

    description = (
        "Control a connected Android device via mobilecli (unified mobile tool). "
        "Prefer 'snapshot' to get @eN element refs, then 'io tap @eN', 'io text \"...\"', "
        "'io fill \"...\"', 'io button BACK|HOME|ENTER', 'io swipe x1,y1 x2,y2', "
        "'apps foreground', 'apps launch <pkg>', 'screenshot' (inspect with analyze_image), "
        "or 'handoff <reason>' for manual login/captcha."
    )
    return [
        StructuredTool.from_function(
            coroutine=mobile_use,
            name=MOBILE_USE,
            description=description,
        )
    ]
