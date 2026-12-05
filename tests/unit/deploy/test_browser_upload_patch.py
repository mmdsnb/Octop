"""Verify forked octop-browser and octop-harness customizations are installed."""

from __future__ import annotations

import inspect


def test_browser_upload_action_installed() -> None:
    """mmdsnb/octop-browser exposes set_input_files and mmdsnb/octop-harness backs browser_use with agent-browser."""
    import sys

    from octop_browser.actions import interact
    from octop_browser.session import BrowserSession
    from octop_browser.tool_interface import _KNOWN_ACTIONS
    from octop_harness.builtin.tools.browser_use import browser_use

    mod = sys.modules["octop_harness.builtin.tools.browser_use"]
    assert hasattr(interact, "set_input_files")
    assert hasattr(BrowserSession, "set_input_files")
    assert "set_input_files" in _KNOWN_ACTIONS
    assert browser_use.name == "browser_use"
    assert hasattr(mod, "_find_agent_browser")
    assert hasattr(mod, "_ensure_cdp_port")


def test_harness_fork_extensions_installed() -> None:
    """mmdsnb/octop-harness carries analyze_image, ACP, and bwrap /etc extensions."""
    from octop_harness.acp.managed import _user_prompt_blocks, managed_system_prompt
    from octop_harness.acp.service import ACPService, set_thread_title
    from octop_harness.acp.session_index import resume_or_create_session
    from octop_harness.backends.bwrap_shell import _ETC_TRY
    from octop_harness.middleware.decision import _TOOLS_ALWAYS_KEPT

    assert "analyze_image" in _TOOLS_ALWAYS_KEPT
    assert hasattr(ACPService, "_apply_model_option")
    assert hasattr(ACPService, "_apply_title")
    assert callable(set_thread_title)
    assert callable(_user_prompt_blocks)
    assert callable(managed_system_prompt)
    assert "system_prompt" in inspect.signature(resume_or_create_session).parameters
    assert "/etc/ssl" in _ETC_TRY
    assert "/etc/alternatives" in _ETC_TRY
