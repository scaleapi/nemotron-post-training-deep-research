"""The python sandbox must not expose the host user's home folder, the host /dev or /etc to model code, and it
must start an interpreter whose libpython is outside /lib and /usr/lib."""
import os
from pathlib import Path

from dr_eval.tools.python import _build_bwrap_command


def _bound_sources(cmd):
    return [cmd[i + 1] for i, arg in enumerate(cmd) if arg in ("--bind", "--ro-bind", "--dev-bind", "--bind-try", "--ro-bind-try")]


def test_sandbox_does_not_bind_the_home_folder():
    cmd = _build_bwrap_command(Path("/opt/some-venv"))
    assert os.path.expanduser("~") not in _bound_sources(cmd)


def test_sandbox_gets_a_minimal_dev_not_the_host_dev():
    cmd = _build_bwrap_command(Path("/opt/some-venv"))
    assert "--dev-bind" not in cmd
    assert cmd[cmd.index("--dev") + 1] == "/dev"


def test_sandbox_still_binds_the_python_environment():
    cmd = _build_bwrap_command(Path("/opt/some-venv"))
    assert "/opt/some-venv" in _bound_sources(cmd)


def test_sandbox_binds_only_the_loader_cache_from_etc():
    # The official python Docker images keep libpython in /usr/local/lib; the loader finds it only
    # through /etc/ld.so.cache. No other /etc file (resolv.conf, hosts) may be visible.
    cmd = _build_bwrap_command(Path("/opt/some-venv"))
    etc = [src for src in _bound_sources(cmd) if src == "/etc" or src.startswith("/etc/")]
    assert etc == ["/etc/ld.so.cache"]
    i = cmd.index("/etc/ld.so.cache")
    assert cmd[i - 1] == "--ro-bind-try" and cmd[i + 1] == "/etc/ld.so.cache"
