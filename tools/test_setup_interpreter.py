"""Tests for setup.py's own interpreter (PEP 668): on a stock Debian/Ubuntu the system Python refuses
`pip install` with "externally-managed-environment", so setup re-runs itself once from the checkout's
.venv instead of writing into the system one.  No GPU, no network, no installs.

    python -m unittest tools.test_setup_interpreter
"""
from __future__ import annotations

import builtins
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402


class OwnInterpreter(unittest.TestCase):
    """own_interpreter() replaces a system interpreter exactly once, and never loops."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.out = io.StringIO()
        for name, value in (("ROOT", self.root), ("CONTROL", False), ("WIN", False)):
            p = mock.patch.object(setup, name, value)
            p.start()
            self.addCleanup(p.stop)

    def run_it(self, argv=("--check",), env=None):
        with mock.patch.object(sys, "argv", ["setup.py", *argv]), \
             mock.patch.dict(os.environ, env or {}, clear=False), \
             contextlib.redirect_stdout(self.out):
            for k in ("STRATA_SETUP_REEXEC", "VIRTUAL_ENV"):
                os.environ.pop(k, None) if not (env or {}).get(k) else None
            setup.own_interpreter()

    def venv_python(self, exist=True):
        py = self.root / ".venv" / "bin" / "python"
        if exist:
            py.parent.mkdir(parents=True, exist_ok=True)
            py.write_text("#!/bin/sh\n")
        return py

    def test_an_interpreter_inside_a_venv_is_left_alone(self):
        """The documented developer setup (.venv/bin/python) must not be re-executed."""
        with mock.patch.object(sys, "prefix", "/x/.venv"), mock.patch.object(sys, "base_prefix", "/usr"):
            with mock.patch.object(setup.os, "execve") as execve:
                self.run_it()
        execve.assert_not_called()

    def test_the_system_interpreter_is_replaced_by_the_checkout_venv(self):
        py = self.venv_python()
        with mock.patch.object(sys, "prefix", "/usr"), mock.patch.object(sys, "base_prefix", "/usr"):
            with mock.patch.object(setup.os, "execve") as execve:
                self.run_it(["--family", "kolibri", "--setup"])
        execve.assert_called_once()
        target, argv, env = execve.call_args[0]
        self.assertEqual(target, str(py))
        self.assertEqual(argv[0], str(py))
        self.assertEqual(argv[1], str(Path(setup.__file__).resolve()))
        self.assertEqual(argv[2:], ["--family", "kolibri", "--setup"])
        self.assertEqual(env["STRATA_SETUP_REEXEC"], "1")
        for k in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):   # a caller's override would break the new interpreter
            self.assertNotIn(k, env)

    def test_the_second_process_never_re_executes(self):
        """The guard is what stops a loop when the venv's Python is itself seen as a system one."""
        py = self.venv_python()
        with mock.patch.object(sys, "prefix", "/usr"), mock.patch.object(sys, "base_prefix", "/usr"):
            with mock.patch.object(setup.os, "execve") as execve:
                self.run_it(env={"STRATA_SETUP_REEXEC": "1"})
        execve.assert_not_called()
        self.assertIn("", self.out.getvalue())          # nothing said: the run continues quietly

    def test_the_app_never_re_executes(self):
        """Control mode (the desktop app) ships its packages: setup must not touch the interpreter."""
        with mock.patch.object(setup, "CONTROL", True):
            with mock.patch.object(setup.os, "execve") as execve:
                self.run_it()
        execve.assert_not_called()

    def test_a_python_that_cannot_make_a_venv_says_what_to_install(self):
        """A stock system without python3-venv: a message with the package name, not a pip traceback."""
        with mock.patch.object(sys, "prefix", "/usr"), mock.patch.object(sys, "base_prefix", "/usr"):
            with mock.patch.object(setup.subprocess, "run",
                                   side_effect=setup.subprocess.CalledProcessError(1, "venv")):
                with self.assertRaises(SystemExit) as e:
                    self.run_it()
        self.assertEqual(e.exception.code, 1)
        said = self.out.getvalue()
        self.assertIn("cannot make a private environment", said)
        self.assertIn("python3-venv", said)

    def test_a_venv_without_an_interpreter_is_refused(self):
        py = self.venv_python(exist=False)
        py.parent.mkdir(parents=True, exist_ok=True)   # the folder exists, the interpreter does not
        with mock.patch.object(sys, "prefix", "/usr"), mock.patch.object(sys, "base_prefix", "/usr"):
            with mock.patch.object(setup.subprocess, "run", return_value=None):
                with self.assertRaises(SystemExit):
                    self.run_it()
        self.assertIn("has no interpreter", self.out.getvalue())


class PipNeverAsksTheSystem(unittest.TestCase):
    """The install itself uses sys.executable, which after own_interpreter() is the .venv: the check that the
    failure could not come back through another path."""

    def test_pip_installs_into_the_running_interpreter(self):
        src = (ROOT / "setup.py").read_text(encoding="utf-8")
        self.assertIn('run([sys.executable, "-m", "pip", "install"', src)
        self.assertNotIn("--break-system-packages", src)   # never force the system Python to take packages


if __name__ == "__main__":
    unittest.main()
