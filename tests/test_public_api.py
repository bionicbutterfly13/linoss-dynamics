"""Public-package import behavior with and without optional dependencies."""

from __future__ import annotations

import subprocess
import sys
import textwrap


def test_optional_exports_remain_introspectable_without_scipy() -> None:
    code = textwrap.dedent(
        """
        import builtins

        real_import = builtins.__import__

        def blocked_import(name, *args, **kwargs):
            if name == "scipy" or name.startswith("scipy."):
                raise ImportError("scipy intentionally blocked")
            return real_import(name, *args, **kwargs)

        builtins.__import__ = blocked_import

        import linoss_dynamics as ld

        namespace = {}
        exec("from linoss_dynamics import *", namespace)
        assert hasattr(ld, "oscillator_mats")
        assert hasattr(ld, "fit_oscillator_mle")
        assert callable(namespace["oscillator_mats"])
        assert callable(namespace["fit_oscillator_mle"])

        try:
            namespace["oscillator_mats"](0.1, 1.0, 0.1)
        except ld.LinOSSError as exc:
            assert "SciPy is required" in str(exc)
        else:
            raise AssertionError("optional call unexpectedly succeeded without scipy")
        """
    )

    completed = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
