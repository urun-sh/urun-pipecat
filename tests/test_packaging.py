#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The shipped examples must not import beyond the declared dependencies.

A customer installs the wheel, adds an extra, and runs an example. An
import the core dependencies and the extras do not provide turns the demo
into a manual `pip install` on hosts where the missing package does not
install cleanly (a compiled module needing system headers, for one), which
is exactly the manual step the extras exist to avoid. These tests scan
every module the wheel ships from the examples for third-party imports and
demand each one be covered by `pyproject.toml` — the package's own
dependencies, the dependencies its core `pipecat-ai` dependency brings, or
an extra.
"""

import ast
import importlib.metadata
import sys
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parent.parent

# The modules the wheel ships from the examples: the `src/urun_pipecat`
# example modules plus the voice-agent mic example, which the wheel maps
# into `urun_pipecat.examples.voice_agent_mic` at build time.
SHIPPED_EXAMPLE_DIRS = [
    ROOT / "src" / "urun_pipecat" / "examples",
    ROOT / "examples" / "voice-agent-mic",
]


def _declared_requirement_names() -> set[str]:
    """Every distribution name `pyproject.toml` declares, extras included."""
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    project = pyproject["project"]
    requirements = list(project["dependencies"])
    for extra in project["optional-dependencies"].values():
        requirements.extend(extra)
    return {canonicalize_name(Requirement(r).name) for r in requirements}


def _pipecat_dependency_names() -> set[str]:
    """What the package's one core dependency brings on its own.

    The examples import what `pipecat-ai[openai]` provides transitively
    (logging, WebSocket and HTTP stacks); those are declared, by way of the
    pinned `pipecat-ai[openai]` range. Markers are evaluated for that extra
    only, so a module pipecat gates behind another extra (its `[local]`
    PyAudio, for one) does not count as provided.
    """
    names = set()
    for raw in importlib.metadata.requires("pipecat-ai") or []:
        requirement = Requirement(raw)
        if requirement.marker is None or requirement.marker.evaluate(
            {"extra": "openai"}
        ):
            names.add(canonicalize_name(requirement.name))
    return names


def _imported_top_level_modules(path: Path, local_modules: set[str]) -> set[str]:
    """The top-level modules `path` imports, anywhere in the file.

    Lazy imports count: the example speaker imports its PortAudio support
    inside a function, and a function-scoped import is as much a packaging
    requirement as a module-scoped one. Relative imports and the example
    directory's own sibling modules are not packaging requirements.
    """
    modules = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules.add(node.module.split(".")[0])
    return {
        module
        for module in modules
        if module not in sys.stdlib_module_names
        and module != "urun_pipecat"
        and module not in local_modules
    }


def _example_files():
    for directory in SHIPPED_EXAMPLE_DIRS:
        local_modules = {p.stem for p in directory.glob("*.py")}
        for path in sorted(directory.glob("*.py")):
            yield path, _imported_top_level_modules(path, local_modules)


# The distribution each installed import resolves to, module name -> dist
# name(s), computed once: a module the environment does not have installed
# (sounddevice on Linux, where the mic extra does not ask for it) cannot be
# resolved this way and must be named by a requirement verbatim instead.
_INSTALLED_DISTRIBUTIONS = importlib.metadata.packages_distributions()


def test_example_imports_are_declared():
    declared = _declared_requirement_names() | _pipecat_dependency_names()
    problems = []
    for path, modules in _example_files():
        for module in sorted(modules):
            distributions = _INSTALLED_DISTRIBUTIONS.get(module, ())
            if distributions:
                covered = any(canonicalize_name(d) in declared for d in distributions)
                providers = ", ".join(sorted(set(distributions)))
            else:
                # Not installed in this environment, so the example can only
                # have declared it by its own name.
                covered = canonicalize_name(module) in declared
                providers = "not installed here"
            if not covered:
                problems.append(
                    f"{path.relative_to(ROOT)} imports {module} ({providers}),"
                    " which neither the core dependencies, the dependencies"
                    " pipecat-ai brings, nor an extra declares"
                )
    assert not problems, "\n".join(problems)


def test_the_mic_extra_declares_every_backend_the_mic_example_touches():
    """The mic extra is the demo's whole dependency surface, Linux apart.

    Linux runs through the PipeWire command-line tools — a system package,
    deliberately not a pip one — so nothing Python needs declaring there;
    everywhere else the example's imports must be inside the extra.
    """
    mic_extra = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"][
        "optional-dependencies"
    ]["mic"]
    declared = {canonicalize_name(Requirement(r).name) for r in mic_extra}
    for name in ("sounddevice",):
        assert canonicalize_name(name) in declared
