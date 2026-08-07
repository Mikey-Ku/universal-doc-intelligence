"""Configuration loading, specifically that it does not depend on the CWD."""

from __future__ import annotations

import subprocess
import sys

from docintel.config import REPO_ROOT, Settings


def test_env_file_is_anchored_to_the_repo_not_the_working_directory():
    """`.env` must resolve from the repository, not from wherever you started.

    A bare relative "env_file" is resolved against the process working
    directory. Launching the API from a parent directory, which is what
    `uvicorn --app-dir` invites, then loaded no secrets at all and failed
    several layers down at query time with an opaque 500. Every path setting
    was already derived from REPO_ROOT; the file supplying the keys has to
    behave the same way.
    """
    env_file = Settings.model_config["env_file"]
    assert env_file == REPO_ROOT / ".env", (
        "env_file must be an absolute path under REPO_ROOT, "
        f"got {env_file!r}, which resolves against the CWD"
    )


def test_settings_load_identically_from_an_unrelated_directory(tmp_path):
    """The regression test for the above, run for real in a foreign CWD.

    Asserting on the config constant alone would still pass if pydantic changed
    how it resolves the value, so this starts a fresh interpreter in an empty
    directory and compares what it actually loaded.
    """
    code = (
        "from docintel.config import settings;"
        "print(settings.generation_model, settings.chroma_dir, "
        "len(settings.openai_api_key))"
    )
    here = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        cwd=REPO_ROOT, check=True,
    )
    elsewhere = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        cwd=tmp_path, check=True,
    )
    assert here.stdout == elsewhere.stdout
