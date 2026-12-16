"""Exercise the shell installer without a real tool directory or network."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.fixture
def install(tmp_path):
    project = tmp_path / "example checkout"
    skill = project / ".agents/skills/msgboard-share"
    shutil.copytree(
        Path(__file__).resolve().parents[1],
        skill,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    alias = project / ".claude/skills/msgboard-share"
    alias.parent.mkdir(parents=True)
    alias.symlink_to("../../.agents/skills/msgboard-share")
    tools = tmp_path / "bin"
    tools.mkdir()
    uv = tools / "uv"
    uv.write_text("""#!/bin/sh
set -eu
if [ "$*" = "tool dir --bin" ]; then
    echo "$HOME/bin"
    exit 0
fi
test "$#" = 5
test "$1 $2 $3 $4" = "tool install --python 3.13"
test "$5" = "$EXPECTED_SKILL"
test -f "$5/pyproject.toml"
test -f "$5/scripts/t3_share/cli.py"
printf '#!/bin/sh\\ntest "$1" = "--help"\\n' > "$HOME/bin/t3-share"
chmod +x "$HOME/bin/t3-share"
""")
    uv.chmod(0o700)

    def invoke():
        return subprocess.run(
            ["/bin/sh", alias / "scripts/install.sh"],
            cwd=tmp_path,
            env={
                "HOME": str(tmp_path),
                "PATH": f"{tools}{os.pathsep}/usr/bin:/bin",
                "EXPECTED_SKILL": str(skill.resolve()),
            },
            capture_output=True,
            text=True,
        )

    return invoke, tools


def test_install_from_link_and_preserve_existing_command(install):
    invoke, tools = install
    result = invoke()
    assert result.returncode == 0, result.stderr
    command = tools / "t3-share"
    assert command.is_file()
    command.write_text("#!/bin/sh\nexit 42\n")
    (tools / "uv").unlink()
    assert invoke().returncode == 0
    assert command.read_text() == "#!/bin/sh\nexit 42\n"
    assert not (tools.parent / ".config").exists()


def test_preserve_broken_symlink(install):
    invoke, tools = install
    command = tools / "t3-share"
    command.symlink_to("missing")
    assert invoke().returncode != 0
    assert command.is_symlink() and not command.exists()
