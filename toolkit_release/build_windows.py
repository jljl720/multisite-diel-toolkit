"""Build and check a portable Windows x64 toolkit from the public source tree."""

import argparse
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
APP_NAME = "MultisiteDielToolkit"
EXAMPLE_FILES = (
    "SOURCE_AND_LICENSE.md",
    "acoustic_hour_subset.csv",
    "acoustic_hour_demo_train.csv",
    "acoustic_hour_demo_targets.csv",
    "acoustic_hour_demo_truth.csv",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New build directory")
    parser.add_argument("--onefile", action="store_true", help="Embed runtime in the EXE")
    args = parser.parse_args()

    if sys.platform != "win32" or platform.machine().lower() not in {"amd64", "x86_64"}:
        parser.exit(1, "Build with 64-bit Python on Windows x64.\n")
    if sys.version_info[:2] != (3, 12) or sys.maxsize <= 2**32:
        parser.exit(1, "Build with 64-bit Python 3.12.\n")

    output = args.output.expanduser().resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.exit(1, f"Choose a new build directory: {output}\n")

    release = output / "release"
    dist = release if args.onefile else release / APP_NAME
    subprocess.run(
        [
            sys.executable, "-m", "PyInstaller",
            "--clean", "--windowed", "--name", APP_NAME,
            "--onefile" if args.onefile else "--onedir",
            "--paths", str(ROOT / "pipelines/paper_network/code"),
            "--distpath", str(release), "--workpath", str(output / "work"),
            "--specpath", str(output),
            str(ROOT / "toolkit_release/app_gui.py"),
        ],
        cwd=ROOT,
        check=True,
    )

    examples = Path("data/public/gothenburg")
    (dist / examples).mkdir(parents=True)
    for filename in EXAMPLE_FILES:
        shutil.copyfile(ROOT / examples / filename, dist / examples / filename)
    for filename in ("README.md", "HANDBOOK.md", "LICENSE.txt", "LICENSE_STATUS.md"):
        shutil.copyfile(ROOT / filename, dist / filename)

    exe = dist / f"{APP_NAME}.exe"
    subprocess.run([str(exe), "--self-test"], cwd=dist, timeout=120, check=True)
    result = dist / "toolkit_release/qa/bundled_self_test.json"
    if not result.is_file():
        raise RuntimeError("The executable did not produce its self-test report.")
    audit = json.loads(result.read_text(encoding="utf-8"))
    if audit["Gothenburg_public_full"]["rows"] != 3136 or audit["Gothenburg_completion_demo"]["target_rows"] != 32:
        raise RuntimeError("Unexpected counts in bundled example data.")
    result.replace(output / "bundled_self_test.json")
    result.parent.rmdir()
    result.parent.parent.rmdir()
    print(f"Build and self-test complete. Launch {exe}")


if __name__ == "__main__":
    main()
