from pathlib import Path
import subprocess
import sys

LOCATION = Path(__file__).resolve().parent
BASE = LOCATION.parent if LOCATION.name == "tests" else LOCATION


def test_reproducibility():
    # Provided: the execution test rebuilds both estimators, then checks their computed outputs.
    for script in ("run-reproducibility.py", "verify-reproducibility.py"):
        completed = subprocess.run(
            [sys.executable, str(BASE / script)],
            cwd=BASE,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        # Provided: propagate unfinished work without printing the child's pending line twice.
        for line in completed.stdout.splitlines():
            if line.startswith("[pending]"):
                raise NotImplementedError(line.removeprefix("[pending]").strip())
        if "RESULT: PENDING" in completed.stdout:
            raise NotImplementedError(
                f"{script} has incomplete checks; finish the named step and rerun it."
            )
        print(completed.stdout, end="")
        if completed.stderr:
            print(f"{script} stderr: {completed.stderr[-4000:].strip()}")
        assert completed.returncode == 0, (
            f"{script} failed; inspect its terminal output and rerun it."
        )
        if script == "verify-reproducibility.py":
            assert "RESULT: PASS" in completed.stdout, (
                f"{script} has incomplete checks; finish the named step and rerun it."
            )


def main():
    test_reproducibility()
    print(f"Execution test passed: {Path(__file__).name}")


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as exc:
        print(f"[pending] {exc}")
        raise SystemExit(0)
    except FileNotFoundError as exc:
        print(f"[pending] run run-reproducibility.py first (missing {exc.filename or exc})")
        raise SystemExit(0)
