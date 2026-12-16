from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys

BASE = Path(__file__).resolve().parent


def main():
    # Provided: defining the byte-fingerprint operation first lets an unfinished slot stop promptly.
    # ---- YOUR TODO ----
    # TODO (Step 6): Calculate a SHA-256 fingerprint from a saved model's bytes
    raise NotImplementedError("TODO (Step 6): Calculate a SHA-256 fingerprint from a saved model's bytes")
    artifacts_dir = BASE / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)
    comparison_path = artifacts_dir / "reproducibility.json"
    comparison_path.unlink(missing_ok=True)
    records = []

    # Provided: each execution trains independently; no model is copied between the two runs.
    for replay_seed in (1, 2):
        relative_dir = Path("artifacts") / f"run-{replay_seed}"
        run_dir = BASE / relative_dir
        run_dir.mkdir(exist_ok=True)
        for filename in ("noshow_model.joblib", "model_metadata.json", "metrics.json"):
            (run_dir / filename).unlink(missing_ok=True)
        command = [
            sys.executable,
            str(BASE / "train.py"),
            "--output",
            relative_dir.as_posix(),
            "--replay-seed",
            str(replay_seed),
        ]
        completed = subprocess.run(
            command,
            cwd=BASE,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if completed.stdout:
            print(completed.stdout, end="")
        if completed.returncode:
            print(f"Training stderr: {completed.stderr[-4000:].strip()}")
            raise SystemExit(completed.returncode)
        if completed.stderr:
            print(f"Training stderr: {completed.stderr.strip()}")
        if "[pending]" in completed.stdout:
            return

        model_path = run_dir / "noshow_model.joblib"
        if not model_path.exists():
            raise FileNotFoundError(model_path)
        metrics = json.loads(
            (run_dir / "metrics.json").read_text(encoding="utf-8")
        )
        records.append(
            {
                "run_directory": relative_dir.as_posix(),
                "model_sha256": hash_model(model_path),
                "roc_auc": metrics["roc_auc"],
                "elapsed_training_seconds": metrics["elapsed_training_seconds"],
                "heldout_ids_sha256": metrics["heldout_ids_sha256"],
            }
        )

    # Provided: publish the first execution as the reusable training component.
    for filename in ("noshow_model.joblib", "model_metadata.json", "metrics.json"):
        shutil.copyfile(BASE / records[0]["run_directory"] / filename, BASE / filename)

    distinct_hashes = len({record["model_sha256"] for record in records})
    same_evaluation_rows = len(
        {record["heldout_ids_sha256"] for record in records}
    ) == 1
    comparison = {
        "runs": records,
        "distinct_model_hashes": distinct_hashes,
        "matching_model_hashes": distinct_hashes == 1,
        "same_evaluation_rows": same_evaluation_rows,
    }
    comparison_path.write_text(
        json.dumps(comparison, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        f"Wrote {comparison_path.relative_to(BASE)}; "
        f"distinct model hashes={distinct_hashes}; "
        f"same evaluation rows={same_evaluation_rows}"
    )
    for record in records:
        print(
            f"{record['run_directory']}: sha256:{record['model_sha256']} "
            f"ROC AUC={record['roc_auc']:.4f}"
        )


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as exc:
        print(f"[pending] {exc}")
        raise SystemExit(0)
    except FileNotFoundError as exc:
        print(f"[pending] run train.py first (missing {exc.filename or exc})")
        raise SystemExit(0)
