from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import time

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent


def main():
    # Provided: output locations stay within this project, including subprocess executions.
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=".")
    parser.add_argument("--replay-seed", type=int, default=1)
    args = parser.parse_args()
    output_dir = (BASE / args.output).resolve()
    if not output_dir.is_relative_to(BASE):
        raise ValueError("The output directory must be inside the lab directory.")
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = BASE / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)

    configuration = json.loads(
        (BASE / "data" / "training-config.json").read_text(encoding="utf-8")
    )
    appointments, labels, appointment_ids = joblib.load(
        BASE / "data" / "training-inputs.joblib"
    )
    ordered_features = configuration["features"]
    split_seed = configuration["split_seed"]
    estimator_seed = configuration["estimator_seed"]

    # Provided: resetting global randomness makes the defective split reproducible for diagnosis.
    # A correct split ignores this global state and uses its explicit configured seed.
    np.random.seed(args.replay_seed)
    # TODO (Step 3): FIX — Repeated executions select different evaluation appointments
    split_random_state = None
    X_train, X_test, y_train, y_test, train_ids, test_ids = train_test_split(
        appointments[ordered_features],
        labels,
        appointment_ids,
        test_size=0.25,
        random_state=split_random_state,
    )

    # Provided: save the split result before fitting, so the planted fault is inspectable immediately.
    def identity(values):
        payload = json.dumps(np.asarray(values).tolist(), separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    split_record = {
        "training_rows": len(X_train),
        "heldout_rows": len(X_test),
        "training_ids_sha256": identity(train_ids),
        "heldout_ids_sha256": identity(test_ids),
        "heldout_appointment_ids": np.asarray(test_ids).tolist(),
    }
    split_path = artifacts_dir / "split-check.json"
    split_path.write_text(
        json.dumps(split_record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        f"Wrote {split_path.relative_to(BASE)}; "
        f"held-out identity={split_record['heldout_ids_sha256']}"
    )

    # Provided: the estimator settings and ordered feature inputs must remain unchanged.
    model = RandomForestClassifier(
        n_estimators=100, max_depth=6, random_state=estimator_seed
    )
    started = time.perf_counter()
    # ---- YOUR TODO ----
    # TODO (Step 4): Fit the fixed estimator using only the training partition
    raise NotImplementedError("TODO (Step 4): Fit the fixed estimator using only the training partition")
    # Provided: keep these lines — Step 4 replaces only the raise line above
    elapsed_seconds = time.perf_counter() - started
    model_path = output_dir / "noshow_model.joblib"

    # ---- YOUR TODO ----
    # TODO (Step 5): Save only the fitted estimator at the supplied model path
    raise NotImplementedError("TODO (Step 5): Save only the fitted estimator at the supplied model path")
    probabilities = model.predict_proba(X_test)[:, 1]
    auc = float(roc_auc_score(y_test, probabilities))

    # Provided: `git rev-parse HEAD` records the commit of the checked-out code; a folder with no Git commit
    # (the lab folder) records the plain value "uncommitted", never Git's error text.
    try:
        revision_result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=BASE,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
    except FileNotFoundError:
        revision_result = None
    if revision_result is not None and revision_result.returncode == 0:
        revision = revision_result.stdout.strip()
    else:
        revision = "uncommitted"
        print("Code revision: uncommitted (this folder has no Git commit)")

    metadata = {
        "code_revision": revision,
        "training_snapshot_id": configuration["training_snapshot_id"],
        "features": ordered_features,
        "split_seed": split_seed,
        "estimator_seed": estimator_seed,
        "training_rows": len(X_train),
        "heldout_rows": len(X_test),
        "heldout_ids_sha256": split_record["heldout_ids_sha256"],
        "heldout_appointment_ids": split_record["heldout_appointment_ids"],
    }
    metrics = {
        "roc_auc": round(auc, 6),
        "elapsed_training_seconds": round(elapsed_seconds, 6),
        "training_rows": len(X_train),
        "heldout_rows": len(X_test),
        "classification_threshold": configuration["classification_threshold"],
        "training_snapshot_id": configuration["training_snapshot_id"],
        "heldout_ids_sha256": split_record["heldout_ids_sha256"],
    }
    for filename, content in (
        ("model_metadata.json", metadata),
        ("metrics.json", metrics),
    ):
        (output_dir / filename).write_text(
            json.dumps(content, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    print(
        f"Wrote {model_path.relative_to(BASE)}; "
        f"ROC AUC={metrics['roc_auc']:.4f}; "
        f"training_seconds={metrics['elapsed_training_seconds']:.6f}"
    )


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as exc:
        print(f"[pending] {exc}")
        raise SystemExit(0)
    except FileNotFoundError as exc:
        print(f"[pending] re-run bash setup.sh (missing {exc.filename or exc})")
        raise SystemExit(0)
