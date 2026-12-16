from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

# --- the course model (written by the tool: the system card's model, trained exactly as the course trains it) ---
"""Train the deterministic course model of the No-Show Prediction Service on synthetic data."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import train_test_split


OUTPUT_DIR = Path(__file__).resolve().parent
N_APPOINTMENTS = 20_000
DATA_SEED = 31415
SPLIT_SEED = 27182
MODEL_SEED = 16180
CLASSIFICATION_THRESHOLD = 0.50

# Import this ordered contract in batch and online scoring implementations.
# Every feature is numeric and integer-valued; all bounds are inclusive.
FEATURE_CONTRACT = {
    "lead_time_days": {"dtype": "int64", "min": 0, "max": 90},
    "prior_no_show_count": {"dtype": "int64", "min": 0, "max": 8},
    "distance_band": {"dtype": "int64", "min": 0, "max": 4},
    "appointment_hour": {"dtype": "int64", "min": 7, "max": 18},
    "weekday": {"dtype": "int64", "min": 0, "max": 6},
    "reminder_sent": {"dtype": "int64", "min": 0, "max": 1},
    "age_band": {"dtype": "int64", "min": 0, "max": 4},
    "visit_type": {"dtype": "int64", "min": 0, "max": 3},
}
FEATURES = list(FEATURE_CONTRACT)

# Category encodings are synthetic, not clinical classifications.
CATEGORY_ENCODINGS = {
    "distance_band": ["nearest", "near", "middle", "far", "farthest"],
    "weekday": ["Monday", "Tuesday", "Wednesday", "Thursday",
                "Friday", "Saturday", "Sunday"],
    "reminder_sent": ["not_sent_by_scoring", "sent_by_scoring"],
    "age_band": ["under_18", "18_to_34", "35_to_49", "50_to_64", "65_plus"],
    "visit_type": ["routine", "follow_up", "procedure", "consultation"],
}


def write_json(path, payload):
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def generate_data():
    """All generated features represent information available at scoring."""
    rng = np.random.default_rng(DATA_SEED)
    n = N_APPOINTMENTS
    features = pd.DataFrame(
        {
            "lead_time_days": rng.integers(0, 91, n),
            "prior_no_show_count": np.minimum(rng.poisson(0.8, n), 8),
            "distance_band": rng.integers(0, 5, n),
            "appointment_hour": rng.integers(7, 19, n),
            "weekday": rng.integers(0, 7, n),
            "reminder_sent": rng.binomial(1, 0.65, n),
            "age_band": rng.integers(0, 5, n),
            "visit_type": rng.integers(0, 4, n),
        },
        columns=FEATURES,
        dtype="int64",
    )

    # Outcomes contain irreducible random variation, not a deterministic rule.
    visit_effect = np.array([0.0, -0.5, 0.7, 0.3])
    log_odds = (
        -3.2
        + 0.055 * features["lead_time_days"].to_numpy()
        + 1.15 * features["prior_no_show_count"].to_numpy()
        + 0.15 * features["distance_band"].to_numpy()
        - 1.35 * features["reminder_sent"].to_numpy()
        + visit_effect[features["visit_type"].to_numpy()]
        + 0.25 * (features["appointment_hour"].to_numpy() < 9)
    )
    probability = 1.0 / (1.0 + np.exp(-log_odds))
    labels = rng.binomial(1, probability).astype("int64")
    appointment_ids = np.array(
        [f"synthetic-{i:05d}" for i in range(n)]
    )
    return features, labels, appointment_ids


def _course_split():
    """The course's own split of its generated appointments (train_course_model.main, unchanged)."""
    features, labels, _appointment_ids = generate_data()
    train_rows, holdout_rows = train_test_split(
        np.arange(N_APPOINTMENTS), test_size=0.25, random_state=SPLIT_SEED, shuffle=True)
    return features.iloc[train_rows], labels[train_rows], features.iloc[holdout_rows], labels[holdout_rows]


def course_fixtures():
    """The held-out appointments the course model is measured on: (features, labels)."""
    _x_train, _y_train, x_holdout, y_holdout = _course_split()
    return x_holdout, y_holdout


def train_course_model():
    """The course's model, trained exactly as the course trains it: (model, holdout features, holdout labels)."""
    x_train, y_train, x_holdout, y_holdout = _course_split()
    model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=MODEL_SEED, n_jobs=1)
    model.fit(x_train, y_train)
    return model, x_holdout, y_holdout
# --- end of the course model ---

BASE = Path(__file__).resolve().parent


def main():
    # Provided: materialize the reading's exact test entry point during data setup too.
    tests_dir = BASE / "tests"
    tests_dir.mkdir(exist_ok=True)
    (tests_dir / "test_reproducibility.py").write_text(
        (BASE / "test-reproducibility.py").read_text(encoding="utf-8"),
        encoding="utf-8",
        newline="\n",
    )

    # Provided: these inputs come directly from the course generator, without resampling.
    data_dir = BASE / "data"
    data_dir.mkdir(exist_ok=True)
    features, labels, appointment_ids = generate_data()
    model, holdout_features, holdout_labels = train_course_model()

    joblib.dump(
        (features, labels, appointment_ids),
        data_dir / "training-inputs.joblib",
    )
    joblib.dump(model, data_dir / "course-model.joblib")
    joblib.dump(
        (holdout_features, holdout_labels),
        data_dir / "holdout.joblib",
    )
    configuration = {
        "features": list(FEATURES),
        "data_seed": int(DATA_SEED),
        "split_seed": int(SPLIT_SEED),
        "estimator_seed": int(MODEL_SEED),
        "classification_threshold": float(CLASSIFICATION_THRESHOLD),
        "training_snapshot_id": f"synthetic-appointments-seed-{DATA_SEED}",
    }
    (data_dir / "training-config.json").write_text(
        json.dumps(configuration, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # Provided: replay the reading's uncontrolled split using two controlled global RNG states.
    # This checks the scenario, not learner outputs, and never writes reference answers.
    measured_auc = []
    model_fingerprints = []
    for replay_seed in (1, 2):
        np.random.seed(replay_seed)
        X_train, X_test, y_train, y_test = train_test_split(
            features[list(FEATURES)], labels, test_size=0.25, random_state=None
        )
        changed_model = RandomForestClassifier(
            n_estimators=100, max_depth=6, random_state=MODEL_SEED
        )
        changed_model.fit(X_train, y_train)
        measured_auc.append(
            round(float(roc_auc_score(y_test, changed_model.predict_proba(X_test)[:, 1])), 4)
        )
        # Hash in-memory serialized estimators without leaving additional model outputs.
        import io

        buffer = io.BytesIO()
        joblib.dump(changed_model, buffer)
        model_fingerprints.append(hashlib.sha256(buffer.getvalue()).hexdigest())

    canonical_auc = round(
        float(roc_auc_score(holdout_labels, model.predict_proba(holdout_features)[:, 1])),
        3,
    )
    properties = {
        "course input population": len(features) == N_APPOINTMENTS,
        "reading's split replay": measured_auc == [0.8485, 0.8585],
        "different replayed model bytes": model_fingerprints[0] != model_fingerprints[1],
        "course held-out ROC AUC": canonical_auc == 0.858,
    }
    for name, satisfied in properties.items():
        if not satisfied:
            raise SystemExit(
                f"SCENARIO CHECK FAILED: {name} — "
                f"rows={len(features)}, replay_auc={measured_auc}, "
                f"course_auc={canonical_auc}"
            )
    print(
        f"Generated {len(features)} synthetic appointments; "
        f"course held-out ROC AUC={canonical_auc:.3f}"
    )


if __name__ == "__main__":
    main()


# ---- PROVIDED BY THE TOOL: the verifier's ground truth (data/expected.json) ----
# What the reference solution produces from this seeded data. Regenerated by the tool — never edit by hand.
# (large reference: compressed, decoded exactly when the block runs)
_TOOL_EXPECTED_Z = """
eNrk3duupVdyHehXMXhtSfN86FcxDCLJzHKlXUUWmEkLguF375iU1SXvLxp9133Rgi6kzb1XrvWveYgYMQ7/44dPv33/+qdPP3//
9k+/ffnbb79+/v3nrz99/cvX7//yj//126+//PB//If/8cPnr9++f/3l5+8//vXXz1/+8uOfP33785dv8V/qf/wPP/z10/ef//z1
l//y8b99/+33L/Gff/v9l/f//af/8cOXv3z627cvn3/8/tunr7+8P/j25edff/n8/mv5x13uGu/l/vzlL59//f37j18/f/vx258/
tbniv//Q5p67rDs+/1Q+f9q7/zS/1M9jrH3m55/PmH86X+rcP9Wf2qqr9lHLz+d+urWMVn/+1H94b/SP9/f31/z08/jURvv06fTP
P/3Ua59/6j9/vnP/6XP706ey/zQ/z5/XrZ/ap3U+/1T355/+9LmPP7XTfirtfn6v+duvP//46fef//gIZ54y+r9+5B8/f/3ty8/f
f/3tX/74l/7+hH//5R/qD//zP/6H/6fHMVv87/8vHkf74X/+5/itb5/++uXHL//9019+//T966+//Pjbr//8b6soHtfHR/hPf/3y
/bevP3/7+xL9+S+fvn37+qevP//rn3//829fvv351798/uO9zHiF/6+X37+98v/6YLOU8n/3xP6vt/i/frf+r1/++1v/JT7Ln399
b/O9vW//8sv3P3/5/vXnf/j0t7/9+vWX73/98sv3b//w7cuXz//Q66jzh/QR/rEA4kF++vzp+6d/9yTj5z/+9uW/f/329Y+f/PD7
Lz//+te/fv3+/csfX/KXOAti0//624/vH3hvb9Xz3t6fvnz6/vtvf2z+//TDX758imf9Nb7Uz5/+5dv7u7/99jX+5pdf47n++s8/
/vzr7798fz9+Z8unX37+8uNPn3754/X/3Wf48c+//v7b+9k/f/ny3+J1/lhjX/769ZfPX96//q8v8Om//P1v35v+/uP3f/nblx/+
87975v/+Jb9+/tc3+PeHVuaa5f31339U62z1f/9RuaWcDz/ao94PP1p9tA+vtW/ntU6/H39rlv7ht1prH38U58LHf7HdsT/8aNT1
4Q/rGLz82bEy/vffaqXwgSb/4rz7w79YT+987D3nx9fi3dc17seHEx9yffit3srHt3rO4hGOMz4+nM5b3fGnH350K394xqkfH+Ep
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
zZcUlEfWgNbgDXAwdodQXeXhbMYWT+jg8MzupAsrZ3Z/U1YKwIZx6G8jm6G6db+WjTUTq5+TvFWVVCzya1DdNpz8aGssJez5nGpC
JhSsH19Q+2xFEokM2odZrb9kGB8hxJPApHskcZzyYLoSeFS4SaJW1zV5CqauYmCEisumh944tpQa1G8b4mkd3Q31KV3CEdfcEwFc
PRrtftE/tpFom2/CVgb/momJooZAWiS3d0b/5/jZn7/85fOvv3//8evnbz9++/Ont5n/j//wQ0AC8w23x+efyudPcQj/NL/Uz+OF
Zc7PP8d2+NP5EgflT/WnGG29QLhafj730/1Dkv3zpz/e07+98m+//vO3eM14E+W9h7/95ev3H799+fI5fhZ00tPih99/+/T1l6+/
/Jd/+936v375//r5t18+/e3bn399b/O9vb9/kE9/+9uvX3/5/tcvv3z/9g/vVf+hv1P3h/8Zf/3pt+9f//Tp5+/f/um333/5h/pP
v/waL/HPP/71189f/vKP//XXn/7y9ad4sf/xw48//vQv3798+/HH9y/Hc4/m1z9v//TXL99/+/rzt3/8r99+/eWPv/v5L5++ffv6
p68/f/r+9ddffvz+59++xD/wl/cOyz/OeIUvf4l3/eXzj3//GF9+/vWXz9/++IWor+N//z/4Bn779ecfP/3+8x9v4rxmoP+/9A3E
I3yP/sd4kJ8+f/r+6d89yfj5j799+e9fv3394yc//P7Lz7/+9a9fv3+PZfIe5LfvX//66fuvv/3bwnkmeu/t/enLp++/x2OPH/2n
H/7y5VM8669//fLj50//8u393d9++xp/88uvP/7xxf/86++/fH8//vz12/dPv/z85cefPv3yx+v/u8/w459//f2397N//vLlv8Xr
vP/zty9//frL5y/vX//XF/j0X/7+t+9Nf//x+7/87cv/tp/+/Ut+/fyvb/B/d0eiUDMS7BonuYc9scjfTlLodK/Zjstba0mUJxfp
TfJz5BwRMRoEDVhOzUjpNRPW9NaVwmABfUOWTcVKHBtmEh5a1FjTG+zEu0Iy71YhfhOAxSJmaHrRdKWILLHivWOeAhf80DWzJXYD
Auo7SU02zmhfE1+hd0Z5slWR2kuxfKN41wtrM/wZ/taRt7cT/qX+aC1hXylTn0pGD9zX52YgZc6OK9GRaxLSnPUm/N6oPNnISxMH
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
ayYQRYFAIpLbO6P/W/zZH7/86fP3v/788PXzjw8//vjxvcz/5T/9LkYC8y23x+dfyuePcQj/Mr/Uz+OFZc7Pn+J1+MP5EgflL/WX
WG29QLhaPp378f5myf708bfv6e9f+dfvf/sRXzO+iRJ/+vPXj1+/ff32z//Hf/B87J/r+rz/8Cl+kfOXOKkjIOmXh+s6X56M9ks4
tj+uT5/Wmyf88jk4uvfL+eXj+bzOL39f+/7bl/7f/8X3c5f/Gf/Hn7/8/PXrpx//9C8/vn+LP/8fv/v0p48/fnz9w9dPH39+/f7t
w88//vrlxx+//+lz/J/ln2b8iy9/+viXH18+f/i3L/njy6fv3z7/+O0vPEHtqP8PPrtfv3/68PGvn377Js4r4/v/7af+xz//8S1+
lj9+f9/m+/b+/SH4+Je/fP/67eefv3z7+eP3P758+fz7/m6s3/32kX3//OVPH+KD+/j548+P//DJxZ9/+PXL//f1x9ff/uR3f/32
6fuf//z1588vn983/uXHz69//vjz+68f3hd8386Tkcf/8YcvH3/+NT7m+KP/+rs/ffkYn+3XP3/58Pnjv/54/+4vv36Nf/Pte3yO
3//24dP3v377+f7489cfPz9++/Tlwy8fv/329f/he/7wx+9//fX92d++fPnv8XXe//z1y5+/fvv85f3X/9cX+PjP//5v3zf988PP
f/3Ll//w5P/jl/z6+X99g/+RY0RJZXjXNfhxD7tXZ3Q7yYuTM7NdbLfWktBNrrybJN2oDiIMNN4p9EjN8Oc1E33zlh9hBICEj2X5
vxK2wkxiPotuaKr4nVAmlN1uvdw3GYVYbgzxFE1+RKR+FW8Ikw+4iod8y5aAARx97yTf2OChfc1mRYgZhcTW72nXw+MbZbbUqs2a
Zvi3jgq7nSglJZm1RCeloXxq7jyoVB93QHGbvVHi+Bbn0dzKJkrcqBF5kZe4BVJqH8zSjrObwaXqsqgFk45ed4Khl7ybyPxaotZz
eCy5sjbTOrUrX8ug4wOwd0J21tgBoz9kHxwwca17Rst/vmJjkw693+TMmS74Ej6vvDOwnq0mNmpvKwRDJaH4RkugjsXkKYPAFlOb
OGB4h44Lvibla3r6zmQYKnXvrfN4AIwCFB1fMKaVOpMhbUkQ7Y5VJLYaINXlisX8UmoVU4i48Jl8XqFrwrHvFsGh2nibHtJ64r7k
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
GzCgEr12G7ciVqFa9tgd+WMGXHbNOHZ2r0IlRFX+m+zwi4f+5TtNn1URhtlELU7LV6Nrxnub52op0q/HkjnYZUZYltYTNumyr+l6
yrRUcfhjd43VzfR5tVbCe0hw/ntRiK4xFzDcP5JPi8eXMqkvivAWXHsykkSvZdt8hcVirI1xP84KKA+7JktQpJTLszDuWot4EmJi
mUrnZgMNV5XE25lkwSXbX2n0lb3Vq/Xavn7ZPyZV9HBEYmZiE9tF9IX0yD9vMKQlLlctTtPl2UzwYl73kWw93tt2BzPyT0eMo297
2hS9dxJQ3O7AqoYQ2Wt28xT8988n6qIEUbwr+63kXTure6ubGO0M+TJjBngcKUWDQ232Sa/E4CBKXXNJM0q3q25lZ/JSTlJBZ9rV
WlVLMaxefBUo07RrkjvhK0RVLDVBBx5BpCUrQ17qX9x8yUB5dA2IBm+Ig3F3KNVVvpzN2uIFHVyeeTrpysoZ7m/qSkHYsA793ch2
qG7p17qxZoL6OclHNUnFRX4tqtuWkx+xxlrCHudUCJlSsDy+sPZ5FEkiMmQfZnX+0mF8lBBPIpPukdRx6oPpRuBJ4SaNWl1q8lRM
XcXCCBOXTYbeOB4pBdRvD8TTObpb6lO6hiNecy8EcGU0evol/9hGkm2+iVsZ/WsmEEWBQCKS23tG/2v82Z+//Pb5+3/+/PD1848P
P/788d3M//JPv4QkMN9ye3z+VD5/jIfwp/mlfh6vLHN+/jVuh387X+JB+al+itXWK4Sr5ddzP96/R7J//fj3z/SPf/mv3//2I/7N
+BDlfYbff/v688OPL18+x5+FnfS0+MOff/349dvXb//+j79b//cv/9+f//j28fcff/7+Pub7eP//g3z8/ffvX7/9/MuXbz9//On9
q3/q76n7yx/xX3/7Hv/J3z785fvnL7/98398//Tb10/xH//3Lx8+fPqvn19+fPjw/k/xPcdh948//gdX6FdI
"""
if __name__ == "__main__":
    import base64 as _b64
    import zlib as _zlib
    import json as _json
    from pathlib import Path as _Path
    _TOOL_EXPECTED = _zlib.decompress(_b64.b64decode("".join(_TOOL_EXPECTED_Z.split()))).decode("utf-8")
    _out = _Path(__file__).resolve().parent / "data" / "expected.json"
    _out.parent.mkdir(parents=True, exist_ok=True)
    _out.write_text(_json.dumps(_json.loads(_TOOL_EXPECTED), indent=2, sort_keys=True) + "\n", encoding="utf-8")
# ---- END OF THE TOOL BLOCK ----
