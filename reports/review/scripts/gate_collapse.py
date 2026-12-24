"""Where does the x40 mixture get lost? From raw telemetry, log and truth only.

    uv run python reports/review/scripts/gate_collapse.py <online runs folder> [condition] [method]

Between two updates heading changes by odometry alone, so each step splits into odometry and update.
turn_upd   heading error added by updates; turn_odo  by odometry (radians, summed with sign)
var_upd    heading variance added by updates; var_odo  by the odometry model
t30        first time the error passes 30 m; the next columns describe the filter just before that
"""
import json
import sys
from pathlib import Path
import numpy as np

root, condition, method = Path(sys.argv[1]), (sys.argv[2:] + ["alias40_novel30"])[0], (sys.argv[3:] + ["mixture_null"])[0]


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


print(f"{condition} {method}\nseed   rms  t30 |  turn_upd turn_odo | heading var: end  added by updates  by odometry | largest update turn (t, resp of best, null, best is right)")
for seed in range(1000, 1020):
    d = root / condition / method / f"seed_{seed}"
    with np.load(d / "log.npz") as f, np.load(d / "truth.npz") as g:
        idx, omega, t = f["obs_index"], f["omega"], f["t"]
        true = g["poses"][idx]
    s = [json.loads(x) for x in (d / "telemetry.jsonl").open()]
    est, cov = np.array([x["estimate"] for x in s]), np.array([x["cov"] for x in s])
    turned = np.add.reduceat(omega, np.r_[0, idx[:-1] + 1])[: len(idx)] * 0.1
    prev = np.r_[0, est[:-1, 2]]
    upd = wrap(est[:, 2] - prev - turned)
    odo = wrap(turned - wrap(true[:, 2] - np.r_[0, true[:-1, 2]]))
    err = np.hypot(*(est - true)[:, :2].T)
    var = cov[:, 2, 2]
    # the model's own heading variance per 0.5 s step, from the white gyro noise alone
    q = 0.003**2 * 0.5
    late = np.flatnonzero(err > 30)
    k = late[0] if len(late) else len(err) - 1
    j = int(np.argmax(np.abs(upd[: k + 1])))
    r = s[j]["responsibilities"]
    right = "-"
    if r:
        c = s[j]["candidates"]["ids"][int(np.argmax(r))]
        right = np.hypot(*(true[c, :2] - true[j, :2])) <= 3
    print(f"{seed} {np.sqrt(np.mean(err**2)):6.1f} {t[idx[k]] if len(late) else np.nan:6.0f} | {upd[: k + 1].sum():+8.2f} {odo[: k + 1].sum():+7.2f}  |"
          f" {var[k]:8.3f} {np.diff(np.r_[0, var[: k + 1]]).sum() - q * (k + 1):8.3f} {q * (k + 1):8.4f} | {upd[j]:+.2f} ({t[idx[j]]:.0f} s, {max(r) if r else 0:.2f}, {s[j]['null_weight']:.2f}, {right})")
