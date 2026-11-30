"""Convert raw production traces into a common format.

Every trace becomes data/processed/<trace>/ with:
  tasks.csv.gz   one row per task:
                   task_id, arrival_s, duration_s, cpu, mem, censored, extra source columns
                   (arrival_s is seconds from trace start; cpu/mem units are in summary.json)
  load_5min.csv  5-minute bins: t_s, cpu_demand, mem_demand, arrivals, running
  summary.json   row counts, units, value ranges, assumptions

Units differ by trace (Azure: cores / GB; Google: fraction of largest machine;
Alibaba: cores / % of machine memory). The simulator config maps them onto VM capacities.
"""
from __future__ import annotations

import gzip
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

BIN_S = 300  # 5 minutes
WARMUP_S = 86_400  # Google load-series warm-up cut


# ---------------------------------------------------------------- common helpers
def _integral(edges: np.ndarray, a: np.ndarray, e: np.ndarray, v: np.ndarray) -> np.ndarray:
    """F(t) = sum_i v_i * |[a_i, e_i) intersect [0, t)| evaluated at every edge t (exact)."""
    def sum_v_min(x: np.ndarray) -> np.ndarray:     # sum_i v_i * min(t, x_i)
        o = np.argsort(x)
        xs, vs = x[o], v[o]
        cv = np.concatenate([[0.0], np.cumsum(vs)])
        cvx = np.concatenate([[0.0], np.cumsum(vs * xs)])
        k = np.searchsorted(xs, edges, side="left")   # number of x_i < t
        return cvx[k] + edges * (cv[-1] - cv[k])
    return sum_v_min(e) - sum_v_min(a)


def load_series(arrival: np.ndarray, end: np.ndarray, cpu: np.ndarray, mem: np.ndarray,
                horizon_s: float, count_arrival: np.ndarray | None = None) -> pd.DataFrame:
    """Time-weighted average demand of task intervals [arrival, end) in 5-min bins.

    count_arrival: optional bool mask; tasks with False still add demand but are not counted
    as arrivals (e.g. VMs already running when the trace starts).
    """
    nb = int(np.ceil(horizon_s / BIN_S))
    edges = np.arange(nb + 1, dtype=float) * BIN_S
    a = np.clip(arrival.astype(float), 0, edges[-1])
    e = np.clip(end.astype(float), 0, edges[-1])
    keep = e > a
    a, e = a[keep], e[keep]
    cols = {}
    for name, v in (("cpu_demand", cpu[keep]), ("mem_demand", mem[keep]), ("running", np.ones(len(a)))):
        cols[name] = np.diff(_integral(edges, a, e, v.astype(float))) / BIN_S
    counted = np.ones(len(arrival), bool) if count_arrival is None else np.asarray(count_arrival, bool)
    inwin = arrival[counted & (arrival >= 0) & (arrival < edges[-1])]
    arrivals = np.bincount((inwin // BIN_S).astype(int), minlength=nb)[:nb]
    return pd.DataFrame({"t_s": edges[:-1], **cols, "arrivals": arrivals})


def write(out: Path, tasks: pd.DataFrame, load: pd.DataFrame, info: dict) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    tasks.to_csv(out / "tasks.csv.gz", index=False, float_format="%.6g")
    load.to_csv(out / "load_5min.csv", index=False, float_format="%.6g")
    d = tasks["duration_s"]
    info.update({
        "n_tasks": int(len(tasks)),
        "n_censored": int(tasks["censored"].sum()),
        "load_span_days": round(float(load["t_s"].iloc[-1] - load["t_s"].iloc[0] + BIN_S) / 86400, 2),
        "n_bins_5min": int(len(load)),
        "duration_s_quantiles": {q: float(d.quantile(q)) for q in (0.1, 0.5, 0.9, 0.99)},
        "cpu_quantiles": {q: float(tasks["cpu"].quantile(q)) for q in (0.1, 0.5, 0.9, 0.99)},
        "mem_quantiles": {q: float(tasks["mem"].quantile(q)) for q in (0.1, 0.5, 0.9, 0.99)},
        "arrivals_per_5min": {"mean": float(load["arrivals"].mean()), "max": int(load["arrivals"].max())},
        "cpu_demand": {"mean": float(load["cpu_demand"].mean()), "min": float(load["cpu_demand"].min()),
                       "max": float(load["cpu_demand"].max())},
    })
    (out / "summary.json").write_text(json.dumps(info, indent=2))
    return info


# ---------------------------------------------------------------- Azure 2019 (V2)
AZURE_COLS = ["vmid", "subscriptionid", "deploymentid", "vmcreated", "vmdeleted", "maxcpu", "avgcpu",
              "p95maxcpu", "vmcategory", "vmcorecountbucket", "vmmemorybucket"]
AZURE_CORES = {"2": 2, "4": 4, "8": 8, "24": 24, ">24": 32}
AZURE_MEM = {"2": 2, "4": 4, "8": 8, "32": 32, "64": 64, ">64": 128}


def azure(raw: Path, out: Path) -> dict:
    df = pd.read_csv(raw / "trace_data_vmtable_vmtable.csv.gz", header=None, names=AZURE_COLS,
                     usecols=["vmcreated", "vmdeleted", "avgcpu", "p95maxcpu", "vmcategory",
                              "vmcorecountbucket", "vmmemorybucket"],
                     dtype={"vmcorecountbucket": str, "vmmemorybucket": str})
    horizon = float(df["vmdeleted"].max())
    cores = df["vmcorecountbucket"].map(AZURE_CORES).astype(float)
    mem = df["vmmemorybucket"].map(AZURE_MEM).astype(float)
    tasks = pd.DataFrame({
        "arrival_s": df["vmcreated"].astype(float),
        "duration_s": (df["vmdeleted"] - df["vmcreated"]).astype(float),
        "cpu": cores,                       # requested cores
        "mem": mem,                         # requested GB
        "util": df["avgcpu"] / 100.0,       # average CPU utilisation of the VM (0..1)
        "p95util": df["p95maxcpu"] / 100.0,
        "category": df["vmcategory"],
        # VMs alive at trace start (created at 0) or at the end are cut by the window
        "censored": ((df["vmcreated"] <= 0) | (df["vmdeleted"] >= horizon)).astype(int),
    }).sort_values("arrival_s", kind="stable").reset_index(drop=True)
    tasks.insert(0, "task_id", np.arange(len(tasks)))
    tasks = tasks[tasks["duration_s"] > 0]
    end = (tasks["arrival_s"] + tasks["duration_s"]).to_numpy()
    # load = actually used cores (requested cores x average utilisation), memory = requested GB
    load = load_series(tasks["arrival_s"].to_numpy(), end,
                       (tasks["cpu"] * tasks["util"]).to_numpy(), tasks["mem"].to_numpy(), horizon,
                       count_arrival=(tasks["arrival_s"] > 0).to_numpy())
    return write(out, tasks, load, {
        "trace": "azure2019_v2", "source": "Azure Public Dataset V2 vmtable",
        "units": {"cpu": "cores (bucket)", "mem": "GB (bucket)", "cpu_demand": "busy cores (cores*avgcpu)",
                  "mem_demand": "allocated GB"},
        "assumptions": ["core bucket '>24' -> 32", "memory bucket '>64' -> 128 GB",
                        "one VM = one task; arrival = vmcreated, duration = vmdeleted - vmcreated",
                        "VMs created at t<=0 or deleted at horizon are flagged censored",
                        "VMs already running at t=0 add load but are not counted as arrivals"],
    })


# ---------------------------------------------------------------- Google 2011
GOOGLE_COLS = ["ts", "missing", "job", "task", "machine", "event", "user", "sched_class", "priority",
               "cpu", "mem", "disk", "diff_machine"]
G_SUBMIT, G_SCHEDULE = 0, 1
G_END = {2: "evict", 3: "fail", 4: "finish", 5: "kill", 6: "lost"}
G_OFFSET_US = 600_000_000  # trace starts 600 s after timestamp 0


def google(raw: Path, out: Path) -> dict:
    parts = sorted(raw.glob("task_events-*.csv.gz"))
    frames = []
    for p in parts:
        f = pd.read_csv(p, header=None, names=GOOGLE_COLS,
                        usecols=["ts", "job", "task", "event", "sched_class", "priority", "cpu", "mem"],
                        dtype={"ts": "int64", "job": "int64", "task": "int32", "event": "int8",
                               "sched_class": "int8", "priority": "int8", "cpu": "float32", "mem": "float32"})
        frames.append(f[f["event"].isin([G_SUBMIT, G_SCHEDULE, *G_END])])
    ev = pd.concat(frames, ignore_index=True)
    ev = ev[ev["ts"] > 0]
    ev["t"] = (ev["ts"] - G_OFFSET_US) / 1e6
    horizon = float(ev["t"].max())
    key = ["job", "task"]
    sub = ev[ev["event"] == G_SUBMIT].groupby(key).agg(arrival_s=("t", "min"), cpu=("cpu", "max"),
                                                      mem=("mem", "max"), priority=("priority", "first"),
                                                      sched_class=("sched_class", "first"))
    sch = ev[ev["event"] == G_SCHEDULE].groupby(key)["t"].min().rename("start_s")
    endf = ev[ev["event"].isin(list(G_END))].sort_values("t").groupby(key).agg(end_s=("t", "last"),
                                                                            end_event=("event", "last"))
    t = sub.join(sch, how="inner").join(endf, how="left").reset_index()
    t["censored"] = t["end_s"].isna().astype(int)
    t["end_s"] = t["end_s"].fillna(horizon)
    t = t[(t["end_s"] > t["start_s"]) & t["cpu"].notna() & (t["cpu"] > 0)]
    tasks = pd.DataFrame({
        "arrival_s": t["arrival_s"],
        "duration_s": t["end_s"] - t["start_s"],       # running time (excludes Google's own queueing)
        "cpu": t["cpu"], "mem": t["mem"].fillna(0),
        "priority": t["priority"], "sched_class": t["sched_class"],
        "end_event": t["end_event"].map(G_END).fillna("running"),
        "censored": t["censored"],
    }).sort_values("arrival_s", kind="stable").reset_index(drop=True)
    tasks.insert(0, "task_id", np.arange(len(tasks)))
    end = (tasks["arrival_s"] + tasks["duration_s"]).to_numpy()
    load = load_series(tasks["arrival_s"].to_numpy(), end, tasks["cpu"].to_numpy(),
                       tasks["mem"].to_numpy(), horizon)
    # warm-up: tasks already running at trace start have no SUBMIT in the window, so early load is
    # under-counted; drop the first day and the trailing partial bin from the load series only.
    load = load[(load["t_s"] >= WARMUP_S) & (load["t_s"] + BIN_S <= horizon)].reset_index(drop=True)
    return write(out, tasks, load, {
        "trace": "google2011", "source": f"Google clusterdata-2011-2 task_events, {len(parts)} parts",
        "units": {"cpu": "requested CPU, fraction of largest machine", "mem": "fraction of largest machine",
                  "cpu_demand": "sum of requested CPU of running tasks"},
        "assumptions": ["task = (job, task index); arrival = first SUBMIT; duration = first SCHEDULE -> last "
                        "terminal event (evict/fail/finish/kill/lost)",
                        "tasks without a terminal event inside the window are censored at the horizon",
                        "tasks submitted before the trace start (ts=0) are dropped",
                        "load series starts after a 1-day warm-up (pre-existing tasks are missing before it)"],
    })


# ---------------------------------------------------------------- Alibaba 2018
ALI_COLS = ["task_name", "instance_num", "job_name", "task_type", "status", "start_time", "end_time",
            "plan_cpu", "plan_mem"]


def alibaba(raw: Path, out: Path) -> dict:
    tgz = raw / "batch_task.tar.gz"
    with tarfile.open(tgz) as tf:
        member = next(m for m in tf.getmembers() if m.name.endswith(".csv"))
        df = pd.read_csv(tf.extractfile(member), header=None, names=ALI_COLS)
    df = df[(df["status"] == "Terminated") & (df["end_time"] > df["start_time"]) & (df["start_time"] > 0)]
    df = df.dropna(subset=["plan_cpu", "plan_mem"])
    t0 = float(df["start_time"].min())
    horizon = float(df["end_time"].max() - t0)
    tasks = pd.DataFrame({
        "arrival_s": df["start_time"] - t0,
        "duration_s": (df["end_time"] - df["start_time"]).astype(float),
        "cpu": df["plan_cpu"] / 100.0 * df["instance_num"],   # cores for all instances of the task
        "mem": df["plan_mem"] / 100.0 * df["instance_num"],   # machine-memory fractions
        "instances": df["instance_num"],
        "censored": 0,
    }).sort_values("arrival_s", kind="stable").reset_index(drop=True)
    tasks.insert(0, "task_id", np.arange(len(tasks)))
    end = (tasks["arrival_s"] + tasks["duration_s"]).to_numpy()
    load = load_series(tasks["arrival_s"].to_numpy(), end, tasks["cpu"].to_numpy(),
                       tasks["mem"].to_numpy(), horizon)
    return write(out, tasks, load, {
        "trace": "alibaba2018", "source": "Alibaba cluster-trace-v2018 batch_task",
        "units": {"cpu": "cores (plan_cpu/100 x instances)", "mem": "normalised machine memory x instances",
                  "cpu_demand": "planned cores of running tasks"},
        "assumptions": ["only Terminated tasks; arrival = start_time (trace has no submit time)",
                        "a task's instances are treated as one aggregate request"],
    })


CONVERTERS = {"azure": azure, "google": google, "alibaba": alibaba}
_ = gzip  # gz handled by pandas
