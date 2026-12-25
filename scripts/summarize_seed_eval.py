#!/usr/bin/env python3
"""--seed-genome 回验汇总 v3：从 ga_logs/run_*/ 提取注入个体并配对汇总。

v2 的 no data 根因（2026-12-23 run 51272055500 artifact 实测）：
注入个体的基因向量（ga_genomes.csv 的 g0..g75）跨轮恒定，但
genome_hash 跨轮变化（227 轮中个体 0/1 各出现 225 个不同 hash，
与每轮借用的配卡组 comp/deck 一同变化），所以按硬编码 hash
认个体永远命中 0 次。hash 不是个体身份，基因向量才是。

v3 身份口径：ga_optimize 按 --seed-genome 的包序把种子注入
个体 0..n-1（日志「个体 i 注入外部参数包」），ga_genomes.csv
中 level=s 的行按个体序排列。故每轮取 s 行前 n 个 hash 分别
对应 n 个种子包；同时校验每个槽位的基因向量跨轮恒定——
不恒定说明注入顺序/口径已变，直接报错退出，不产出假汇总。

口径: 精评(f) fitness —— 个体×build 种子池均值, 按 (run,build) 去重。

用法: summarize_seed_eval.py <ga_logs> [种子包路径逗号分隔]
  第二参数与 workflow 的 seeds 输入同序，标签取文件名去 seed_ 前缀；
  缺省为 data/seeds/seed_r8champ.toml,data/seeds/seed_tpe_best.toml。
"""
import csv
import glob
import os
import sys
from collections import defaultdict
from statistics import mean, stdev

DEFAULT_SEEDS = "data/seeds/seed_r8champ.toml,data/seeds/seed_tpe_best.toml"


def seed_names(arg):
    names = []
    for path in arg.split(","):
        stem = os.path.splitext(os.path.basename(path.strip()))[0]
        if stem.startswith("seed_"):
            stem = stem[len("seed_"):]
        if stem:
            names.append(stem)
    return names


def fail(msg):
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(1)


root = sys.argv[1] if len(sys.argv) > 1 else "ga_logs"
names = seed_names(sys.argv[2] if len(sys.argv) > 2 else DEFAULT_SEEDS)
if not names:
    fail("no seed packs given")
if len(set(names)) != len(names):
    fail(f"duplicate seed labels: {names}")

runs = sorted(glob.glob(os.path.join(root, "run_*")))
if not runs:
    fail(f"no data: no run_* under {root}")

# 每轮: 槽位 -> hash（s 行前 n 个），并校验基因向量跨轮恒定
slot_vector = [None] * len(names)
run_targets = {}  # run -> {hash: name}
for r in runs:
    path = os.path.join(r, "ga_genomes.csv")
    if not os.path.exists(path):
        fail(f"no data: missing {path}")
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        s_rows = [row for row in csv.DictReader(f) if row.get("level") == "s"]
    if len(s_rows) < len(names):
        fail(f"{r}: only {len(s_rows)} screened individuals, "
             f"cannot hold {len(names)} injected seeds")
    targets = {}
    for slot, name in enumerate(names):
        row = s_rows[slot]
        vector = tuple(row.get(f"g{i}", "") for i in range(76))
        if slot_vector[slot] is None:
            slot_vector[slot] = vector
        elif vector != slot_vector[slot]:
            diff = sum(1 for a, b in zip(vector, slot_vector[slot]) if a != b)
            fail(f"{r}: slot {slot} ({name}) gene vector changed across runs "
                 f"({diff}/76 genes differ); injection order assumption broken, "
                 f"refusing to summarize mislabeled individuals")
        targets[row["genome_hash"]] = name
    if len(targets) != len(names):
        fail(f"{r}: injected slots share a genome_hash, cannot tell seeds apart")
    run_targets[os.path.basename(r)] = targets

per = defaultdict(lambda: defaultdict(dict))  # run -> name -> {build: fitness}
for r in runs:
    run = os.path.basename(r)
    targets = run_targets[run]
    path = os.path.join(r, "ga_detail.csv")
    if not os.path.exists(path):
        fail(f"no data: missing {path}")
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            name = targets.get(row.get("genome_hash", ""))
            if name is None or row.get("level") != "f":
                continue
            try:
                fit = float(row["fitness"])
            except (KeyError, ValueError):
                continue
            per[run][name][row["build"]] = fit

missing = [run for run in run_targets
           if any(not per[run].get(name) for name in names)]
if missing:
    fail(f"no data: {len(missing)}/{len(runs)} runs lack full-eval (f) rows "
         f"for every injected seed (first: {missing[0]})")

print(f"总轮数={len(runs)} 双方在场轮数={len(runs) - len(missing)}")
rows = []
for name in names:
    vals = [fv for v in per.values() for fv in v.get(name, {}).values()]
    sd = stdev(vals) if len(vals) > 1 else 0.0
    print(f"[{name}] build观测数={len(vals)} 精评fitness均值={mean(vals):.1f} ±{sd:.1f}")
    rows.append((name, len(vals), f"{mean(vals):.2f}", f"{sd:.2f}"))

if len(names) == 2:
    diffs, wins = [], 0
    for run, v in sorted(per.items()):
        fa = list(v.get(names[0], {}).values())
        fb = list(v.get(names[1], {}).values())
        if fa and fb:
            d = mean(fa) - mean(fb)
            diffs.append(d)
            if d > 0:
                wins += 1
    if not diffs:
        fail("no data: no paired runs to compare")
    sd = stdev(diffs) if len(diffs) > 1 else 0.0
    print(f"轮级配对差({names[0]}-{names[1]}): n={len(diffs)} "
          f"均值={mean(diffs):+.1f} ±{sd:.1f} 胜率={wins}/{len(diffs)}")
    rows.append((f"pair_{names[0]}_minus_{names[1]}", len(diffs),
                 f"{mean(diffs):+.2f}", f"{wins}/{len(diffs)}"))

out = os.path.join(root, "seed_eval_summary.csv")
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["name", "build_obs", "f_fitness_mean", "f_fitness_std"])
    for r in rows:
        w.writerow(r)
print("summary:", out)
