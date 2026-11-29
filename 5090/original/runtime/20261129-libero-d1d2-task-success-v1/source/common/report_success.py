"""Verify paired LIBERO rollouts and generate a completion-rate report."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from paper_style import BASELINE, EDGE, METHOD, paper_axis, use_venue


MODELS = {"pi05": "π0.5 LIBERO", "groot": "GR00T N1.7-3B LIBERO", "cogact": "CogACT Base"}
ARMS = ("D1", "D2")
TASK_NAMES = {0: "汤罐和番茄酱入篮", 9: "马克杯放进微波炉并关门"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(test, description):
    if not test:
        raise ValueError(description)


def first(record, *options, default=None):
    return next((record[key] for key in options if key in record), default)


def simulator_preflight(run):
    text = (run / "provenance/simulator-preflight.json").read_text(encoding="utf-8")
    receipt = json.loads(text[text.index("{"):])
    require(receipt["status"] == "PASS", "Shared simulator preflight")
    return {(task["task_id"], init["init_id"]): init for task in receipt["tasks"] for init in task["initial_states"]}


def events_for(source, episode):
    raw = first(episode, "queries", "query_rows", "query_records", "query_results")
    if isinstance(raw, list):
        return raw
    path = source.with_name("queries.json")
    if path.exists():
        raw = read(path)
        return raw if isinstance(raw, list) else raw["queries"]
    return []


def check_episode(run, model, path, fixture, max_steps):
    row = read(path)
    task = int(first(row, "task_id", "task_index"))
    init = int(first(row, "init_id", "initial_state_id", "episode"))
    arm = row["arm"]
    require(arm in ARMS and (task, init) in fixture, (path, "episode identity"))
    expected = fixture[task, init]
    seed = int(first(row, "seed", "episode_seed", "env_seed"))
    require(seed == expected["seed"], (path, "frozen episode seed"))
    identity = row.get("simulator_identity", {}) | row
    init_sha = first(identity, "initial_state_sha256", "initial_state_hash", "init_sha256", "initial_hash", "init_sha")
    settle_sha = first(identity, "settled_state_sha256", "settled_sim_sha256", "initial_sim_sha256",
                       "settled_sha256", "post_settle_sha256")
    require(init_sha == expected["init_sha256"], (path, "frozen LIBERO state SHA"))
    require(settle_sha == expected["sim_post_settle_sha256"], (path, "post-settle state versus independent preflight"))
    source = path.relative_to(run).as_posix()
    info = dict(model=model, arm=arm, task_id=task, init_id=init, seed=seed, initial_state_sha256=init_sha,
                settled_state_sha256=settle_sha, source=source)
    if row.get("error") or row.get("status", "COMPLETE") not in ("COMPLETE", "PASS"):
        return {**info, "error": row.get("error") or row.get("status", "ERROR")}, []
    steps = int(first(row, "steps", "simulator_steps", "control_steps", "num_steps", "actions_to_success_or_timeout"))
    success = row["success"]
    require(isinstance(success, bool) and 0 < steps <= max_steps and (success or steps == max_steps),
            (path, "success or control step count"))
    with np.load(path.with_name("trajectory.npz"), allow_pickle=False) as trajectory:
        controls = trajectory["applied_controls"] if "applied_controls" in trajectory else trajectory["executed_actions"]
        expected_steps = row.get("executed_simulator_steps", steps)
        require(steps <= expected_steps <= max_steps and controls.shape == (expected_steps, 7) and
                np.isfinite(controls).all(), (path, "raw applied controls"))
        if "success_predicate" in trajectory:
            flags = trajectory["success_predicate"]
            require(flags.shape == (expected_steps,) and flags.dtype.kind == "b", (path, "raw success flag geometry"))
            success_indices = np.flatnonzero(flags)
            require(bool(len(success_indices)) == success and (not success or success_indices[0]+1 == steps),
                    (path, "raw simulator success flags"))
    queries = events_for(path, row)
    cadence = int(first(row, "actions_per_query", "replan", "consumed_per_query"))
    require(cadence > 0 and len(queries) == (expected_steps + cadence-1)//cadence,
            (path, "query inventory versus actions actually sent to the simulator"))
    noises = []
    for index, q in enumerate(queries):
        query_index = int(first(q, "query_index", "query", "index"))
        seed_read = int(first(q, "query_seed", "noise_seed", "seed"))
        require(query_index == index and seed_read == seed*1000+index, (path, "noise seed", index, seed_read))
        noises.append(first(q, "noise_sha256", "noise_hash", "source_noise_sha256"))
        events = q["events"]
        require(len(events) == (4 if model == "groot" else 10), (path, "denoise step count", index))
        require(first(q, "graph_replay_count", "graph_replays", "cuda_graph_replays") == (5 if model == "groot" else 1),
                (path, "Graph replays", index))
        require(arm != "D2" or all(e["route"] == "compute" for e in events), (path, "D2 physical compute", index))
        require(index or all(e["route"] != "chunk" for e in events), (path, "episode cache reset"))
    require(queries and all(isinstance(noise, str) and len(noise) == 64 for noise in noises),
            (path, "missing per-query noise evidence"))
    hits = row.get("reuse_hits", {})
    if not isinstance(hits, dict):
        hits = {}
    adjacent, cross = (first(hits, "step", "adjacent", "adjacent_steps", "adjacent_step"),
                       first(hits, "chunk", "cross", "cross_query", "across_query"))
    if adjacent is None or cross is None:
        hit_counts = Counter(e.get("route") for query in queries for e in query.get("events", []))
        if not hit_counts:
            hit_counts = {"step": sum(q.get("adjacent_hits", 0) for q in queries),
                          "chunk": sum(q.get("cross_hits", 0) for q in queries)}
        adjacent = first(row, "adjacent_hits", "step_hits", default=hit_counts["step"])
        cross = first(row, "cross_hits", "chunk_hits", default=hit_counts["chunk"])
    require(arm == "D1" or (adjacent == 0 and cross == 0), (path, "D2 reuse must be zero"))
    if model == "cogact":
        info["clip_counts"] = row["actuator_clip_counts"]
    return dict(**info, success=success, steps=steps, queries=len(queries), cadence=cadence,
                adjacent_hits=adjacent, cross_hits=cross), noises


def wilson(count, n):
    z = 1.959963984540054
    p = count/n
    denominator = 1+z*z/n
    center = (p+z*z/(2*n))/denominator
    half_width = z*(p*(1-p)/n+z*z/(4*n*n))**.5/denominator
    return [0.0 if count == 0 else center-half_width, 1.0 if count == n else center+half_width]


def tally(pairs):
    n = len(pairs)
    table = {arm: sum(row[arm]["success"] for row in pairs) for arm in ARMS}
    return dict(n=n, arms={arm: dict(count=count, rate=count/n, wilson_95=wilson(count, n),
                adjacent_hits=sum(item[arm]["adjacent_hits"] for item in pairs),
                cross_hits=sum(item[arm]["cross_hits"] for item in pairs)) for arm,count in table.items()},
                d1_only=sum(p["D1"]["success"] and not p["D2"]["success"] for p in pairs),
                d2_only=sum(p["D2"]["success"] and not p["D1"]["success"] for p in pairs))


def collect(run, attempts):
    fixture = simulator_preflight(run)
    protocol = read(run / "provenance/protocol.json")
    require(sha256((run / "provenance/comparison.md").read_bytes()).hexdigest() == protocol["comparison_sha256"],
            "Frozen comparison config SHA-256")
    scheduled = {(task,init) for task in protocol["task_ids"] for init in protocol["init_ids"]}
    episode_rows, report = [], {}
    for model, rel in attempts.items():
        files = sorted((run / rel).rglob("episode.json"))
        seen, errors, noise, encountered = {}, [], {}, set()
        for path in files:
            row, hashes = check_episode(run, model, path, fixture, protocol["max_control_steps"])
            key = (row["task_id"], row["init_id"], row["arm"])
            require(key not in encountered, (path, "duplicate episode key"))
            encountered.add(key)
            if row.get("error"):
                errors.append(row)
            else:
                seen[key], noise[key] = row, hashes
        pairs = []
        for task, init in sorted(scheduled):
            keys = [(task, init, arm) for arm in ARMS]
            if not all(key in seen for key in keys):
                continue
            pair = {key[-1]: seen[key] for key in keys}
            require(pair["D1"]["settled_state_sha256"] and pair["D1"]["settled_state_sha256"] ==
                    pair["D2"]["settled_state_sha256"], (model, task, init, "post-settle D1/D2 simulator state"))
            common = min(len(noise[key]) for key in keys)
            require(noise[keys[0]][:common] == noise[keys[1]][:common], (model, task, init, "common action-noise SHA"))
            pairs.append(dict(task_id=task, init_id=init, shared_queries=common, **pair))
        episode_rows.extend(seen.values())
        episode_rows.extend(errors)
        result = dict(status="PASS" if len(pairs) == len(scheduled) else ("PARTIAL" if pairs else "NOT RUN"),
                      source=rel, goal=len(scheduled), valid_rollouts=len(seen),
                      unpaired_rollouts=len(seen)-2*len(pairs), errors=errors, pairs=pairs)
        if pairs:
            result.update(tally(pairs))
            cadences = {p[a]["cadence"] for p in pairs for a in ARMS}
            require(len(cadences) == 1, (model, "one action cadence per evaluation"))
            result["actions_per_query"] = next(iter(cadences))
            result["tasks"] = {task: tally(rows) for task in protocol["task_ids"]
                               if (rows := [p for p in pairs if p["task_id"] == task])}
            if model == "cogact":
                result["actuator_clipping"] = {arm: dict(control_steps=sum(p[arm]["steps"] for p in pairs),
                    xyz_rotvec=np.sum([p[arm]["clip_counts"] for p in pairs], axis=0).tolist()) for arm in ARMS}
        report[model] = result
    return protocol, report, episode_rows


def chart(report, out):
    models = [model for model in MODELS if report.get(model, {}).get("pairs")]
    if not models:
        return
    use_venue("ieee")
    plt.rcParams["svg.fonttype"] = "none"
    fig, ax = plt.subplots(figsize=(5.9, 1.35+0.5*len(models)), layout="constrained")
    paper_axis(ax, grid_axis="x")
    ax.set(yticks=list(range(len(models))), yticklabels=[MODELS[m]+(" (zero-shot)" if m == "cogact" else "")
                                                       for m in models],
           xlim=(-.015,1.165), ylim=(len(models)-0.48,-0.52), xlabel="Task completion rate")
    ax.set_xticks(np.linspace(0,1,6))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for index, model in enumerate(models):
        for arm, offset, face, marker in (("D1", -.13, METHOD, "D"), ("D2", .13, BASELINE, "o")):
            total = report[model]["n"]
            result = report[model]["arms"][arm]
            lo, hi = result["wilson_95"]
            p = result["rate"]
            ax.errorbar(p,index+offset,xerr=[[p-lo],[hi-p]],fmt=marker,mfc=face,mec=EDGE,mew=.55,ms=4.8,
                        color=EDGE,elinewidth=.75,capsize=2,label=arm if index == 0 else None)
            ax.annotate(f'{result["count"]}/{total}', (hi,index+offset), xytext=(4,0), textcoords="offset points",va="center")
    ax.legend(loc="lower right", ncol=2)
    for suffix in ("svg", "pdf"):
        fig.savefig(out / f"success-rate.{suffix}", bbox_inches="tight", pad_inches=.11)
    plt.close(fig)


def write_csv(path, rows):
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def webpage(report, protocol, out, sensitivity=None, replay=None):
    def format_scope(result):
        n = result["n"]
        return "".join(f'<td>{item["count"]}/{n} ({item["rate"]:.0%})</td>'
                       for arm in ARMS for item in [result["arms"][arm]]) + f'<td>{result["d1_only"]} / {result["d2_only"]}</td>'

    combined, stratified = [], []
    for model, label in MODELS.items():
        data = report.get(model, {"status": "NOT RUN", "source": "arms/"})
        title = label + (" · Panda 零样本诊断" if model == "cogact" else "")
        numbers = format_scope(data) if data.get("pairs") else f'<td colspan="3">{escape(data["status"])}</td>'
        if "arms" in data:
            d1 = data["arms"]["D1"]
            numbers += f'<td>{d1["adjacent_hits"]} / {d1["cross_hits"]}</td>'
        else:
            numbers += "<td>—</td>"
        coverage = f'{len(data.get("pairs", []))}/{data.get("goal", 10)} 对'
        if data.get("status") != "PASS":
            coverage += f' · {data["status"]}'
        cadence = data.get("actions_per_query", "—")
        combined.append(f'<tr><th>{escape(title)}</th>{numbers}<td>{cadence}</td><td>{coverage} · <a href="../{escape(data["source"],quote=True)}/">原始目录</a></td></tr>')
        for task, row in data.get("tasks", {}).items():
            stratified.append(f'<tr><th>{escape(label)}</th><td>{TASK_NAMES[task]}</td>{format_scope(row)}</tr>')
    image = ('<figure><img src="success-rate.svg" alt="各模型 D1 和 D2 的任务完成率与 Wilson 区间">'
             '<figcaption>点为回合完成比例，横线为 Wilson 95% 区间。区间描述本次小样本。'
             '<a href="success-rate.svg">SVG</a> · <a href="success-rate.pdf">PDF</a></figcaption></figure>') if stratified else ""
    sensitivity_section = ""
    if sensitivity and sensitivity.get("pairs"):
        rel = escape(sensitivity["source"], quote=True)
        sensitivity_section = f'''<section><h2>π0.5 · OpenPI 预处理与控制频率复测</h2>
<p>同一专用前端使用 PIL 双线性缩放，每次只执行前 5 个动作。仍使用 520 步上限、同一批初始状态和相同配对路线规则。</p>
<div class="scroll"><table><thead><tr><th>范围</th><th>D1</th><th>D2</th><th>仅 D1／仅 D2 成功</th></tr></thead>
<tbody><tr><th>全部配对</th>{format_scope(sensitivity)}</tr>
{''.join(f'<tr><th>{TASK_NAMES[task]}</th>{format_scope(row)}</tr>' for task,row in sensitivity["tasks"].items())}
</tbody></table></div><p><a href="../{rel}/">补充回合原始目录</a></p></section>'''
    replay_links = ""
    if replay:
        replay_links = " · ".join(f'<a href="../{escape(path,quote=True)}">{escape(Path(path).stem)}</a>' for path in replay)
        replay_links = f'<p>保存动作的独立 MuJoCo CPU 复演记录。{replay_links}</p>'
    clip_note = ""
    clip = report.get("cogact", {}).get("actuator_clipping")
    if clip:
        axes = [" / ".join(f'{value/clip[arm]["control_steps"]:.0%}' for value in clip[arm]["xyz_rotvec"][:3]) for arm in ARMS]
        clip_note = f'<p>CogACT 零样本诊断的平移控制裁剪比例，按 X／Y／Z 轴为 D1 {axes[0]}，D2 {axes[1]}。原始动作和裁剪标志保存在逐回合轨迹。</p>'
    html = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Xubo RTX 5090 · LIBERO D1/D2 任务完成率</title><style>
:root{{font:16px system-ui,'Microsoft YaHei',sans-serif;background:#edf1f5;color:#1f2937}}*{{box-sizing:border-box}}
body{{margin:0}}main{{max-width:1040px;margin:auto;padding:28px}}header,section{{margin:0 0 17px;padding:20px 24px;background:#fff;border:1px solid #dbe2ea;border-radius:12px}}
header{{border-top:5px solid #245477}}h1{{margin:0 0 8px;font-size:clamp(1.5rem,4vw,2.35rem)}}h2{{font-size:1.22rem;margin:0 0 12px}}
p,li{{line-height:1.55}}a{{color:#124973;text-underline-offset:3px}}.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;white-space:nowrap;font-size:.92rem}}
thead{{background:#edf3f8}}th,td{{text-align:left;padding:9px 10px;border-bottom:1px solid #e0e7ee}}
figure{{margin:18px 0 0;max-width:720px}}img{{width:100%}}figcaption{{color:#455466;font-size:.86rem}}
@media(max-width:640px){{main{{padding:11px}}header,section{{padding:15px}}}}</style><main>
<header><h1>LIBERO 闭环任务完成率</h1><p>Xubo 实体 RTX 5090 · LIBERO-10 · 两个任务，每个任务五个官方初始状态。D1 开启两级复用，D2 完整执行去噪。</p></header>
<section><h2>配对成功率</h2><div class="scroll"><table><thead><tr><th>模型</th><th>D1</th><th>D2</th><th>仅 D1／仅 D2 成功</th><th>D1 相邻／跨查询命中</th><th>动作／查询</th><th>证据</th></tr></thead><tbody>{''.join(combined)}</tbody></table></div>{image}</section>
<section><h2>分任务结果</h2><div class="scroll"><table><thead><tr><th>模型</th><th>任务</th><th>D1</th><th>D2</th><th>仅 D1／仅 D2 成功</th></tr></thead><tbody>{''.join(stratified)}</tbody></table></div></section>
{sensitivity_section}
<section><h2>评测条件</h2><ul><li>每对从同一初始状态、环境种子和逐查询噪声开始。两臂分别执行动作并按各自最新观测闭环推理。</li><li>模拟器的 <code>check_success()</code> 首次为真计为成功，最长 {protocol["max_control_steps"]} 个控制步。每回合开头清空复用状态。</li>
<li>π0.5 以 D2 实际选出的逐查询路线锁定配对 D1。D2 首次成功后的继续回放用于收集完整路线。GR00T 和 CogACT 使用 exact-v8 锁定路线。三模型两臂均实际执行 GPU 打分和 Graph。</li>
<li>CogACT 使用原 CogACT Base Fractal 权重和反归一化，通过确定性的笛卡尔控制适配驱动 LIBERO Panda。该行反映此零样本设置。参见 <a href="https://github.com/microsoft/CogACT/blob/main/sim_cogact/cogact_policy.py">CogACT 官方控制代码</a>。</li></ul>
{clip_note}{replay_links}<p><a href="episodes.csv">逐回合 CSV</a> · <a href="report.json">结果与配对 JSON</a> · <a href="../provenance/protocol.json">冻结协议</a> · <a href="../README.md">复现与限制</a></p></section></main></html>'''
    (out / "index.html").write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--attempt", action="append", default=[], metavar="MODEL=RUN_RELATIVE_PATH")
    parser.add_argument("--pi05-sensitivity", metavar="RUN_RELATIVE_PATH")
    args = parser.parse_args()
    attempts = {"pi05":"arms/pi05/closed-loop-v1", "groot":"arms/groot/paired-v1",
                "cogact":"arms/cogact/libero-fractal-zero-shot-v2"}
    attempts.update(item.split("=", 1) for item in args.attempt)
    protocol, report, episodes = collect(args.run, attempts)
    out = args.run / "report"
    out.mkdir(exist_ok=True)
    sensitivity = None
    if args.pi05_sensitivity:
        _, extra, extra_rows = collect(args.run, {"pi05": args.pi05_sensitivity})
        sensitivity = extra["pi05"]
        episodes = [dict(row, protocol="main") for row in episodes] + [dict(row, protocol="pi05_sensitivity") for row in extra_rows]
    receipts = {}
    for path in sorted((args.run / "provenance").glob("cpu-replay-*.json")):
        data = read(path)
        receipts[path.relative_to(args.run).as_posix()] = {k: data[k] for k in ("replay_count", "exact_success_and_step_matches")}
    (out / "report.json").write_text(json.dumps(dict(protocol=protocol, models=report, pi05_sensitivity=sensitivity,
                                                    independent_cpu_replay=receipts), indent=2,
                                                ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    if episodes:
        write_csv(out / "episodes.csv", episodes)
    chart(report, out)
    webpage(report, protocol, out, sensitivity, receipts)


if __name__ == "__main__":
    main()
