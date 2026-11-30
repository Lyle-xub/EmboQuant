"""Compare the VLM W4 floor with the original paired LIBERO rollouts."""

import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT.parent / "20261129-libero-d1d2-task-success-v1"
sys.path.insert(0, str(BASE / "source/common"))

from report_success import ARMS, MODELS, TASK_NAMES, collect, events_for, first, read, require, wilson, write_csv
from paper_style import BASELINE, EDGE, METHOD, paper_axis, use_venue


VLM_SLOTS = {"pi05": 45, "groot": 40, "cogact": 83}
LOCKED_PROMOTIONS = {"groot": 10, "cogact": 23}


def read_queries(root, row):
    path = root / row["source"]
    return events_for(path, read(path))


def check_floor(model, episode, queries):
    path = episode["source"]
    totals = Counter({"promotions": 0, "vlm_slots": 0, "actual_w2": 0,
                      "all_executed_promotions": 0, "all_executed_vlm_slots": 0})
    per_slot = Counter()
    slot_labels = None
    for q in queries:
        receipt = q["vlm_floor"]
        labels, before, after = (receipt[field] for field in ("slot_labels", "original_widths", "executed_widths"))
        if slot_labels is None:
            slot_labels = labels
        require(labels == slot_labels and len(set(labels)) == len(labels) == VLM_SLOTS[model], (path, "stable VLM slot labels"))
        require(len(labels) == len(before) == len(after) and set(before) <= {2,4,6,8},
                (path, "VLM slots must have measured precision"))
        require(after == [4 if b == 2 else b for b in before], (path, "only W2 -> W4 is permitted"))
        require(receipt["promotions"] == before.count(2) and after.count(2) == 0, (path, "VLM floor dispatch"))
        if model in LOCKED_PROMOTIONS:
            require(receipt["promotions"] == LOCKED_PROMOTIONS[model], (path, "locked pre-floor VLM slots"))
        totals.update(all_executed_promotions=receipt["promotions"], all_executed_vlm_slots=len(labels), actual_w2=after.count(2))
        after_success = q.get("after_first_success", False)
        if model == "pi05":
            require(after_success == (episode["success"] and q["action_index"] >= episode["steps"]),
                    (path, "first-success scoring boundary"))
        if not after_success:
            totals.update(promotions=receipt["promotions"], vlm_slots=len(labels))
            per_slot.update(label for label, width in zip(labels, before, strict=True) if width == 2)
    return dict(totals, promoted_by_slot=dict(sorted(per_slot.items())))


def prepare(run, baseline, attempts, cogact_same_cache_original=None):
    protocol, floor, _ = collect(run, attempts)
    original = read(baseline / "report/report.json")
    require(protocol == original["protocol"], "Preserved rollout protocol")
    cache_proof = None
    if cogact_same_cache_original:
        _, original_cogact, _ = collect(run, {"cogact": cogact_same_cache_original})
        joint = (run / cogact_same_cache_original).parent
        require(joint == (run / attempts["cogact"]).parent, "CogACT same-process raw sibling paths")
        cache_proof = read(joint / "summary.json")
        require(cache_proof["status"] == "PASS" and cache_proof["same_native_fp8_gemm_runner"] is True and
                len(cache_proof["frozen_fp8_shapes"]) == 17 and cache_proof["shared_graph_executables"] > 0,
                "CogACT same-process frozen FP8 runner proof")
    comparison, flat = {}, []
    for model in MODELS:
        old = original["models"].get(model, {})
        old_root = baseline
        if model == "cogact" and cogact_same_cache_original:
            old = original_cogact[model]
            old_root = run
        new = floor[model]
        old_pairs = {(p["task_id"],p["init_id"]):p for p in old.get("pairs", [])}
        checked, model_totals = [], {arm: Counter() for arm in ARMS}
        seen_cogact_graphs = {"original": set(), "floor4": set()}
        for pair in new.get("pairs", []):
            key = (pair["task_id"],pair["init_id"])
            require(key in old_pairs, (model, key, "no valid original pair"))
            original_pair = old_pairs[key]
            shared_floor = min(pair[arm]["queries"] for arm in ARMS)
            floor_by_arm = {arm: read_queries(run, pair[arm]) for arm in ARMS}
            for i in range(shared_floor):
                a, b = (floor_by_arm[arm][i]["vlm_floor"] for arm in ARMS)
                require(a["slot_labels"] == b["slot_labels"] and a["original_widths"] == b["original_widths"] and
                        a["executed_widths"] == b["executed_widths"], (model, key, i, "D1/D2 VLM matched route"))
                require([e["bits"] for e in floor_by_arm["D1"][i]["events"]] ==
                        [e["bits"] for e in floor_by_arm["D2"][i]["events"]], (model, key, i, "D1/D2 denoise precision"))
            for arm in ARMS:
                before, after = original_pair[arm], pair[arm]
                require(all(before[k] == after[k] for k in ("seed", "initial_state_sha256", "settled_state_sha256", "cadence")),
                        (model, arm, key, "original-to-floor episode pairing"))
                original_queries = read_queries(old_root, before)
                floor_queries = floor_by_arm[arm]
                if model == "cogact" and cache_proof:
                    for mode, queries in (("original", original_queries), ("floor4",floor_queries)):
                        seen_cogact_graphs[mode].update(q["graph_entry_id"] for q in queries)
                for qa, qb in zip(original_queries, floor_queries):
                    require(first(qa, "noise_sha256", "noise_hash", "source_noise_sha256") ==
                            first(qb, "noise_sha256", "noise_hash", "source_noise_sha256"), (model, arm, key, "original-to-floor noise"))
                    if model != "pi05":
                        require([e["bits"] for e in qa["events"]] == [e["bits"] for e in qb["events"]],
                                (model, arm, key, "exact-v8 action width schedule"))
                proof = check_floor(model, after, floor_queries)
                model_totals[arm].update({name: count for name, count in proof.items() if name != "promoted_by_slot"})
                flat.append(dict(model=model, task_id=key[0], init_id=key[1], arm=arm,
                    original_success=before["success"], w4_floor_success=after["success"], original_steps=before["steps"],
                    w4_floor_steps=after["steps"], original_adjacent_hits=before["adjacent_hits"],
                    original_cross_hits=before["cross_hits"], floor_adjacent_hits=after["adjacent_hits"],
                    floor_cross_hits=after["cross_hits"], original_run=old_root.name, original_source=before["source"],
                    w4_floor_source=after["source"], original_queries=before["queries"], w4_floor_queries=after["queries"],
                    comparable_query_noise=min(len(original_queries),len(floor_queries)), **proof))
            checked.append(pair)
        n = len(checked)
        compare = {arm: summarize([r for r in flat if r["model"] == model and r["arm"] == arm]) for arm in ARMS}
        task_rows = {task: {arm: summarize([r for r in flat if r["model"] == model and r["arm"] == arm and r["task_id"] == task])
                           for arm in ARMS} for task in protocol["task_ids"]}
        if n:
            require(all(model_totals[a]["promotions"] > 0 for a in ARMS), (model, "nothing was promoted"))
        comparison[model] = dict(status=new["status"], pairs=n, goal=new["goal"], source=new["source"],
                                 original_run=old_root.name, original_source=old.get("source"),
                                 arms=compare, tasks=task_rows, dispatch=model_totals, floor_d1_only_pairs=new.get("d1_only", 0),
                                 floor_d2_only_pairs=new.get("d2_only", 0))
        if model == "cogact" and cache_proof:
            used = seen_cogact_graphs["original"] | seen_cogact_graphs["floor4"]
            shared = seen_cogact_graphs["original"] & seen_cogact_graphs["floor4"]
            require(shared and len(used) <= cache_proof["shared_graph_executables"], "CogACT actual reuse of captured graph executables")
            comparison[model]["same_cache_proof"] = dict(path=(joint / "summary.json").relative_to(run).as_posix(),
                shared_graph_ids=sorted(shared), frozen_fp8_shapes=cache_proof["frozen_fp8_shapes"])
    return comparison, flat


def summarize(rows):
    if not rows:
        return None
    n = len(rows)
    original = sum(r["original_success"] for r in rows)
    floor = sum(r["w4_floor_success"] for r in rows)
    return dict(n=n, original=original, floor=floor, delta_pp=100*(floor-original)/n,
                gains=sum(not r["original_success"] and r["w4_floor_success"] for r in rows),
                losses=sum(r["original_success"] and not r["w4_floor_success"] for r in rows),
                original_queries=sum(r["original_queries"] for r in rows),
                w4_floor_executed_queries=sum(r["w4_floor_queries"] for r in rows),
                original_adjacent=sum(r["original_adjacent_hits"] for r in rows),
                original_cross=sum(r["original_cross_hits"] for r in rows),
                floor_adjacent=sum(r["floor_adjacent_hits"] for r in rows), floor_cross=sum(r["floor_cross_hits"] for r in rows))


def chart(data, out):
    selected = [m for m in MODELS if data[m]["pairs"]]
    if not selected:
        return
    use_venue("ieee")
    plt.rcParams["svg.fonttype"] = "none"
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 1.75+.42*len(selected)), sharex=True, sharey=True, layout="constrained")
    for ax, arm in zip(axes, ARMS, strict=True):
        paper_axis(ax, grid_axis="x")
        ax.set(title=arm, ylabel="", xlabel="Task completion rate", xlim=(-.016,1.13), ylim=(len(selected)-.55,-.45),
               yticks=range(len(selected)), yticklabels=[MODELS[m]+(" (zero-shot)" if m == "cogact" else "") for m in selected])
        ax.set_xticks([0,.25,.5,.75,1])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        for index, model in enumerate(selected):
            rates = data[model]["arms"][arm]
            n = rates["n"]
            for label, offset, color, marker in (("original",-.13,BASELINE,"o"),("floor",.13,METHOD,"D")):
                count = rates[label]
                lo, hi = wilson(count,n)
                p = count/n
                ax.errorbar(p,index+offset,xerr=[[p-lo],[hi-p]],fmt=marker,mfc=color,mec=EDGE,mew=.55,ms=4.9,
                            color=EDGE,elinewidth=.8,capsize=2,label={"original":"Original","floor":"VLM W4 floor"}[label] if not index else None)
                ax.annotate(f"{count}/{n}", (hi,index+offset), xytext=(4,0), textcoords="offset points", va="center")
    axes[1].legend(loc="lower right",ncol=2)
    for suffix in ("svg","pdf"):
        fig.savefig(out / f"vlm-floor-success.{suffix}", bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def webpage(data, out, baseline_href, same_cache_original=False, replay=None):
    table, details, dispatch = [], [], []
    for model, label in MODELS.items():
        row = data[model]
        label += " · Panda 零样本" if model == "cogact" else ""
        if not row["pairs"]:
            table.append(f'<tr><th>{escape(label)}</th><td colspan="5">{row["status"]}</td></tr>')
            continue
        for arm, r in row["arms"].items():
            table.append(f'<tr><th>{escape(label)}</th><td>{arm}</td><td>{r["original"]}/{r["n"]}</td><td>{r["floor"]}/{r["n"]}</td>'
                         f'<td>{r["delta_pp"]:+.0f}</td><td>{r["gains"]} / {r["losses"]}</td></tr>')
            raw = row["dispatch"][arm]
            dispatch.append(f'<tr><th>{escape(label)}</th><td>{arm}</td><td>{raw["promotions"]:,} / {raw["vlm_slots"]:,}</td>'
                            f'<td>{raw["actual_w2"]}</td><td>{r["original_adjacent"]} / {r["original_cross"]}</td>'
                            f'<td>{r["floor_adjacent"]} / {r["floor_cross"]}</td></tr>')
        for task, arms in row["tasks"].items():
            if not arms["D1"]:
                continue
            cells = ''.join(f'<td>{stats["original"]}/{stats["n"]} → {stats["floor"]}/{stats["n"]}</td>' for stats in arms.values())
            details.append(f'<tr><th>{escape(label)}</th><td>{TASK_NAMES[task]}</td>{cells}</tr>')
    img = ('<figure><img src="vlm-floor-success.svg" alt="原配置与 VLM 最低 W4 的完成率和 Wilson 区间">'
           '<figcaption>点为观测成功比例，横线为 Wilson 95% 区间。<a href="vlm-floor-success.svg">SVG</a> · '
           '<a href="vlm-floor-success.pdf">PDF</a></figcaption></figure>') if dispatch else ""
    cogact_note = ""
    if same_cache_original:
        row = data["cogact"]
        paired = escape(row["original_source"], quote=True)
        floor = escape(row["source"], quote=True)
        cogact_note = (f'<p>CogACT 主表由同一进程重跑原配置和最低 W4，四组共用实际冻结 FP8 算法缓存。'
                       f'<a href="../{paired}/">同缓存原配置</a> · <a href="../{floor}/">同缓存最低 W4</a>。另保留首次'
                       f'运行的 <a href="../arms/cogact/libero-fractal-floor4-v1/summary.json">独立调优对照</a>。</p>')
    replay_note = ""
    if replay:
        sources = " · ".join(f'<a href="../{escape(path,quote=True)}">{escape(Path(path).stem)}</a>' for path in replay)
        replay_note = f'<p>保存动作的独立 MuJoCo CPU 复演记录。{sources}</p>'
    html = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Xubo RTX 5090 · VLM 最低 W4</title><style>
:root{{font:16px system-ui,'Microsoft YaHei',sans-serif;background:#edf2f6;color:#1a2634}}body{{margin:0}}main{{max-width:1140px;padding:28px;margin:auto}}
header,section{{margin:0 0 17px;padding:20px 26px;border:1px solid #dde4ec;background:#fff;border-radius:12px}}header{{border-top:5px solid #214f73}}
h1{{margin:0 0 8px;font-size:clamp(1.6rem,4vw,2.4rem)}}h2{{font-size:1.2rem;margin:0 0 11px}}p,li{{line-height:1.55}}a{{color:#174b72;text-underline-offset:3px}}
.table{{overflow:auto}}table{{width:100%;border-collapse:collapse;white-space:nowrap;font-size:.92rem;font-variant-numeric:tabular-nums}}
th,td{{border-bottom:1px solid #e4eaf1;padding:8px 10px;text-align:left}}thead{{background:#edf3f7}}figure{{margin:17px 0 0;max-width:870px}}img{{width:100%}}figcaption{{color:#43566a;font-size:.85rem}}
@media(max-width:650px){{main{{padding:12px}}header,section{{padding:15px}}}}</style><main>
<header><h1>VLM 禁用 W2 的闭环对照</h1><p>实体 RTX 5090 · LIBERO-10 · 两任务各五个官方初始状态。原选 W2 的 VLM 槽提升到 W4，其余位宽与动作去噪策略沿用。</p></header>
<section><h2>任务完成率</h2><div class="table"><table><thead><tr><th>模型</th><th>复用</th><th>原配置</th><th>VLM 最低 W4</th><th>变化（百分点）</th><th>由失败转成功／由成功转失败</th></tr></thead><tbody>{''.join(table)}</tbody></table></div>{img}</section>
<section><h2>分任务</h2><div class="table"><table><thead><tr><th>模型</th><th>任务</th><th>D1 原配置 → 最低 W4</th><th>D2 原配置 → 最低 W4</th></tr></thead><tbody>{''.join(details)}</tbody></table></div></section>
<section><h2>GPU 分派与两级复用</h2><div class="table"><table><thead><tr><th>模型</th><th>组别</th><th>晋升槽／全部 VLM 槽</th><th>实际 VLM W2</th><th>原相邻／跨查询</th><th>新相邻／跨查询</th></tr></thead><tbody>{''.join(dispatch)}</tbody></table></div>
<p>晋升槽和复用按第一次成功或回合超时的计分范围累计。检查实际 VLM W2 覆盖全部 Graph 回放。π0.5 按新 D2 观测产生的路线与 D1 配对，继续使用 10 动作主设置。D2 首次成功后只继续收集参考分派。GR00T 和 CogACT 的动作去噪各步沿用锁定配置。CogACT 继续使用 Fractal→Panda 的零样本控制适配。<a href="../arms/pi05/closed-loop-v1/vlm-coverage-audit.json">π0.5 全 VLM 核验</a> · <a href="../provenance/groot-floor4-v2-projection-floor.json">GR00T 投影核验</a></p>{cogact_note}{replay_note}
<p><a href="{escape(baseline_href,quote=True)}">原配置报告</a> · <a href="comparison-episodes.csv">配对回合 CSV</a> · <a href="report.json">完整 JSON</a> · <a href="../README.md">复现和原始证据</a></p></section></main></html>'''
    (out / "index.html").write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--attempt", action="append", default=[], metavar="MODEL=RUN_RELATIVE_PATH")
    parser.add_argument("--cogact-same-cache-original", metavar="RUN_RELATIVE_PATH")
    args = parser.parse_args()
    attempts = dict(pi05="arms/pi05/closed-loop-v1", groot="arms/groot/floor4-v2", cogact="arms/cogact/libero-fractal-floor4-v1")
    attempts.update(item.split("=",1) for item in args.attempt)
    data, rows = prepare(args.run, BASE, attempts, args.cogact_same_cache_original)
    out = args.run / "report"
    out.mkdir(exist_ok=True)
    replay = {}
    for path in sorted((args.run / "provenance").glob("cpu-replay-*.json")):
        receipt = read(path)
        replay[path.relative_to(args.run).as_posix()] = {k:receipt[k] for k in ("replay_count", "exact_success_and_step_matches")}
    (out / "report.json").write_text(json.dumps(dict(models=data, episodes=rows, independent_cpu_replay=replay),
                                               indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    if rows:
        write_csv(out / "comparison-episodes.csv", rows)
    chart(data, out)
    webpage(data, out, f"../../{BASE.name}/report/index.html", bool(args.cogact_same_cache_original), replay)


if __name__ == "__main__":
    main()
