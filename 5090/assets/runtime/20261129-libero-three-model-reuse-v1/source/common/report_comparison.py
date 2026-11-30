"""Generate the RTX 5090 LIBERO HTML report and publication figures from verified samples."""

import argparse
import csv
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from audit_controls import read, require, sha
from paper_style import BASELINE, EDGE, METHOD, ORANGE, paper_axis, use_venue


NAMES = {"pi05": "π0.5 LIBERO", "groot": "GR00T N1.7-3B LIBERO", "cogact": "CogACT Base"}
INTERNAL_SHAPES = {"pi05": "10×32", "groot": "40×132", "cogact": "16×7"}
LABELS = {"A": "原生 Eager", "B": "原生 16-bit · TorchInductor + CUDA Graph", "C": "公开 FlashRT 16-bit",
          "D1": "实时 QG128 · 开两级复用", "D2": "实时 QG128 · 关两级复用"}
FACES = {"A": BASELINE, "B": BASELINE, "C": ORANGE, "D1": METHOD, "D2": METHOD}
MARKERS = {"A": "o", "B": "s", "C": "^", "D1": "D", "D2": "v"}


def summarize(values):
    v = np.asarray(values, dtype=np.float64)
    require(len(v) == 24 and np.isfinite(v).all(), "Expected 24 finite observations")
    pct = {f"p{p}_ms": float(np.percentile(v, p)) for p in (10, 50, 90, 95)}
    return dict(n=len(v), **pct, min_ms=float(v.min()), max_ms=float(v.max()))


def write_csv(path, rows):
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_evidence(run):
    controls = read(run / "provenance/abc-audit.json")["arms"]
    pairs = read(run / "provenance/d-pair-audit.json")
    with (run / "provenance/d-timing-samples.csv").open(newline="", encoding="utf-8") as stream:
        new = list(csv.DictReader(stream))
    rows, raw, differences, weights = [], [], [], {}
    for model in NAMES:
        for arm, label in LABELS.items():
            row = dict(model=model, arm=arm, label=label)
            origin = controls.get(f"{model}/{arm}")
            if origin and origin["status"] == "NOT RUN":
                rows.append({**row, **origin, "n": 0})
                continue
            if origin:
                path = run / origin["samples"]
                require(all(sha(path.with_name(name)) == digest for name, digest in origin["files"].items()),
                        (model, arm, "historical snapshot changed"))
                records = read(path)
                if isinstance(records, dict):
                    records = records["samples"]
                samples = [dict(model=model, arm=arm, rep=r["rep"], index=r["index"], wall_ms=r[origin["latency_field"]])
                           for r in records]
                location, status = origin["samples"], "历史实测 · 已复核"
            else:
                require(pairs[model]["status"] == "PASS", (model, arm, "new pair status"))
                samples = [dict(model=model, arm=arm, rep=int(r["rep"]), index=int(r["index"]), wall_ms=float(r["wall_ms"]))
                           for r in new if r["model"] == model and r["arm"] == arm]
                location, status = pairs[model]["arms"][arm]["samples"], "本批新实测"
            weights[model, arm] = {(r["rep"], r["index"]): r["wall_ms"] for r in samples}
            raw.extend(dict(r, source=location) for r in samples)
            rows.append(dict(**row, status="PASS", provenance=status, samples=location,
                             **summarize([r["wall_ms"] for r in samples])))
        a, b = weights[model, "D1"], weights[model, "D2"]
        require(a.keys() == b.keys(), (model, "paired sample indices"))
        for rep, index in a:
            differences.append(dict(model=model, rep=rep, index=index, d1_ms=a[rep, index], d2_ms=b[rep, index],
                                    d1_minus_d2_ms=a[rep, index] - b[rep, index]))
        pairs[model]["paired_difference"] = summarize([r["d1_minus_d2_ms"] for r in differences if r["model"] == model])
        pairs[model]["d2_minus_anchor_ms"] = float(np.median(list(b.values())) - pairs[model]["anchor_ms"])
        pairs[model]["p50_reduction_pct"] = float((1 - np.median(list(a.values()))/np.median(list(b.values())))*100)
    return rows, raw, differences, pairs


def cogact_timing_retest(run):
    rel = "arms/cogact/reuse-pair-v4"
    root = run / rel
    require(read(root / "status.json")["status"] == "PASS", "CogACT v4 did not pass joint Graph verification")
    grouped = {arm: read(root / arm / "status.json") for arm in ("D1", "D2")}
    require(all(arm["status"] == "PASS" and arm["n"] == 24 for arm in grouped.values()), "CogACT grouped retest")
    result = read(root / "interleaved/status.json")
    require(result["status"] == "PASS" and result["pairs"] == 64, "CogACT interleaved retest")
    with (root / "interleaved/samples.csv").open(newline="", encoding="utf-8") as stream:
        samples = list(csv.DictReader(stream))
    for arm in ("D1", "D2"):
        rows = [row for row in samples if row["arm"] == arm]
        require(len(rows) == 64 and sum(row["position"] == "0" for row in rows) == 32 and
                np.isclose(np.median([float(row["ms"]) for row in rows]), result["arms"][arm]["p50_ms"]),
                (arm, "CogACT balanced interleaved raw latency"))
    require(len(samples) == 128, "CogACT interleaved samples inventory")
    return dict(path=rel, grouped=grouped, interleaved=result)


def interval(ax, text, y, q, face, marker):
    low, center, high = (q[f"p{p}_ms"] for p in (10, 50, 90))
    ax.errorbar(center, y, xerr=[[center-low], [high-center]], fmt=marker, ms=5.4,
                color=EDGE, markerfacecolor=face, markeredgecolor=EDGE,
                markeredgewidth=0.55, elinewidth=0.9, capsize=2)
    ax.annotate(text, (high, y), xytext=(5, 0), textcoords="offset points", ha="left", va="center", fontsize=7.0)


def save(fig, out, stem):
    for suffix in ("svg", "pdf"):
        fig.savefig(out / f"{stem}.{suffix}", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def figures(rows, pairs, out):
    use_venue("ieee")
    plt.rcParams["svg.fonttype"] = "none"
    fig, axes = plt.subplots(1, 3, figsize=(8.7, 2.2), sharex=True, layout="constrained")
    max_p90 = max(row["p90_ms"] for row in rows if row["status"] == "PASS")
    for ax, model in zip(axes, NAMES, strict=True):
        paper_axis(ax, grid_axis="x")
        ax.set(title=NAMES[model], xlim=(0, 1.17*max_p90), ylim=(4.6,-0.6),
               yticks=range(5), yticklabels=list(LABELS), xlabel="CPU-to-CPU latency (ms)")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        for i, row in enumerate(row for row in rows if row["model"] == model):
            arm = row["arm"]
            if row["status"] == "PASS":
                interval(ax, f'{row["p50_ms"]:.2f}', i, row, FACES[arm], MARKERS[arm])
            else:
                ax.text(3, i, "Unavailable", va="center", color="#555555", fontsize=7)
    save(fig, out, "latency")

    fig, ax = plt.subplots(figsize=(5.7, 1.75), layout="constrained")
    paper_axis(ax, grid_axis="x")
    ax.axvline(0, color=EDGE, linewidth=0.75, linestyle="--")
    ax.set(yticks=range(3), yticklabels=list(NAMES.values()), ylim=(2.55,-0.55),
           xlabel="Paired CPU-to-CPU latency difference, D1 − D2 (ms)")
    low = min(p["paired_difference"]["p10_ms"] for p in pairs.values())
    high = max(0, max(p["paired_difference"]["p90_ms"] for p in pairs.values()))
    span = max(high-low, 1)
    ax.set_xlim(low-.08*span, high+.18*span)
    for y, model in enumerate(NAMES):
        q = pairs[model]["paired_difference"]
        interval(ax, f'{q["p50_ms"]:+.2f}', y, q, METHOD, "D")
    save(fig, out, "paired-difference")


HTML_CSS = """
:root{font-family:system-ui,'Microsoft YaHei',sans-serif;color:#202935;background:#edf1f5}
*{box-sizing:border-box}body{margin:0}main{max-width:1150px;margin:auto;padding:28px 30px 45px}
header,section{background:white;border:1px solid #d9e0e7;border-radius:12px;padding:20px 25px;margin-bottom:17px}
header{border-top:5px solid #255276}h1{margin:2px 0 9px;font-size:clamp(1.75rem,4vw,2.65rem);letter-spacing:-.035em}
h2{margin:0 0 12px;font-size:1.25rem}p,li{line-height:1.55}p{margin:.6em 0}small,figcaption,.muted{color:#435267}
a{color:#134d7a;text-underline-offset:3px}a:focus-visible{outline:2px solid #153c5a}.scroll{overflow:auto}
table{border-collapse:collapse;width:100%;font-size:.9rem;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{text-align:right;padding:8px 12px;border-bottom:1px solid #e5eaf0}th:first-child,td:first-child{text-align:left}
thead{background:#eff3f7}td.pair-row{background:#f2f8fd}.detail{font-size:.9rem}.badge{font-weight:650;color:#244763}
figure{margin:14px 0 0}img{width:100%;height:auto}figure.narrow{max-width:700px}figcaption{font-size:.84rem}
nav{display:flex;gap:8px 18px;flex-wrap:wrap;margin-top:13px;font-size:.91rem}ul{padding-left:1.2rem}
@media(max-width:650px){main{padding:13px}header,section{padding:15px}.figure-scroll{overflow:auto}figure img{min-width:520px}}
"""


def link(path, label):
    return f'<a href="{escape(path, quote=True)}">{escape(label)}</a>'


def webpage(rows, pairs, cogact, destination):
    summaries = {(row["model"],row["arm"]): row for row in rows}
    latency_rows = []
    audit_rows = []
    for model, label in NAMES.items():
        cells = []
        for arm in LABELS:
            r = summaries[model, arm]
            if r["status"] == "PASS":
                cells.append(f'<td class="{"pair-row" if arm.startswith("D") else ""}">{link("../"+r["samples"], f"{r['p50_ms']:.3f}")}'
                             f'<br><small>{r["p10_ms"]:.3f}–{r["p90_ms"]:.3f}</small></td>')
            else:
                cells.append(f'<td>{link("../"+r["evidence"], "NOT RUN")}</td>')
        latency_rows.append(f'<tr><th scope="row">{escape(label)}</th>{"".join(cells)}</tr>')
        data = pairs[model]
        a, b = (data["arms"][arm] for arm in ("D1", "D2"))
        err = data["action_error"]
        audit_rows.append(f'<tr><th scope="row">{escape(label)}</th><td>{a["adjacent"]} / {a["cross"]}</td>'
                          f'<td>{a["compute"]} / {b["compute"]}</td><td>{b["adjacent"]} / {b["cross"]}</td>'
                          f'<td>{a["graph_replays_per_query"]}</td><td>{data["gpu"]["locked_slots"]}</td>'
                          f'<td>{INTERNAL_SHAPES[model]} → {"×".join(map(str,a["output_shape"]))}</td>'
                          f'<td>{err["mae"]:.5f} / {err["max_abs"]:.5f}</td></tr>')
    coverage = sum(row["status"] == "PASS" for row in rows)
    anchor = "、".join(f'{name} {pairs[model]["anchor_ms"]:.3f} → {summaries[model,"D2"]["p50_ms"]:.3f} ms'
                       for model, name in NAMES.items())
    gripper = pairs["cogact"]["action_error"]
    grouped, interleaved = cogact["grouped"], cogact["interleaved"]
    retest = cogact["path"]
    raw_paths = ''.join(f'<li>{link("../"+pairs[model]["source"]+"/", label+" D1/D2 原始目录")}</li>'
                        for model,label in NAMES.items())
    page = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Xubo RTX 5090 · LIBERO 推理对比</title><style>{HTML_CSS}</style></head>
<body><main><header><p class="badge">Xubo RTX 5090 · LIBERO · Batch 1</p><h1>三模型推理与两级残差复用</h1>
<p>六个 D1/D2 组合均在实体 RTX 5090 上新测。全表 {coverage}/15 个组合有实测并通过核验。每组依序回放两条 LIBERO 序列的八个冻结请求，各三遍。</p>
<nav>{link("#latency","整查询延迟")} {link("#reuse","复用与动作核验")} {link("#evidence","原始数据与方法")}</nav></header>
<section id="latency"><h2>整查询 CPU 到 CPU 延迟</h2><p>主数值为 P50，单位毫秒。表内第二行和图中横线为 24 次实测的 P10–P90。A/B/C 来自逐项核对过的历史原始样本。</p>
<div class="scroll"><table><thead><tr><th scope="col">模型</th>{''.join(f'<th scope="col" title="{escape(label,quote=True)}">{code}</th>' for code,label in LABELS.items())}</tr></thead><tbody>{''.join(latency_rows)}</tbody></table></div>
<p class="detail">{' · '.join(f'<strong>{a}</strong> {escape(s)}' for a,s in LABELS.items())}</p>
<div class="figure-scroll"><figure><img src="latency.svg" alt="各模型的五组 P50 CPU 到 CPU 延迟和 P10–P90 横线"><figcaption>点为 P50，横线为样本 P10–P90 分位数区间。{link("latency.svg","SVG")} · {link("latency.pdf","PDF")}</figcaption></figure></div></section>
<section id="reuse"><h2>实测复用、分派与动作</h2><p>相邻步复用以本次请求中上一同精度步实际生成的残差为来源。跨查询复用核验同序列上一请求在同一步实际生成的同精度残差。每个序列首请求清空跨查询状态。</p>
<div class="scroll"><table><thead><tr><th scope="col">模型</th><th scope="col">D1 命中<br>相邻 / 跨查询</th><th scope="col">实际新算步<br>D1 / D2</th><th scope="col">D2 命中<br>相邻 / 跨查询</th><th scope="col">Graph / 请求</th><th scope="col">GPU 路由槽</th><th scope="col">内部动作 → 输出</th><th scope="col">动作误差<br>MAE / 最大绝对误差</th></tr></thead><tbody>{''.join(audit_rows)}</tbody></table></div>
<div class="figure-scroll"><figure class="narrow"><img src="paired-difference.svg" alt="三个模型 D1 减 D2 的逐请求配对差"><figcaption>逐一配对相同重复编号和请求，再计算 D1−D2。点为配对差中位数，横线为配对差 P10–P90，两图的分位数均描述样本分布。{link("paired-difference.svg","SVG")} · {link("paired-difference.pdf","PDF")}</figcaption></figure></div>
<p class="detail">CogACT 在 {gripper["gripper_slots"]} 个配对夹爪槽中有 {gripper["gripper_disagreements"]} 个不同。动作误差在反归一化输出上计算，实验覆盖固定观测的开环推理。</p>
<h2>CogACT 计时顺序复测</h2><p>按臂分开测量的 v4 复测重现了 v3 的 D1 回归。按请求交错测量时，D2 的中位延迟升高，配对差方向反转。</p>
<div class="scroll"><table><thead><tr><th scope="col">回放顺序</th><th scope="col">每臂请求数</th><th scope="col">D1 P50 (ms)</th><th scope="col">D2 P50 (ms)</th><th scope="col">证据</th></tr></thead><tbody>
<tr><th scope="row">按臂分开 · v4</th><td>{grouped["D1"]["n"]}</td><td>{grouped["D1"]["p50_ms"]:.3f}</td><td>{grouped["D2"]["p50_ms"]:.3f}</td><td>{link('../'+retest+'/status.json','联合 Graph 核验')}</td></tr>
<tr><th scope="row">按请求交错 · v4</th><td>{interleaved["pairs"]}</td><td>{interleaved["arms"]["D1"]["p50_ms"]:.3f}</td><td>{interleaved["arms"]["D2"]["p50_ms"]:.3f}</td><td>{link('../'+retest+'/interleaved/samples.csv','原始配对样本')}</td></tr>
</tbody></table></div><p class="detail">交错测试配对差中位数 {interleaved["delta_d1_minus_d2_p50_ms"]:+.3f} ms，样本 P5–P95 为 [{interleaved["delta_d1_minus_d2_p05_ms"]:+.3f}, {interleaved["delta_d1_minus_d2_p95_ms"]:+.3f}] ms。主表使用按臂分开的 v3。{link('../'+retest+'/interleaved/status.json','交错复测配置与动作核验')}</p></section>
<section id="evidence"><h2>原始数据与方法</h2><ul>
<li>计时从已解码 CPU 观测到 CPU 动作返回。权重、编译、捕获、预热和 profiler 另行记录。D1/D2 使用共同的单份 QG128 权重和锁定路线，实际执行 GPU scorer 与所选 CUDA 条件分支。解锁四档为补充回放。</li>
<li>历史关复用锚点到新 D2 的 P50 变化为 {escape(anchor)}。GR00T 首请求的 5,278 个 GPU kernel 符号及次数与锚点逐项匹配，墙钟差异保留。</li>
<li>GR00T C 使用公开 FP16 前端与上游调度。输入适配将 228 个 DiT 矩阵直接以原 checkpoint 的 FP16 值写入，逐帧更新视觉 K/V，CPU 到 CPU 计时包含原生 BF16 Qwen 输入准备。</li>
<li>CogACT 两臂共享同进程已冻结的 cuBLASLt 算法。公开 FlashRT 的两次 CogACT 16-bit 尝试都在模型注册表处返回 <code>Unknown config: cogact</code>。{link('../provenance/cogact-public-16bit-recheck.json','实际 API 输出')} · {link('https://github.com/flashrt-project/FlashRT/blob/f0653da8ed18505d2bd2177c78f9eac6cb6626ee/flash_rt/api.py#L642','公开注册表')}</li>
{raw_paths}</ul><nav>{link('summary.csv','汇总 CSV')} {link('samples.csv','全部样本 CSV')} {link('paired-timing.csv','配对差 CSV')} {link('report.json','报告 JSON')} {link('../provenance/frozen.sha256','冻结哈希')} {link('../provenance/abc-audit.json','A/B/C 核验')} {link('../provenance/d-pair-audit.json','D1/D2 核验')} {link('../source/common/','核验和绘图源码')} {link('../provenance/comparison.md','冻结配置表')}</nav></section>
</main></body></html>'''
    destination.write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    out = args.run / "report"
    out.mkdir(parents=True, exist_ok=True)
    rows, raw, differences, pairs = load_evidence(args.run)
    retest = cogact_timing_retest(args.run)
    write_csv(out / "summary.csv", rows)
    write_csv(out / "samples.csv", raw)
    write_csv(out / "paired-timing.csv", differences)
    (out / "report.json").write_text(json.dumps(dict(arms=rows, pairs=pairs, cogact_timing_retest=retest),
                                               ensure_ascii=False, indent=2)+"\n",
                                    encoding="utf-8")
    figures(rows, pairs, out)
    webpage(rows, pairs, retest, out / "index.html")


if __name__ == "__main__":
    main()
