"""Render the RTX 5090 four-group comparison from its original raw query samples."""

import argparse
import csv
import hashlib
from html import escape
import json
import math
from pathlib import Path
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
import numpy as np


HERE = Path(__file__).resolve().parent
RTX5090 = HERE.parents[1]
RUNTIME = RTX5090 / "original/runtime/20261129-libero-three-model-reuse-v1"
sys.path.insert(0, str(RUNTIME / "source/common"))
from paper_style import INK, METHOD, ORANGE, TEAL, bar_style, paper_axis, save_paper, use_venue


MODELS = (
    ("pi05", "π0.5", METHOD, ""),
    ("groot", "GR00T N1.7", ORANGE, ""),
    ("cogact", "CogACT", TEAL, "/"),
)
ARMS = ("A", "B", "D2", "D1")
LIBERO_ARMS = ("native", "fixed", "D2", "D1")


def read_json(path):
    return json.loads(path.read_bytes())


def load_rows(configuration):
    fixture = read_json(HERE / configuration["manifest"])
    if fixture["archive_sha256"] != configuration["fixture_sha256"]:
        raise ValueError("The configuration uses a different frozen fixture")
    with (RUNTIME / "inputs/requests.npz").open("rb") as archive:
        if hashlib.file_digest(archive, "sha256").hexdigest() != fixture["archive_sha256"]:
            raise ValueError("Frozen fixture bytes changed")
    observations = fixture["observations"]
    expected = {(rep, idx) for rep in range(fixture["repetitions"]) for idx in range(len(observations))}
    rows = []
    measurements = {}
    for arm in ARMS:
        for model, label, _, _ in MODELS:
            source = configuration["arms"][arm]["samples"][model]
            samples = read_json(HERE / source)
            if isinstance(samples, dict):
                samples = samples["samples"]
            samples = [row for row in samples if row.get("arm", arm) == arm]
            seen = set()
            times = []
            for row in samples:
                identity = int(row["rep"]), int(row["index"])
                if identity not in expected or identity in seen:
                    raise ValueError(f"Wrong or duplicate query {identity} in {source}")
                seen.add(identity)
                observation = observations[identity[1]]
                for key in ("sequence", "frame", "seed"):
                    if key in row and int(row[key]) != int(observation[key]):
                        raise ValueError(f"Query {identity} has different {key} in {source}")
                elapsed = float(row["wall_ms"] if "wall_ms" in row else row["ms"])
                if not math.isfinite(elapsed) or elapsed <= 0:
                    raise ValueError(f"Invalid latency for query {identity} in {source}")
                times.append(elapsed)
                rows.append({"configuration": arm, "model": model, "rep": identity[0], "index": identity[1],
                             "sequence": observation["sequence"], "frame": observation["frame"],
                             "seed": observation["seed"], "elapsed_ms": elapsed, "source": source})
            if seen != expected:
                raise ValueError(f"Incomplete query set in {source}")
            p10, p90, p95 = np.percentile(times, (10, 90, 95))
            measurements[arm, model] = {"configuration": arm, "model": model, "name": label, "n": len(times),
                                         "p10_ms": float(p10), "p50_ms": statistics.median(times),
                                         "p90_ms": float(p90), "p95_ms": float(p95), "source": source}
    for (arm, model), record in measurements.items():
        if arm in ("D1", "D2"):
            record["speedup_eager"] = measurements["A", model]["p50_ms"] / record["p50_ms"]
            record["speedup_graph_reference"] = measurements["B", model]["p50_ms"] / record["p50_ms"]
        else:
            record.update(speedup_eager=None, speedup_graph_reference=None)
    return rows, measurements


def load_cogact_libero(spec):
    manifest = read_json(HERE / spec["manifest"])
    fixture_sha = spec["fixture_sha256"]
    with (HERE / spec["archive"]).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != fixture_sha or manifest["archive_sha256"] != fixture_sha:
            raise ValueError("The CogACT-LIBERO frozen archive changed")
    queries = {row["case"]: row for row in manifest["queries"]}
    if (len(queries) != 20 or set(queries) != set(range(20)) or len({row["sequence"] for row in queries.values()}) != 4
            or any(row["action_index"] != 8 * row["query_index"] for row in queries.values())):
        raise ValueError("Expected 20 physically archived CogACT-LIBERO H8 queries from four sequences")
    expected = {(rep, case) for rep in range(spec["repetitions"]) for case in queries}
    controls = read_json(HERE / spec["controls"] / "status.json")
    hybrid = read_json(HERE / spec["hybrid"] / "status.json")
    checkpoint = spec["checkpoint_sha256"]
    if (controls["status"] != "PASS" or hybrid["status"] != "PASS" or hybrid["model_subject"] != "libero"
            or controls["checkpoint"]["checkpoint_sha256"] != checkpoint or hybrid["checkpoint"]["checkpoint_sha256"] != checkpoint
            or controls["frozen_inputs_sha256"] != fixture_sha or controls["n"] != len(expected)
            or hybrid["paired_samples"] != len(expected) or hybrid["repetitions"] != spec["repetitions"]):
        raise ValueError("The CogACT-LIBERO hybrid and controls do not share the verified checkpoint and query set")

    timings, sources = {}, {}
    for field, rep_field, arms in (("controls", "rep", ("native", "fixed")), ("hybrid", "repetition", ("D2", "D1"))):
        source = f'{spec[field]}/timing.csv'
        with (HERE / source).open(encoding="utf-8", newline="") as stream:
            records = list(csv.DictReader(stream))
        seen = set()
        for arm in arms:
            timings[arm], sources[arm] = [], source
        for row in records:
            identity = int(row[rep_field]), int(row["case"])
            if identity not in expected or identity in seen:
                raise ValueError(f"Missing or duplicate CogACT-LIBERO timed query {identity} in {source}")
            seen.add(identity)
            request = queries[identity[1]]
            if (row["sequence"], int(row["query_index"])) != (request["sequence"], request["query_index"]):
                raise ValueError(f"CogACT-LIBERO timed query {identity} changed its frozen identity")
            if field == "hybrid" and (int(row["seed"]), int(row["action_index"])) != (request["seed"], request["action_index"]):
                raise ValueError(f"CogACT-LIBERO hybrid timed query {identity} changed its frozen noise or action index")
            for arm in arms:
                elapsed = float(row[f"{arm.lower()}_ms"])
                if not math.isfinite(elapsed) or elapsed <= 0:
                    raise ValueError(f"Invalid CogACT-LIBERO CPU latency {identity} in {source}")
                timings[arm].append(elapsed)
        if seen != expected:
            raise ValueError(f"Incomplete matched CogACT-LIBERO timing data in {source}")

    rows = []
    native_p50 = float(np.median(timings["native"]))
    fixed_p50 = float(np.median(timings["fixed"]))
    for arm in LIBERO_ARMS:
        p50, p90 = map(float, np.percentile(timings[arm], (50, 90)))
        receipt = (tuple(controls[f"{arm}_p{quantile}_ms"] for quantile in (50, 90)) if arm in ("native", "fixed")
                   else tuple(hybrid["arms"][arm][f"p{quantile}_ms"] for quantile in (50, 90)))
        if not np.allclose((p50, p90), receipt, rtol=0, atol=1e-9):
            raise ValueError(f"Original CogACT-LIBERO {arm} status and raw CPU timings disagree")
        rows.append(dict(configuration=arm, model=spec["model"], name=spec["arms"][arm]["name"], n=len(expected),
                         p50_ms=p50, p90_ms=p90, speedup_native_eager=native_p50 / p50,
                         speedup_reference=fixed_p50 / p50 if arm in ("D1", "D2") else None, source=sources[arm]))
    paired_speedup = float(np.median(np.asarray(timings["D2"]) / timings["D1"]))
    if not np.isclose(paired_speedup, hybrid["median_paired_speedup"], rtol=0, atol=1e-9):
        raise ValueError("Original CogACT-LIBERO hybrid paired speedup receipt changed")
    return dict(model=spec["model"], checkpoint_sha256=checkpoint, fixture_sha256=fixture_sha,
                distinct_queries=len(queries), repetitions=spec["repetitions"], results=rows, paired_speedup=paired_speedup)


def display_rows(configuration, measurements, libero):
    by_group = {}
    libero_rows = {row["configuration"]: row for row in libero["results"]}
    for group in ARMS:
        for model, _, _, _ in MODELS:
            if model == "cogact" and group != "B":
                arm = "native" if group == "A" else group
                row = libero_rows[arm]
                by_group[group, model] = {
                    **row, "name": libero["model"], "speedup_reference": None,
                    "speedup_eager": row["speedup_native_eager"] if group != "A" else None,
                    "execution": configuration["cogact_libero"]["arms"][arm]["execution"],
                }
            else:
                row = measurements[group, model]
                by_group[group, model] = {
                    **row, "name": "CogACT-Base" if model == "cogact" else row["name"],
                    "speedup_reference": row["speedup_graph_reference"],
                    "execution": configuration["arms"][group]["execution"],
                }
    return by_group


def plot(configuration, measurements, out, font_file):
    use_venue("ieee")
    cjk = ["Noto Serif CJK SC", "SimSun", "Noto Serif SC", "Songti SC"]
    if font_file:
        font_manager.fontManager.addfont(font_file)
        cjk.insert(0, font_manager.FontProperties(fname=font_file).get_name())
    available = {face.name for face in font_manager.fontManager.ttflist}
    cjk_face = next((name for name in cjk if name in available), None)
    if cjk_face is None:
        raise RuntimeError("Install a Chinese serif font, or pass --font /path/to/font.ttf or .otf")
    plt.rcParams.update({"font.family": ["STIXGeneral", cjk_face],
                         "svg.fonttype": "path", "savefig.facecolor": "white", "hatch.linewidth": 0.6})
    fig, axis = plt.subplots(figsize=(12.8, 4.5))
    maximum = max(row["p90_ms"] for row in measurements.values())
    height = maximum * 1.16
    positions = np.arange(len(ARMS)) * 1.12
    for i, (model, title, color, hatch) in enumerate(MODELS):
        offsets = positions + (i - 1) * 0.305
        bars = [measurements[arm, model] for arm in ARMS]
        axis.bar(offsets, [row["p50_ms"] for row in bars], 0.245, label=title,
                 **bar_style(color, hatch=hatch, linewidth=0.9))
        for pos, row in zip(offsets, bars, strict=True):
            p50 = row["p50_ms"]
            patch = {"boxstyle": "square,pad=0.11", "facecolor": color, "edgecolor": "none"} if hatch else None
            axis.annotate(f"{p50:.2f}", (pos, p50), xytext=(0, -5), textcoords="offset points",
                          ha="center", va="top", fontsize=13, color=INK, bbox=patch)
            axis.plot([pos, pos], [p50, row["p90_ms"]], linewidth=.8, color=INK, zorder=3)
            axis.plot(pos, row["p90_ms"], marker="_", markersize=5, linewidth=0, color=INK, zorder=3)
            if row["speedup_eager"] is not None:
                caption = f'Eager {row["speedup_eager"]:.2f}×'
                if row["speedup_reference"] is not None:
                    caption += f'\n参考 {row["speedup_reference"]:.2f}×'
                axis.annotate(caption, (pos, row["p90_ms"]), xytext=(0, 4), textcoords="offset points",
                              ha="center", va="bottom", fontsize=9, linespacing=1.12, color=INK)
    axis.set_ylim(0, height)
    axis.set_xlim(positions[0] - 0.48, positions[-1] + 0.48)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    axis.set_ylabel("CPU 到 CPU 延迟（ms）", fontsize=14, labelpad=11)
    axis.set_xticks(positions, [configuration["display_groups"][arm] for arm in ARMS], fontsize=13)
    axis.tick_params(axis="y", labelsize=12, width=0.7, length=4)
    axis.tick_params(axis="x", length=0, pad=10)
    paper_axis(axis)
    fig.subplots_adjust(left=.082, right=.987, bottom=.115, top=.91)
    axis.legend(loc="lower right", bbox_to_anchor=(1, 1.015), ncol=3, frameon=False,
                fontsize=12, handlelength=1.4, columnspacing=1.15, borderaxespad=0)
    for ext in ("svg", "png"):
        fig.savefig(out / f"latency.{ext}", dpi=300)
    save_paper(fig, out / "latency")


def table(title, headers, rows):
    heading = "".join(f'<th scope="col">{escape(value)}</th>' for value in headers)
    body = "\n".join('<tr><th scope="row">' + escape(row[0]) + '</th>' +
                     "".join(f"<td>{escape(value)}</td>" for value in row[1:]) + "</tr>" for row in rows)
    return (f'<div class="scroll"><table><caption>{escape(title)}</caption><thead><tr>{heading}</tr></thead>'
            f'<tbody>{body}</tbody></table></div>')


def write_report(configuration, measurements, libero, out):
    def ratio(value):
        return "—" if value is None else f"{value:.2f}×"

    values = [(row["name"], configuration["display_groups"][group], str(row["n"]), f'{row["p50_ms"]:.3f}',
               f'{row["p90_ms"]:.3f}', ratio(row["speedup_eager"]), ratio(row["speedup_reference"]), row["execution"])
              for (group, _), row in measurements.items()]
    timing_table = table("四组 CPU 到 CPU 延迟（ms）",
                         ("模型", "配置组", "样本", "P50", "P90", "相对 Eager", "相对参考", "实际执行"), values)
    notes = "\n".join(f"<p>{escape(note)}</p>" for note in configuration["notes"])
    (out / "index.html").write_text(f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>QMQ · RTX 5090 延迟配置对照</title>
<style>
body{{margin:0;background:#fafbfc;color:#18232e;font:16px/1.65 system-ui,sans-serif}}
main{{max-width:1140px;margin:auto;padding:2.25rem 1.3rem}}h1{{line-height:1.2;margin:0 0 1rem}}
figure{{margin:1.3rem 0 1.6rem;background:white;border:1px solid #dce2e8}}img{{width:100%;display:block}}
figcaption{{padding:.6rem 1rem;border-top:1px solid #e3e8ee}}a{{color:#075183}}
.scroll{{overflow-x:auto;margin:1.25rem 0}}table{{width:100%;border-collapse:collapse}}
caption{{text-align:left;font-weight:650;padding:.35rem 0}}th,td{{text-align:left;padding:.5rem .7rem;border-bottom:1px solid #dce2e8}}
td{{font-variant-numeric:tabular-nums}}footer{{border-top:1px solid #dce2e8;margin-top:2rem;padding-top:.8rem}}
</style></head><body><main>
<h1>QMQ · RTX 5090 延迟配置对照</h1>
<p>三种模型均采用 batch size 1，计时从 CPU 观测到 CPU 动作。各柱的检查点、样本数和实际配置列在表中。</p>
<figure><img src="latency.svg" alt="π0.5、GR00T 与 CogACT 的四组整查询延迟；柱高为 P50，刻线为 P90">
<figcaption><a href="latency.svg">SVG</a> · <a href="latency.pdf">PDF</a> · <a href="latency.png">PNG</a></figcaption></figure>
{timing_table}
{notes}
<p>CogACT-LIBERO 的两批回放共享检查点、观测和噪声。原生 Eager 与固定语言 FP8 在一个进程交错计时，混合 D1 与 D2 在另一个进程交错计时。混合 D1 相对 D2 的逐对加速中位数为 {libero['paired_speedup']:.3f}×。这些数据来自冻结请求回放。</p>
<p><a href="../cogact-libero/">CogACT-LIBERO 原始证据</a> · <a href="cogact-libero-summary.csv">CogACT-LIBERO 汇总 CSV</a> · <a href="summary.csv">历史 CogACT-Base 数据</a></p>
<footer><a href="raw.csv">历史逐查询 CSV</a> · <a href="summary.csv">历史汇总 CSV</a> · <a href="summary.json">主图汇总 JSON</a> · <a href="configuration.json">配置与来源 JSON</a> · <a href="../../../README.md#运行">运行命令</a> · <a href="../index.html">5090 实验数据</a></footer>
</main></body></html>
''', encoding="utf-8", newline="\n")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "configuration.json")
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    configuration = read_json(args.config)
    rows, measurements = load_rows(configuration)
    libero = load_cogact_libero(configuration["cogact_libero"])
    visible = display_rows(configuration, measurements, libero)
    args.output.mkdir(parents=True, exist_ok=True)
    plot(configuration, visible, args.output, args.font)
    summary = list(measurements.values())
    write_csv(args.output / "raw.csv", rows)
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "cogact-libero-summary.csv", libero["results"])
    (args.output / "summary.json").write_text(
        json.dumps({"fixture_sha256": configuration["fixture_sha256"], "results": summary, "cogact_libero": libero,
                    "display_results": [{**row, "display_group": group} for (group, _), row in visible.items()]},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    write_report(configuration, visible, libero, args.output)


if __name__ == "__main__":
    main()
