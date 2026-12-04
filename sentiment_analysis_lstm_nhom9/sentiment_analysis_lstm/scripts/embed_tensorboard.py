import base64
import glob
from io import BytesIO
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUNS_DIR = Path("runs")
REPORT_FILES = [
    Path("reports/final_report/final_report.html"),
    Path("reports/final_report/model_report.html"),
]

def load_scalars_from_runs(runs_dir: Path):
    data = {}
    for model_dir in sorted(runs_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        event_files = sorted(glob.glob(str(model_dir / "events.out.tfevents*")))
        if not event_files:
            continue
        ea = EventAccumulator(event_files[-1])
        ea.Reload()
        tags = ea.Tags().get("scalars", [])
        metrics = {}
        for tag in tags:
            events = ea.Scalars(tag)
            metrics[tag] = ([e.step for e in events], [e.value for e in events])
        if metrics:
            data[model_dir.name] = metrics
    return data

def render_charts_base64(data: dict) -> str:
    all_tags = sorted({tag for m in data.values() for tag in m.keys()})
    n_tags = len(all_tags)
    cols = 2
    rows = (n_tags + 1) // 2

    fig, axes = plt.subplots(rows, cols, figsize=(13, 4.2 * rows), dpi=130)
    axes = axes.flatten() if n_tags > 1 else [axes]
    colors = ["#2563eb", "#f97316", "#16a34a", "#dc2626", "#7c3aed"]

    for idx, tag in enumerate(all_tags):
        ax = axes[idx]
        for m_idx, (model_name, metrics) in enumerate(data.items()):
            if tag not in metrics:
                continue
            steps, values = metrics[tag]
            ax.plot(
                steps,
                values,
                marker="o",
                markersize=4,
                linewidth=1.8,
                color=colors[m_idx % len(colors)],
                label=model_name,
            )
        ax.set_title(tag, fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)

        # Định dạng trục Y chuẩn cho learning_rate (số nhỏ 1e-3, 1e-4)
        if "lr" in tag.lower() or "learning_rate" in tag.lower():
            formatter = ScalarFormatter(useMathText=True)
            formatter.set_powerlimits((-2, 2))
            ax.yaxis.set_major_formatter(formatter)

    # Ẩn ô trống nếu số lượng biểu đồ lẻ
    for empty_idx in range(n_tags, len(axes)):
        axes[empty_idx].set_visible(False)

    plt.tight_layout()
    buf = BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    return f"""
    <section id="tensorboard-training-curves" style="margin-top: 32px; padding: 20px; border-top: 2px solid #e5e7eb; background: #ffffff; color: #111827;">
      <h2>Training Curves (TensorBoard Logs)</h2>
      <p>Biểu đồ quá trình huấn luyện trích xuất trực tiếp từ thư mục <code>runs/</code>.</p>
      <img src="data:image/png;base64,{img_b64}" alt="Training Curves" style="max-width: 100%; height: auto; border: 1px solid #e5e7eb; border-radius: 6px;" />
    </section>
    """

def main():
    data = load_scalars_from_runs(RUNS_DIR)
    if not data:
        print("Không tìm thấy dữ liệu trong runs/")
        return

    section_html = render_charts_base64(data)
    for report_path in REPORT_FILES:
        if not report_path.exists():
            continue
        html_text = report_path.read_text(encoding="utf-8")
        if 'id="tensorboard-training-curves"' in html_text:
            start = html_text.index('<section id="tensorboard-training-curves"')
            end = html_text.index("</section>", start) + len("</section>")
            html_text = html_text[:start] + section_html + html_text[end:]
        elif "</body>" in html_text:
            html_text = html_text.replace("</body>", f"{section_html}\n</body>")
        else:
            html_text += section_html

        report_path.write_text(html_text, encoding="utf-8")
        print(f"[OK] Đã cập nhật biểu đồ nhanh vào: {report_path}")

if __name__ == "__main__":
    main()