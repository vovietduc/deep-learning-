import base64
import glob
from io import BytesIO
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUNS_DIR = Path("runs")
TARGET_MODELS = [
    "gru_rmsprop",
    "lstm_rmsprop",
    "gru_adam",
    "lstm_adam",
    "gru_sgd",
    "lstm_sgd",
]
REPORT_FILES = [
    Path("reports/final_report/final_report.html"),
    Path("reports/final_report/model_report.html"),
]


def load_scalars_from_runs(runs_dir: Path):
    data = {}
    for model_name in TARGET_MODELS:
        model_dir = runs_dir / model_name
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
            data[model_name] = metrics
    return data


def render_charts_base64(data: dict) -> str:
    all_tags = sorted({tag for m in data.values() for tag in m.keys()})
    n_tags = len(all_tags)
    cols = 2
    rows = (n_tags + 1) // 2

    fig, axes = plt.subplots(rows, cols, figsize=(13, 4.4 * rows), dpi=140)
    axes = axes.flatten() if n_tags > 1 else [axes]
    # 6 màu phân biệt rõ cho 6 tổ hợp (LSTM/GRU x 3 Optimizer)
    colors = ["#059669", "#2563eb", "#f97316", "#8b5cf6", "#dc2626", "#64748b"]

    for idx, tag in enumerate(all_tags):
        ax = axes[idx]
        for m_idx, (model_name, metrics) in enumerate(data.items()):
            if tag not in metrics:
                continue
            steps, values = metrics[tag]
            linestyle = "-" if model_name.startswith("gru") else "--"
            ax.plot(
                steps,
                values,
                marker="o",
                markersize=4,
                linewidth=2.0,
                linestyle=linestyle,
                color=colors[m_idx % len(colors)],
                label=model_name,
            )
        ax.set_title(tag, fontsize=11, fontweight="bold", color="#0f172a")
        ax.set_xlabel("Epoch")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.5, ncol=2)

        if "lr" in tag.lower() or "learning_rate" in tag.lower():
            formatter = ScalarFormatter(useMathText=True)
            formatter.set_powerlimits((-2, 2))
            ax.yaxis.set_major_formatter(formatter)

    for empty_idx in range(n_tags, len(axes)):
        axes[empty_idx].set_visible(False)

    plt.tight_layout()
    buf = BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    return f"""
    <section id="tensorboard-training-curves" class="card" style="margin-top: 1.5rem;">
      <h2>Biểu đồ Hội tụ Trực quan (TensorBoard Logs)</h2>
      <p>Đối chiếu 6 cấu hình <strong>LSTM</strong> (nét đứt) và <strong>GRU</strong> (nét liền) qua 3 bộ tối ưu <strong>RMSprop, Adam, SGD + Momentum</strong> trích xuất từ thư mục <code>runs/</code>.</p>
      <figure>
        <img src="data:image/png;base64,{img_b64}" alt="Training Curves" />
        <figcaption>Đường cong Loss, Accuracy và Learning Rate theo từng Epoch trên tập Train/Validation.</figcaption>
      </figure>
    </section>
    """


def main():
    data = load_scalars_from_runs(RUNS_DIR)
    if not data:
        print("Không tìm thấy dữ liệu trong runs/ cho 6 cấu hình LSTM/GRU.")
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
        elif "<footer>" in html_text:
            html_text = html_text.replace("<footer>", f"{section_html}\n<footer>")
        elif "</body>" in html_text:
            html_text = html_text.replace("</body>", f"{section_html}\n</body>")
        else:
            html_text += section_html

        report_path.write_text(html_text, encoding="utf-8")
        print(f"[OK] Đã nhúng biểu đồ TensorBoard (6 cấu hình) vào: {report_path}")


if __name__ == "__main__":
    main()