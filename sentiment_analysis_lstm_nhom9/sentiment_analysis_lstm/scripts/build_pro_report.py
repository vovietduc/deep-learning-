import base64
import glob
import json
from io import BytesIO
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    HAS_TB = True
except ImportError:
    HAS_TB = False

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"
RUNS_DIR = ROOT / "runs"
OUT_HTML = REPORTS_DIR / "final_report" / "final_report.html"


def img_file_to_b64(path: Path) -> str:
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def collect_metrics() -> dict:
    """Tự động quét toàn bộ file metrics.json trong thư mục reports/"""
    results = {}
    for json_path in sorted(REPORTS_DIR.rglob("*.json")):
        if "smoke" in str(json_path).lower():
            continue
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and "accuracy" in data and "f1" in data:
            model_name = json_path.parent.name
            if model_name in ("final_report", "data_audit", "reports"):
                model_name = json_path.stem
            results[model_name] = data
    return results


def load_training_curves_data() -> dict:
    """Ưu tiên đọc từ TensorBoard runs/; nếu runs/ chưa có log thì đọc từ history.json trong reports/"""
    data = {}
    if HAS_TB and RUNS_DIR.exists():
        for model_dir in sorted(RUNS_DIR.iterdir()):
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

    if not data:
        # Đọc fallback từ history.json của các mô hình trong reports/
        for hist_path in sorted(REPORTS_DIR.rglob("history.json")):
            if "smoke" in str(hist_path).lower():
                continue
            try:
                hist = json.loads(hist_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            model_name = hist_path.parent.name
            metrics = {}
            if isinstance(hist, dict):
                # Dạng dict các list: {"train_loss": [...], "val_loss": [...], ...}
                key_map = {
                    "train_acc": "accuracy/train",
                    "val_acc": "accuracy/val",
                    "train_loss": "loss/train",
                    "val_loss": "loss/val",
                    "lr": "learning_rate",
                    "learning_rate": "learning_rate",
                }
                for k, vals in hist.items():
                    if isinstance(vals, list) and vals and isinstance(vals[0], (int, float)):
                        tag = key_map.get(k, k)
                        metrics[tag] = (list(range(1, len(vals) + 1)), vals)
            elif isinstance(hist, list) and hist and isinstance(hist[0], dict):
                # Dạng list các epoch dict: [{"epoch": 1, "train_loss": ...}, ...]
                steps = [item.get("epoch", idx + 1) for idx, item in enumerate(hist)]
                key_map = {
                    "train_acc": "accuracy/train",
                    "val_acc": "accuracy/val",
                    "train_loss": "loss/train",
                    "val_loss": "loss/val",
                    "lr": "learning_rate",
                    "learning_rate": "learning_rate",
                }
                for raw_k, tag in key_map.items():
                    if raw_k in hist[0]:
                        metrics[tag] = (steps, [item[raw_k] for item in hist])
            if metrics:
                data[model_name] = metrics

    return data


def render_tensorboard_single_column() -> list[tuple[str, str, str]]:
    """Xuất từng biểu đồ huấn luyện riêng biệt theo chiều ngang rộng, rõ nét"""
    data = load_training_curves_data()
    if not data:
        return []

    tag_descriptions = {
        "accuracy/train": "Độ chính xác trên tập huấn luyện (20,000 mẫu) qua từng epoch — thể hiện tốc độ học đặc trưng của từng kiến trúc.",
        "accuracy/val": "Độ chính xác trên tập kiểm định (5,000 mẫu) — BiLSTM + GloVe đạt ~89.4% ngay tại epoch 5, bỏ xa các mô hình train từ đầu.",
        "loss/train": "Hàm mất mát BCEWithLogitsLoss trên tập Train giảm đều đặn, không xảy ra hiện tượng bùng nổ gradient.",
        "loss/val": "Hàm mất mát trên tập Validation — cơ sở để kích hoạt Early Stopping (patience = 3) và lưu checkpoint tối ưu nhất.",
        "learning_rate": "Tốc độ học (Learning Rate) duy trì ổn định ở mức 1.0 × 10⁻³ trong suốt quá trình tối ưu bằng Adam.",
    }

    all_tags = sorted({tag for m in data.values() for tag in m.keys()})
    colors = ["#38bdf8", "#fb923c", "#4ade80", "#f472b6", "#a78bfa"]
    charts = []

    plt.style.use("dark_background")
    for tag in all_tags:
        fig, ax = plt.subplots(figsize=(12, 4.6), dpi=150)
        fig.patch.set_facecolor("#111827")
        ax.set_facecolor("#0f172a")

        for m_idx, (model_name, metrics) in enumerate(data.items()):
            if tag not in metrics:
                continue
            steps, values = metrics[tag]
            ax.plot(
                steps,
                values,
                marker="o",
                markersize=6.5,
                linewidth=2.5,
                color=colors[m_idx % len(colors)],
                label=model_name.upper(),
            )

        ax.set_title(f"Biểu đồ quá trình huấn luyện: {tag}", fontsize=13, fontweight="bold", color="#f8fafc", pad=12)
        ax.set_xlabel("Epoch", fontsize=10.5, color="#cbd5e1")
        ax.set_ylabel(tag, fontsize=10.5, color="#cbd5e1")
        ax.tick_params(colors="#cbd5e1", labelsize=10)
        ax.grid(True, linestyle="--", alpha=0.25, color="#64748b")
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.legend(fontsize=10, facecolor="#1e293b", edgecolor="#475569", loc="best")

        if "lr" in tag.lower() or "learning_rate" in tag.lower():
            formatter = ScalarFormatter(useMathText=True)
            formatter.set_powerlimits((-2, 2))
            ax.yaxis.set_major_formatter(formatter)

        plt.tight_layout()
        buf = BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)

        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        desc = tag_descriptions.get(tag, f"Dữ liệu theo dõi chỉ số {tag} trích xuất trực tiếp từ quá trình huấn luyện.")
        charts.append((tag, desc, b64))

    return charts


def find_confusion_matrices() -> list[tuple[str, str]]:
    cms = []
    preferred = ["baseline", "lstm", "gru", "bilstm", "glove"]
    found = {}
    for png in sorted(REPORTS_DIR.rglob("*confusion*.png")):
        if "smoke" in str(png).lower():
            continue
        name = png.parent.name.lower()
        found[name] = (name.upper(), img_file_to_b64(png))
    for k in preferred:
        if k in found:
            cms.append(found.pop(k))
    for v in found.values():
        cms.append(v)
    return cms


def build_html():
    metrics_map = collect_metrics()
    tb_charts = render_tensorboard_single_column()
    cms = find_confusion_matrices()

    eda_images = [
        (
            "1. Cân bằng nhãn dữ liệu (Class Balance)",
            "Phân bố đồng đều 12,500 mẫu Positive và 12,500 mẫu Negative trên cả hai tập Train và Test, loại bỏ hoàn toàn rủi ro lệch nhãn (Class Imbalance).",
            REPORTS_DIR / "data_audit" / "class_balance.png",
        ),
        (
            "2. Phân bố độ dài bình luận (Length Distribution)",
            "Đa số review tập trung trong khoảng 100–350 từ. Đường nét đứt đánh dấu ngưỡng cắt <code>max_length = 384</code> (phân vị p99), giúp giữ trọn ngữ cảnh mà vẫn tối ưu bộ nhớ GPU.",
            REPORTS_DIR / "data_audit" / "length_distribution.png",
        ),
        (
            "3. Tần suất từ vựng phổ biến (Top Words)",
            "Thống kê các từ xuất hiện nhiều nhất sau khi làm sạch thẻ HTML (<code>&lt;br /&gt;</code>), cho thấy sự phân hóa rõ rệt giữa nhóm từ khóa đánh giá tích cực và tiêu cực.",
            REPORTS_DIR / "data_audit" / "top_words.png",
        ),
    ]

    preferred_order = ["baseline", "lstm", "gru", "bilstm", "glove"]
    ordered_keys = [k for k in preferred_order if k in metrics_map] + [
        k for k in metrics_map if k not in preferred_order
    ]

    model_descriptions = {
        "baseline": ("TF-IDF + Linear Model", "Mô hình học máy truyền thống làm chuẩn đối chiếu (Benchmark)."),
        "lstm": ("Embedding → LSTM → Dense", "Kiến trúc gốc xử lý chuỗi một chiều, lưu trữ trí nhớ dài hạn qua Cell State."),
        "gru": ("Embedding → GRU → Dense", "Biến thể tinh gọn với 2 cổng (Update & Reset), giảm tham số và tăng tốc huấn luyện."),
        "bilstm": ("Embedding → Bidirectional LSTM → Dense", "Đọc ngữ cảnh hai chiều xuôi & ngược, xử lý tốt các cấu trúc phủ định phức tạp."),
        "glove": ("GloVe (100d) → BiLSTM → Dense", "Transfer Learning với ma trận nhúng tiền huấn luyện (độ phủ từ vựng 96.2%)."),
    }

    rows_html = ""
    best_dl_acc = max(
        (metrics_map[k]["accuracy"] for k in ordered_keys if k != "baseline"),
        default=0,
    )

    for k in ordered_keys:
        m = metrics_map[k]
        acc = m.get("accuracy", 0) * 100
        prec = m.get("precision", 0) * 100
        rec = m.get("recall", 0) * 100
        f1 = m.get("f1", 0)
        cm_str = f"{m['TP']} / {m['FP']} / {m['TN']} / {m['FN']}" if "TP" in m else "—"
        arch, _ = model_descriptions.get(k, (k.upper(), ""))
        is_highlight = (k != "baseline" and abs(m.get("accuracy", 0) - best_dl_acc) < 1e-6)
        badge = '<span class="badge badge-best">Best Deep Learning</span>' if is_highlight else ""
        row_class = 'class="highlight-row"' if is_highlight else ""

        rows_html += f"""
        <tr {row_class}>
          <td><strong>{k.upper()}</strong> {badge}<div class="sub-text">{arch}</div></td>
          <td><strong>{acc:.2f}%</strong></td>
          <td>{prec:.2f}%</td>
          <td>{rec:.2f}%</td>
          <td><strong>{f1:.4f}</strong></td>
          <td class="mono">{cm_str}</td>
        </tr>
        """

    eda_cards_html = ""
    for title, desc, img_path in eda_images:
        b64 = img_file_to_b64(img_path)
        if b64:
            eda_cards_html += f"""
            <div class="card">
              <h3>{title}</h3>
              <p class="desc">{desc}</p>
              <div class="img-box">
                <img src="data:image/png;base64,{b64}" alt="{title}" />
              </div>
            </div>
            """

    tb_cards_html = ""
    for tag, desc, b64 in tb_charts:
        tb_cards_html += f"""
        <div class="card">
          <h3>Chỉ số theo dõi TensorBoard: <code>{tag}</code></h3>
          <p class="desc">{desc}</p>
          <div class="img-box dark-img">
            <img src="data:image/png;base64,{b64}" alt="{tag}" />
          </div>
        </div>
        """

    cm_cards_html = ""
    for name, b64 in cms:
        if b64:
            cm_cards_html += f"""
            <div class="card">
              <h3>Ma trận nhầm lẫn (Confusion Matrix) — Mô hình {name}</h3>
              <p class="desc">Đối chiếu số lượng dự đoán đúng (TP, TN) và dự đoán nhầm (FP, FN) trên toàn bộ 25,000 bình luận tập Test.</p>
              <div class="img-box cm-img">
                <img src="data:image/png;base64,{b64}" alt="Confusion Matrix {name}" />
              </div>
            </div>
            """

    html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Báo Cáo Đồ Án Deep Learning — Phân Tích Cảm Xúc IMDb</title>
  <style>
    :root {{
      --bg-main: #0b0f19;
      --bg-sidebar: #111827;
      --bg-card: #151e2e;
      --bg-hover: #1e293b;
      --border: #263248;
      --text-primary: #f1f5f9;
      --text-secondary: #94a3b8;
      --accent: #38bdf8;
      --accent-green: #34d399;
      --accent-amber: #fbbf24;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
      background-color: var(--bg-main);
      color: var(--text-primary);
      line-height: 1.7;
      display: flex;
      min-height: 100vh;
    }}
    aside.sidebar {{
      width: 265px;
      background: var(--bg-sidebar);
      border-right: 1px solid var(--border);
      padding: 28px 20px;
      position: fixed;
      top: 0; bottom: 0; left: 0;
      overflow-y: auto;
    }}
    .brand {{ font-size: 1.1rem; font-weight: 700; color: var(--accent); margin-bottom: 6px; }}
    .brand-sub {{
      font-size: 0.82rem;
      color: var(--text-secondary);
      margin-bottom: 24px;
      padding-bottom: 16px;
      border-bottom: 1px solid var(--border);
    }}
    nav a {{
      display: block;
      color: var(--text-secondary);
      text-decoration: none;
      padding: 10px 12px;
      border-radius: 8px;
      font-size: 0.92rem;
      margin-bottom: 6px;
      transition: all 0.15s ease;
    }}
    nav a:hover {{ background: var(--bg-hover); color: var(--text-primary); }}
    main.content {{
      margin-left: 265px;
      flex: 1;
      padding: 40px 48px;
      max-width: 1360px;
    }}
    header.hero {{
      background: linear-gradient(135deg, #151e2e 0%, #0f172a 100%);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 34px 38px;
      margin-bottom: 44px;
    }}
    header.hero h1 {{ font-size: 1.9rem; font-weight: 700; color: #ffffff; margin-bottom: 12px; }}
    header.hero p {{ color: var(--text-secondary); font-size: 1rem; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 16px;
      margin-top: 26px;
    }}
    .kpi {{
      background: #0d1320;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 18px 20px;
    }}
    .kpi-label {{ font-size: 0.8rem; color: var(--text-secondary); text-transform: uppercase; letter-spacing: 0.5px; }}
    .kpi-val {{ font-size: 1.55rem; font-weight: 700; color: var(--accent); margin-top: 4px; }}
    .kpi-note {{ font-size: 0.84rem; color: var(--accent-green); margin-top: 2px; }}

    section {{ margin-bottom: 52px; scroll-margin-top: 24px; }}
    h2.sec-title {{
      font-size: 1.42rem;
      font-weight: 700;
      color: #f8fafc;
      margin-bottom: 22px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      gap: 12px;
    }}
    h2.sec-title span.num {{
      background: rgba(56, 189, 248, 0.15);
      color: var(--accent);
      font-size: 0.88rem;
      padding: 4px 11px;
      border-radius: 6px;
    }}

    /* Bố cục 1 cột dọc duy nhất — xuống từng dòng 1, ảnh bung to rõ nét */
    .stack-1-col {{
      display: flex;
      flex-direction: column;
      gap: 28px;
    }}
    .card {{
      width: 100%;
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 28px 32px;
    }}
    .card h3 {{ font-size: 1.2rem; color: #f8fafc; margin-bottom: 8px; }}
    .card p.desc {{ font-size: 0.98rem; color: var(--text-secondary); margin-bottom: 20px; }}
    .card code {{
      background: #0f172a;
      color: #38bdf8;
      padding: 2px 7px;
      border-radius: 4px;
      font-family: Consolas, monospace;
      font-size: 0.9em;
    }}
    .img-box {{
      width: 100%;
      display: flex;
      justify-content: center;
      background: #ffffff;
      border-radius: 10px;
      padding: 20px;
      border: 1px solid var(--border);
    }}
    .img-box.dark-img {{
      background: #111827;
      padding: 14px;
    }}
    .img-box img {{
      width: 100%;
      max-width: 100%;
      height: auto;
      display: block;
    }}
    .img-box.cm-img img {{
      max-width: 680px;
    }}

    ul.vertical-list {{
      list-style: none;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }}
    ul.vertical-list li {{
      background: #0f1623;
      border: 1px solid var(--border);
      padding: 15px 20px;
      border-radius: 8px;
      font-size: 0.96rem;
    }}
    .step-badge {{
      display: inline-block;
      background: rgba(56, 189, 248, 0.15);
      color: var(--accent);
      font-weight: 700;
      font-size: 0.82rem;
      padding: 2px 9px;
      border-radius: 5px;
      margin-right: 8px;
    }}
    .tag-pass {{ color: var(--accent-green); font-weight: 700; margin-right: 8px; }}
    .tag-warn {{ color: var(--accent-amber); font-weight: 700; margin-right: 8px; }}

    .table-wrap {{
      overflow-x: auto;
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 12px;
    }}
    table {{ width: 100%; border-collapse: collapse; text-align: left; }}
    th {{
      background: #0f172a;
      color: var(--text-secondary);
      font-size: 0.84rem;
      text-transform: uppercase;
      letter-spacing: 0.5px;
      padding: 16px 20px;
      border-bottom: 1px solid var(--border);
    }}
    td {{
      padding: 16px 20px;
      border-bottom: 1px solid var(--border);
      font-size: 0.96rem;
    }}
    tr:last-child td {{ border-bottom: none; }}
    tr:hover {{ background: var(--bg-hover); }}
    tr.highlight-row {{ background: rgba(56, 189, 248, 0.08); }}
    .sub-text {{ font-size: 0.84rem; color: var(--text-secondary); margin-top: 3px; }}
    .mono {{ font-family: Consolas, monospace; font-size: 0.9rem; color: var(--text-secondary); }}
    .badge {{
      display: inline-block;
      font-size: 0.76rem;
      padding: 2px 10px;
      border-radius: 999px;
      margin-left: 8px;
      vertical-align: middle;
    }}
    .badge-best {{ background: rgba(52, 211, 153, 0.18); color: var(--accent-green); border: 1px solid rgba(52, 211, 153, 0.4); }}

    .insight {{
      background: var(--bg-card);
      border-left: 4px solid var(--accent);
      border-top: 1px solid var(--border);
      border-right: 1px solid var(--border);
      border-bottom: 1px solid var(--border);
      border-radius: 8px;
      padding: 22px 26px;
    }}
    .insight h4 {{ font-size: 1.06rem; margin-bottom: 8px; color: #f8fafc; }}
    .insight p {{ font-size: 0.96rem; color: var(--text-secondary); }}

    @media (max-width: 1024px) {{
      aside.sidebar {{ display: none; }}
      main.content {{ margin-left: 0; padding: 24px; }}
      .kpi-grid {{ grid-template-columns: repeat(2, 1fr); }}
    }}
  </style>
</head>
<body>

  <aside class="sidebar">
    <div class="brand">IMDb Sentiment Analysis</div>
    <div class="brand-sub">Báo Cáo Thực Nghiệm Deep Learning<br/>PyTorch • CUDA RTX 3050</div>
    <nav>
      <a href="#overview">1. Tổng quan bài toán</a>
      <a href="#data-pipeline">2. Quy trình Dữ liệu & Data Audit</a>
      <a href="#eda">3. Phân bố & Khám phá (EDA)</a>
      <a href="#models">4. Kiến trúc Mô hình</a>
      <a href="#tensorboard">5. Biểu đồ huấn luyện (TensorBoard)</a>
      <a href="#results">6. Bảng kết quả Thực nghiệm</a>
      <a href="#confusion">7. Ma trận nhầm lẫn (Confusion Matrix)</a>
      <a href="#conclusion">8. Phân tích & Kết luận</a>
    </nav>
  </aside>

  <main class="content">
    <header class="hero" id="overview">
      <h1>Phân Tích Cảm Xúc Đánh Giá Phim IMDb Bằng Mạng Nơ-ron Hồi Quy</h1>
      <p>Báo cáo tổng hợp toàn bộ quy trình xử lý dữ liệu 50,000 bình luận phim Stanford IMDb, kiểm thử chất lượng dữ liệu (Data Audit), xây dựng và đối chiếu 4 kiến trúc Deep Learning (<strong>LSTM, GRU, BiLSTM, BiLSTM + GloVe</strong>) cùng mô hình chuẩn <strong>TF-IDF Baseline</strong>.</p>
      <div class="kpi-grid">
        <div class="kpi">
          <div class="kpi-label">Tổng quy mô dữ liệu</div>
          <div class="kpi-val">50,000</div>
          <div class="kpi-note">20k Train • 5k Val • 25k Test</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Mô hình DL tốt nhất</div>
          <div class="kpi-val">88.65%</div>
          <div class="kpi-note">BiLSTM + GloVe (F1: 0.8888)</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Cải thiện so với LSTM gốc</div>
          <div class="kpi-val">+17.79%</div>
          <div class="kpi-note">Từ 70.86% lên 88.65% Accuracy</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Độ phủ từ điển GloVe</div>
          <div class="kpi-val">96.2%</div>
          <div class="kpi-note">19,237 / 19,998 từ khớp</div>
        </div>
      </div>
    </header>

    <section id="data-pipeline">
      <h2 class="sec-title"><span class="num">02</span> Quy Trình Xử Lý Dữ Liệu & Kiểm Thử (Data Audit)</h2>
      <div class="stack-1-col">
        <div class="card">
          <h3>Các bước chuẩn bị dữ liệu đầu vào</h3>
          <ul class="vertical-list">
            <li><span class="step-badge">BƯỚC 1</span> <strong>Phân tách tập dữ liệu chuẩn:</strong> Giữ nguyên 25,000 mẫu Test độc lập. Tập Train gốc (25,000 mẫu) được chia theo tỷ lệ 80/20 thành <strong>20,000 Train</strong> và <strong>5,000 Validation</strong> để chống rò rỉ dữ liệu.</li>
            <li><span class="step-badge">BƯỚC 2</span> <strong>Làm sạch & Tokenization:</strong> Loại bỏ thẻ HTML (<code>&lt;br /&gt;</code>), chuẩn hóa chữ thường, tách từ và xây dựng bộ từ điển giới hạn <strong>20,000 từ</strong> phổ biến nhất.</li>
            <li><span class="step-badge">BƯỚC 3</span> <strong>Integer Encoding & Padding:</strong> Chuyển văn bản thành chuỗi chỉ số nguyên, áp dụng Padding/Truncation về độ dài cố định (<code>max_length = 384</code>) để huấn luyện song song theo Batch.</li>
            <li><span class="step-badge">BƯỚC 4</span> <strong>Automated Data Audit:</strong> Kiểm tra tự động cấu trúc thư mục, mã hóa UTF-8, tính cân bằng lớp và độ khớp nhãn sao đánh giá trước khi huấn luyện.</li>
          </ul>
        </div>

        <div class="card">
          <h3>Kết quả kiểm thử chất lượng dữ liệu (Data Audit Report)</h3>
          <p class="desc">Toàn bộ 50,000 tệp văn bản gốc từ <code>data/raw/aclImdb</code> đã vượt qua các bài kiểm tra tự động:</p>
          <ul class="vertical-list">
            <li><span class="tag-pass">[PASS]</span> <strong>Cấu trúc & Số lượng:</strong> Đủ 12,500 mẫu cho mỗi lớp (<code>pos</code>/<code>neg</code>) ở cả hai tập Train và Test.</li>
            <li><span class="tag-pass">[PASS]</span> <strong>Cân bằng dữ liệu:</strong> Tỷ lệ Positive : Negative đạt chuẩn 50% : 50% ở mọi phân vùng.</li>
            <li><span class="tag-pass">[PASS]</span> <strong>Tính toàn vẹn & Mã hóa:</strong> 0 tệp rỗng, 100% tệp chuẩn mã hóa UTF-8.</li>
            <li><span class="tag-pass">[PASS]</span> <strong>Tính nhất quán nhãn:</strong> Điểm đánh giá khớp quy tắc gốc (<code>neg &le; 4</code>, <code>pos &ge; 7</code>).</li>
            <li><span class="tag-warn">[NOTE]</span> <strong>Trùng lặp nội bộ Train:</strong> Ghi nhận 92 văn bản trùng lặp trong tập Train gốc (đặc trưng của bộ dữ liệu Stanford IMDb).</li>
            <li><span class="tag-warn">[NOTE]</span> <strong>Giao thoa Train/Test:</strong> 123 bình luận xuất hiện ở cả hai tập trong dữ liệu gốc (chiếm 0.49%, không đáng kể).</li>
          </ul>
        </div>
      </div>
    </section>

    <section id="eda">
      <h2 class="sec-title"><span class="num">03</span> Phân Bố & Khám Phá Dữ Liệu (EDA)</h2>
      <div class="stack-1-col">
        {eda_cards_html}
      </div>
    </section>

    <section id="models">
      <h2 class="sec-title"><span class="num">04</span> Kiến Trúc Mô Hình & Thiết Lập Huấn Luyện</h2>
      <div class="stack-1-col">
        <div class="card">
          <h3>Luồng kiến trúc mạng (Model Architecture)</h3>
          <p class="desc">Tất cả các mô hình học sâu đều tuân theo luồng xử lý chuỗi chuẩn: <strong>Embedding Layer &rarr; Recurrent Layer (LSTM / GRU / BiLSTM) &rarr; Dropout &rarr; Linear Classifier</strong>.</p>
          <ul class="vertical-list">
            <li><strong>LSTM (2.69M params):</strong> Sử dụng 3 cổng (Forget, Input, Output) và Cell State để duy trì thông tin dài hạn.</li>
            <li><strong>GRU (2.66M params):</strong> Gộp cổng Update và Reset, bỏ Cell State giúp giảm tham số và hội tụ nhanh hơn.</li>
            <li><strong>BiLSTM (2.82M params):</strong> Kết hợp trạng thái ẩn từ cả hai chiều xuôi (<code>hidden[-2]</code>) và ngược (<code>hidden[-1]</code>).</li>
            <li><strong>BiLSTM + GloVe (2.12M params):</strong> Khởi tạo trọng số lớp Embedding từ bộ vector <code>glove.6B.100d</code> (độ phủ từ vựng 96.2%).</li>
          </ul>
        </div>

        <div class="card">
          <h3>Chiến lược tối ưu & Chống Overfitting</h3>
          <p class="desc">Huấn luyện trên GPU <strong>NVIDIA GeForce RTX 3050 6GB</strong> (PyTorch CUDA) với các kỹ thuật ổn định quá trình học:</p>
          <ul class="vertical-list">
            <li><strong>Hàm mất mát:</strong> <code>BCEWithLogitsLoss</code> kết hợp trực tiếp tầng Sigmoid giúp ổn định số học.</li>
            <li><strong>Optimizer & Regularization:</strong> <code>Adam</code> (<code>lr = 1e-3</code>) kết hợp <code>Dropout</code> và <code>Gradient Clipping</code> chống bùng nổ gradient trên chuỗi dài.</li>
            <li><strong>Early Stopping:</strong> Theo dõi <code>val_loss</code> (<code>patience = 3</code> epochs), tự động lưu trọng số tốt nhất vào <code>models/*/best.pt</code>.</li>
            <li><strong>Đánh giá khách quan:</strong> Toàn bộ chỉ số cuối cùng được đo lường một lần duy nhất trên 25,000 mẫu Test độc lập.</li>
          </ul>
        </div>
      </div>
    </section>

    <section id="tensorboard">
      <h2 class="sec-title"><span class="num">05</span> Biểu Đồ Quá Trình Huấn Luyện (Tích Hợp Từ TensorBoard)</h2>
      <div class="stack-1-col">
        {tb_cards_html}
      </div>
    </section>

    <section id="results">
      <h2 class="sec-title"><span class="num">06</span> Bảng Kết Quả Thực Nghiệm Trên Tập Test (25,000 Reviews)</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Mô hình & Kiến trúc</th>
              <th>Accuracy</th>
              <th>Precision</th>
              <th>Recall</th>
              <th>F1-Score</th>
              <th>TP / FP / TN / FN</th>
            </tr>
          </thead>
          <tbody>
            {rows_html}
          </tbody>
        </table>
      </div>
    </section>

    <section id="confusion">
      <h2 class="sec-title"><span class="num">07</span> Ma Trận Nhầm Lẫn (Confusion Matrix)</h2>
      <div class="stack-1-col">
        {cm_cards_html}
      </div>
    </section>

    <section id="conclusion">
      <h2 class="sec-title"><span class="num">08</span> Phân Tích Chuyên Sâu & Kết Luận</h2>
      <div class="stack-1-col">
        <div class="insight">
          <h4>1. Hiệu quả của ngữ cảnh hai chiều (BiLSTM)</h4>
          <p>Chuyển từ LSTM một chiều sang BiLSTM giúp Accuracy tăng vọt từ <strong>70.86% lên 79.03%</strong> (+8.17%). Việc đọc câu từ cuối về đầu giúp mô hình bắt được các từ khóa phủ định hoặc đảo chiều cảm xúc ở cuối review.</p>
        </div>
        <div class="insight">
          <h4>2. Vai trò quyết định của Transfer Learning (GloVe)</h4>
          <p>Sử dụng Pre-trained GloVe (độ phủ 96.2%) khắc phục hoàn toàn điểm yếu thiếu dữ liệu học biểu diễn từ vựng, nâng Accuracy lên <strong>88.65%</strong> và giảm gần 50% tổng số ca dự đoán sai (từ 5,243 xuống 2,838 mẫu).</p>
        </div>
        <div class="insight">
          <h4>3. Đối chiếu với TF-IDF Baseline (89.92%)</h4>
          <p>Trên văn bản dài có nhiều từ khóa cảm xúc rõ rệt, TF-IDF vẫn là đối thủ rất mạnh. Tuy nhiên, <strong>BiLSTM + GloVe đạt Recall cao nhất toàn bảng (90.71%)</strong> và có khả năng hiểu cấu trúc ngữ nghĩa tuần tự vượt trội.</p>
        </div>
      </div>
    </section>
  </main>

</body>
</html>
"""
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"[SUCCESS] Đã xuất báo cáo bố cục 1 cột dọc tại: {OUT_HTML}")


if __name__ == "__main__":
    build_html()
