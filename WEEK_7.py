# -*- coding: utf-8 -*-
"""
==============================================================================
BÀI TẬP BUỔI 8 - AIT1001: GIỚI THIỆU TRÍ TUỆ NHÂN TẠO
Chủ đề: Từ Hệ chuyên gia đến Học máy và Học sâu
File: iris_knn_mlp.py (1 file độc lập, tự chứa dữ liệu mặc định & hỗ trợ nhập input)
==============================================================================

Thông tin sinh viên:
- Họ và tên   : Nguyễn Duy Sơn
- Mã sinh viên: 26023002
- Lớp         : AI3
- Ngành       : Trí tuệ nhân tạo
- Trường      : Trường Đại học Công nghệ, Đại học Quốc gia Hà Nội

Chức năng chính:
1. Tự tải bộ dữ liệu hoa Iris từ scikit-learn (150 mẫu, 4 đặc trưng, 3 loài),
   hoặc cho phép nhập đường dẫn file CSV riêng (vd: data/iris.csv).
2. Cho phép chọn chạy nhanh (cấu hình mặc định khớp báo cáo) HOẶC tự nhập
   siêu tham số qua bàn phím: test_size, random_state, k (k-NN), các lớp ẩn
   & hàm kích hoạt & max_iter (MLP), max_depth (Cây quyết định).
3. Huấn luyện & so sánh 3 mô hình bằng Pipeline (StandardScaler chỉ fit trên
   tập train để tránh rò rỉ dữ liệu):
     - k-NN
     - MLP (mạng nơ-ron nhiều lớp)
     - Cây quyết định (xuất kèm luật NẾU–THÌ dễ giải thích như hệ chuyên gia)
4. Đánh giá chi tiết: Accuracy (Train/Test), ma trận nhầm lẫn, báo cáo
   Precision/Recall/F1, danh sách mẫu dự đoán sai, kiểm tra chéo 5 phần
   (Stratified 5-Fold CV), khảo sát k-NN theo k và chi tiết kiến trúc MLP.
5. Tự động lưu biểu đồ kết quả vào thư mục results/ (nếu có matplotlib).
6. Chế độ dự đoán tương tác: nhập 4 số đo của một bông hoa Iris mới để xem
   dự đoán và xác suất từ cả 3 mô hình kèm đường đi luật NẾU–THÌ.

Cài đặt thư viện (nếu chưa có):
    pip install numpy pandas scikit-learn matplotlib

Cách chạy:
    python iris_knn_mlp.py              # Chạy tương tác, cho phép nhập input
    python iris_knn_mlp.py --no-input   # Chạy nhanh không dừng hỏi input
    python iris_knn_mlp.py --no-plot    # Không xuất file ảnh biểu đồ
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings

try:
    import numpy as np
    import pandas as pd
    from sklearn.datasets import load_iris
    from sklearn.metrics import (
        ConfusionMatrixDisplay,
        accuracy_score,
        classification_report,
        confusion_matrix,
    )
    from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier, export_text
except ImportError as exc:
    print(f"[LỖI] Thiếu thư viện: {exc}")
    print("Vui lòng cài đặt bằng lệnh:")
    print("    pip install numpy pandas scikit-learn matplotlib")
    sys.exit(1)

try:
    import matplotlib

    matplotlib.use("Agg")  # Chạy an toàn cả trên server/Codespaces không có màn hình GUI
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

warnings.filterwarnings("ignore", category=UserWarning)

FEATURE_LABELS_VI = [
    "Chiều dài đài hoa (cm)",
    "Chiều rộng đài hoa (cm)",
    "Chiều dài cánh hoa (cm)",
    "Chiều rộng cánh hoa (cm)",
]
FEATURE_SHORT_VI = ["dai_dai", "rong_dai", "dai_canh", "rong_canh"]


def safe_input(prompt_text: str) -> str | None:
    """Đọc input an toàn; trả về None nếu luồng nhập kết thúc (EOF)."""
    try:
        return input(prompt_text).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None


def prompt_float(prompt_text: str, default: float, min_val: float, max_val: float) -> float:
    while True:
        raw = safe_input(f"{prompt_text} [mặc định {default}]: ")
        if raw is None or raw == "":
            return default
        try:
            val = float(raw)
            if min_val <= val <= max_val:
                return val
            print(f"  -> Vui lòng nhập số trong khoảng [{min_val}, {max_val}].")
        except ValueError:
            print("  -> Giá trị không hợp lệ. Vui lòng nhập một số thực (dùng dấu chấm, vd: 0.3).")


def prompt_int(prompt_text: str, default: int, min_val: int, max_val: int) -> int:
    while True:
        raw = safe_input(f"{prompt_text} [mặc định {default}]: ")
        if raw is None or raw == "":
            return default
        try:
            val = int(raw)
            if min_val <= val <= max_val:
                return val
            print(f"  -> Vui lòng nhập số nguyên trong khoảng [{min_val}, {max_val}].")
        except ValueError:
            print("  -> Giá trị không hợp lệ. Vui lòng nhập một số nguyên.")


def prompt_hidden_layers(default: tuple[int, ...] = (16, 8)) -> tuple[int, ...]:
    default_str = ",".join(str(x) for x in default)
    while True:
        raw = safe_input(
            f"Các lớp ẩn của MLP (vd: 16,8 hoặc 32,16 hoặc 10) [mặc định {default_str}]: "
        )
        if raw is None or raw == "":
            return default
        try:
            parts = [p.strip() for p in raw.replace(" ", ",").split(",") if p.strip()]
            layers = tuple(int(p) for p in parts)
            if layers and all(1 <= n <= 512 for n in layers):
                return layers
            print("  -> Mỗi lớp cần từ 1 đến 512 nơ-ron.")
        except ValueError:
            print("  -> Định dạng chưa đúng. Ví dụ hợp lệ: 16,8 hoặc 32,16,8 hoặc 12")


def prompt_choice(prompt_text: str, options: list[str], default: str) -> str:
    opts_str = "/".join(options)
    while True:
        raw = safe_input(f"{prompt_text} ({opts_str}) [mặc định {default}]: ")
        if raw is None or raw == "":
            return default
        low = raw.lower()
        if low in options:
            return low
        print(f"  -> Vui lòng chọn một trong: {opts_str}")


def prompt_yes_no(prompt_text: str, default: bool = True) -> bool:
    hint = "Y/n" if default else "y/N"
    raw = safe_input(f"{prompt_text} [{hint}]: ")
    if raw is None or raw == "":
        return default
    return raw.lower() in ("y", "yes", "c", "co", "có", "1")


def load_dataset(csv_path: str | None = None):
    """Tải bộ dữ liệu Iris mặc định hoặc từ file CSV do người dùng cung cấp."""
    if csv_path:
        if not os.path.exists(csv_path):
            print(f"[CẢNH BÁO] Không tìm thấy file '{csv_path}'. Chuyển sang dùng load_iris() mặc định.")
        else:
            df = pd.read_csv(csv_path)
            target_candidates = ["nhan", "species", "target", "label", "class", "variety"]
            target_col = None
            for col in df.columns:
                if col.strip().lower() in target_candidates:
                    target_col = col
                    break
            if target_col is None:
                target_col = df.columns[-1]
            feature_cols = [c for c in df.columns if c != target_col]
            if len(feature_cols) != 4:
                print(
                    f"[LƯU Ý] File CSV có {len(feature_cols)} đặc trưng: {feature_cols}."
                )
            X = df[feature_cols].to_numpy(dtype=float)
            y_raw = df[target_col]
            classes = sorted(y_raw.unique().tolist(), key=lambda x: str(x))
            class_to_idx = {c: i for i, c in enumerate(classes)}
            y = np.array([class_to_idx[v] for v in y_raw], dtype=int)
            class_names = [str(c) for c in classes]
            return X, y, feature_cols, class_names, f"CSV: {csv_path}"

    iris = load_iris()
    return iris.data, iris.target, FEATURE_SHORT_VI, [str(c) for c in iris.target_names], "scikit-learn load_iris()"


def get_config(args) -> dict:
    """Thu thập cấu hình mặc định hoặc tương tác qua bàn phím."""
    cfg = {
        "csv_path": args.csv,
        "test_size": args.test_size,
        "random_state": args.seed,
        "k": args.k,
        "hidden_layers": tuple(int(x.strip()) for x in args.hidden.split(",") if x.strip()),
        "activation": args.activation,
        "max_iter": args.max_iter,
        "max_depth": args.depth,
        "save_plots": not args.no_plot,
    }

    if args.no_input:
        return cfg

    print("Chọn chế độ cấu hình:")
    print("  [1] Chạy nhanh với cấu hình mặc định (khớp báo cáo: test=0.3, k=5, MLP=(16,8), depth=3)")
    print("  [2] Tự nhập các giá trị siêu tham số theo ý muốn")
    mode = safe_input("Nhập lựa chọn (1 hoặc 2) [mặc định 1]: ")

    if mode == "2":
        print("\n--- NHẬP CẤU HÌNH THÍ NGHIỆM (nhấn Enter để giữ mặc định) ---")
        csv_raw = safe_input("Đường dẫn file CSV Iris (Enter để dùng load_iris có sẵn): ")
        cfg["csv_path"] = csv_raw if csv_raw else None
        cfg["test_size"] = prompt_float("Tỉ lệ tập kiểm tra test_size (0.1 - 0.5)", cfg["test_size"], 0.1, 0.5)
        cfg["random_state"] = prompt_int("Hạt giống ngẫu nhiên random_state", cfg["random_state"], 0, 99999)
        cfg["k"] = prompt_int("Số láng giềng k cho mô hình k-NN", cfg["k"], 1, 30)
        cfg["hidden_layers"] = prompt_hidden_layers(cfg["hidden_layers"])
        cfg["activation"] = prompt_choice("Hàm kích hoạt của MLP", ["relu", "tanh", "logistic"], cfg["activation"])
        cfg["max_iter"] = prompt_int("Số vòng lặp huấn luyện tối đa max_iter của MLP", cfg["max_iter"], 100, 5000)
        cfg["max_depth"] = prompt_int("Độ sâu tối đa max_depth của Cây quyết định", cfg["max_depth"], 1, 15)
        cfg["save_plots"] = prompt_yes_no("Lưu biểu đồ kết quả ra thư mục results/?", cfg["save_plots"])

    return cfg


def print_mlp_details(mlp_clf: MLPClassifier, n_features: int, n_classes: int):
    """In cấu trúc mạng MLP và tổng số tham số học được."""
    sizes = [n_features] + list(mlp_clf.hidden_layer_sizes) + [n_classes]
    weight_shapes = [w.shape for w in mlp_clf.coefs_]
    bias_shapes = [b.shape for b in mlp_clf.intercepts_]
    total_params = sum(w.size for w in mlp_clf.coefs_) + sum(b.size for b in mlp_clf.intercepts_)
    breakdown = " + ".join(
        f"{sizes[i]}×{sizes[i+1]}+{sizes[i+1]}" for i in range(len(sizes) - 1)
    )
    print(f"\n--- CHI TIẾT KIẾN TRÚC MLP ({' -> '.join(str(s) for s in sizes)}) ---")
    print(f"Hàm kích hoạt              : {mlp_clf.activation}")
    print(f"Số epoch hội tụ (n_iter_)  : {mlp_clf.n_iter_}")
    if mlp_clf.loss_curve_:
        print(f"Loss đầu tiên -> cuối      : {mlp_clf.loss_curve_[0]:.4f} -> {mlp_clf.loss_curve_[-1]:.4f}")
    print(f"Kích thước ma trận trọng số: {weight_shapes}")
    print(f"Kích thước vector bias     : {bias_shapes}")
    print(f"Tổng số tham số học được   : {total_params} ({breakdown})")


def save_plots(
    results_dir: str,
    models: dict,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str],
    summary_df: pd.DataFrame,
    sweep_df: pd.DataFrame,
    mlp_clf: MLPClassifier,
    chosen_k: int,
):
    """Lưu 3 biểu đồ PNG minh họa kết quả thực nghiệm."""
    if not HAS_MATPLOTLIB:
        print("\n[LƯU Ý] Chưa cài matplotlib nên bỏ qua bước lưu biểu đồ ảnh.")
        print("        Cài thêm bằng: pip install matplotlib")
        return

    os.makedirs(results_dir, exist_ok=True)

    # 1. Ma trận nhầm lẫn cho cả 3 mô hình
    n_models = len(models)
    fig, axes = plt.subplots(1, n_models, figsize=(4.6 * n_models, 4.2))
    if n_models == 1:
        axes = [axes]
    for ax, (name, pipe) in zip(axes, models.items()):
        y_pred = pipe.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"{name}\nTest Acc = {acc:.3f}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Dự đoán")
        ax.set_ylabel("Thực tế")
    fig.suptitle("Ma trận nhầm lẫn trên tập kiểm tra Iris", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    cm_path = os.path.join(results_dir, "confusion_matrix_iris.png")
    plt.savefig(cm_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 2. Biểu đồ cột so sánh Train / Test / 5-Fold CV
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    x_pos = np.arange(len(summary_df))
    w = 0.25
    b1 = ax.bar(x_pos - w, summary_df["Train Acc"], w, label="Train Accuracy", color="#93c5fd")
    b2 = ax.bar(x_pos, summary_df["Test Acc"], w, label="Test Accuracy", color="#1d4ed8")
    b3 = ax.bar(
        x_pos + w,
        summary_df["CV5 Mean"],
        w,
        yerr=summary_df["CV5 Std"],
        capsize=4,
        label="5-Fold CV (TB ± độ lệch)",
        color="#15803d",
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(summary_df["Mô hình"], fontsize=10)
    min_bar = min(
        summary_df["Train Acc"].min(),
        summary_df["Test Acc"].min(),
        (summary_df["CV5 Mean"] - summary_df["CV5 Std"]).min(),
    )
    ax.set_ylim(max(0.0, min_bar - 0.1), 1.09)
    ax.set_ylabel("Độ chính xác (Accuracy)")
    ax.set_title("So sánh hiệu quả các mô hình trên bộ dữ liệu Iris", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.006,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    plt.tight_layout()
    cmp_path = os.path.join(results_dir, "so_sanh_mo_hinh_iris.png")
    plt.savefig(cmp_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 3. Khảo sát k-NN theo k và đường cong Loss của MLP
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

    ax1.plot(sweep_df["k"], sweep_df["Train Acc"], "o--", label="Train Acc", color="#64748b")
    ax1.plot(sweep_df["k"], sweep_df["Test Acc"], "s-", label="Test Acc", color="#1d4ed8", linewidth=2)
    ax1.plot(sweep_df["k"], sweep_df["CV5 Mean"], "^-", label="5-Fold CV Mean", color="#15803d")
    if chosen_k in sweep_df["k"].values:
        ax1.axvline(chosen_k, color="#dc2626", linestyle=":", label=f"k đang chọn ({chosen_k})")
    ax1.set_xticks(sweep_df["k"])
    ax1.set_xlabel("Số láng giềng k")
    ax1.set_ylabel("Độ chính xác (Accuracy)")
    ax1.set_title("Ảnh hưởng của siêu tham số k trong k-NN", fontsize=11, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.5)

    if mlp_clf.loss_curve_:
        epochs = np.arange(1, len(mlp_clf.loss_curve_) + 1)
        ax2.plot(epochs, mlp_clf.loss_curve_, color="#6d28d9", linewidth=2)
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Hàm mất mát (Cross-Entropy Loss)")
        ax2.set_title(
            f"Đường cong mất mát khi huấn luyện MLP\n({mlp_clf.n_iter_} epoch, loss cuối = {mlp_clf.loss_curve_[-1]:.4f})",
            fontsize=11,
            fontweight="bold",
        )
        ax2.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    sweep_path = os.path.join(results_dir, "khao_sat_knn_va_mlp_loss.png")
    plt.savefig(sweep_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print("\nĐã lưu 3 biểu đồ kết quả tại:")
    print(f"  - {cm_path}")
    print(f"  - {cmp_path}")
    print(f"  - {sweep_path}")


def trace_tree_path(
    tree_clf: DecisionTreeClassifier,
    sample: np.ndarray,
    feature_names: list[str],
    class_names: list[str],
) -> str:
    """Truy vết các luật NẾU–THÌ của cây quyết định được kích hoạt cho 1 mẫu."""
    tree = tree_clf.tree_
    node = 0
    steps = []
    while tree.feature[node] != -2:  # -2 là nút lá
        feat_idx = tree.feature[node]
        thresh = tree.threshold[node]
        val = sample[0, feat_idx]
        if val <= thresh:
            steps.append(f"{feature_names[feat_idx]} ({val:.2f}) <= {thresh:.2f}")
            node = tree.children_left[node]
        else:
            steps.append(f"{feature_names[feat_idx]} ({val:.2f}) > {thresh:.2f}")
            node = tree.children_right[node]
    pred_cls = class_names[int(np.argmax(tree.value[node][0]))]
    if not steps:
        return f"-> Kết luận: {pred_cls}"
    return "NẾU " + " VÀ ".join(steps) + f" => Kết luận: {pred_cls}"


def predict_single_sample(
    sample_vals: list[float],
    models: dict,
    dt_raw: DecisionTreeClassifier,
    feature_names: list[str],
    class_names: list[str],
    X_train: np.ndarray,
):
    """Dự đoán loài hoa cho 1 mẫu đầu vào bằng tất cả các mô hình."""
    arr = np.array([sample_vals], dtype=float)
    print("\n" + "-" * 64)
    print("Đầu vào:", ", ".join(f"{name}={v:.2f}" for name, v in zip(feature_names, sample_vals)))

    # Cảnh báo nếu giá trị nằm ngoài biên dữ liệu huấn luyện
    mins, maxs = X_train.min(axis=0), X_train.max(axis=0)
    out_of_range = [
        f"{feature_names[i]} ({sample_vals[i]:.2f} ngoài [{mins[i]:.1f}, {maxs[i]:.1f}])"
        for i in range(len(sample_vals))
        if sample_vals[i] < mins[i] or sample_vals[i] > maxs[i]
    ]
    if out_of_range:
        print("[LƯU Ý] Giá trị vượt ngoài phạm vi dữ liệu Iris đã học:", "; ".join(out_of_range))

    votes = []
    print("\nKết quả dự đoán từ các mô hình:")
    for name, pipe in models.items():
        pred_idx = int(pipe.predict(arr)[0])
        pred_label = class_names[pred_idx]
        votes.append(pred_label)
        if hasattr(pipe, "predict_proba"):
            probs = pipe.predict_proba(arr)[0]
            prob_str = " | ".join(f"{cls}: {p*100:.1f}%" for cls, p in zip(class_names, probs))
            print(f"  - {name:<26}: {pred_label:<12} ({prob_str})")
        else:
            print(f"  - {name:<26}: {pred_label}")

    if arr.shape[1] == dt_raw.n_features_in_:
        print("\nGiải thích theo luật Cây quyết định (dạng Hệ chuyên gia):")
        print("  " + trace_tree_path(dt_raw, arr, feature_names, class_names))

    # Đa số biểu quyết giữa các mô hình
    unique_votes, counts = np.unique(votes, return_counts=True)
    best_idx = int(np.argmax(counts))
    print(f"\n==> KẾT LUẬN ĐA SỐ ({counts[best_idx]}/{len(votes)} mô hình): {unique_votes[best_idx]}")
    print("-" * 64)


def interactive_prediction_loop(
    models: dict,
    dt_raw: DecisionTreeClassifier,
    feature_names: list[str],
    class_names: list[str],
    X_train: np.ndarray,
):
    """Vòng lặp cho người dùng nhập số đo hoa mới để dự đoán trực tiếp."""
    n_feat = X_train.shape[1]
    print("\n" + "=" * 68)
    print("  DỰ ĐOÁN TƯƠNG TÁC CHO MẪU HOA IRIS MỚI")
    print("=" * 68)
    print("Hướng dẫn:")
    print(f"  - Nhập {n_feat} số đo trên 1 dòng (cách nhau bởi dấu cách hoặc dấu phẩy),")
    print("    ví dụ: 5.1 3.5 1.4 0.2")
    print("  - Hoặc nhấn Enter để nhập từng đặc trưng một.")
    print("  - Gõ 'mau' để chạy thử 3 bông hoa mẫu (setosa, versicolor, virginica).")
    print("  - Gõ 'q' để thoát.")

    while True:
        raw = safe_input("\nNhập 4 số đo [hoặc 'mau' / Enter từng số / 'q' thoát]: ")
        if raw is None or raw.lower() in ("q", "quit", "exit", "thoat", "thoát"):
            print("Đã kết thúc chế độ dự đoán tương tác.")
            break

        if raw.lower() in ("mau", "mẫu", "demo"):
            if n_feat == 4:
                demos = [
                    ("Mẫu thử setosa", [5.1, 3.5, 1.4, 0.2]),
                    ("Mẫu thử versicolor", [6.0, 2.9, 4.5, 1.5]),
                    ("Mẫu thử virginica", [6.5, 3.0, 5.5, 2.0]),
                ]
                for title, vals in demos:
                    print(f"\n>>> {title}:")
                    predict_single_sample(vals, models, dt_raw, feature_names, class_names, X_train)
            else:
                print("  -> Chế độ 'mau' áp dụng cho bộ dữ liệu Iris 4 đặc trưng.")
            continue

        if raw == "":
            # Nhập từng đặc trưng một
            vals = []
            aborted = False
            for i in range(n_feat):
                label = FEATURE_LABELS_VI[i] if (n_feat == 4 and i < len(FEATURE_LABELS_VI)) else feature_names[i]
                while True:
                    s = safe_input(f"  + {label}: ")
                    if s is None or s.lower() in ("q", "quit", "exit"):
                        aborted = True
                        break
                    try:
                        vals.append(float(s))
                        break
                    except ValueError:
                        print("    -> Vui lòng nhập một số (dùng dấu chấm, vd: 5.1).")
                if aborted:
                    break
            if aborted:
                print("Đã thoát chế độ dự đoán tương tác.")
                break
        else:
            # Tách 4 số trên cùng 1 dòng
            tokens = [t.strip() for t in raw.replace(",", " ").split() if t.strip()]
            if len(tokens) != n_feat:
                print(f"  -> Cần đúng {n_feat} số (bạn vừa nhập {len(tokens)} số). Ví dụ: 5.1 3.5 1.4 0.2")
                continue
            try:
                vals = [float(t) for t in tokens]
            except ValueError:
                print("  -> Có giá trị không phải số. Vui lòng dùng dấu chấm thập phân (vd: 5.1 3.5 1.4 0.2).")
                continue

        predict_single_sample(vals, models, dt_raw, feature_names, class_names, X_train)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Buổi 8 AIT1001 - Demo phân loại hoa Iris: so sánh k-NN, MLP và Cây quyết định."
    )
    parser.add_argument("--csv", type=str, default=None, help="Đường dẫn file CSV Iris tùy chọn.")
    parser.add_argument("--test-size", type=float, default=0.3, help="Tỉ lệ tập test (mặc định 0.3).")
    parser.add_argument("--seed", type=int, default=42, help="random_state (mặc định 42).")
    parser.add_argument("--k", type=int, default=5, help="Số láng giềng k cho k-NN (mặc định 5).")
    parser.add_argument("--hidden", type=str, default="16,8", help="Các lớp ẩn MLP, vd: 16,8.")
    parser.add_argument("--activation", type=str, default="relu", choices=["relu", "tanh", "logistic"])
    parser.add_argument("--max-iter", type=int, default=1000, help="Số epoch tối đa MLP (mặc định 1000).")
    parser.add_argument("--depth", type=int, default=3, help="max_depth cho Cây quyết định (mặc định 3).")
    parser.add_argument("--no-input", action="store_true", help="Chạy thẳng với tham số mặc định/CLI, không hỏi input.")
    parser.add_argument("--no-plot", action="store_true", help="Không lưu file biểu đồ PNG.")
    parser.add_argument("--predict", type=str, default=None, help="Dự đoán nhanh 1 mẫu từ CLI, vd: '5.1,3.5,1.4,0.2'.")
    return parser.parse_args()


STUDENT_INFO = {
    "ho_ten": "Nguyễn Duy Sơn",
    "msv": "26023002",
    "lop": "AI3",
    "nganh": "Trí tuệ nhân tạo",
    "truong": "Trường Đại học Công nghệ, Đại học Quốc gia Hà Nội",
}


def print_header():
    """In tiêu đề bài tập và thông tin sinh viên."""
    print("=" * 68)
    print("  BÀI TẬP BUỔI 8 - AIT1001: GIỚI THIỆU TRÍ TUỆ NHÂN TẠO")
    print("  DEMO PHÂN LOẠI HOA IRIS: SO SÁNH k-NN, MLP VÀ CÂY QUYẾT ĐỊNH")
    print("-" * 68)
    print(f"  Họ và tên   : {STUDENT_INFO['ho_ten']}")
    print(f"  Mã sinh viên: {STUDENT_INFO['msv']}")
    print(f"  Lớp         : {STUDENT_INFO['lop']}")
    print(f"  Ngành       : {STUDENT_INFO['nganh']}")
    print(f"  Trường      : {STUDENT_INFO['truong']}")
    print("=" * 68)


def main():
    args = parse_args()
    print_header()
    cfg = get_config(args)

    # 1. Tải dữ liệu
    X, y, feature_names, class_names, source_desc = load_dataset(cfg["csv_path"])
    print("\n" + "=" * 68)
    print("  1. THÔNG TIN BỘ DỮ LIỆU")
    print("=" * 68)
    print(f"Nguồn dữ liệu : {source_desc}")
    print(f"Số mẫu        : {X.shape[0]} | Số đặc trưng: {X.shape[1]} | Số lớp: {len(class_names)}")
    dist_all = {class_names[i]: int(np.sum(y == i)) for i in range(len(class_names))}
    print(f"Phân bố lớp   : {dist_all}\n")

    df_stats = pd.DataFrame(X, columns=feature_names).describe().loc[["mean", "std", "min", "50%", "max"]]
    print("Thống kê mô tả các đặc trưng:")
    print(df_stats.round(3).to_string())

    # 2. Chia tập Train / Test (stratify để giữ cân bằng tỉ lệ lớp)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["test_size"], random_state=cfg["random_state"], stratify=y
    )
    print("\n" + "=" * 68)
    print("  2. CHIA TẬP DỮ LIỆU & TIỀN XỬ LÝ (TRÁNH RÒ RỈ DỮ LIỆU)")
    print("=" * 68)
    dist_tr = {class_names[i]: int(np.sum(y_train == i)) for i in range(len(class_names))}
    dist_te = {class_names[i]: int(np.sum(y_test == i)) for i in range(len(class_names))}
    print(f"Tập Train ({100 - cfg['test_size']*100:.0f}%): {len(X_train)} mẫu | {dist_tr}")
    print(f"Tập Test  ({cfg['test_size']*100:.0f}%): {len(X_test)} mẫu | {dist_te}")

    scaler_preview = StandardScaler().fit(X_train)
    print(f"StandardScaler mean (chỉ fit trên Train): {np.round(scaler_preview.mean_, 4)}")
    print(f"StandardScaler std  (chỉ fit trên Train): {np.round(scaler_preview.scale_, 4)}")

    # Bảo đảm k <= số mẫu tối thiểu trong mỗi tập train
    k_val = min(cfg["k"], len(X_train))
    if k_val != cfg["k"]:
        print(f"[LƯU Ý] k={cfg['k']} vượt số mẫu train, tự chỉnh thành k={k_val}.")

    # 3. Xây dựng 3 mô hình trong Pipeline
    knn_name = f"k-NN (k={k_val})"
    mlp_name = f"MLP {cfg['hidden_layers']}"
    dt_name = f"Cây quyết định (depth={cfg['max_depth']})"

    models = {
        knn_name: Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=k_val)),
        ]),
        mlp_name: Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(
                hidden_layer_sizes=cfg["hidden_layers"],
                activation=cfg["activation"],
                max_iter=cfg["max_iter"],
                random_state=cfg["random_state"],
            )),
        ]),
        dt_name: Pipeline([
            ("scaler", StandardScaler()),
            ("clf", DecisionTreeClassifier(
                max_depth=cfg["max_depth"],
                random_state=cfg["random_state"],
            )),
        ]),
    }

    # Cây quyết định & k-NN trên dữ liệu gốc (chưa chuẩn hóa) để đối chiếu với slide
    dt_raw = DecisionTreeClassifier(max_depth=cfg["max_depth"], random_state=cfg["random_state"])
    dt_raw.fit(X_train, y_train)
    knn_raw = KNeighborsClassifier(n_neighbors=k_val).fit(X_train, y_train)

    print("\n" + "=" * 68)
    print("  3. LUẬT CÂY QUYẾT ĐỊNH (DỮ LIỆU GỐC - ĐỐI CHIẾU HỆ CHUYÊN GIA)")
    print("=" * 68)
    print(export_text(dt_raw, feature_names=feature_names))
    print(
        f"So sánh nhanh KHÔNG chuẩn hóa (raw): "
        f"k-NN Test Acc = {accuracy_score(y_test, knn_raw.predict(X_test)):.4f} | "
        f"Cây quyết định Test Acc = {accuracy_score(y_test, dt_raw.predict(X_test)):.4f}"
    )

    # 4. Huấn luyện và đánh giá chi tiết từng mô hình
    print("\n" + "=" * 68)
    print("  4. HUẤN LUYỆN VÀ ĐÁNH GIÁ CHI TIẾT TRÊN TẬP KIỂM TRA")
    print("=" * 68)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg["random_state"])
    summary_rows = []

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        y_pred_tr = pipe.predict(X_train)
        y_pred_te = pipe.predict(X_test)
        tr_acc = accuracy_score(y_train, y_pred_tr)
        te_acc = accuracy_score(y_test, y_pred_te)
        n_ok = int(np.sum(y_pred_te == y_test))
        n_err = len(y_test) - n_ok
        cv_scores = cross_val_score(pipe, X, y, cv=skf, scoring="accuracy")

        print(f"\n>>> MÔ HÌNH: {name}")
        print(f"  - Train Accuracy : {tr_acc:.4f} ({int(np.sum(y_pred_tr == y_train))}/{len(y_train)} mẫu đúng)")
        print(f"  - Test Accuracy  : {te_acc:.4f} ({n_ok}/{len(y_test)} mẫu đúng, sai {n_err} mẫu)")
        print(f"  - 5-Fold CV      : {np.round(cv_scores, 4)} | TB = {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        cm = confusion_matrix(y_test, y_pred_te)
        cm_df = pd.DataFrame(
            cm,
            index=[f"Thật: {c}" for c in class_names],
            columns=[f"Dự đoán: {c}" for c in class_names],
        )
        print("\n  Ma trận nhầm lẫn (Confusion Matrix):")
        print(cm_df.to_string())

        print("\n  Báo cáo phân loại (Classification Report):")
        print(classification_report(y_test, y_pred_te, target_names=class_names, digits=4, zero_division=0))

        err_idxs = np.where(y_pred_te != y_test)[0]
        if len(err_idxs) > 0:
            print(f"  Các mẫu bị dự đoán sai ({len(err_idxs)} mẫu):")
            for i in err_idxs:
                print(
                    f"    - Test idx={i:2d} | {np.round(X_test[i], 2)} "
                    f"| thật={class_names[y_test[i]]} -> dự đoán={class_names[y_pred_te[i]]}"
                )
        else:
            print("  Không có mẫu nào bị dự đoán sai trên tập kiểm tra.")

        summary_rows.append({
            "Mô hình": name,
            "Train Acc": round(tr_acc, 4),
            "Test Acc": round(te_acc, 4),
            f"Đúng/{len(y_test)}": f"{n_ok}/{len(y_test)}",
            "CV5 Mean": round(float(cv_scores.mean()), 4),
            "CV5 Std": round(float(cv_scores.std()), 4),
        })

    # Chi tiết kiến trúc mạng MLP
    mlp_clf = models[mlp_name].named_steps["clf"]
    print_mlp_details(mlp_clf, X.shape[1], len(class_names))

    # 5. Bảng tổng hợp so sánh
    summary_df = pd.DataFrame(summary_rows)
    print("\n" + "=" * 68)
    print("  5. BẢNG SO SÁNH TỔNG HỢP")
    print("=" * 68)
    print(summary_df.to_string(index=False))

    # 6. Khảo sát siêu tham số k của k-NN
    print("\n" + "=" * 68)
    print("  6. KHẢO SÁT SIÊU THAM SỐ k TRONG k-NN (CÓ CHUẨN HÓA StandardScaler)")
    print("=" * 68)
    k_candidates = sorted({1, 3, 5, 7, 9, 11, 13, 15, k_val})
    max_cv_train = int(len(X) * 4 / 5)
    k_candidates = [k for k in k_candidates if 1 <= k <= min(len(X_train), max_cv_train)]

    sweep_rows = []
    for k_i in k_candidates:
        pipe_k = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=k_i)),
        ])
        pipe_k.fit(X_train, y_train)
        tr_k = accuracy_score(y_train, pipe_k.predict(X_train))
        te_k = accuracy_score(y_test, pipe_k.predict(X_test))
        cv_k = cross_val_score(pipe_k, X, y, cv=skf, scoring="accuracy")
        mark = "  <-- k đang chọn" if k_i == k_val else ""
        print(
            f"  k={k_i:2d} | Train={tr_k:.4f} | Test={te_k:.4f} ({int(round(te_k*len(y_test)))}/{len(y_test)}) "
            f"| CV5={cv_k.mean():.4f} ± {cv_k.std():.4f}{mark}"
        )
        sweep_rows.append({
            "k": k_i,
            "Train Acc": tr_k,
            "Test Acc": te_k,
            "CV5 Mean": cv_k.mean(),
        })
    sweep_df = pd.DataFrame(sweep_rows)

    # 7. Lưu biểu đồ PNG
    if cfg["save_plots"]:
        save_plots(
            results_dir="results",
            models=models,
            X_test=X_test,
            y_test=y_test,
            class_names=class_names,
            summary_df=summary_df,
            sweep_df=sweep_df,
            mlp_clf=mlp_clf,
            chosen_k=k_val,
        )

    # 8. Dự đoán nhanh qua CLI (nếu có) hoặc vòng lặp nhập input trực tiếp
    if args.predict:
        try:
            vals = [float(t.strip()) for t in args.predict.replace(",", " ").split() if t.strip()]
            if len(vals) == X.shape[1]:
                predict_single_sample(vals, models, dt_raw, feature_names, class_names, X_train)
            else:
                print(f"[LỖI] --predict cần đúng {X.shape[1]} số.")
        except ValueError:
            print("[LỖI] Giá trị truyền cho --predict không hợp lệ.")

    if not args.no_input:
        interactive_prediction_loop(models, dt_raw, feature_names, class_names, X_train)


if __name__ == "__main__":
    main()
