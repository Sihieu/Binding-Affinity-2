# VN-EGNN-LBA: E(3)-Equivariant Graph Neural Networks for Protein-Ligand Binding Affinity

## 📌 Giới thiệu (Overview)
Dự án này là phiên bản tùy chỉnh của kiến trúc **VN-EGNN** (ban đầu được thiết kế để tìm kiếm túi liên kết trên protein) thành một **Mô hình Hồi quy Đồ thị Dị thể (Heterogeneous Graph Regression Model)** nhằm dự đoán Ái lực Liên kết (Binding Affinity - `pKd`) của phức hợp Protein-Ligand.

Chúng tôi sử dụng cơ chế **Virtual Nodes (Nút Ảo)** để trích xuất và tổng hợp thông tin toàn cục từ cả nguyên tử bề mặt của Protein và Ligand, giúp mô hình nắm bắt được các tương tác tầm xa và sự thay đổi không gian (allosteric changes).

### Tính năng cốt lõi:
- **Xây dựng đồ thị dị thể (Heterogeneous Graph):** Tính toán các tương tác thông qua thư viện PyTorch Geometric (PyG) với chiến lược radius sampling.
- **Mô hình hóa rõ ràng các loại cạnh:** Hỗ trợ các cạnh đặc thù như `Protein-Protein`, `Ligand-Ligand`, và `Ligand-Protein`.
- **Cơ chế Nút Ảo (Virtual Node):** Củng cố thông tin và kiến thức hình học toàn cục một cách hiệu quả.
- **Xử lý LMDB nguyên bản:** Có khả năng làm việc trực tiếp với dữ liệu theo định dạng LMDB của `atom3d` mà không cần cài đặt các parser tốn kém hoặc phức tạp viết bằng C++.

---

## 📂 Thực mục dự án (Project Structure)
Cấu trúc thư mục của dự án theo chuẩn thiết kế module hóa, hỗ trợ mở rộng và bảo trì một cách dễ dàng:

```text
vnegnnLBA/
├── configs/             # Chứa toàn bộ file cấu hình (Hydra configs). Cấu hình training, model, dataset, optimizer, callbacks...
│   ├── data/            # Cấu hình liên quan đến tham số dữ liệu.
│   ├── model/           # Cấu hình siêu tham số của mô hình VN-EGNN.
│   ├── experiment/      # Chứa cấu hình kết hợp để chạy các thí nghiệm khác nhau.
│   ├── train.yaml       # Cấu hình tổng thể cho quá trình huấn luyện.
│   └── eval.yaml        # Cấu hình tổng thể cho quá trình đánh giá.
├── data/                # Nơi chứa các tệp dữ liệu được tải về và trích xuất (vd: LBA-split-by-sequence-identity-30).
├── src/                 # Thư mục mã nguồn chính của dự án.
│   ├── datasets/        # Chứa code thiết lập DataModule và Dataset từ LMDB sang PyTorch Geometric.
│   ├── models/          # Các kiến trúc cốt lõi của mạng nơ-ron rời rạc/VN-EGNN.
│   ├── modules/         # Các khối module EGNN thành phần.
│   ├── wrappers/        # Chứa các vòng lặp Training/Validation (PyTorch Lightning LightningModule) cho bài toán Regression LBA.
│   ├── utils/           # Các hàm hỗ trợ, xử lý log, đo lường, v.v.
│   ├── train.py         # Điểm bắt đầu (entry point) để chạy huấn luyện.
│   └── eval.py          # Điểm bắt đầu để chạy đánh giá trên Test set.
├── notebooks/           # Các sổ tay Jupyter hỗ trợ phân tích dữ liệu hoặc trực quan hóa.
├── scripts/             # Chứa các script tiện ích.
├── environment.yaml     # File định nghĩa môi trường cho Conda.
└── README.md            # Tài liệu dự án.
```

---

## 🚀 Hướng dẫn cài đặt và sử dụng

### 1. Cài đặt môi trường
Bạn nên sử dụng môi trường Conda để cài đặt cấu hình dễ dàng thông qua file `environment.yaml`:

```bash
# Tạo môi trường có tên vnegnn từ file yaml
conda env create -f environment.yaml

# Kích hoạt môi trường
conda activate vnegnn

# (Tuỳ chọn) Cài đặt thêm một số thư viện liên quan đến xử lý bảng và LMDB
pip install lmdb pandas
```

### 2. Chuẩn bị dữ liệu
Trước khi huấn luyện mô hình, đảm bảo rằng bộ dữ liệu LMDB (Ví dụ: `LBA-split-by-sequence-identity-30`) đã được chuẩn bị và giải nén hoặc nằm trong thư mục `data/` trong máy của bạn theo cấu trúc:
`data/LBA-split-by-sequence-identity-30/`

### 3. Huấn luyện mô hình (Training)
Chạy script `train.py` để khởi động quá trình Huấn luyện. Dự án sử dụng hệ thống cấu hình [Hydra](https://hydra.cc/docs/intro/) và framework [PyTorch Lightning](https://lightning.ai/):

```bash
# Lệnh huấn luyện cơ bản (Bạn có thể điều chỉnh experiment cho phù hợp)
python src/train.py experiment=vnegnn_lba
```

Nếu muốn tuỳ biến các siêu tham số (Hyperparameters), bạn có thể gán giá trị của chúng trực tiếp trên command line:
```bash
python src/train.py data.batch_size=32 trainer.max_epochs=100 trainer.accelerator='gpu'
```

### 4. Đánh giá mô hình (Evaluation)
Để đánh giá mô hình trên tập Test Dataset hoặc kiểm tra các checkpoint bạn đã lưu trong quá trình training, hãy sử dụng đoạn lệnh sau:

```bash
python src/eval.py ckpt_path=/duong/dan/den/file/model/cua/ban.ckpt
```

---

## 🙏 Lời cảm ơn (Credits)
Dự án này được kế thừa và dựa trên nguồn gốc của mô hình VN-EGNN, được cải tiến và thiết kế chuyên biệt để mở rộng giải quyết các bài toán Hồi quy dự đoán Ái lực Liên kết (Binding Affinity Regression).
