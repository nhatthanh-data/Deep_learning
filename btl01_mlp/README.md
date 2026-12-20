# BTL01 – Xấp xỉ hàm Gaussian 2 chiều bằng MLP (PyTorch)

## Cài đặt
```
pip install -r requirements.txt
```
## Chạy lại từ đầu (CPU, không phụ thuộc đường dẫn cá nhân)
```
python run_experiments.py --group A     # số mẫu A = 200..2000
python run_experiments.py --group B     # B = 1..10, 16, 32, 64 (1 tầng ẩn)
python run_experiments.py --group C     # C = 1..6 tầng ẩn x 16 nơ-ron
python run_experiments.py --group B2    # bổ sung: quá khớp với A = 40
python make_figures.py                  # hình, bảng tổng hợp, chọn mô hình theo validation, đánh giá test
```
(`--group all` chạy tất cả; mỗi nhóm có thể chạy tiếp nếu bị ngắt.) Dữ liệu tự sinh vào `data/` nếu chưa có.

## Cấu trúc
- `config.py` – baseline và danh sách giá trị A/B/C, seed.
- `data.py` – hàm Gaussian, sinh/chia dữ liệu (seed 42), chuẩn hoá cố định.
- `model.py` – `MLP(nn.Module)` tuỳ biến số tầng/nơ-ron.
- `train.py` – vòng lặp train/validation tự cài đặt, early stopping, checkpoint.
- `evaluate.py` – MSE, MAE, RMSE, R².
- `run_experiments.py`, `make_figures.py` – chạy thí nghiệm, xuất hình/bảng.
- `data/` CSV dữ liệu · `logs/` loss theo epoch · `results/` kết quả từng lần chạy + tổng hợp · `figures/` · `checkpoints/` (`best_model.pt` là mô hình được chọn) · `report/` báo cáo và slide.

## Quy ước
- Ma trận hiệp phương sai dùng: C = [[0.3, -0.5], [-0.5, 2]] (đề bị lỗi hiển thị; sửa `COV` trong `data.py` nếu đề gốc khác).
- Test (100 mẫu) chỉ dùng đánh giá cuối; chọn mô hình bằng validation. `test_big` (5000 mẫu) chỉ để tham khảo.
