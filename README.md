# Recommender system trên Netflix Prize data

Project học tập: dựng lại một phiên bản thu nhỏ (replica) của cách giải Netflix Prize, rồi thêm 3 model (challenger) để so sánh.
Phần giải thích lý thuyết, công thức và phân tích kết quả nằm trong [docs/BAO_CAO.md](docs/BAO_CAO.md).

## Setup

```
pip install -r requirements.txt
```

`requirements.txt` không ghim version. Các model GPU cần PyTorch bản CUDA (máy làm thí nghiệm dùng Python 3.12, torch 2.6.0+cu124).
Nếu `pip` cài bản CPU, hãy cài bản CUDA theo hướng dẫn trên pytorch.org.

Tải dataset Kaggle `netflix-inc/netflix-prize-data` và đặt các file vào `data/`:

```
data/
  combined_data_1.txt ... combined_data_4.txt
  probe.txt
  qualifying.txt
  movie_titles.csv
  README
```

Mọi lệnh đều chạy từ thư mục gốc của project.

Riêng phần chấm trên quiz/test (lần chạy 2) cần thêm `data/external/qual_ratings.csv.gz`, lấy từ GitHub `gtakacs/netflix_prize`.
Đây là label không chính thức, repo không có license, chưa đối chiếu với `judging.txt` chính thức. Xem mục 6.6 của báo cáo.

## Phần cứng

Thí nghiệm chạy trên RTX 4050 6GB VRAM và 16GB RAM. **Đừng chạy nhiều job lớn cùng lúc**: nên chạy lần lượt từng lệnh, nếu không dễ bị hết RAM hoặc VRAM.
Cần vài GB đĩa trống (`cache/` khoảng 1.1GB, `cache/models/` khoảng 1.4GB).

## Tái lập kết quả

Chạy đúng thứ tự: các model sau dùng output của bước trước, và `blend` đọc mọi file khớp pattern trong `preds/`.

```
python -m src.data
python -m src.mf --model baseline
python -m src.mf --model svd --factors 50 --epochs 30
python -m src.mf --model svd --factors 200 --epochs 30
python -m src.mf --model svdpp --factors 200 --epochs 30
python -m src.mf --model timesvdpp --factors 50 --epochs 30
python -m src.mf --model timesvdpp --factors 200 --epochs 30
python -m src.knn
python -m src.rbm --epochs 20
python -m src.knn --residual-from cache/models/svdpp_f200.npz --name knn_svdpp
python -m src.blend --models "baseline,knn*,svd*,timesvdpp*,rbm*" --name blend_replica
python -m src.new_bpmf --iters 80
python -m src.new_ae --epochs 30
python -m src.new_flip --epochs 30
python -m src.blend --models "*" --name blend_challenger
```

Mỗi model ghi `preds/<name>.npy` và `preds/<name>.json` (có `rmse_A`, `rmse_B`). Con số báo cáo là `rmse_B`.
Nếu `preds/` có thêm file từ thí nghiệm khác, `--models "*"` sẽ blend cả chúng và kết quả sẽ khác.

### Flag của `src.mf`

- `--freg`: regularization của các factor p, q, y (mặc định lấy từ bảng trong code: 0.015).
- `--lr-mult`: nhân mọi learning rate (mặc định 1.0).
- `--decay`: hệ số giảm learning rate mỗi epoch (mặc định 0.9).

## Lần chạy 2: quiz/test

Lần chạy 2 cần output của lần chạy 1 cho mọi predictor trong `MODELS` của `src/final.py`.
Ngoài các lệnh ở trên, cần thêm các bản đã tune (chạy sau hai lệnh blend, để `--models "*"` không gộp chúng vào):

```
python -m src.mf --model svdpp --factors 200 --epochs 40 --freg 0.008 --name c_svdpp_f200_r008
python -m src.mf --model timesvdpp --factors 200 --epochs 40 --freg 0.008 --name c_timesvdpp_f200_r008
python -m src.rbm --hidden 200 --epochs 20 --name c_rbm_h200
python -m src.new_bpmf --factors 200 --iters 80 --name new_bpmf_f200
python -m src.new_ae --epochs 30 --dropout 0.5 --name new_ae_d50
```

Sau đó train lại với probe nằm trong train (PowerShell). Trong chế độ này số epoch/iteration được đọc từ `preds/<name>.json` của lần chạy 1, prediction ghi vào `preds_full/`:

```powershell
$env:REC_CACHE="cache_full"
python -m src.data
python -m src.mf --model baseline
python -m src.mf --model svd --factors 50
python -m src.mf --model svd --factors 200
python -m src.mf --model svdpp --factors 200
python -m src.mf --model timesvdpp --factors 50
python -m src.mf --model timesvdpp --factors 200
python -m src.mf --model svdpp --factors 200 --freg 0.008 --name c_svdpp_f200_r008
python -m src.mf --model timesvdpp --factors 200 --freg 0.008 --name c_timesvdpp_f200_r008
python -m src.knn
python -m src.knn --residual-from cache_full/models/svdpp_f200.npz --name knn_svdpp
python -m src.rbm
python -m src.rbm --hidden 200 --name c_rbm_h200
python -m src.new_bpmf
python -m src.new_bpmf --factors 200 --name new_bpmf_f200
python -m src.new_ae
python -m src.new_ae --dropout 0.5 --name new_ae_d50
Remove-Item Env:REC_CACHE
python -m src.final
```

`src.final` phải chạy khi `REC_CACHE` đã được xoá. Nó fit blend trên prediction probe của lần chạy 1, áp lên prediction qualifying, rồi mới đọc label để tính điểm, và ghi `preds_full/final.json`.

## Thời gian chạy (ước lượng thô)

Tính từ thời gian mỗi epoch ghi trong `preds/*.json` trên máy nói trên; `mf` và `new_flip` có early stopping nên có thể dừng sớm hơn.

| Lệnh | Thời gian |
|---|---|
| `mf --model baseline` | dưới 1 phút |
| `mf` svd f50 / f200 | tối đa khoảng 3 / 13 phút |
| `mf` svdpp f200 | tối đa khoảng 28 phút |
| `mf` timesvdpp f50 / f200 | tối đa khoảng 10 / 30 phút |
| `knn` (mỗi lần) | vài phút (riêng similarity khoảng 2 phút) |
| `new_bpmf --iters 80` | khoảng 12 phút |
| `new_flip` | khoảng 12 phút |
| `data`, `rbm`, `new_ae`, `blend` | không ghi lại thời gian |

## Top-N demo

```
python -m src.recommend --model cache/models/svdpp_f200.npz --user 6 --n 10
```

`--user` là CustomerID gốc của Netflix. Output gồm các phim user chấm cao nhất và top-N phim chưa xem theo predicted rating.
Nên dùng model `svd` hoặc `svdpp`: file `.npz` không lưu các thành phần thời gian của `timesvdpp`, và `baseline` không lưu `.npz`.

## Tests

```
python -m pytest tests -q
```

Test dùng dữ liệu giả nhỏ, không cần dataset thật.
Muốn thử pipeline trên mẫu nhỏ: `python -m src.data --sample 5000` tạo `cache_sample/`; đặt biến môi trường `REC_CACHE=cache_sample` cho các lệnh sau (prediction ghi vào `preds_sample/`).

## Lưu ý về kết quả

`rmse_B` của lần chạy 1 đo trên một nửa probe set, **không so sánh được** với RMSE trên test set của Netflix Prize.
Lần chạy 2 (label không chính thức): blend tất cả predictor với GBDT đạt test RMSE 0.87398 (quiz 0.87476), **không** đánh bại 0.8567 của đội thắng 2009. Bảng đầy đủ ở mục 6.6 và giới hạn ở mục 7 của báo cáo.
