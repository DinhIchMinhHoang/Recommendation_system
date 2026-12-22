# Dataset

Dữ liệu không được đưa lên repo. Tự tải về theo hướng dẫn dưới đây.

## 1. Netflix Prize data (bắt buộc)

**Nguồn:** Kaggle, [netflix-inc/netflix-prize-data](https://www.kaggle.com/datasets/netflix-inc/netflix-prize-data). Dữ liệu gốc do Netflix công bố cho cuộc thi [Netflix Prize](http://www.netflixprize.com) (2006–2009).

Tải bằng nút **Download** trên trang Kaggle (cần đăng nhập), hoặc bằng Kaggle CLI (cần cài `kaggle` và có API token), chạy từ thư mục gốc của project:

```
kaggle datasets download -d netflix-inc/netflix-prize-data -p data --unzip
```

Sau khi giải nén, `data/` cần có:

| File | Kích thước (byte) | Nội dung |
|---|---|---|
| `combined_data_1.txt` | 495032008 | rating training (phần 1) |
| `combined_data_2.txt` | 555207357 | rating training (phần 2) |
| `combined_data_3.txt` | 465157779 | rating training (phần 3) |
| `combined_data_4.txt` | 552537802 | rating training (phần 4) |
| `probe.txt` | 10782692 | cặp phim–user của probe set |
| `qualifying.txt` | 52452386 | cặp cần dự đoán, không có rating |
| `movie_titles.csv` | 577547 | id, năm phát hành, tên phim |
| `README` | 5916 | mô tả định dạng và điều khoản của Netflix |

Gồm 100.480.507 rating (1–5 sao) của 480.189 user cho 17.770 phim, thu thập từ 10/1998 đến 12/2005.

**Điều khoản** (theo file `README` của Netflix): chỉ dùng cho nghiên cứu; không được phân phối lại khi chưa được phép; không dùng cho mục đích thương mại khi chưa được phép; không được ngụ ý Netflix bảo trợ; phải ghi nhận việc dùng dataset trong công bố.

## 2. Label quiz/test (chỉ cần cho lần chạy 2)

**Nguồn:** GitHub [gtakacs/netflix_prize](https://github.com/gtakacs/netflix_prize). Đặt file tại `data/external/qual_ratings.csv.gz` (1579643 byte).

Đây là label **không chính thức**: repo không có license và file chưa được đối chiếu với `judging.txt` chính thức của Netflix. Các số RMSE quiz/test tính từ file này chỉ đáng tin ở mức độ đó.

## 3. Tạo cache

```
python -m src.data
```

Lệnh này đọc `data/` và ghi các mảng `.npy` vào `cache/`. Chạy thử trên mẫu nhỏ: `python -m src.data --sample 5000`. Các bước huấn luyện xem [README.md](../README.md).
