# Báo cáo: hiểu recommender system qua Netflix Prize

Tài liệu này dành cho người muốn hiểu recommender system hoạt động thế nào. Mọi mô tả về method đều theo đúng code trong `src/`.
Cách chạy xem [README.md](../README.md). Slide bài giảng nằm ở thư mục gốc (`Slide bài giảng recommender-systems.pdf`).

## 1. Kiến thức nền

Recommender system dự đoán và đề xuất các item (phim, sản phẩm, bài báo) phù hợp với từng user.
Dữ liệu cơ bản là một ma trận user x item, trong đó phần lớn ô còn trống.

### 1.1. Rating prediction và ranking

- **Rating prediction**: dự đoán giá trị của ô trống, ví dụ user u sẽ chấm phim i mấy sao. Còn gọi là matrix completion.
- **Ranking (top-N)**: chỉ cần thứ tự, tức là N item nào nên đưa cho user. Giá trị tuyệt đối của điểm số không quan trọng.

Netflix Prize là bài toán rating prediction, đo bằng RMSE:

    RMSE = sqrt( (1/n) * Σ (r_ui - r̂_ui)² )

RMSE phạt nặng các lỗi lớn. RMSE thấp không tự động có nghĩa là top-N tốt.
Project này tối ưu RMSE; `src/recommend.py` chỉ xếp hạng theo predicted rating để demo và không đo chất lượng ranking.

### 1.2. CF, content-based, hybrid

| Cách tiếp cận | Dựa vào | Điểm yếu chính |
|---|---|---|
| Collaborative filtering (CF) | Rating và hành vi của nhiều user | Cold start: user hoặc item mới chưa có rating |
| Content-based | Thuộc tính item và lịch sử của chính user | Cần thuộc tính tốt, gợi ý dễ quanh quẩn |
| Hybrid / ensemble | Kết hợp nhiều nguồn hoặc nhiều model | Phức tạp hơn |

Slide còn nêu knowledge-based (gợi ý theo yêu cầu và ràng buộc user đưa ra), và các mục tiêu ngoài độ chính xác: novelty, serendipity, diversity, long-tail, fairness.

Toàn bộ model ở đây là **CF**. Metadata phim (tên, năm) chỉ dùng để in kết quả. "Hybrid" trong project là ensemble của nhiều model CF.

- **Explicit feedback**: rating 1 đến 5 sao.
- **Implicit feedback**: chỉ biết user *đã chọn* phim nào để xem hoặc chấm. Bản thân việc chọn đã mang thông tin về sở thích.

## 2. Netflix Prize

- Bắt đầu năm 2006. Giải thưởng lớn 1 triệu USD cho đội cải thiện RMSE ít nhất 10% so với Cinematch, hệ thống của Netflix.
- Cinematch: RMSE 0.9514 trên quiz set, 0.9525 trên test set.
- Năm 2009, **BellKor's Pragmatic Chaos** thắng với test RMSE **0.8567** (cải thiện 10.06%).

Dữ liệu: 100,480,507 rating, 480,189 user, 17,770 phim, từ 10/1998 đến 12/2005. Mỗi rating có user id, movie id, số sao và ngày.

Protocol của cuộc thi:

1. **Training set**: các rating công khai.
2. **Probe set** (1,408,395 cặp): nằm trong training data, được công bố để các đội tự đánh giá. Phân bố giống qualifying.
3. **Qualifying set** (2,817,131 cặp): chỉ cho user, phim, ngày; rating bị giấu. Gồm hai nửa:
   - **quiz**: điểm hiện trên leaderboard;
   - **test**: quyết định người thắng. Các đội không biết cặp nào thuộc nửa nào.

Ý nghĩa của thiết kế này: tối ưu theo leaderboard (quiz) không bảo đảm thắng trên test.

## 3. Cách chia dữ liệu trong project

Code: `src/data.py`, `src/common.py`.

| Tập | Số rating | Dùng để |
|---|---|---|
| train = toàn bộ rating trừ probe | 99,072,112 | Train các model |
| probe nửa A (ngẫu nhiên, seed 0) | khoảng 704 nghìn | Early stopping, fit blend |
| probe nửa B (phần còn lại) | khoảng 704 nghìn | **Chỉ để báo cáo** (`rmse_B`) |

`probe_mask_A()` trong `common.py` tạo nửa A. Đây là cách chia của **lần chạy 1**: trừ mục 6.6 (lần chạy 2, đo trên quiz/test), mọi con số trong báo cáo này đo trên probe, và nếu không ghi `rmse_A` thì là `rmse_B`.

Nói cho chính xác: số trên nửa B có hiển thị trong quá trình làm (mỗi file `preds/*.json` đều ghi), nhưng không hyperparameter nào được chọn dựa vào chúng. Ngoại lệ: flipped SVD++ (`new_flip`) bị bỏ khỏi lần chạy chấm test vì ablation trên nửa B cho thấy nó gần như không đóng góp. Số test không bị ảnh hưởng, vì nhãn test không tham gia quyết định này.

Các cặp (user, phim) của probe và qualifying được dùng làm **implicit feedback không kèm rating** (mảng `imp_ptr`, `imp_m`).
Ta biết user đã chấm phim đó, không biết chấm mấy sao. Đây là thông tin mà đề thi cung cấp công khai.

`data.py` đọc file text bằng numba, lưu `.npy` vào `cache/`, sắp train theo user rồi theo ngày để các bước sau truy cập nhanh.

## 4. Các method

Ký hiệu: r_ui là rating, r̂_ui là dự đoán, μ là trung bình toàn cục, u là user, i là phim.
Mọi dự đoán được clip về đoạn [1, 5] khi lưu.

### 4.1. Baseline (bias model)

**Trực giác.** Có user chấm rộng tay, có phim được khen chung. Tách các xu hướng này ra trước, phần còn lại mới là "sở thích riêng".

    r̂_ui = μ + b_u + b_i

Học b_u, b_i bằng SGD có regularization: với sai số e = r - r̂, cập nhật b_u ← b_u + γ(e - λ b_u).

**Code.** `src/mf.py`, `--model baseline` (số factor bằng 0).
`knn.py` và `new_ae.py` dùng một baseline khác, tính trực tiếp bằng trung bình có shrinkage (λ_item = 25, λ_user = 10).

**Kết quả.** 0.98146.

### 4.2. SVD (matrix factorization)

**Trực giác.** Mỗi phim được mô tả bằng một vector ẩn q_i, mỗi user bằng vector p_u cùng số chiều.
Các chiều có thể ứng với "mức độ hành động", "dành cho trẻ em", nhưng model tự học, không ai gán tên.

    r̂_ui = μ + b_u + b_i + q_i · p_u

Đây không phải SVD theo nghĩa đại số tuyến tính: ma trận thiếu quá nhiều ô, nên chỉ fit trên các ô đã biết bằng SGD:

    q_i ← q_i + γ(e p_u - λ q_i)
    p_u ← p_u + γ(e q_i - λ p_u)

**Code.** `src/mf.py`, hàm `_epoch`. γ = 0.007, giảm 0.9 lần mỗi epoch; λ = 0.015 cho factor, 0.005 cho bias.
Dừng khi `rmse_A` không cải thiện 2 epoch liên tiếp, và giữ kết quả của epoch tốt nhất.

**Kết quả.** f50: 0.91527. f200: 0.91437. Tăng factor gấp 4 chỉ cải thiện rất ít.

### 4.3. SVD++

**Trực giác.** Thêm implicit feedback: *tập phim user đã chấm* cho biết gu của họ, kể cả khi chưa biết số sao.
Điều này đặc biệt có ích cho user có ít rating nhưng nhiều cặp trong probe/qualifying.

    r̂_ui = μ + b_u + b_i + q_i · ( p_u + |N(u)|^(-1/2) Σ_{j∈N(u)} y_j )

N(u) gồm phim đã chấm trong train cùng phim trong probe/qualifying. Mỗi phim j có thêm vector y_j.

**Code.** `src/mf.py`, `--model svdpp`. Cập nhật mọi y_j sau từng rating sẽ rất chậm, nên code giữ tổng `sumy`, cộng dồn gradient vào `acc`, rồi cập nhật y_j một lần sau khi xử lý xong user.

**Kết quả.** f200: 0.91015, tốt hơn SVD f200 (0.91437).

### 4.4. timeSVD++

**Trực giác.** Sở thích và cách chấm điểm thay đổi theo thời gian: một phim có thể được đánh giá khác đi sau vài năm, một user có thể khó tính dần, hoặc hôm đó tâm trạng tốt.

    r̂_ui(t) = μ + b_u + α_u dev_u(t) + b_u,t
              + (b_i + b_i,bin(t)) (c_u + c_u,t)
              + q_i · (p_u + α^p_u dev_u(t) + implicit term)

    dev_u(t) = sign(t - t_u) |t - t_u|^0.4       (t_u: ngày chấm trung bình của user)

- b_i,bin(t): bias của phim theo 30 khoảng thời gian;
- b_u,t: bias riêng của user trong đúng một ngày;
- c_u, c_u,t: hệ số co giãn item bias theo user;
- α_u, α^p_u: xu hướng trôi dần của bias và factor.

**Code.** `src/mf.py`, `--model timesvdpp`; bộ learning rate `LR_T`, `REG_T`. Đây là bản rút gọn: không phải mọi thành phần trong paper đều có.

**Kết quả.** f50: 0.90609. f200: 0.90536. Đây là model đơn tốt nhất trong nhóm cổ điển. Riêng yếu tố thời gian đã hơn việc tăng số factor.

### 4.5. Item-item kNN

**Trực giác.** Muốn đoán điểm cho phim i, hãy xem user đã chấm thế nào các phim *giống* i.

Làm việc trên **residual** e_ui = r_ui - baseline_ui, để độ giống không bị chi phối bởi việc phim hay hoặc dở.

    ρ_ij = Σ e_ui e_uj / sqrt( Σ e_ui² · Σ e_uj² )    (tổng trên các user chấm cả i và j)
    s_ij = ρ_ij · n_ij / (n_ij + 100)                 (shrinkage: ít user chung thì ít tin)

    r̂_ui = baseline_ui + Σ_j max(s_ij, 0) e_uj / Σ_j max(s_ij, 0)

Tổng cuối chạy trên K = 30 phim giống i nhất mà user đã chấm.

**Code.** `src/knn.py`: `similarity` (tính ma trận 17,770 x 17,770 trên GPU), `neighbours`.

**Kết quả.** 0.93811, kém hơn matrix factorization.

### 4.6. kNN trên residual của SVD++

**Trực giác.** SVD++ nắm cấu trúc toàn cục, kNN nắm quan hệ cục bộ giữa vài phim. Chạy kNN trên phần SVD++ chưa giải thích được thì hai thứ bổ sung nhau.

**Code.** `src/knn.py --residual-from cache/models/svdpp_f200.npz`: thay baseline_ui bằng dự đoán của SVD++.

**Kết quả.** 0.92546. Tốt hơn kNN thường nhiều (0.93811), nhưng đứng một mình vẫn kém SVD++ (0.91015); giá trị của nó, nếu có, nằm ở blend.

### 4.7. Conditional RBM

**Trực giác.** Một mạng hai lớp xác suất. Visible unit là rating của các phim user đã chấm (softmax 5 mức), hidden unit là các "đặc điểm gu" nhị phân. Mọi user dùng chung trọng số.

    P(h_f = 1) = σ( b_f + Σ_{i,k} v_ik W_ikf + Σ_i R_i D_if )
    P(v_ik = 1 | h) = softmax_k( b_ik + Σ_f h_f W_ikf )

R là vector 0/1 của mọi phim user đã chấm hoặc được hỏi (implicit feedback, phần "conditional").
Train bằng contrastive divergence CD-1: gradient ≈ thống kê trên data trừ thống kê sau một bước tái tạo.
Dự đoán là kỳ vọng Σ_k k · P(v_ik = k).

**Code.** `src/rbm.py`: 100 hidden unit, batch 500, có momentum.

**Kết quả.** 0.92142. Yếu hơn matrix factorization khi đứng một mình, nhưng mắc lỗi theo kiểu khác.

### 4.8. Challenger: Bayesian PMF

**Trực giác.** SGD cho ra *một* bộ vector và cần chọn regularization bằng tay. BPMF coi vector và cả regularization là biến ngẫu nhiên, lấy mẫu nhiều bộ từ posterior bằng Gibbs sampling, rồi **lấy trung bình dự đoán**.

    r = μ + b_u + b_i + p_u · q_i + b_i,bin(t) + b_u,t + noise(1/α)

[p_u, b_u] và [q_i, b_i] có Normal-Wishart prior; hai time bias có Gaussian prior với precision được lấy mẫu.
Mỗi iteration: lấy mẫu toàn bộ phía user, toàn bộ phía phim, các time bias, rồi noise precision α.

**Code.** `src/new_bpmf.py`: 100 factor, 80 iteration, bỏ 15 mẫu đầu (burn-in), trung bình 65 mẫu. Chạy trên GPU.

**Kết quả.** 0.89764. Model đơn tốt nhất toàn project.

### 4.9. Challenger: deep autoencoder

**Trực giác.** Mạng nơ-ron nén lịch sử của user thành một vector rồi tái tạo ra điểm cho *mọi* phim.

- Input: residual rating theo phim, nối với vector 0/1 của phim đã chấm hoặc được hỏi.
- Các lớp ẩn 512, 512, 1024, 512, 512; activation SELU; dropout 0.8 sau lớp 1024.
- Loss: MSE. Mỗi batch giấu ngẫu nhiên khoảng 50% rating khỏi input và chỉ tính loss trên phần bị giấu, để mạng không học cách chép lại input.
- **Dense re-feeding**: lấy output (đầy đủ mọi phim) làm một training example mới.

**Code.** `src/new_ae.py`, theo ý tưởng của Kuchaiev & Ginsburg (2017). Adam, giảm một nửa learning rate khi `rmse_A` không cải thiện.

**Kết quả.** 0.91183.

### 4.10. Challenger: flipped SVD++

**Trực giác.** SVD++ nói "gu của user thể hiện qua tập phim họ chấm". Lật lại: "bản chất của phim thể hiện qua tập user đã chấm nó".

    r̂_ui = μ + b_i + b_u + p_u · ( q_i + |R(i)|^(-1/2) Σ_{v∈R(i)} y_v )

R(i) là tập user đã chấm hoặc được hỏi về phim i.

**Code.** `src/new_flip.py`: dùng lại kernel SVD++ của `mf.py` với user và phim đổi chỗ, 50 factor.
Lưu ý trong code: y_v bị regularize mạnh hơn hẳn ở phim phổ biến (decay theo từng rating). Cách nới lỏng 30 lần làm training diverge, nên giữ nguyên.

**Kết quả.** 0.91385.

## 5. Blending

Mỗi model sai theo một kiểu. Kết hợp chúng thường tốt hơn model tốt nhất. Đây là bài học lớn nhất của Netflix Prize.

Code: `src/blend.py`. Label duy nhất được dùng để fit là probe nửa A; `tests/` có kiểm tra rằng đổi label nửa B không làm đổi output.

### 5.1. Ridge regression

    r̂ = w0 + Σ_m w_m · pred_m,     chọn w để giảm Σ_A (r - r̂)² + λ||w||²,   λ = 1

Đơn giản, ít overfit. Trọng số của một model có thể âm khi nó giúp khử lỗi của model khác.

### 5.2. GBDT (LightGBM)

Gradient boosted decision trees: cộng dồn nhiều cây nhỏ, cây sau sửa lỗi của cây trước.
Khác ridge, nó học được tương tác kiểu "với user ít rating thì tin model X hơn".

Feature gồm: dự đoán của các model, log(1 + số rating của user), log(1 + số rating của phim), ngày chấm, và output của ridge.
Cấu hình: learning rate 0.03, 31 leaves, min_data_in_leaf 200, early stopping 100 vòng trên 20% của nửa A.

## 6. Kết quả và phân tích

### 6.1. Model đơn

| Model | rmse_B | Nhóm |
|---|---|---|
| baseline | 0.98146 | replica |
| kNN (k=30, shrink=100) | 0.93811 | replica |
| kNN trên residual SVD++ | 0.92546 | replica |
| RBM (100 hidden) | 0.92142 | replica |
| SVD f50 | 0.91527 | replica |
| SVD f200 | 0.91437 | replica |
| SVD++ f200 | 0.91015 | replica |
| timeSVD++ f50 | 0.90609 | replica |
| timeSVD++ f200 | 0.90536 | replica |
| flipped SVD++ | 0.91385 | mới |
| autoencoder | 0.91183 | mới |
| Bayesian PMF | 0.89764 | mới |

### 6.2. Blend

| Blend | Input | ridge | GBDT |
|---|---|---|---|
| REPLICA | 9 predictor cổ điển | 0.89569 | 0.89270 |
| CHALLENGER | replica + 3 model mới | 0.88593 | **0.88393** |

Cải thiện với GBDT: 0.89270 - 0.88393 = **0.00877 RMSE (0.98%)**.

### 6.3. Đọc bảng này thế nào

- Từ baseline đến SVD: bước nhảy lớn nhất (0.981 xuống 0.915). Tương tác user-item là phần quan trọng.
- SVD, SVD++, timeSVD++: mỗi loại thông tin mới (implicit, thời gian) giúp nhiều hơn việc tăng factor.
- Blend replica (0.89270) tốt hơn model đơn tốt nhất của nó (0.90536) khoảng 0.013.
- GBDT hơn ridge ở cả hai blend (khoảng 0.002 đến 0.003).

### 6.4. Vì sao challenger thắng

Điều quan sát được: thêm 3 model mới làm blend tốt hơn ở cả ridge lẫn GBDT, trong cùng một protocol.

Ablation: thêm từng model mới vào blend replica (GBDT, probe nửa B, bộ model của lần chạy đầu, trước khi tune):

| Blend | rmse_B | Cải thiện so với classic |
|---|---|---|
| classic (replica) | 0.89270 | |
| classic + autoencoder | 0.88791 | 0.00479 |
| classic + BPMF | 0.88808 | 0.00462 |
| classic + flipped SVD++ | 0.89252 | 0.00018 |
| classic + cả ba | 0.88393 | 0.00877 |

Autoencoder và BPMF đóng góp gần bằng nhau, flipped SVD++ gần như không đóng góp. Autoencoder yếu hơn timeSVD++ khi đứng một mình (0.91183 so với 0.90536) nhưng vẫn giúp blend nhiều: model đơn mạnh hay yếu không nói hết giá trị của nó trong blend.

BPMF đơn lẻ (0.89764) vẫn kém blend replica (0.89270): ensemble nhiều model vừa phải vẫn hơn một model tốt.

### 6.5. Tuning

Sau bảng ablation, một số hyperparameter được thử lại và so trên `rmse_A`:

| Thử | rmse_A trước | rmse_A sau | Kết luận |
|---|---|---|---|
| SVD++ f200, `--freg 0.008` (mặc định 0.015) | 0.9099 | 0.9022 | tốt hơn |
| timeSVD++ f200, `--freg 0.008` | 0.9048 | 0.8970 | tốt hơn |
| BPMF 200 factor (so với 100) | 0.8968 | 0.8961 | tốt hơn một chút |
| RBM 200 hidden (so với 100) | 0.9210 | 0.9196 | tốt hơn một chút |

Không tốt hơn: `freg` 0.03 hoặc 0.04; kNN với k=80 hoặc shrink=500; autoencoder với dropout 0.5.

### 6.6. Lần chạy 2: quiz và test set

**Nguồn label.** `data/external/qual_ratings.csv.gz`, lấy từ GitHub `gtakacs/netflix_prize`. Đây là label **không chính thức**: repo không có license, và file chưa được đối chiếu với `judging.txt` chính thức. Cờ `is_test` trong file bị đảo so với README của repo đó: `is_test == 0` mới là test (1,408,789 dòng). Kiểm tra độ khớp: baseline đạt test RMSE 0.979, gần với số của baseline trên probe.

**Protocol** (`src/final.py`):

1. Lần chạy 1 (train không gồm probe): chọn số epoch và fit blend trên toàn bộ probe.
2. Lần chạy 2 (train gồm cả probe): train lại với đúng số epoch đó rồi dự đoán qualifying.
3. Label của qualifying được đọc sau cùng, chỉ để tính điểm.

Lưu ý: trước lần này ta chưa thấy kết quả nào trên test. Lần chạy được thực hiện **một lần**, sau khi mọi lựa chọn đã chốt.

Blend "classic" gồm mọi predictor không có tiền tố `new_` (kể cả các bản đã tune `c_*`). Blend "all" gồm cả 16 predictor. `new_flip` không nằm trong danh sách `MODELS` của `final.py`.

| Predictor | quiz | test |
|---|---|---|
| baseline | 0.97984 | 0.97907 |
| svd_f50 | 0.91115 | 0.91055 |
| svd_f200 | 0.91023 | 0.90964 |
| svdpp_f200 | 0.90578 | 0.90527 |
| timesvdpp_f50 | 0.90017 | 0.89948 |
| timesvdpp_f200 | 0.89941 | 0.89873 |
| c_svdpp_f200_r008 | 0.89769 | 0.89727 |
| c_timesvdpp_f200_r008 | 0.89102 | 0.89052 |
| knn_k30_s100 | 0.93001 | 0.92858 |
| knn_svdpp | 0.91610 | 0.91550 |
| rbm_h100 | 0.91817 | 0.91723 |
| c_rbm_h200 | 0.91584 | 0.91477 |
| new_bpmf | 0.89007 | 0.88937 |
| new_bpmf_f200 | 0.88932 | 0.88853 |
| new_ae | 0.90916 | 0.90876 |
| new_ae_d50 | 0.90968 | 0.90946 |
| blend classic, ridge | 0.88467 | 0.88392 |
| blend classic, GBDT | 0.88200 | 0.88113 |
| blend all, ridge | 0.87676 | 0.87602 |
| **blend all, GBDT** | **0.87476** | **0.87398** |

So với các mốc trên test set:

| Mốc | test RMSE | Cải thiện so với Cinematch |
|---|---|---|
| Cinematch | 0.9525 | |
| Blend all GBDT của ta | 0.87398 | 8.24% |
| Progress Prize 2007 (số theo trí nhớ, chưa kiểm tra lại) | 0.8723 | 8.43% |
| BellKor's Pragmatic Chaos 2009 | 0.8567 | 10.06% |

**Không đánh bại đội thắng** (còn cách 0.0173), và cũng chưa đạt mốc Progress Prize 2007.

## 7. Giới hạn

- **Replica là bản thu nhỏ**: 9 predictor và một blend, không phải hàng trăm predictor như đội thắng.
- **0.88393 không so sánh được với 0.8567** vì đo trên probe nửa B. Số so được là test RMSE 0.87398 ở mục 6.6, và nó vẫn kém 0.8567. **Project này không đánh bại đội thắng 2009.**
- **Label quiz/test không chính thức** (mục 6.6), nên các số ở đó chỉ đáng tin ở mức nguồn label đáng tin.
- **Hyperparameter ban đầu đặt theo trí nhớ về các paper**; chỉ một phần nhỏ được tune lại (mục 6.5).
- **Chiến thắng không đến từ deep learning mới hơn**: BPMF là method từ năm 2008.
- Chỉ chạy một seed cho mỗi model và một cách chia A/B; không có khoảng tin cậy.
- Nửa A được dùng cho cả early stopping lẫn fit blend. Nửa B không tham gia việc fit nào, nhưng số của nó đã hiển thị trong lúc làm (mục 3).
- Chỉ đo RMSE. Chất lượng top-N, diversity, cold start không được đánh giá.
- `recommend.py` chỉ dùng μ, bias và p · q, nên không phản ánh các thành phần thời gian.

## 8. Bài tập và hướng tiếp theo

1. Tạo mẫu nhỏ (`python -m src.data --sample 5000`, đặt `REC_CACHE=cache_sample`), đổi số factor và λ, quan sát overfit qua `rmse_A`.
2. Ablation ngược: từ blend đầy đủ, bỏ từng model một (`--models` liệt kê tên), dùng `--name` khác nhau. So với bảng ở mục 6.4.
3. Trong `timeSVD++`, tắt từng thành phần thời gian. Thành phần nào đáng giá nhất?
4. Xem trọng số ridge (cần thêm một dòng in `w` trong bản sao của `blend.py`). Model nào có trọng số âm?
5. Thêm metric ranking (precision@N, NDCG) và so với thứ tự theo RMSE.
6. Thử content-based đơn giản với năm phát hành trong `movie_titles.csv`, rồi đưa vào blend.
7. Tune hyperparameter trên nửa A một cách có hệ thống, giữ nguyên nguyên tắc không chọn theo nửa B.

## Tài liệu đọc thêm

- Koren, "Factorization Meets the Neighborhood" (KDD 2008): SVD++.
- Koren, "Collaborative Filtering with Temporal Dynamics" (KDD 2009): timeSVD++.
- Salakhutdinov, Mnih, Hinton, "Restricted Boltzmann Machines for Collaborative Filtering" (ICML 2007).
- Salakhutdinov & Mnih, "Bayesian Probabilistic Matrix Factorization using MCMC" (ICML 2008).
- Kuchaiev & Ginsburg, "Training Deep AutoEncoders for Collaborative Filtering" (2017).
