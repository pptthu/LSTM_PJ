<!--
Báo cáo cuối kỳ (tiếng Việt). Bản gốc; bản tiếng Anh dịch từ file này.
Mọi con số lấy từ experiments/results/ (lần chạy 2, max_len = 400), có ghi nguồn ngay dưới bảng/đoạn.
MSSV để trống trong repo (public); chỉ điền vào bản PDF khi xuất.
Created: 2026-11-29T00:30:00+07:00
Last Updated: 2026-11-29T02:00:00+07:00
-->

<div class="cover" markdown="1">

**TRƯỜNG ĐẠI HỌC GIAO THÔNG VẬN TẢI TP. HỒ CHÍ MINH**<br>
**VIỆN CÔNG NGHỆ THÔNG TIN, ĐIỆN, ĐIỆN TỬ**

**MÔN HỌC: HỌC SÂU (DEEP LEARNING)**

**BÁO CÁO ĐỒ ÁN CUỐI KỲ**

# PHÂN LOẠI CẢM XÚC REVIEW PHIM IMDb BẰNG LSTM

Embedding + LSTM + Linear, mở rộng GRU, BiLSTM và GloVe, so sánh với baseline TF-IDF + Logistic Regression

**Đề tài số 3 (nhóm chủ đề LLMs) — NHÓM 1**

**Giảng viên hướng dẫn: TS. Nguyễn Thị Khánh Tiên**

| STT | Họ và tên | MSSV | Ngành | Đóng góp |
| :---: | :--- | :---: | :--- | :---: |
| 1 | Phạm Phương Thanh Thư | [điền khi xuất PDF] | Data Science & AI | 100% |
| 2 | Nguyễn Khánh Toàn | [điền khi xuất PDF] | Data Science & AI | 100% |
| 3 | Ngô Hồng Phúc | [điền khi xuất PDF] | Smart Logistics | 88% |
| 4 | Phạm Thị Muội | [điền khi xuất PDF] | Data Science & AI | 93% |
| 5 | Nguyễn Thái Bảo | [điền khi xuất PDF] | Data Science & AI | 97% |
| 6 | Nguyễn Bảo Đại | [điền khi xuất PDF] | Data Science & AI | 100% |

TP. Hồ Chí Minh, tháng 11 năm 2026

</div>

---

## Mục lục

- [Tóm tắt](#tóm-tắt)
- [1. Báo cáo vấn đề và phạm vi](#1-báo-cáo-vấn-đề-và-phạm-vi)
- [2. Dữ liệu mẫu và mô tả](#2-dữ-liệu-mẫu-và-mô-tả)
- [3. Mã nguồn](#3-mã-nguồn)
- [4. Hướng dẫn cài đặt và chạy](#4-hướng-dẫn-cài-đặt-và-chạy)
- [5. Demo](#5-demo)
- [6. Kết quả so sánh với baseline](#6-kết-quả-so-sánh-với-baseline)
- [7. Phân tích lỗi và giới hạn](#7-phân-tích-lỗi-và-giới-hạn)
- [Kết luận](#kết-luận)
- [Tài liệu tham khảo](#tài-liệu-tham-khảo)
- [Phụ lục](#phụ-lục)

Báo cáo đi theo đúng 7 mục "Báo cáo nên có" của môn học. Mọi con số đều có file nguồn trong thư mục `experiments/results/` của repo <https://github.com/pptthu/LSTM_PJ>.

---

## Tóm tắt

Nhóm xây dựng mô hình đọc một review phim tiếng Anh và đoán review đó khen (positive) hay chê (negative). Mô hình chính theo đề là **Embedding + LSTM + Linear**. Nhóm mở rộng thêm GRU, BiLSTM, BiLSTM + GloVe (đóng băng và fine-tune) và BiLSTM + attention, rồi so với hai baseline: đoán theo lớp nhiều nhất và **TF-IDF + Logistic Regression**.

| Hạng mục | Nội dung |
| :--- | :--- |
| Bài toán | Phân loại nhị phân cảm xúc review phim IMDb |
| Dữ liệu | IMDb (Maas et al., 2011): train 22.304, validation 2.473 (chia theo phim, đã loại trùng), test 25.000 giữ nguyên |
| Mô hình | 2 baseline + 6 mô hình RNN, mỗi mô hình RNN chạy 3 seed (42, 123, 2025) |
| Cách đánh giá | Chọn mô hình và checkpoint chỉ trên validation; mỗi checkpoint chạy test đúng một lần; báo mean ± std của 3 seed |
| Kết quả chính | LSTM 86,48 ± 0,32%; GRU (chọn theo val) **88,16 ± 0,18%**; TF-IDF + LR **89,94%** |
| So với baseline | TF-IDF + LR hơn GRU 1,8 điểm, có ý nghĩa thống kê (McNemar, p < 0,001) |
| Điểm yếu chính | Review dài trên 600 token (80,8%), review khen chê lẫn lộn, điểm sát ngưỡng 4 và 7 (78,9%) |
| Mục tiêu đăng ký | Đạt cả 6 mục tiêu M1–M6 |

Kết quả quan trọng nhất của đồ án không chỉ là một con số accuracy. Nhóm có ba phát hiện chính:

1. Độ dài cắt `max_len` ảnh hưởng lớn hơn việc đổi kiến trúc: tăng từ 250 lên 400 token làm mọi mô hình tăng 1,6–2,2 điểm.
2. Trên IMDb, một baseline cổ điển đọc toàn bộ review vẫn thắng các mô hình RNN học từ đầu.
3. Mô hình sai nhiều nhất ở những review cần hiểu cấu trúc câu: đổi ý sau "but", phủ định, mỉa mai.

---

## 1. Báo cáo vấn đề và phạm vi

### 1.1 Tên đề tài và hướng chính

- **Tên đề tài:** Phân loại cảm xúc (tích cực / tiêu cực) cho review phim tiếng Anh trên IMDb bằng mạng hồi quy LSTM, so sánh với GRU, BiLSTM và embedding GloVe.
- **Loại bài toán:** Classification nhị phân.
- **Hướng chính:** AI dự đoán. Mô hình học sâu dự đoán nhãn cảm xúc của một đoạn văn bản.

### 1.2 Người sử dụng và vấn đề

- **Người sử dụng:** nền tảng review phim, hãng phim và bộ phận marketing muốn theo dõi phản hồi của khán giả; sinh viên học NLP cần một pipeline mẫu chạy lại được.
- **Khó khăn hiện tại:**
  - Lượng review rất lớn, đọc và gán nhãn bằng tay không kịp.
  - Review dài: trên tập train, trung bình 231,8 từ, trung vị 173 từ. Câu kết luận thường nằm ở cuối.
  - Phủ định làm đổi nghĩa ("not bad"). Người viết còn mỉa mai, hoặc khen trước rồi chê ở cuối. Đếm từ khoá tích cực / tiêu cực sẽ đoán sai những trường hợp này.
  - Nhiều mô hình chỉ báo một con số accuracy, không cho biết mô hình sai ở loại câu nào và vì sao sai.

Nguồn số độ dài: `experiments/results/eda/eda_summary.csv`.

### 1.3 Mục tiêu

Chỉ tiêu được đặt **trước khi chạy** trong bản đăng ký đề tài (`docs/PURPOSE.md` §4). Cột "Kết quả" là số thật sau khi chạy (chi tiết ở mục 6.6).

| # | Đầu ra | Chỉ tiêu | Kết quả | Đạt |
| :--- | :--- | :--- | :--- | :---: |
| M1 | Mô hình bắt buộc Embedding + LSTM + Linear | Test accuracy ≥ 85% | 86,48 ± 0,32% | ✅ |
| M2 | Biến thể GRU, BiLSTM, BiLSTM + GloVe | Mô hình tốt nhất: test accuracy ≥ 88%, macro-F1 ≥ 0,88 | GRU 88,16%, macro-F1 0,8816 | ✅ |
| M3 | So sánh với TF-IDF + LR | Bảng so sánh công bằng, báo trung thực kể cả khi baseline thắng | Có; baseline thắng, kiểm định McNemar | ✅ |
| M4 | Phân tích lỗi theo nhóm tình huống | Số liệu từng nhóm, mỗi nhóm ≥ 10 ví dụ sai có giải thích | 7 nhóm × 10 ví dụ, thêm 50 lỗi gán tay | ✅ |
| M5 | Demo nhập review → nhãn + xác suất + từ ảnh hưởng | Chạy trên CPU, < 1 giây/review | Trung vị 60 ms, chậm nhất 199 ms | ✅ |
| M6 | Tái lập kết quả | 3 seed, mean ± std; chạy lại theo README lệch ≤ 1% | Clone sạch, chạy lại ra đúng số (lệch 0,00 điểm) | ✅ |

### 1.4 Phạm vi

| Loại | Nội dung |
| :--- | :--- |
| **Bắt buộc (theo đề)** | Tiền xử lý (làm sạch HTML, tách từ, vocab từ train, cắt/đệm); Embedding + LSTM + Linear bằng PyTorch; đánh giá; demo; README |
| **Mở rộng (theo đề)** | GRU; BiLSTM; BiLSTM + GloVe (đóng băng và fine-tune) |
| **Nhóm tự thêm** | Baseline TF-IDF + LR và majority; BiLSTM + attention pooling; thí nghiệm `max_len` và cách cắt; phân tích lỗi theo 7 nhóm tình huống; giải thích mô hình bằng occlusion; đối chiếu với DistilBERT của Lab 3 (không train lại) |
| **Để sau** | Đánh giá chéo trên Rotten Tomatoes |
| **Ngoài phạm vi** | Phân loại nhiều mức (1–10 sao), review trung tính, văn bản tiếng Việt, triển khai production |

---

## 2. Dữ liệu mẫu và mô tả

### 2.1 Nguồn, trường dữ liệu, quyền sử dụng

- **Nguồn:** Large Movie Review Dataset v1.0 (Maas et al., ACL 2011), <https://ai.stanford.edu/~amaas/data/sentiment/>, file `aclImdb_v1.tar.gz` (khoảng 84 MB).
- **Quy mô gốc:** 50.000 review có nhãn, gồm 25.000 train và 25.000 test. Mỗi tập cân bằng 12.500 positive / 12.500 negative. Mỗi phim có tối đa 30 review. Tác giả đã tách để phim ở train và test không trùng nhau. Có thêm 50.000 review không nhãn, nhóm không dùng.
- **Trường dữ liệu nhóm dùng:**

| Trường | Ý nghĩa | Dùng để |
| :--- | :--- | :--- |
| `text` | Nội dung review tiếng Anh, còn thẻ `<br />` | Đầu vào (sau khi làm sạch) |
| `label` | 0 = negative (điểm ≤ 4), 1 = positive (điểm ≥ 7). Không có review điểm 5–6 | Nhãn |
| `rating` | Điểm 1–10, lấy từ tên file `id_rating.txt` | Chỉ để phân tích lỗi, không đưa vào mô hình |
| `movie_id` | Mã phim `tt...`, lấy từ `urls_*.txt` | Chia dữ liệu theo phim, kiểm tra rò rỉ |

- **Quyền sử dụng:** bộ dữ liệu công khai cho nghiên cứu, trích dẫn bài báo gốc. Repo không phát tán lại toàn bộ dữ liệu, chỉ đưa kèm dữ liệu mẫu (mục 2.5).
- **Embedding học sẵn:** GloVe 6B 100d (Pennington et al., 2014), giấy phép ODC-PDDL.
- **Phương án thay thế:** bản Hugging Face `stanfordnlp/imdb` (cùng nội dung nhưng không có mã phim, nên không chia theo phim được).

### 2.2 Chia dữ liệu

| Split | Lấy từ | Trước khi loại trùng | Sau khi loại trùng | % positive | Số phim | Dùng cho |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| train | train gốc | 22.499 | **22.304** | 50,25% | 3.081 | Huấn luyện; xây vocab, fit TF-IDF |
| val | train gốc | 2.501 | **2.473** | 49,94% | 343 | Chọn epoch, siêu tham số, mô hình |
| test | test gốc | 25.000 | **25.000** | 50,00% | 3.581 | Chỉ chạy một lần ở cuối |

- **Chia theo phim:** validation lấy từ train gốc bằng `StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)`, fold 0, nhóm theo mã phim. Nhờ vậy review của cùng một phim không nằm ở cả train và val. Nhóm dùng lại file chia của Lab 3 (`data/splits/train_val_split.json`), nên train/val giống hệt Lab 3 và so được trực tiếp với số DistilBERT của Lab 3.
- **Ba seed (42, 123, 2025) chỉ đổi khởi tạo mô hình**, không đổi cách chia dữ liệu.

### 2.3 Vấn đề của bộ dữ liệu và cách xử lý

Nhóm băm (SHA-1) văn bản đã làm sạch để tìm review trùng nội dung, rồi xử lý theo quy tắc chốt trước:

| Vấn đề | Số lượng | Xử lý |
| :--- | ---: | :--- |
| Review trùng trong train/val | 98 (87 ở train, 11 ở val) | Giữ 1 bản |
| Review train/val trùng với test | 123 (106 ở train, 17 ở val) | Bỏ bản ở train/val, giữ test nguyên vẹn |
| Phim có review ở cả train và test (`tt0406816`) | 2 review train, 23 review test | Bỏ 2 review train |
| **Tổng số bỏ khỏi train/val** | **223** | |
| Review trùng ngay trong test | 201 bản thừa (394 review nằm trong nhóm trùng) | Giữ nguyên để test vẫn là 25.000 review gốc; chỉ ghi nhận |
| Nhóm trùng nội dung nhưng khác nhãn | 0 | — |
| `label` không khớp `rating`, văn bản rỗng | 0 | — |
| Review gốc có thẻ `<br />` | 58,7% số review | Bỏ khi làm sạch |

Sau khi xử lý, code tự kiểm (và dừng nếu sai): 0 nội dung chung giữa train/val và test, 0 mã phim chung giữa ba tập.

Nguồn: `experiments/results/data_prep/prepare_stats.json`, `experiments/results/eda/eda_quality_issues.csv`.

### 2.4 Thống kê mô tả (EDA)

EDA chạy trên dữ liệu **đã loại trùng**, thống kê riêng từng tập đã chia. Hình dùng cột và histogram, không dùng biểu đồ tròn.

**Độ dài review (đếm theo từ, sau khi làm sạch):**

| Split | Trung bình | Trung vị | P90 | P95 | Dài nhất | > 200 từ | > 400 từ | > 600 từ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 231,8 | 173 | 455 | 593 | 2.459 | 40,8% | 13,2% | 4,8% |
| val | 231,3 | 173 | 448 | 589 | 1.832 | 41,7% | 12,6% | 4,8% |
| test | 226,3 | 170 | 439 | 576 | 2.235 | 39,8% | 12,3% | 4,4% |

![Phân bố độ dài review](../../experiments/plots/eda/eda_length_hist.png)

*Hình 2.1. Phân bố độ dài review theo từng tập.* Phân bố lệch phải, có đuôi dài. Nghĩa là phải chọn `max_len` cẩn thận: cắt ngắn quá sẽ mất câu kết luận ở cuối review (mục 6.3).

**Phân bố điểm:** hai đầu thang điểm chiếm ưu thế. Trên train, điểm 1 có 4.502 review và điểm 10 có 4.236 review; điểm 4 và 7 (sát ngưỡng) lần lượt có 2.410 và 2.258 review.

**Phủ định:** 89,5% review train có ít nhất một dấu hiệu phủ định (`not`, `no`, `never`, `n't`…). Tỷ lệ này là 93,6% ở lớp negative và 85,4% ở lớp positive. Vì phủ định có mặt ở gần như mọi review, mô hình không thể chỉ dựa vào sự có mặt của "not". Mô hình phải hiểu phủ định đổi nghĩa từ đi sau nó ("not good" khác "not bad").

![Tỷ lệ review có phủ định](../../experiments/plots/eda/eda_negation_share.png)

*Hình 2.2. Tỷ lệ review có ít nhất một dấu hiệu phủ định, theo tập và nhãn.*

**Từ phổ biến (đã bỏ stopword, train):** lớp negative dùng `bad` 6.406 lần; lớp positive nổi bật với `great` 5.697, `best` 3.828, `love` 3.707. Từ `good` xuất hiện nhiều ở cả hai lớp (6.461 và 6.725 lần) vì hay đi với phủ định hoặc so sánh.

![Từ phổ biến theo nhãn](../../experiments/plots/eda/eda_top_words.png)

*Hình 2.3. Từ phổ biến nhất của từng nhãn (gộp train + val + test, đã bỏ stopword). "movie", "film", "good" đứng đầu ở cả hai nhãn, nên đếm từ đơn lẻ không đủ để phân loại.*

Nguồn: `experiments/results/eda/` (`eda_lengths.csv`, `eda_ratings.csv`, `eda_negation.csv`, `eda_top_words_content.csv`); hình ở `experiments/plots/eda/`.

### 2.5 Dữ liệu mẫu đi kèm repo

| File | Nội dung | Dùng cho |
| :--- | :--- | :--- |
| `data/sample/sample_100.csv` | 100 review lấy từ tập test, 50 âm / 50 dương, có chủ đích lấy ca khó: điểm 4 và 7, phủ định, review dài ≥ 500 từ, review ngắn ≤ 20 từ, và ngẫu nhiên. Chọn tất định (`random.Random(42)`) | Chạy thử demo, minh hoạ |
| `data/sample/handwritten_30.csv` | 30 câu nhóm tự viết, 6 loại × 5 câu: positive, negative, phủ định, mỉa mai, khen chê lẫn lộn, ngoài miền phim. Nhãn 15/15. Viết **trước khi** có mô hình RNN | Thử độ bền của mô hình (nhóm tình huống 7) |

Kiểm tra `handwritten_30.csv` không lấy từ IMDb: so với 50.000 review train và test, 0 câu trùng nguyên văn (`experiments/results/data_prep/handwritten_30_check.json`). Các câu do AI soạn nháp theo prompt ở `docs/references/PROMPT_HANDWRITTEN_30.md`, rồi được nhóm duyệt và sửa nhãn.

---

## 3. Mã nguồn

### 3.1 Cấu trúc repo

```
LSTM_PJ/
├── configs/            # 1 file YAML cho mỗi mô hình (lstm, gru, bilstm, bilstm_glove_frozen, bilstm_glove_ft, bilstm_attention)
├── data/sample/        # sample_100.csv, handwritten_30.csv (được commit); dữ liệu gốc không commit
├── src/
│   ├── data/           # download, clean, split, prepare (loại trùng), eda, tokenizer, vocab, dataset
│   ├── models/         # baseline.py (Majority, TF-IDF + LR), rnn.py (SentimentRNN), glove.py
│   ├── training/       # monitor.py: ghi history, early stopping theo val acc, lưu checkpoint
│   ├── eval/           # metrics.py, error_analysis.py, explain.py (occlusion, deletion test)
│   ├── demo/           # app.py (Gradio), benchmark.py (đo thời gian CPU)
│   ├── utils/          # seed, đường dẫn
│   ├── train.py        # train 1 config với 1 seed
│   ├── evaluate.py     # đánh giá val/test, bảng so sánh, McNemar
│   └── predict.py      # predict(text) -> (label, prob)
├── tests/              # 98 test pytest
├── scripts/kaggle/     # pipeline đã chạy trên Kaggle (D1–D8) và script kiểm tái lập (M6)
├── experiments/        # results/ (số liệu), plots/ (hình); checkpoint không commit
└── docs/               # PURPOSE, DATA, MODELS, experiments/EXP_01–07, báo cáo
```

Mỗi bước đọc đầu vào từ file của bước trước và ghi kết quả ra `experiments/results/`. Notebook trình bày (`notebooks/presentation.ipynb`) chỉ đọc lại các file này, không train lại.

### 3.2 Cơ sở lý thuyết của các mô hình

| Mô hình | Là gì | Vì sao dùng | Điểm mạnh | Điểm yếu |
| :--- | :--- | :--- | :--- | :--- |
| **TF-IDF + Logistic Regression** | Biểu diễn review bằng tần suất từ và cụm 2 từ (có trọng số IDF), rồi phân loại tuyến tính | Baseline cổ điển mạnh cho phân loại văn bản | Đọc **toàn bộ** review; nhanh; cụm 2 từ bắt được "not good" | Không hiểu thứ tự từ ngoài cụm 2 từ; không hiểu nghĩa từ mới |
| **LSTM** (Hochreiter & Schmidhuber, 1997) | Mạng hồi quy đọc từng từ theo thứ tự, có ô nhớ `c_t` và 3 cổng (quên, vào, ra) | Mô hình bắt buộc của đề; cổng giúp giữ thông tin qua chuỗi dài, giảm vanishing gradient | Hiểu thứ tự từ; về lý thuyết bắt được phủ định và đổi giọng | Phải nén cả review vào một vector cuối; chậm; dễ overfit khi dữ liệu vừa phải |
| **GRU** (Cho et al., 2014) | Biến thể gọn của LSTM: 2 cổng (cập nhật, reset), không có ô nhớ riêng | So xem cấu trúc đơn giản hơn có đủ không | Ít tham số hơn, train nhanh hơn, thường dễ tối ưu hơn | Cùng hạn chế "vector cuối" như LSTM |
| **BiLSTM** | Hai LSTM đọc xuôi và đọc ngược, ghép hai trạng thái cuối | Mỗi vị trí có ngữ cảnh cả trước lẫn sau | Có thêm ngữ cảnh hai chiều | Gấp đôi tính toán; trạng thái cuối của chiều ngược chỉ nằm ở token đầu |
| **GloVe** (Pennington et al., 2014) | Vector từ học sẵn trên Wikipedia + Gigaword (6 tỉ từ) | So embedding học sẵn với embedding học từ đầu | Từ hiếm vẫn có nghĩa tốt; đóng băng thì ít tham số phải train | Chỉ học sẵn ở **mức từ**, không theo ngữ cảnh; fine-tune dễ làm hỏng |
| **Attention pooling** | Tính trọng số cho mọi vị trí rồi lấy tổng có trọng số các output, thay cho trạng thái cuối | Cho mô hình nhìn thẳng vào từ quan trọng ở bất kỳ đâu | Không phải dồn thông tin qua 400 bước; hội tụ nhanh | Trọng số attention không chắc là lời giải thích đúng (Jain & Wallace, 2019) |

Công thức LSTM tại bước t (σ là sigmoid, ⊙ là nhân từng phần tử):

```
f_t = σ(W_f·[h_{t-1}, x_t] + b_f)        cổng quên
i_t = σ(W_i·[h_{t-1}, x_t] + b_i)        cổng vào
o_t = σ(W_o·[h_{t-1}, x_t] + b_o)        cổng ra
c̃_t = tanh(W_c·[h_{t-1}, x_t] + b_c)     nội dung mới
c_t = f_t ⊙ c_{t-1} + i_t ⊙ c̃_t          ô nhớ: cộng dồn, nên gradient ít bị triệt tiêu
h_t = o_t ⊙ tanh(c_t)
```

GRU gộp cổng quên và cổng vào thành một cổng cập nhật z_t: `h_t = (1 − z_t) ⊙ h_{t-1} + z_t ⊙ h̃_t`. Vì vậy mỗi lớp GRU có 3 bộ trọng số, LSTM có 4.

### 3.3 Các mô hình đã cài đặt

Tất cả mô hình RNN dùng chung một class `SentimentRNN` (`src/models/rnn.py`). Mỗi mô hình chỉ khác **đúng một biến** so với mô hình đứng trước, nên biết được thay đổi nào tạo ra khác biệt.

```
review → làm sạch → tách từ → id [B, 400] + độ dài thật [B]
→ Embedding(25.000, 100) → pack_padded_sequence (bỏ qua phần đệm)
→ LSTM / GRU (hidden 128, 1 lớp, 1 hoặc 2 chiều)
→ trạng thái ẩn cuối (BiLSTM: ghép 2 chiều → 256) hoặc attention pooling
→ Dropout 0,5 → Linear → 1 logit → sigmoid khi dự đoán
```

| Mã | Mô hình | Thay đổi so với mô hình trước | Tham số (train được) |
| :--- | :--- | :--- | ---: |
| M0a | Majority | Luôn đoán lớp nhiều nhất trong train | 0 |
| M0b | TF-IDF (1–2 gram, `min_df=2`, 398.264 đặc trưng) + LR | Chọn `C` trên val | 398.265 |
| M1 | LSTM (đề bài) | — | 2.617.889 |
| M2 | GRU | LSTM → GRU | 2.588.449 |
| M3 | BiLSTM | 1 chiều → 2 chiều | 2.735.777 |
| M4a | BiLSTM + GloVe đóng băng | Embedding ngẫu nhiên → GloVe, không train embedding | 2.735.777 (235.777) |
| M4b | BiLSTM + GloVe fine-tune | Như M4a nhưng train tiếp embedding | 2.735.777 |
| E1 | BiLSTM + attention | Trạng thái cuối → attention pooling (thêm 33.025 tham số) | 2.768.802 |

Nguồn số tham số: `experiments/results/<mô hình>/summary.json` (đếm bằng code, không ước lượng).

**Tiền xử lý:**

- Làm sạch: bỏ `<br />`, gộp khoảng trắng (`src/data/clean.py`).
- Tách từ: chữ thường, tách `n't` thành token riêng để giữ phủ định ("didn't" → "did", "n't") (`src/data/tokenizer.py`).
- Vocab: chỉ xây từ train, 25.000 từ, tần suất ≥ 2; `<pad>` = 0, `<unk>` = 1.
- GloVe phủ 98,72% vocab; từ không có trong GloVe được khởi tạo ngẫu nhiên (`experiments/results/data_prep/glove_coverage.json`).
- Cắt ở 400 token, giữ phần đầu (`post`); con số 400 được chốt bằng thí nghiệm ở mục 6.3.

**Huấn luyện** (`src/train.py`, `configs/*.yaml`):

| Siêu tham số | Giá trị |
| :--- | :--- |
| Hàm mất mát | `BCEWithLogitsLoss` |
| Optimizer | Adam, lr 1e-3, weight decay 1e-5 |
| Batch size | 64 |
| Gradient clipping | 5,0 |
| Số epoch | Tối đa 20; early stopping theo **val accuracy**, patience 3 |
| Checkpoint | Giữ epoch có val accuracy cao nhất |
| Seed | 42, 123, 2025 |
| Phần cứng | Kaggle Tesla T4 |

Nhóm chọn checkpoint theo val accuracy, không theo val loss. Lý do: ở Lab 3, val loss thấp nhất ngay epoch 1 rồi tăng, trong khi val accuracy vẫn tăng thêm vài epoch. Đồ án này cũng gặp lại hiện tượng đó ở 12/18 lần chạy (mục 6.2).

### 3.4 Kiểm thử

`tests/` có 98 test pytest, chạy offline không cần dữ liệu thật. Các test kiểm tra: shape đầu ra của mô hình, mô hình overfit được 1 batch, lưu và nạp checkpoint cho cùng dự đoán, quy tắc loại trùng và chia dữ liệu, metric, phân tích lỗi, giải thích mô hình, hàm `predict` và demo. Kết quả lần chạy ngày 29/11/2026: `98 passed`.

---

## 4. Hướng dẫn cài đặt và chạy

Chi tiết đầy đủ ở `README.md` của repo. Phần này tóm tắt các bước.

### 4.1 Cài đặt

```bash
git clone https://github.com/pptthu/LSTM_PJ.git
cd LSTM_PJ
python -m venv .venv
.venv\Scripts\activate            # Windows; Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Trên Kaggle thì không cài `requirements.txt` (để không nâng phiên bản thư viện có sẵn của Kaggle); xem `docs/phases/TRAINING.md`.

### 4.2 Chạy toàn bộ pipeline

Chạy từ thư mục gốc của repo, theo thứ tự. Bước 4 nên chạy trên GPU (Kaggle T4: khoảng 2–4 phút mỗi lần train); các bước khác chạy được trên CPU.

```bash
# 0. Kiểm tra code
python -m pytest

# 1. Dữ liệu: tải, làm sạch, loại trùng, chia; EDA
python -m src.data.download
python -m src.data.prepare
python -m src.data.eda

# 2. Baseline (chọn C trên val)
python -m src.models.baseline

# 3. GloVe (chỉ cho M4a/M4b): đặt glove.6B.100d.txt vào data/glove/

# 4. Train: 6 config × 3 seed
python -m src.train --config configs/gru.yaml --seed 42

# 5. Đánh giá trên val, so sánh, chọn mô hình
python -m src.evaluate --exp gru --split val
python -m src.evaluate --compare --split val

# 6. Test — chạy một lần sau khi đã chọn mô hình
python -m src.models.baseline --eval-test
python -m src.evaluate --exp gru --split test
python -m src.evaluate --compare --split test

# 7. Phân tích lỗi và giải thích mô hình
python -m src.eval.error_analysis
python -m src.eval.explain

# 8. Dự đoán, demo, đo thời gian
python -m src.predict "The cast is wonderful, but the script is a mess."
python -m src.demo.app            # mở http://127.0.0.1:7860
python -m src.demo.benchmark
```

### 4.3 Kiểm tra tái lập (mục tiêu M6)

Nhóm clone repo sạch trên Kaggle (Tesla T4), chạy đúng các lệnh trên cho GRU seed 42: download → prepare → train → evaluate val/test. Kết quả:

| | Lần chạy chính | Chạy lại từ clone sạch | Chênh |
| :--- | ---: | ---: | ---: |
| Val accuracy | 0,8827 | 0,8827 | 0,00 điểm |
| Test accuracy | 0,8796 | 0,8796 | 0,00 điểm |
| `content_hash` của dữ liệu đã xử lý | 1029824945594009414 | 1029824945594009414 | giống |

Nguồn: `experiments/results/repro/m6_gru_seed42.json`. Checkpoint không có trong repo (dung lượng lớn); muốn chạy demo ngay mà không train thì cần chép checkpoint GRU vào `experiments/checkpoints/gru/`.

---

## 5. Demo

### 5.1 Chức năng

Ứng dụng Gradio (`src/demo/app.py`) dùng mô hình GRU seed 123 (seed có val accuracy cao nhất của GRU). Người dùng nhập một review tiếng Anh, ứng dụng trả về:

1. **Nhãn dự đoán** và **xác suất** của từng lớp.
2. **Thời gian suy luận** trên CPU.
3. **Tô màu từng từ** theo occlusion: che từng từ rồi đo xác suất thay đổi. Xanh là từ đẩy về positive, đỏ là từ đẩy về negative.
4. Các câu ví dụ lấy từ `handwritten_30.csv` và `sample_100.csv` để bấm thử.

Demo dùng chung hàm `predict(text) -> (label, prob)` trong `src/predict.py`, không có logic dự đoán riêng.

![Demo: câu khen](../../experiments/plots/demo/demo_screenshot.png)

*Hình 5.1. Câu khen rõ ràng: đoán Positive 96%. Các từ "believable", "emotional", "performance" được tô xanh.*

![Demo: câu đổi ý sau "but"](../../experiments/plots/demo/demo_screenshot_2.png)

*Hình 5.2. Một lỗi điển hình: "The lead actor is excellent and the visuals are impressive, but the repetitive plot makes the overall experience exhausting." Ý chính là chê (sau "but"), nhưng mô hình đoán Positive 97%: "excellent", "impressive" kéo về positive, còn "repetitive" và "exhausting" không được tô đỏ ("exhausting" thậm chí hơi xanh). Mục 7 phân tích loại lỗi này.*

### 5.2 Thời gian suy luận (mục tiêu M5)

Đo trên 130 review (100 review mẫu + 30 câu tự viết), CPU Intel, PyTorch 2.14.1 bản CPU, mô hình đã nạp sẵn. Thời gian tính cả dự đoán, occlusion trên 120 token đầu và dựng giao diện tô màu.

| Chỉ số | Giá trị |
| :--- | ---: |
| Trung vị | 59,9 ms |
| P95 | 96,1 ms |
| Chậm nhất | 199,4 ms |
| Tỷ lệ review dưới 1 giây | 100% |
| Độ dài review (token): trung vị / dài nhất | 159 / 1.235 |

Nguồn: `experiments/results/demo/latency.json`. Thời gian hiện trong ảnh chụp (278 ms, 14 ms) là từng lần bấm riêng lẻ, không phải số đo benchmark; cả hai đều dưới 1 giây.

---

## 6. Kết quả so sánh với baseline

### 6.1 Cách đánh giá

- **Chỉ số:** accuracy (dữ liệu cân bằng 1:1 nên accuracy dùng được), macro-F1, ROC-AUC, precision và recall từng lớp, confusion matrix (báo cả dương tính giả lẫn âm tính giả). Thêm số tham số, thời gian train và thời gian suy luận.
- **Quy trình chống "nhìn trộm" test:**
  1. Mọi lựa chọn (`C` của baseline, `max_len`, epoch, mô hình chính) đều dựa trên **validation**.
  2. Chọn xong mới chạy test, mỗi checkpoint **đúng một lần**.
  3. Không quay lại sửa mô hình sau khi xem test.
- **Độ ổn định:** mỗi mô hình RNN chạy 3 seed, báo mean ± std (độ lệch chuẩn mẫu, ddof = 1).
- **Kiểm định:** McNemar trên cùng 25.000 review test, giữa mô hình chọn theo val và TF-IDF + LR.

### 6.2 Theo dõi quá trình huấn luyện

Mỗi epoch ghi train/val loss, train/val accuracy, val F1, chuẩn gradient trung bình và thời gian (`experiments/results/<mô hình>/seed_*/history.csv`).

![Learning curve của GRU](../../experiments/plots/training/gru_curves.png)

*Hình 6.1. Learning curve của GRU, 3 seed chồng lên nhau. Ngôi sao đánh dấu epoch có val accuracy cao nhất.*

![Learning curve của LSTM](../../experiments/plots/training/lstm_curves.png)

*Hình 6.2. Learning curve của LSTM. Val loss tăng lại từ khoảng epoch 7–8 trong khi train loss vẫn giảm: dấu hiệu overfit. Các seed tốt nhất ở epoch khác nhau (7 và 11).*

Nhận xét trên 18 lần chạy (6 mô hình × 3 seed):

- **Early stopping hoạt động đúng:** cả 18 lần đều dừng trước trần 20 epoch (dừng ở epoch 6–17).
- **Overfit nhanh:** tại epoch tốt nhất, train accuracy cao hơn val accuracy 2–10 điểm. Ở 12/18 lần chạy, val loss thấp nhất xuất hiện **sớm hơn** epoch có val accuracy cao nhất. Điều này xác nhận chọn checkpoint theo val accuracy là đúng.
- **Không nổ gradient:** chuẩn gradient trung bình mỗi epoch lớn nhất là 4,74 (BiLSTM + GloVe fine-tune), dưới ngưỡng clipping 5,0. Attention ổn định nhất (≤ 0,61).
- **Tốc độ hội tụ khác nhau:** attention và GloVe fine-tune tốt nhất ở epoch 3–4; GRU ở epoch 6–7; LSTM ở epoch 7–11 (không đều giữa các seed); GloVe đóng băng chậm nhất, epoch 9–14.

### 6.3 Chốt `max_len` trước khi train chính

Review dài và có đuôi dài (mục 2.4), nên nhóm chạy thử trước để chọn độ dài cắt. Quy tắc được **đặt trước khi chạy**: lấy val accuracy cao nhất; nếu chênh dưới 0,5 điểm thì chọn độ dài ngắn hơn (chạy nhanh hơn).

| `max_len` | % review train bị cắt | Val accuracy (LSTM, seed 42) | Epoch tốt nhất | Thời gian train (s) |
| ---: | ---: | ---: | ---: | ---: |
| 200 | 52,3% | 83,02% | 13 | 162,2 |
| 250 | 38,6% | 83,74% | 10 | 138,7 |
| **400** | 18,7% | **86,01%** | 7 | 128,5 |
| 600 | 7,9% | 86,29% | 9 | 191,5 |

![Chốt max_len](../../experiments/plots/report/maxlen_pilot.png)

*Hình 6.3. Val accuracy của LSTM theo `max_len` trong bước pilot.*

600 chỉ hơn 400 là 0,28 điểm (dưới 0,5) nên nhóm **chốt 400**. Nguồn: `experiments/results/pilot_decision.json`, `pilot_maxlen.csv`, `data_prep/truncation_by_maxlen.json`.

Sau khi chọn được mô hình tốt nhất, nhóm thử thêm cách cắt trên GRU (seed 42, chỉ val):

| Biến thể GRU | `max_len` | Cách cắt | Val accuracy |
| :--- | ---: | :--- | ---: |
| Cắt còn 200 | 200 | giữ phần đầu | 84,71% |
| **Mô hình chính** | 400 | giữ phần đầu (`post`) | 88,27% |
| Giữ phần cuối | 400 | `pre` | 88,64% |
| Giữ đầu + cuối | 400 | `head_tail` | 88,56% |
| Dài hơn | 600 | giữ phần đầu | 88,52% |

Ở 400 token chỉ 18,7% review bị cắt. Vì vậy đổi cách cắt chỉ tác động tới một phần nhỏ dữ liệu, và các chênh lệch 0,3–0,4 điểm ở đây nằm trong mức nhiễu của 1 seed. Nguồn: `experiments/results/maxlen_comparison.csv`.

**Bài học quy trình.** Ở lần chạy đầu tiên, nhóm bỏ sót bước chốt `max_len` và dùng mặc định 250. Phát hiện ra, nhóm chạy lại toàn bộ theo đúng kế hoạch. So sánh hai lần chạy cho thấy `max_len` là siêu tham số ảnh hưởng lớn nhất của đồ án:

| Mô hình | Test acc, `max_len` 250 (lần 1, không dùng) | Test acc, `max_len` 400 (lần 2) | Chênh |
| :--- | ---: | ---: | ---: |
| LSTM | 84,92% | 86,48% | +1,56 |
| GRU | 86,58% | 88,16% | +1,58 |
| BiLSTM | 84,33% | 86,53% | +2,20 |
| BiLSTM + GloVe đóng băng | 86,21% | 87,87% | +1,66 |
| BiLSTM + GloVe fine-tune | 84,78% | 86,72% | +1,94 |
| BiLSTM + attention | 86,58% | 88,28% | +1,70 |

Ở lần chạy 1, LSTM không đạt chỉ tiêu M1 (84,92% < 85%). Nguồn: `experiments/results/run1_maxlen250/comparison_test.csv`. Mọi số còn lại trong báo cáo là của lần chạy 2.

### 6.4 Bảng kết quả chính

Test IMDb 25.000 review. Mô hình RNN: mean ± std của 3 seed.

| Mô hình | Val acc | Test acc | Test macro-F1 | Test ROC-AUC | Tham số | Train/seed (s) | Suy luận (ms/review, GPU T4) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M0a Majority | 49,94% | 50,00% | 0,3333 | 0,5000 | 0 | — | — |
| **M0b TF-IDF + LR** (`C` = 10) | **89,85%** | **89,94%** | **0,8994** | **0,9630** | 398.265 | 5,5 | 0,32 (CPU) |
| M1 LSTM (đề bài) | 86,09 ± 0,33% | 86,48 ± 0,32% | 0,8648 | 0,9321 | 2.617.889 | 162,7 | 0,31 |
| **M2 GRU (chọn theo val)** | **88,27 ± 0,45%** | 88,16 ± 0,18% | 0,8816 | 0,9499 | 2.588.449 | 122,8 | 0,32 |
| M3 BiLSTM | 86,29 ± 0,93% | 86,53 ± 0,45% | 0,8652 | 0,9369 | 2.735.777 | 194,2 | 0,38 |
| M4a BiLSTM + GloVe đóng băng | 87,76 ± 0,31% | 87,87 ± 0,29% | 0,8787 | 0,9505 | 2.735.777 (235.777) | 227,4 | 0,38 |
| M4b BiLSTM + GloVe fine-tune | 86,70 ± 0,65% | 86,72 ± 0,34% | 0,8670 | 0,9441 | 2.735.777 | 109,5 | 0,38 |
| E1 BiLSTM + attention | 88,26 ± 0,58% | 88,28 ± 0,16% | 0,8828 | 0,9527 | 2.768.802 | 171,2 | 0,41 |
| *DistilBERT (Lab 3, tham chiếu, không train lại)* | — | *93,00–93,40%* | — | — | 66.955.010 | — | — |

Nguồn: `experiments/results/comparison_val.csv`, `comparison_test.csv`, `<mô hình>/test_summary.json`. Kết quả theo từng seed ở Phụ lục C.

![So sánh test accuracy](../../experiments/plots/report/model_comparison_test.png)

*Hình 6.4. Test accuracy của các mô hình (mean ± std 3 seed; baseline chạy một lần). Majority (50%) không vẽ. Vẽ bằng `scripts/report/make_figures.py`.*

**GRU được chọn vì có mean val accuracy cao nhất** (88,27%). BiLSTM + attention chỉ kém 0,01 điểm trên val và hơn 0,12 điểm trên test; cả hai chênh lệch đều nhỏ hơn độ lệch giữa các seed, nên thực chất hai mô hình ngang nhau. Nhóm giữ GRU theo quy tắc chọn trên val và không đổi lựa chọn sau khi xem test.

### 6.5 So sánh từng thay đổi

Mỗi dòng chỉ đổi một biến, so với mô hình ở cột "So với".

| Thay đổi | So với | Val | Test | Nhận xét |
| :--- | :--- | ---: | ---: | :--- |
| LSTM → **GRU** | LSTM | +2,18 | +1,68 | GRU ít hơn 29.440 tham số, train nhanh hơn 25%, ổn định hơn (epoch tốt nhất 6–7 ở cả 3 seed). Cấu trúc 2 cổng dễ tối ưu hơn trên chuỗi 400 token với 22 nghìn review |
| 1 chiều → **2 chiều** | LSTM | +0,20 | +0,05 | Gần như không giúp, nhỏ hơn độ lệch giữa seed (± 0,93 điểm val). Cảm xúc review nằm chủ yếu ở từ khoá, không cần đọc ngược; thêm 4,5% tham số và chậm hơn 19% |
| Ngẫu nhiên → **GloVe đóng băng** | BiLSTM | +1,47 | +1,34 | Chỉ train 8,6% tham số nên ít overfit hơn (train acc tại điểm tốt nhất khoảng 92%), ổn định nhất (± 0,31). Đổi lại hội tụ chậm |
| Ngẫu nhiên → **GloVe fine-tune** | BiLSTM | +0,41 | +0,19 | Mất gần hết lợi ích của GloVe: với lr 1e-3, 2,5 triệu tham số embedding bị kéo lệch khỏi GloVe chỉ sau 3–4 epoch rồi overfit |
| Trạng thái cuối → **attention** | BiLSTM | +1,97 | +1,75 | Thay đổi có lợi nhất trên BiLSTM; ROC-AUC và val loss tại điểm tốt nhất (0,291) tốt nhất trong 6 mô hình; hội tụ nhanh vì gradient đi thẳng tới từ quan trọng |

Nguồn: `docs/experiments/EXP_02`–`EXP_06`.

### 6.6 So sánh với baseline TF-IDF + LR

**Baseline thắng.** TF-IDF + LR đạt 89,94% test, hơn GRU 1,8 điểm và hơn mọi mô hình RNN của nhóm.

**Confusion matrix trên test** (GRU seed 123, cùng checkpoint dùng cho McNemar, phân tích lỗi và demo):

| | GRU: đoán negative | GRU: đoán positive | TF-IDF + LR: đoán negative | TF-IDF + LR: đoán positive |
| :--- | ---: | ---: | ---: | ---: |
| Thật negative (12.500) | 11.069 | **1.431** (dương tính giả) | 11.197 | 1.303 |
| Thật positive (12.500) | **1.516** (âm tính giả) | 10.984 | 1.211 | 11.289 |

| | Precision neg | Recall neg | Precision pos | Recall pos |
| :--- | ---: | ---: | ---: | ---: |
| GRU seed 123 | 0,880 | 0,886 | 0,885 | 0,879 |
| TF-IDF + LR | 0,902 | 0,896 | 0,897 | 0,903 |

Hai chiều lỗi của cả hai mô hình gần cân bằng, nên không có lớp nào bị bỏ rơi. GRU hơi nghiêng về đoán negative (âm tính giả 1.516 so với dương tính giả 1.431).

![Confusion matrix GRU](../../experiments/plots/eval/gru_seed_123_test_cm.png)

*Hình 6.5. Confusion matrix của GRU seed 123 trên test.*

![ROC GRU](../../experiments/plots/eval/gru_seed_123_test_roc.png)

*Hình 6.6. Đường ROC của GRU seed 123 trên test (AUC = 0,9487).*

**Kiểm định McNemar** (GRU seed 123 so với TF-IDF + LR, 25.000 review test):

| | TF-IDF + LR đúng | TF-IDF + LR sai |
| :--- | ---: | ---: |
| GRU đúng | 20.967 | 1.086 |
| GRU sai | 1.519 | 1.428 |

Baseline đúng riêng 1.519 review, GRU đúng riêng 1.086 review; χ² = 71,64, p chính xác = 2,2 × 10⁻¹⁷. Vậy baseline tốt hơn **có ý nghĩa thống kê**, không phải do may rủi. Nguồn: `experiments/results/mcnemar.json`.

**Vì sao baseline thắng?**

1. **Đầu vào khác nhau.** TF-IDF đọc **toàn bộ** review. RNN chỉ thấy 400 token đầu, mà 18,7% review dài hơn thế. Trên nhóm review dài hơn 600 token, GRU chỉ đúng 80,8% trong khi baseline đúng 89,9% (mục 7.1).
2. **Từ khoá đã đủ mạnh.** Phần lớn review IMDb có từ cảm xúc rõ (great, worst, boring, 7/10). Cụm 2 từ của TF-IDF còn bắt được một phần phủ định ("not good").
3. **Ít dữ liệu cho mô hình học từ đầu.** RNN phải tự học nghĩa của 25.000 từ chỉ với 22 nghìn review, nên overfit nhanh (mục 6.2). GloVe đóng băng giúp được 1,3 điểm, nhưng GloVe chỉ học sẵn ở mức từ.
4. **Mốc tham chiếu.** DistilBERT ở Lab 3 (cùng split) đạt 93,00–93,40%. Mô hình học sẵn cả mạng theo ngữ cảnh mới vượt rõ TF-IDF trên IMDb. Mô hình này có 67 triệu tham số, gấp khoảng 26 lần GRU.

**Ưu điểm còn lại của GRU:** hiểu phủ định tốt hơn trên câu ngắn tự viết (5/5 so với 3/5, mục 7.3), và cho ra xác suất theo từng từ để giải thích (mục 7.4). Tuy vậy, chính nhóm câu khen chê lẫn lộn mà RNN được kỳ vọng làm tốt thì GRU vẫn sai nhiều.

---

## 7. Phân tích lỗi và giới hạn

Phân tích làm trên test của GRU seed 123 (accuracy 88,21%, 2.947 lỗi: 1.431 dương tính giả, 1.516 âm tính giả). Phân tích chỉ để **mô tả**, nhóm không quay lại sửa mô hình. Mỗi nhóm tình huống được so với baseline trên cùng các review đó.

### 7.1 Accuracy theo nhóm tình huống

Quy tắc gán nhóm (`src/eval/error_analysis.py`): độ dài theo số token của mô hình; phủ định theo số lần xuất hiện từ phủ định; "đổi ý cuối bài" là có từ but / however / although… nằm sau 70% độ dài review; "ứng viên mỉa mai" theo từ khoá và dấu nháy quanh lời khen; điểm sát ngưỡng là 4 hoặc 7; OOV là tỷ lệ từ ngoài vocab.

| Nhóm | Nhóm con | Số review | GRU | TF-IDF + LR | GRU − LR |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 1. Độ dài (token) | < 100 | 2.290 | 88,9% | 90,8% | −1,9 |
| | 100–300 | 15.529 | 89,3% | 90,1% | −0,8 |
| | 300–600 | 5.342 | 87,4% | 89,1% | −1,7 |
| | **> 600** | 1.839 | **80,8%** | 89,9% | **−9,1** |
| | Bị cắt (> 400) | 4.400 | 83,2% | 89,3% | −6,1 |
| 2. Phủ định (số lần) | 0–2 | 11.207 | 89,3% | 90,5% | −1,3 |
| | 6+ | 5.353 | 85,8% | 89,6% | −3,8 |
| 3. Đổi ý cuối bài | Có | 11.795 | 86,7% | 88,6% | −1,9 |
| | Không | 13.205 | 89,6% | 91,1% | −1,6 |
| 4. Ứng viên mỉa mai | Có | 590 | 88,8% | 91,5% | −2,7 |
| 5. Điểm | Cực trị (1, 10) | 10.021 | 92,4% | 94,4% | −2,0 |
| | **Sát ngưỡng (4, 7)** | 4.942 | **78,9%** | 79,3% | −0,4 |
| 6. Tỷ lệ OOV | < 1% | 9.037 | 89,5% | 91,6% | −2,0 |
| | > 3% | 4.305 | 85,9% | 87,6% | −1,7 |

Nguồn: `experiments/results/error_analysis/by_group.csv` (bảng đầy đủ có cả các nhóm con ở giữa).

![Accuracy theo nhóm](../../experiments/plots/error_analysis/acc_by_group.png)

*Hình 7.1. Accuracy của GRU và baseline theo từng nhóm tình huống.*

Đọc bảng:

- **Review dài là điểm yếu riêng của RNN.** Khoảng cách với baseline tăng từ dưới 2 điểm lên 9,1 điểm ở nhóm trên 600 token. Baseline không bị cắt nên không giảm theo độ dài.
- **Điểm sát ngưỡng khó với cả hai mô hình** (khoảng 79%). Review điểm 4 hoặc 7 thường tự khen chê lẫn lộn, nên đây là giới hạn của dữ liệu, không riêng của mô hình.
- **Nhiều phủ định** (6+ lần) làm GRU kém baseline 3,8 điểm, nhiều hơn mức trung bình 1,8 điểm.

### 7.2 Ví dụ lỗi và nguyên nhân

**Ví dụ có giải thích.** Mỗi nhóm có 10 ví dụ sai, được chọn trong số lỗi tự tin nhất, kèm giải thích viết tay. Tổng cộng 70 ví dụ, ở `experiments/results/error_analysis/error_examples.csv`. Một số ví dụ:

| Nhóm | Review | Nhãn thật → đoán | Nguyên nhân |
| :--- | :--- | :--- | :--- |
| > 600 token | `test_neg_8319`, điểm 4, 871 token | negative → positive (99,8%) | Kết luận chê ("rotten by the end", 1.5/4) nằm cuối bài, bị cắt ở token 400; phần đầu khen diễn xuất và hình ảnh |
| Phủ định 6+ | `test_neg_90`, điểm 2 | negative → positive (99,9%) | "not given a 1 (awful) vote" rồi khen diễn xuất "superb", "lovely": mô hình bám lời khen diễn viên, bỏ qua lời chê cốt truyện |
| OOV > 3% | `test_pos_6963`, điểm 8 | positive → negative (positive 0,04%) | "lovably lousy dreck": khen bằng toàn từ chê (puerile, cheap, tacky), nhiều tên riêng và từ hiếm |
| Sát ngưỡng | `test_neg_3794`, điểm 4 | negative → positive (99,98%) | Nhiễu nhãn: "excellent movie… Highly Recommended: 7/10" nhưng file gốc chấm 4 |

**Phân loại 50 lỗi bằng tay.** Nhóm đọc và gán nguyên nhân cho 50 lỗi (`experiments/results/error_analysis/manual_label_50.csv`). Lưu ý: 50 lỗi này được lấy ngẫu nhiên trong **nhóm lỗi có từ đổi ý cuối bài hoặc có dấu hiệu mỉa mai** (1.591 trên 2.947 lỗi). Mục đích là soi kỹ các ca khó, nên tỷ lệ dưới đây **không** đại diện cho toàn bộ lỗi.

| Nguyên nhân | Số lỗi | Tỷ lệ |
| :--- | ---: | ---: |
| Khen chê lẫn lộn (mixed) | 14 | 28% |
| Phủ định đọc theo nghĩa đen | 9 | 18% |
| Khác (nhầm nội dung kể chuyện với đánh giá, ít tín hiệu…) | 8 | 16% |
| Đổi đối tượng (khen phim khác, diễn viên, nhạc phim…) | 6 | 12% |
| Mỉa mai | 6 | 12% |
| Kết luận bị cắt mất (sau token 400) | 4 | 8% |
| Nhiễu nhãn (nội dung ngược với điểm) | 3 | 6% |

Nguyên nhân gán tay chỉ là **giả thuyết**. Nhóm kiểm chứng một phần bằng occlusion ở mục 7.4.

### 7.3 Ba mươi câu tự viết

Chấm trên 25 câu; 5 câu ngoài miền phim chỉ xem dự đoán, không tính accuracy.

| Loại câu (5 câu mỗi loại) | GRU | TF-IDF + LR |
| :--- | ---: | ---: |
| Positive rõ | 3/5 | 5/5 |
| Negative rõ | 5/5 | 5/5 |
| Phủ định ("not a bad film at all") | **5/5** | 3/5 |
| Mỉa mai | 2/5 | 1/5 |
| Khen chê lẫn lộn | **1/5** | 1/5 |
| **Tổng (25 câu được chấm)** | **16/25 (64%)** | 15/25 (60%) |
| Ngoài miền phim (không chấm) | 3/5 khớp nhãn mong đợi | 5/5 |

Nguồn: `experiments/results/error_analysis/summary.json`, `handwritten_30_predictions.csv`.

- GRU xử lý phủ định trên câu ngắn tốt hơn baseline. Đây đúng là điểm mạnh kỳ vọng của mô hình tuần tự.
- Cả hai mô hình gần như hỏng ở câu khen chê lẫn lộn và câu mỉa mai.
- Nhóm thử thêm cả 6 checkpoint (GRU và attention, 3 seed mỗi mô hình) trên 5 câu khen chê lẫn lộn. Attention đúng 1–2/5, GRU 1–2/5; attention không xử lý đổi ý tốt hơn (`experiments/results/error_analysis/handwritten_mixed_by_checkpoint.csv`).

### 7.4 Giải thích mô hình: mô hình dựa vào tín hiệu nào?

**Phương pháp occlusion** (`src/eval/explain.py`): lần lượt thay từng từ bằng `<unk>` và đo xác suất dự đoán giảm bao nhiêu. Từ làm xác suất thay đổi nhiều là từ quan trọng.

**Kiểm chứng bằng deletion test:** trên 300 review validation, bỏ k từ quan trọng nhất theo occlusion, rồi so với bỏ k từ ngẫu nhiên. Nếu occlusion chỉ đúng từ mô hình thực sự dựa vào, độ tự tin phải giảm mạnh hơn nhiều so với khi bỏ ngẫu nhiên.

| k từ bị bỏ | Độ tự tin giảm (top occlusion) | Độ tự tin giảm (ngẫu nhiên) | Tỷ lệ đổi nhãn (top) | Tỷ lệ đổi nhãn (ngẫu nhiên) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0,123 | 0,002 | 17,0% | 0,7% |
| 3 | 0,252 | 0,005 | 30,0% | 1,3% |
| 5 | 0,354 | 0,015 | **39,3%** | **3,7%** |
| 10 | 0,521 | 0,032 | 59,0% | 5,3% |

Chỉ cần bỏ 5 từ quan trọng nhất là 39,3% dự đoán bị đổi nhãn, gấp khoảng 10 lần so với bỏ 5 từ ngẫu nhiên. Vậy occlusion chỉ đúng những từ mô hình dựa vào, và quyết định của mô hình tập trung vào một vài từ.

![Deletion test](../../experiments/plots/explain/deletion_test.png)

*Hình 7.2. Deletion test: bỏ từ quan trọng theo occlusion so với bỏ từ ngẫu nhiên.*

![Occlusion trên một lỗi phủ định](../../experiments/plots/explain/occlusion_sample_wrong_test_neg_5453.png)

*Hình 7.3. Occlusion trên review `test_neg_5453` (nhãn negative, mô hình đoán positive 99,6%). Kết luận "not very satisfying" ở cuối bài: mô hình dựa gần như hoàn toàn vào "satisfying" và bỏ qua "not".*

**Các từ mô hình dựa vào nhiều nhất** (trung bình trên validation, `experiments/results/explain/top_tokens_val.csv`):

- Đẩy về positive: awesome, gorgeous, compelling, enjoyable, powerful, satisfying; và các con số **"7", "8"**.
- Đẩy về negative: disappointment, disappointing, poorly, worse, laughable, boring, worst, awful, predictable; và con số **"4"**.

Phần lớn là từ cảm xúc đúng nghĩa. Riêng các con số cho thấy mô hình **dùng cả điểm người viết tự ghi trong review** ("7/10", "4 out of 10"). Đây là tín hiệu có thật trong dữ liệu, nhưng là một dạng đường tắt.

**Kiểm tra các đường tắt khác:**

| Đường tắt nghi ngờ | Cách kiểm | Kết quả | Kết luận |
| :--- | :--- | :--- | :--- |
| Tên diễn viên, tên riêng | Che mọi tên riêng (trung bình 14,9 token/review, 281 review) so với che cùng số từ ngẫu nhiên | Xác suất thay đổi 0,069 so với 0,078; đổi nhãn 6,4% so với 5,3% | Không dựa vào tên riêng nhiều hơn từ ngẫu nhiên |
| Độ dài review | Tương quan Spearman giữa độ dài và xác suất positive (300 review) | ρ = −0,04, p = 0,46 | Độ dài không quyết định nhãn |
| | Tương quan giữa độ dài và độ tự tin | ρ = −0,13, p = 0,02 | Review dài làm mô hình kém tự tin hơn một chút, khớp với mục 7.1 |

Nguồn: `experiments/results/explain/summary.json`; hình tô màu từng ví dụ ở `experiments/plots/explain/`.

![Occlusion trên câu khen chê lẫn lộn](../../experiments/plots/explain/occlusion_hand_mixed_20.png)

*Hình 7.4. Occlusion trên một câu khen chê lẫn lộn tự viết: lời khen ở nửa đầu áp đảo phần chê sau "but".*

### 7.5 Hướng xử lý cho từng nhóm lỗi

Các hướng dưới đây là **đề xuất**, nhóm chưa thử (trừ những chỗ ghi "đã thử").

| Nhóm lỗi | Nguyên nhân chính | Hướng xử lý |
| :--- | :--- | :--- |
| Review dài, kết luận bị cắt | Chỉ đọc 400 token đầu | Đã thử giữ phần cuối hoặc đầu + cuối: +0,3–0,4 điểm val, trong mức nhiễu. Tiếp theo: chia review thành đoạn rồi gộp (hierarchical), hoặc kết hợp với TF-IDF cho review dài |
| Khen chê lẫn lộn, đổi ý sau "but" | Trạng thái cuối không giữ được trọng tâm của câu | Đã thử attention: không cải thiện trên câu tự viết. Tiếp theo: thêm dữ liệu có đổi ý, đánh trọng số cao cho mệnh đề sau từ nối, hoặc dùng mô hình học sẵn theo ngữ cảnh (DistilBERT) |
| Phủ định | Phủ định xa từ bị phủ định, nhiều tầng | Đã giữ `n't` khi tách từ (GRU đúng 5/5 câu phủ định ngắn). Tiếp theo: tăng dữ liệu bằng câu đảo phủ định |
| Mỉa mai | Nghĩa ngược lời, cần kiến thức ngoài câu | Ngoài khả năng của mô hình mức từ; cần mô hình học sẵn lớn |
| Điểm sát ngưỡng (4, 7) | Bản thân review đã nửa khen nửa chê | Trả thêm mức "không chắc" khi xác suất gần 0,5 thay vì ép thành 2 nhãn |
| Đổi đối tượng | Khen hoặc chê thứ khác bộ phim | Phân tích cảm xúc theo khía cạnh (aspect-based) |
| Nhiều từ OOV, từ hiếm | Vocab 25.000 từ từ train | GloVe đóng băng (đã thử, +1,3 điểm); tách từ con (subword) |
| Nhiễu nhãn | Người viết chọn sai điểm | Lọc các review có điểm tự ghi trái với nhãn trước khi train |

### 7.6 Giới hạn

1. **Thua baseline đơn giản.** Mô hình RNN tốt nhất kém TF-IDF + LR 1,8 điểm, có ý nghĩa thống kê. Muốn vượt rõ thì phải dùng mô hình học sẵn theo ngữ cảnh (DistilBERT ở Lab 3: 93,0–93,4%).
2. **Chưa hiểu cấu trúc câu.** Mô hình sai nhiều ở khen chê lẫn lộn, phủ định nhiều tầng và mỉa mai (mục 7.2, 7.3).
3. **Cắt độ dài.** 18,7% review train dài hơn 400 token; nhóm trên 600 token chỉ đúng 80,8%.
4. **Dựa một phần vào điểm tự ghi.** Các token "7", "8", "4" nằm trong nhóm ảnh hưởng mạnh nhất. Trên review không ghi điểm, độ chính xác có thể thấp hơn.
5. **Dữ liệu chỉ có review phân cực.** IMDb không có review điểm 5–6, nên mô hình chưa được kiểm trên review trung tính. Trên review ngoài miền phim, kết quả chỉ mang tính tham khảo.
6. **Test còn review trùng nội bộ.** Có 201 bản trùng được giữ lại để test vẫn đúng 25.000 review gốc. Các khác biệt rất nhỏ trên test nên được đọc thận trọng.
7. **Độ ổn định.** Độ lệch giữa các seed (đến ± 0,93 điểm val) lớn hơn một số khác biệt giữa các mô hình. Thí nghiệm `max_len` và cách cắt chỉ chạy 1 seed.
8. **Phân tích lỗi gán tay** chỉ có 50 lỗi, lấy có chủ đích trong nhóm khó, nên chưa đại diện cho toàn bộ lỗi.

---

## Kết luận

Nhóm đã xây dựng đầy đủ pipeline phân loại cảm xúc review IMDb: chuẩn bị dữ liệu không rò rỉ (chia theo phim, loại 223 review trùng), 2 baseline, 6 mô hình RNN × 3 seed, đánh giá test một lần, phân tích lỗi, giải thích mô hình và demo. Cả 6 mục tiêu đăng ký đều đạt.

Trả lời các câu hỏi của đề:

- **LSTM theo đề bài đạt 86,48%.** GRU tốt hơn LSTM khoảng 2 điểm dù ít tham số hơn. BiLSTM gần như không giúp. GloVe đóng băng giúp được 1,3 điểm; fine-tune GloVe thì mất gần hết lợi ích. Attention pooling giúp BiLSTM tăng 1,75 điểm, ngang với GRU.
- **Trên IMDb, TF-IDF + Logistic Regression (89,94%) vẫn tốt hơn mọi mô hình RNN học từ đầu**, có ý nghĩa thống kê. Nguyên nhân chính là RNN chỉ đọc 400 token đầu và phải tự học nghĩa từ với dữ liệu vừa phải.
- **Siêu tham số quan trọng nhất là độ dài cắt**, không phải kiến trúc: tăng 250 → 400 token làm mọi mô hình tăng 1,6–2,2 điểm.

Bài học về quy trình: **thiết kế cách đánh giá trước, rồi mới tối ưu mô hình.** Quy tắc chọn trên validation và chạy test một lần giúp nhóm giữ được lựa chọn GRU dù attention cao hơn một chút trên test. Còn việc bỏ sót bước chốt `max_len` ở lần chạy đầu cho thấy phải làm đúng từng bước của kế hoạch.

---

## Tài liệu tham khảo

1. Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). *Learning Word Vectors for Sentiment Analysis.* ACL 2011.
2. Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory.* Neural Computation, 9(8).
3. Cho, K., et al. (2014). *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation.* EMNLP 2014.
4. Chung, J., Gulcehre, C., Cho, K., & Bengio, Y. (2014). *Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling.* arXiv:1412.3555.
5. Pennington, J., Socher, R., & Manning, C. D. (2014). *GloVe: Global Vectors for Word Representation.* EMNLP 2014.
6. Wang, S., & Manning, C. D. (2012). *Baselines and Bigrams: Simple, Good Sentiment and Topic Classification.* ACL 2012.
7. Jain, S., & Wallace, B. C. (2019). *Attention is not Explanation.* NAACL 2019.
8. Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). *DistilBERT, a distilled version of BERT.* arXiv:1910.01108.
9. McNemar, Q. (1947). *Note on the sampling error of the difference between correlated proportions or percentages.* Psychometrika, 12(2).
10. Nguyễn Thị Khánh Tiên. Bài giảng Học sâu, Chương 6: Recurrent Neural Networks. Trường ĐH Giao thông Vận tải TP.HCM.

---

## Phụ lục

### A. Bản đăng ký đề tài (10 mục)

| Mục | Nội dung tóm tắt | Chi tiết |
| :--- | :--- | :--- |
| 1. Tên đề tài | Phân loại cảm xúc review phim IMDb bằng LSTM, so sánh GRU, BiLSTM, GloVe | Mục 1.1 |
| 2. Hướng chính | AI dự đoán | Mục 1.1 |
| 3. Người sử dụng và vấn đề | Nền tảng review, hãng phim, sinh viên NLP; review dài, phủ định, mỉa mai | Mục 1.2 |
| 4. Mục tiêu | M1–M6 | Mục 1.3 |
| 5. Dữ liệu | IMDb Maas 2011, 50.000 review có nhãn; GloVe 6B 100d; phương án thay thế HF | Mục 2.1 |
| 6. Phạm vi | Bắt buộc / mở rộng / ngoài phạm vi | Mục 1.4 |
| 7. Phương pháp | Baseline Majority, TF-IDF + LR; LSTM, GRU, BiLSTM, GloVe | Mục 3.2, 3.3 |
| 8. Sản phẩm | Mã nguồn, checkpoint, demo Gradio, dữ liệu mẫu, tài liệu, test | Mục 3, 5 |
| 9. Đánh giá | Accuracy, F1, ROC-AUC, confusion matrix; chia theo phim; 3 seed; 7 nhóm tình huống | Mục 6.1, 7.1 |
| 10. Kế hoạch và rủi ro | Rủi ro và cách xử lý | Phụ lục B |

Bản đầy đủ: `docs/PURPOSE.md`.

### B. Rủi ro đã gặp

| Rủi ro | Điều đã xảy ra | Cách xử lý |
| :--- | :--- | :--- |
| Không có GPU | Máy cá nhân không đủ để train 18 lần | Train trên Kaggle Tesla T4; demo chạy trên CPU |
| Rò rỉ dữ liệu | 123 review train/val trùng test; 1 phim có ở cả train và test | Loại khỏi train/val, giữ test nguyên (mục 2.3) |
| Làm sai thứ tự kế hoạch | Lần chạy 1 bỏ sót bước chốt `max_len` | Chạy lại toàn bộ theo đúng kế hoạch; giữ số lần 1 để so sánh (mục 6.3) |
| LSTM thua baseline | TF-IDF + LR hơn mọi mô hình RNN | Báo cáo trung thực, kiểm định McNemar, phân tích nguyên nhân (mục 6.6) |
| File GloVe lớn | 822 MB | Chỉ lọc theo vocab ra ma trận nhỏ |

### C. Kết quả theo từng seed

| Mô hình | Seed | Epoch tốt nhất / dừng | Train acc tại epoch tốt nhất | Val acc | Test acc |
| :--- | ---: | :---: | ---: | ---: | ---: |
| LSTM | 42 | 7 / 10 | 90,71% | 86,01% | 86,11% |
| LSTM | 123 | 11 / 14 | 96,05% | 86,45% | 86,62% |
| LSTM | 2025 | 11 / 14 | 95,82% | 85,81% | 86,71% |
| GRU | 42 | 7 / 10 | 96,51% | 88,27% | 87,96% |
| GRU | 123 | 7 / 10 | 96,81% | 88,72% | 88,21% |
| GRU | 2025 | 6 / 9 | 95,32% | 87,83% | 88,30% |
| BiLSTM | 42 | 8 / 11 | 95,79% | 87,30% | 87,04% |
| BiLSTM | 123 | 9 / 12 | 93,27% | 86,09% | 86,30% |
| BiLSTM | 2025 | 8 / 11 | 93,88% | 85,48% | 86,24% |
| GloVe đóng băng | 42 | 12 / 15 | 92,73% | 87,67% | 87,94% |
| GloVe đóng băng | 123 | 9 / 12 | 89,96% | 87,51% | 87,56% |
| GloVe đóng băng | 2025 | 14 / 17 | 93,67% | 88,11% | 88,12% |
| GloVe fine-tune | 42 | 4 / 7 | 94,19% | 87,34% | 86,65% |
| GloVe fine-tune | 123 | 3 / 6 | 89,08% | 86,70% | 87,08% |
| GloVe fine-tune | 2025 | 3 / 6 | 88,40% | 86,05% | 86,42% |
| Attention | 42 | 4 / 7 | 93,54% | 88,76% | 88,37% |
| Attention | 123 | 4 / 7 | 93,66% | 88,39% | 88,38% |
| Attention | 2025 | 3 / 6 | 91,18% | 87,63% | 88,10% |

Nguồn: `experiments/results/<mô hình>/seed_*/metrics.json`, `test_metrics.json`.
