<!--
Báo cáo cuối kỳ (tiếng Việt). Bản gốc để dựng file Word (scripts/report/build_docx.py); bản tiếng Anh dịch từ file này.
Viết theo mạch báo cáo của nhóm M, bổ sung các mục theo "Báo cáo nên có" của cô.
Mọi con số lấy từ experiments/results/ (lần chạy 2, max_len = 400); bảng nguồn ở Phụ lục D.
MSSV để trống trong repo (public); chỉ điền khi dựng file nộp.
Created: 2026-11-29T00:30:00+07:00
Last Updated: 2026-11-29T03:00:00+07:00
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

## Mục lục

---

## Tóm tắt

Báo cáo này trình bày bài toán phân loại cảm xúc cho review phim tiếng Anh trên IMDb: đọc một review và cho biết người viết khen (positive) hay chê (negative). Mô hình chính theo đề là Embedding + LSTM + Linear. Nhóm mở rộng thêm GRU, BiLSTM, BiLSTM với embedding GloVe (đóng băng và fine-tune) và BiLSTM với attention pooling, rồi đặt tất cả cạnh hai baseline: đoán theo lớp nhiều nhất và TF-IDF + Logistic Regression.

Yêu cầu quan trọng nhất của đồ án là phép so sánh phải đáng tin. Vì vậy dữ liệu được chia theo phim, các review trùng nội dung bị loại khỏi tập huấn luyện, mọi lựa chọn đều dựa trên tập validation, và tập test 25.000 review chỉ được chạy đúng một lần cho mỗi checkpoint cuối. Mỗi mô hình RNN được huấn luyện với ba seed để tách khác biệt thật giữa các mô hình khỏi dao động ngẫu nhiên.

| Hạng mục | Kết quả của đồ án |
| :--- | :--- |
| Bài toán | Phân loại nhị phân cảm xúc review phim IMDb |
| Dữ liệu | 22.304 review train, 2.473 review validation (chia theo phim, đã loại trùng), 25.000 review test giữ nguyên |
| Mô hình | 2 baseline và 6 mô hình RNN, mỗi mô hình RNN chạy 3 seed |
| Kết quả chính | LSTM 86,48 ± 0,32%; GRU (chọn theo validation) 88,16 ± 0,18%; TF-IDF + LR 89,94% |
| So với baseline | TF-IDF + LR tốt hơn GRU 1,8 điểm, có ý nghĩa thống kê (McNemar, p < 0,001) |
| Điểm yếu chính | Review dài hơn 600 token, review khen chê lẫn lộn, review có điểm sát ngưỡng 4 hoặc 7 |
| Mục tiêu đăng ký | Đạt cả 6 mục tiêu M1–M6 |

*Bảng 1: Tóm tắt phạm vi, cách đánh giá và kết quả chính của đồ án.*

Kết quả cho thấy ba điều. Thứ nhất, độ dài cắt chuỗi `max_len` ảnh hưởng tới accuracy nhiều hơn việc đổi kiến trúc: tăng từ 250 lên 400 token làm mọi mô hình tăng 1,6–2,2 điểm. Thứ hai, trên IMDb một baseline cổ điển đọc toàn bộ review vẫn thắng các mô hình hồi quy học từ đầu. Thứ ba, lỗi của mô hình tập trung ở những review cần hiểu cấu trúc câu: đổi ý sau "but", phủ định nhiều tầng và mỉa mai. Đồ án vì vậy không dừng ở một con số accuracy, mà chỉ ra mô hình sai ở đâu và vì sao.

---

## Chương 1. Phân loại cảm xúc review IMDb bằng LSTM

### 1.1 Vấn đề và phạm vi

Lượng review phim trên các nền tảng như IMDb quá lớn để đọc và gán nhãn bằng tay. Một nền tảng review, một hãng phim hay bộ phận marketing cần biết nhanh khán giả đang khen hay chê. Bài toán nghe đơn giản nhưng có ba khó khăn. Review IMDb khá dài: trên tập train, trung bình 231,8 từ và trung vị 173 từ, và câu kết luận thường nằm ở cuối. Phủ định làm đổi nghĩa ("not bad" là khen). Người viết còn hay mỉa mai, hoặc khen diễn viên trước rồi chê cốt truyện ở câu cuối. Cách đếm từ khoá tích cực và tiêu cực sẽ đoán sai đúng những trường hợp này. Mạng hồi quy như LSTM đọc review theo thứ tự từ, nên về lý thuyết có thể nắm được phủ định và sự đổi giọng. Đồ án kiểm tra xem điều đó có đúng trên thực tế hay không.

Đề bài yêu cầu mô hình Embedding + LSTM + Linear, mở rộng với GRU, BiLSTM và GloVe. Nhóm bổ sung baseline TF-IDF + Logistic Regression để biết mô hình học sâu có thực sự tốt hơn một phương pháp cổ điển hay không, thêm BiLSTM với attention pooling, thí nghiệm về độ dài cắt chuỗi, phân tích lỗi theo nhóm tình huống, giải thích mô hình bằng occlusion và một demo. Phân loại nhiều mức (1–10 sao), review trung tính, văn bản tiếng Việt và triển khai thực tế nằm ngoài phạm vi. Đánh giá chéo trên bộ Rotten Tomatoes được để lại làm hướng phát triển.

Trước khi chạy, nhóm đặt sáu mục tiêu đo được trong bản đăng ký đề tài. Bảng 1.1 đặt chỉ tiêu cạnh kết quả thật.

| # | Mục tiêu | Chỉ tiêu đặt trước | Kết quả | Đạt |
| :--- | :--- | :--- | :--- | :---: |
| M1 | Mô hình Embedding + LSTM + Linear | Test accuracy ≥ 85% | 86,48 ± 0,32% | ✅ |
| M2 | Biến thể GRU, BiLSTM, GloVe | Mô hình tốt nhất ≥ 88%, macro-F1 ≥ 0,88 | GRU 88,16%, macro-F1 0,8816 | ✅ |
| M3 | So sánh với TF-IDF + LR | Cùng cách chia dữ liệu, báo trung thực kể cả khi thua | Baseline thắng, có kiểm định McNemar | ✅ |
| M4 | Phân tích lỗi theo nhóm | Mỗi nhóm có số liệu và ≥ 10 ví dụ sai có giải thích | 7 nhóm × 10 ví dụ, thêm 50 lỗi gán tay | ✅ |
| M5 | Demo | Chạy trên CPU, dưới 1 giây/review | Trung vị 60 ms, chậm nhất 199 ms | ✅ |
| M6 | Tái lập | 3 seed; chạy lại theo README lệch ≤ 1% | Chạy lại từ repo sạch ra đúng số | ✅ |

*Bảng 1.1: Mục tiêu đăng ký và kết quả. Chỉ tiêu được ghi trước khi huấn luyện để tránh chọn thước đo sau khi đã thấy kết quả.*

### 1.2 Dữ liệu mẫu và mô tả

#### 1.2.1 Nguồn và cấu trúc dữ liệu

Nhóm dùng Large Movie Review Dataset của Maas và cộng sự (2011), bộ dữ liệu công khai cho nghiên cứu. Bộ này có 50.000 review có nhãn, chia sẵn thành 25.000 review train và 25.000 review test, mỗi tập cân bằng 12.500 positive và 12.500 negative. Nhãn được suy ra từ điểm người viết chấm: điểm từ 4 trở xuống là negative, từ 7 trở lên là positive. Review điểm 5–6 không có trong bộ dữ liệu. Mỗi phim có tối đa 30 review, và tác giả đã tách để phim ở train và phim ở test không trùng nhau.

Ngoài nội dung review và nhãn, nhóm giữ thêm hai trường: điểm gốc (1–10) và mã phim. Điểm gốc chỉ dùng để phân tích lỗi, không đưa vào mô hình. Mã phim dùng để chia dữ liệu và kiểm tra rò rỉ. Nhóm chọn bản gốc của Stanford thay vì bản trên Hugging Face vì bản Hugging Face không có mã phim, nên không chia theo phim được. Embedding học sẵn là GloVe 6B 100 chiều (Pennington và cộng sự, 2014), giấy phép công khai.

Tập validation được tách từ train gốc theo phim, xem mục 1.3. Bảng 1.2 cho quy mô cuối cùng của từng tập.

| Tập | Lấy từ | Số review | % positive | Số phim | Dùng cho |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Train | Train gốc | 22.304 | 50,25% | 3.081 | Huấn luyện; xây vocab; fit TF-IDF |
| Validation | Train gốc | 2.473 | 49,94% | 343 | Chọn epoch, siêu tham số, mô hình |
| Test | Test gốc | 25.000 | 50,00% | 3.581 | Chạy một lần để báo cáo |

*Bảng 1.2: Quy mô các tập sau khi loại trùng. Nhãn gần như cân bằng ở cả ba tập, nên accuracy là thước đo dùng được, nhưng báo cáo vẫn trình bày cả hai chiều lỗi.*

#### 1.2.2 Khảo sát dữ liệu

Khảo sát được chạy lại trên dữ liệu đã loại trùng, riêng cho từng tập đã chia. Đặc điểm nổi bật nhất là độ dài. Phân bố độ dài lệch phải với đuôi dài (Hình 1.1): khoảng 41% review train dài hơn 200 từ, 13% dài hơn 400 từ và gần 5% dài hơn 600 từ; review dài nhất có 2.459 từ. Với mạng hồi quy, điều này có hai hệ quả. Mô hình phải cắt review ở một độ dài cố định, nên có thể mất câu kết luận ở cuối. Và chuỗi càng dài thì thông tin ở đầu càng khó giữ lại tới trạng thái cuối. Mục 1.5 chọn độ dài cắt bằng thí nghiệm thay vì đoán.

![Phân bố độ dài review](../../experiments/plots/eda/eda_length_hist.png)

*Hình 1.1: Phân bố độ dài review (số từ sau khi làm sạch) trên ba tập. Đường đứt đoạn đánh dấu các mốc 200, 400 và 600 từ.*

| Tập | Trung bình | Trung vị | P90 | P95 | > 200 từ | > 400 từ | > 600 từ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 231,8 | 173 | 455 | 593 | 40,8% | 13,2% | 4,8% |
| Validation | 231,3 | 173 | 448 | 589 | 41,7% | 12,6% | 4,8% |
| Test | 226,3 | 170 | 439 | 576 | 39,8% | 12,3% | 4,4% |

*Bảng 1.3: Thống kê độ dài review theo từ. Ba tập có phân bố gần như giống nhau, nên kết luận về độ dài rút ra trên validation áp dụng được cho test.*

Phủ định xuất hiện ở gần như mọi review: 89,5% review train có ít nhất một dấu hiệu như "not", "no", "never" hay "n't" (Hình 1.2). Tỷ lệ này cao hơn ở lớp negative (93,6%) so với lớp positive (85,4%), nhưng khoảng cách đó quá nhỏ để dùng làm tín hiệu. Mô hình phải hiểu phủ định đổi nghĩa từ đi sau nó, chứ không thể chỉ dựa vào việc "not" có mặt. Vì lý do này, bước tách từ được thiết kế để giữ "n't" thành một token riêng.

![Tỷ lệ review có phủ định](../../experiments/plots/eda/eda_negation_share.png)

*Hình 1.2: Tỷ lệ review có ít nhất một dấu hiệu phủ định, theo tập và nhãn.*

Các từ phổ biến nhất cũng cho thấy giới hạn của cách đếm từ (Hình 1.3). "Movie", "film" và "good" đứng đầu ở cả hai nhãn; riêng "good" xuất hiện 6.461 lần trong review negative và 6.725 lần trong review positive của tập train, vì hay đi cùng phủ định hoặc so sánh. Những từ phân biệt rõ là "bad" ở lớp negative và "great", "best", "love" ở lớp positive. Phân bố điểm thì dồn về hai đầu thang: điểm 1 và 10 chiếm khoảng 39% tập train, còn điểm 4 và 7, sát ngưỡng phân lớp, chiếm khoảng 21%.

![Từ phổ biến theo nhãn](../../experiments/plots/eda/eda_top_words.png)

*Hình 1.3: Các từ phổ biến nhất của từng nhãn sau khi bỏ stopword (gộp ba tập). Hai nhãn dùng chung phần lớn từ vựng thường gặp.*

#### 1.2.3 Dữ liệu mẫu đi kèm

Repo không phát tán lại toàn bộ dữ liệu, mà kèm hai bộ dữ liệu mẫu. Bộ thứ nhất gồm 100 review lấy từ tập test, 50 negative và 50 positive. Bộ này được chọn có chủ đích để chứa ca khó: review điểm 4 và 7, review có phủ định gần từ cảm xúc, review dài trên 500 từ và review rất ngắn, bên cạnh các review ngẫu nhiên. Bộ thứ hai gồm 30 câu nhóm tự viết **trước khi** có mô hình, chia đều 6 loại: khen rõ, chê rõ, phủ định, mỉa mai, khen chê lẫn lộn và câu ngoài lĩnh vực phim. Các câu được soạn nháp với trợ giúp của AI rồi nhóm duyệt và sửa nhãn. So với 50.000 review IMDb, không câu nào trùng nguyên văn. Bộ 30 câu dùng để thử độ bền của mô hình ở mục 1.7 và làm ví dụ trong demo.

### 1.3 Thiết kế chống rò rỉ dữ liệu

Một con số test chỉ có ý nghĩa khi mô hình chưa từng thấy dữ liệu test dưới bất kỳ hình thức nào. Với IMDb, rò rỉ có thể đi qua hai đường. Đường thứ nhất là review của cùng một phim nằm ở cả train và validation: mô hình có thể học tên phim, tên diễn viên thay vì học cảm xúc, làm validation trông tốt hơn thực tế. Đường thứ hai là review trùng nội dung: cùng một văn bản xuất hiện ở train và test thì mô hình chỉ cần nhớ.

Để chặn đường thứ nhất, validation được tách từ train gốc theo nhóm phim, bằng StratifiedGroupKFold 10 phần với seed 42 và lấy phần đầu tiên làm validation. Cách chia này giữ tỷ lệ nhãn và bảo đảm không phim nào nằm ở cả hai phía. Nhóm dùng lại đúng file chia của Lab 3, nên train và validation trùng với Lab 3, và kết quả DistilBERT của Lab 3 so sánh trực tiếp được.

Để chặn đường thứ hai, mỗi review được băm SHA-1 trên văn bản đã làm sạch. Quy tắc xử lý được chốt trước khi xem kết quả: tập test luôn giữ nguyên 25.000 review, mọi bản trùng đều bị loại ở phía train hoặc validation. Bảng 1.4 cho số lượng thực tế.

| Vấn đề phát hiện | Số lượng | Cách xử lý |
| :--- | ---: | :--- |
| Review trùng ngay trong train và validation | 98 | Giữ một bản |
| Review train hoặc validation trùng với test | 123 | Bỏ bản ở train/validation |
| Phim có review ở cả train và test | 1 phim (2 review train) | Bỏ 2 review train |
| **Tổng số review bị loại khỏi train/validation** | **223** | |
| Review trùng ngay trong test | 201 bản thừa | Giữ nguyên để test vẫn là bộ gốc |
| Nhóm trùng nội dung nhưng khác nhãn | 0 | Không cần xử lý |

*Bảng 1.4: Các vấn đề rò rỉ và trùng lặp được phát hiện, cùng cách xử lý. Sau khi xử lý, không còn nội dung hay mã phim nào chung giữa các tập.*

Phát hiện bất ngờ nhất là một phim (mã tt0406816) có 2 review ở train và 23 review ở test, dù tác giả bộ dữ liệu nói phim ở hai phía không trùng nhau. Đây là ngoại lệ của chính bộ dữ liệu, không phải lỗi chia. Bước chuẩn bị dữ liệu tự kiểm tra các điều kiện trên mỗi lần chạy và dừng ngay nếu có vi phạm. Vì thế các con số trong báo cáo gắn với một bộ dữ liệu sạch, không phụ thuộc vào việc người chạy có nhớ kiểm tra hay không.

Cuối cùng, giao thức đánh giá được giữ chặt. Hệ số `C` của baseline, độ dài cắt, epoch dừng và việc chọn mô hình chính đều dựa trên validation. Chỉ khi đã chọn xong, mỗi checkpoint mới chạy test đúng một lần, và nhóm không quay lại sửa mô hình sau khi xem kết quả test.

### 1.4 Kiến trúc mô hình

Tất cả mô hình học sâu dùng chung một khung. Review được làm sạch (bỏ thẻ `<br />`), đưa về chữ thường và tách thành token, trong đó "n't" được tách riêng để giữ phủ định. Vocab gồm 25.000 từ thường gặp nhất trong train, chỉ lấy từ xuất hiện ít nhất hai lần. Mỗi review được cắt hoặc đệm về 400 token. Embedding 100 chiều biến mỗi token thành vector. Một lớp hồi quy với 128 chiều ẩn đọc chuỗi vector, và lớp tuyến tính biến biểu diễn cuối cùng thành một logit; sigmoid của logit là xác suất positive. Chuỗi được đóng gói theo độ dài thật trước khi vào lớp hồi quy, nên mô hình không đọc phần đệm và trạng thái cuối đúng là trạng thái tại token cuối thật của review.

LSTM (Hochreiter và Schmidhuber, 1997) là mô hình bắt buộc của đề. Ngoài trạng thái ẩn, LSTM có một ô nhớ được cập nhật bằng phép cộng, điều khiển bởi ba cổng: cổng quên, cổng vào và cổng ra. Vì ô nhớ được cộng dồn thay vì nhân liên tiếp, gradient ít bị triệt tiêu khi lan ngược qua chuỗi dài. Đây là lý do LSTM được dùng cho văn bản dài như review IMDb. GRU (Cho và cộng sự, 2014) gộp cổng quên và cổng vào thành một cổng cập nhật và bỏ ô nhớ riêng, nên mỗi lớp có ba bộ trọng số thay vì bốn. BiLSTM chạy thêm một LSTM đọc ngược và ghép hai trạng thái cuối. GloVe thay embedding khởi tạo ngẫu nhiên bằng vector từ đã học sẵn trên 6 tỉ từ của Wikipedia và Gigaword; với vocab của nhóm, GloVe phủ 98,72% số từ. Attention pooling, thay vì chỉ lấy trạng thái cuối, tính một trọng số cho mọi vị trí rồi lấy tổng có trọng số, cho phép mô hình nhìn thẳng vào từ quan trọng ở bất kỳ đâu trong review.

| Mô hình | Ý tưởng chính | Kỳ vọng | Rủi ro |
| :--- | :--- | :--- | :--- |
| TF-IDF + LR | Tần suất từ và cụm 2 từ, phân loại tuyến tính | Đọc toàn bộ review, nhanh, cụm 2 từ bắt được "not good" | Không hiểu thứ tự từ ngoài cụm 2 từ |
| LSTM | Ô nhớ và 3 cổng, đọc tuần tự | Hiểu thứ tự từ, phủ định, đổi giọng | Phải nén cả review vào một vector cuối; dễ overfit |
| GRU | 2 cổng, không có ô nhớ riêng | Ít tham số, dễ tối ưu hơn | Cùng giới hạn "vector cuối" như LSTM |
| BiLSTM | Thêm chiều đọc ngược | Ngữ cảnh hai phía | Gấp đôi tính toán; chiều ngược kết thúc ở token đầu |
| GloVe | Vector từ học sẵn | Từ hiếm vẫn có nghĩa; đóng băng thì ít tham số | Chỉ học sẵn ở mức từ; fine-tune dễ làm hỏng |
| Attention pooling | Tổng có trọng số mọi vị trí | Không dồn thông tin qua 400 bước | Trọng số attention không chắc là lời giải thích đúng |

*Bảng 1.5: Cơ sở lý thuyết của các mô hình và kỳ vọng trước khi chạy. Mục 1.6 kiểm tra từng kỳ vọng này.*

Các mô hình được sắp xếp để mỗi mô hình chỉ khác **đúng một yếu tố** so với mô hình đứng trước nó (Bảng 1.6). Nhờ vậy, mỗi khác biệt về kết quả có thể quy về đúng một thay đổi: loại ô hồi quy, số chiều đọc, cách khởi tạo embedding, hoặc cách gộp thông tin.

| Mã | Mô hình | Khác mô hình trước ở | Số tham số |
| :--- | :--- | :--- | ---: |
| M0a | Majority | Luôn đoán lớp nhiều nhất trong train | 0 |
| M0b | TF-IDF (1–2 gram) + Logistic Regression | Chọn `C` trên validation | 398.265 |
| M1 | LSTM (đề bài) | — | 2.617.889 |
| M2 | GRU | LSTM → GRU | 2.588.449 |
| M3 | BiLSTM | 1 chiều → 2 chiều | 2.735.777 |
| M4a | BiLSTM + GloVe đóng băng | Embedding ngẫu nhiên → GloVe, không train embedding | 2.735.777 (train 235.777) |
| M4b | BiLSTM + GloVe fine-tune | Như M4a nhưng train tiếp embedding | 2.735.777 |
| E1 | BiLSTM + attention | Trạng thái cuối → attention pooling | 2.768.802 |

*Bảng 1.6: Danh mục mô hình. Phần lớn tham số của mô hình RNN nằm ở embedding (25.000 × 100 = 2,5 triệu), nên đóng băng GloVe giảm số tham số phải train xuống còn 8,6%.*

### 1.5 Huấn luyện và chốt độ dài chuỗi

Mọi mô hình RNN được huấn luyện với cùng cấu hình: hàm mất mát binary cross-entropy trên logit, Adam với learning rate 10⁻³ và weight decay 10⁻⁵, batch 64, dropout 0,5 trước lớp tuyến tính, và cắt chuẩn gradient ở 5,0. Huấn luyện tối đa 20 epoch và dừng sớm khi accuracy trên validation không tăng trong 3 epoch liên tiếp; checkpoint được giữ ở epoch có validation accuracy cao nhất. Toàn bộ 18 lần huấn luyện (6 mô hình × 3 seed 42, 123, 2025) chạy trên GPU Tesla T4 của Kaggle.

Nhóm chọn dừng sớm theo validation accuracy thay vì validation loss. Kinh nghiệm từ Lab 3 cho thấy validation loss có thể chạm đáy rất sớm rồi tăng, trong khi accuracy vẫn còn tăng thêm vài epoch: mô hình trở nên quá tự tin ở một số mẫu sai, nhưng tổng số mẫu đúng vẫn tăng. Hiện tượng này lặp lại trong đồ án: ở 12 trên 18 lần chạy, validation loss thấp nhất xuất hiện sớm hơn epoch có accuracy cao nhất. Hình 1.4 và Hình 1.5 cho thấy rõ điều đó. Train loss giảm đều, còn validation loss chạm đáy quanh epoch 4–8 rồi tăng lại, trong khi validation accuracy vẫn đi ngang hoặc nhích lên.

![Learning curve của GRU](../../experiments/plots/training/gru_curves.png)

*Hình 1.4: Learning curve của GRU, ba seed chồng lên nhau. Ngôi sao đánh dấu epoch có validation accuracy cao nhất, tức checkpoint được giữ lại.*

![Learning curve của LSTM](../../experiments/plots/training/lstm_curves.png)

*Hình 1.5: Learning curve của LSTM. So với GRU, LSTM hội tụ chậm hơn và không đều giữa các seed: một seed tốt nhất ở epoch 7, hai seed còn lại ở epoch 11.*

Quá trình huấn luyện ổn định. Cả 18 lần chạy đều dừng trước trần 20 epoch, trong khoảng epoch 6 đến 17. Chuẩn gradient trung bình mỗi epoch lớn nhất là 4,74, dưới ngưỡng cắt, nên không có hiện tượng nổ gradient. Tốc độ hội tụ khác nhau rõ theo kiến trúc: attention và GloVe fine-tune đạt tốt nhất sau 3–4 epoch, GRU sau 6–7 epoch, LSTM sau 7–11 epoch, còn GloVe đóng băng chậm nhất (9–14 epoch) vì chỉ một phần nhỏ tham số được cập nhật. Mọi mô hình đều overfit sớm: tại epoch tốt nhất, train accuracy cao hơn validation 2–10 điểm.

Siêu tham số cần cân nhắc nhất là độ dài cắt `max_len`. Mục 1.2.2 cho thấy cắt quá ngắn sẽ mất phần cuối của nhiều review, còn cắt quá dài làm huấn luyện chậm và chuỗi khó học hơn. Thay vì chọn theo cảm tính, nhóm chạy thử LSTM với bốn mức trên validation, với quy tắc đặt trước: lấy accuracy cao nhất, nhưng nếu chênh lệch dưới 0,5 điểm thì chọn mức ngắn hơn vì chạy nhanh hơn.

![Chốt max_len](../../experiments/plots/report/maxlen_pilot.png)

*Hình 1.6: Validation accuracy của LSTM (seed 42) theo độ dài cắt. Accuracy tăng mạnh tới 400 token rồi gần như đi ngang.*

| `max_len` | % review train bị cắt | Validation accuracy | Thời gian huấn luyện (s) |
| ---: | ---: | ---: | ---: |
| 200 | 52,3% | 83,02% | 162,2 |
| 250 | 38,6% | 83,74% | 138,7 |
| **400** | 18,7% | **86,01%** | 128,5 |
| 600 | 7,9% | 86,29% | 191,5 |

*Bảng 1.7: Bước chạy thử chọn độ dài cắt. Mức 600 chỉ hơn 400 là 0,28 điểm, dưới ngưỡng 0,5, nhưng huấn luyện lâu hơn gần 50%, nên nhóm chốt 400.*

Ở 400 token, chỉ 18,7% review train bị cắt. Nhóm thử thêm trên GRU xem nên giữ phần nào của các review bị cắt. Giữ phần cuối cho 88,64% validation accuracy, giữ cả đầu lẫn cuối cho 88,56%, tăng lên 600 token cho 88,52%, so với 88,27% khi giữ phần đầu. Các chênh lệch 0,3–0,4 điểm này nằm trong mức dao động giữa các seed, nên cách cắt mặc định được giữ nguyên.

Lần chạy đầu tiên của nhóm lại bỏ sót đúng bước chốt độ dài này và dùng mặc định 250 token. Khi phát hiện, nhóm chạy lại toàn bộ theo đúng kế hoạch. So sánh hai lần chạy (Bảng 1.8) cho một kết luận ngoài dự kiến: độ dài cắt ảnh hưởng tới kết quả nhiều hơn mọi thay đổi kiến trúc. Ở 250 token, chính LSTM theo đề bài còn không đạt chỉ tiêu 85%.

| Mô hình | Test acc, 250 token (lần 1, không dùng) | Test acc, 400 token (lần 2) | Chênh |
| :--- | ---: | ---: | ---: |
| LSTM | 84,92% | 86,48% | +1,56 |
| GRU | 86,58% | 88,16% | +1,58 |
| BiLSTM | 84,33% | 86,53% | +2,20 |
| BiLSTM + GloVe đóng băng | 86,21% | 87,87% | +1,66 |
| BiLSTM + GloVe fine-tune | 84,78% | 86,72% | +1,94 |
| BiLSTM + attention | 86,58% | 88,28% | +1,70 |

*Bảng 1.8: Ảnh hưởng của độ dài cắt lên cả sáu mô hình. Mọi số khác trong báo cáo là của lần chạy 2.*

### 1.6 Kết quả so sánh với baseline

#### 1.6.1 Kết quả chính

Bảng 1.9 và Hình 1.7 tổng hợp kết quả trên 25.000 review test. Với mô hình RNN, mỗi ô là trung bình ± độ lệch chuẩn của ba seed.

| Mô hình | Val acc | Test acc | Test macro-F1 | Test ROC-AUC | Tham số | Train/seed (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| M0a Majority | 49,94% | 50,00% | 0,3333 | 0,5000 | 0 | — |
| **M0b TF-IDF + LR** | **89,85%** | **89,94%** | **0,8994** | **0,9630** | 398.265 | 5,5 |
| M1 LSTM (đề bài) | 86,09 ± 0,33% | 86,48 ± 0,32% | 0,8648 | 0,9321 | 2.617.889 | 162,7 |
| **M2 GRU (được chọn)** | **88,27 ± 0,45%** | 88,16 ± 0,18% | 0,8816 | 0,9499 | 2.588.449 | 122,8 |
| M3 BiLSTM | 86,29 ± 0,93% | 86,53 ± 0,45% | 0,8652 | 0,9369 | 2.735.777 | 194,2 |
| M4a BiLSTM + GloVe đóng băng | 87,76 ± 0,31% | 87,87 ± 0,29% | 0,8787 | 0,9505 | 2.735.777 | 227,4 |
| M4b BiLSTM + GloVe fine-tune | 86,70 ± 0,65% | 86,72 ± 0,34% | 0,8670 | 0,9441 | 2.735.777 | 109,5 |
| E1 BiLSTM + attention | 88,26 ± 0,58% | 88,28 ± 0,16% | 0,8828 | 0,9527 | 2.768.802 | 171,2 |
| *DistilBERT (Lab 3, tham chiếu)* | — | *93,00–93,40%* | — | — | 66.955.010 | — |

*Bảng 1.9: Kết quả trên validation và test. DistilBERT là kết quả của Lab 3 trên cùng cách chia dữ liệu, chỉ để làm mốc tham chiếu, không được huấn luyện lại trong đồ án.*

![So sánh test accuracy](../../experiments/plots/report/model_comparison_test.png)

*Hình 1.7: Test accuracy của các mô hình (trung bình ± độ lệch chuẩn ba seed; baseline chạy một lần). Hai đường dọc là chỉ tiêu M1 (85%) và M2 (88%).*

Quy tắc chọn mô hình được đặt trước: mô hình có validation accuracy trung bình cao nhất. GRU đạt 88,27%, cao hơn BiLSTM + attention đúng 0,01 điểm, nên GRU được chọn làm mô hình chính. Trên test, attention lại cao hơn GRU 0,12 điểm. Cả hai chênh lệch đều nhỏ hơn nhiều so với độ lệch giữa các seed, nên thực chất hai mô hình ngang nhau. Nhóm giữ GRU theo đúng quy tắc, vì đổi lựa chọn sau khi xem test chính là dùng test để chọn mô hình.

#### 1.6.2 Đóng góp của từng thay đổi

Vì mỗi mô hình chỉ khác mô hình trước một yếu tố, có thể đọc riêng tác động của từng thay đổi (Bảng 1.10) và đối chiếu với kỳ vọng ở Bảng 1.5.

| Thay đổi | So với | Δ Val | Δ Test |
| :--- | :--- | ---: | ---: |
| LSTM → GRU | LSTM | +2,18 | +1,68 |
| Một chiều → hai chiều | LSTM | +0,20 | +0,05 |
| Embedding ngẫu nhiên → GloVe đóng băng | BiLSTM | +1,47 | +1,34 |
| Embedding ngẫu nhiên → GloVe fine-tune | BiLSTM | +0,41 | +0,19 |
| Trạng thái cuối → attention pooling | BiLSTM | +1,97 | +1,75 |

*Bảng 1.10: Tác động của từng thay đổi, tính bằng điểm phần trăm.*

**GRU tốt hơn LSTM khoảng 2 điểm**, dù ít hơn 29.440 tham số và huấn luyện nhanh hơn 25%. GRU cũng ổn định hơn: cả ba seed đều tốt nhất ở epoch 6–7, và validation loss tại điểm tốt nhất là 0,337 ± 0,005, so với 0,44 ± 0,07 của LSTM. Với chuỗi 400 token và khoảng 22 nghìn review, cấu trúc hai cổng gọn hơn dường như dễ tối ưu hơn.

**Đọc hai chiều gần như không giúp.** BiLSTM chỉ hơn LSTM 0,05 điểm test, nhỏ hơn nhiều so với độ lệch giữa các seed của chính nó (± 0,93 điểm validation, lớn nhất trong sáu mô hình). Đổi lại, BiLSTM tốn thêm 4,5% tham số và chậm hơn 19%. Lý do có thể là cảm xúc của review nằm chủ yếu ở từ khoá, không cần đọc ngược mới hiểu, và trạng thái cuối của chiều ngược chỉ nằm ở token đầu tiên của review.

**GloVe chỉ có ích khi được đóng băng.** Đóng băng GloVe tăng 1,34 điểm test và cho độ lệch giữa các seed nhỏ nhất (± 0,31). Vì chỉ 8,6% tham số được cập nhật, mô hình ít overfit hơn: train accuracy tại epoch tốt nhất khoảng 92%, thấp hơn các mô hình khác. Ngược lại, fine-tune GloVe mất gần hết lợi ích. Với learning rate 10⁻³, 2,5 triệu tham số embedding bị kéo lệch khỏi GloVe chỉ sau 3–4 epoch rồi overfit.

**Attention là thay đổi có lợi nhất trên BiLSTM** (+1,75 điểm test), và cho ROC-AUC cao nhất trong sáu mô hình (0,9527). Attention cũng hội tụ nhanh nhất, vì gradient đi thẳng tới các từ quan trọng thay vì phải lan ngược qua 400 bước. Kết quả này cho thấy điểm yếu của BiLSTM thường nằm ở việc chỉ dùng trạng thái cuối, không phải ở bản thân lớp hồi quy.

#### 1.6.3 So với TF-IDF + Logistic Regression

TF-IDF + Logistic Regression đạt 89,94% trên test, hơn GRU 1,8 điểm và hơn mọi mô hình RNN của nhóm. Để biết khác biệt này có thật hay do may rủi, nhóm dùng kiểm định McNemar trên cùng 25.000 review test, so GRU (seed 123, seed có validation cao nhất) với baseline (Bảng 1.11). Kiểm định chỉ dựa trên các review mà hai mô hình bất đồng: baseline đúng riêng 1.519 review, GRU đúng riêng 1.086 review. Thống kê χ² = 71,64, với p chính xác khoảng 2 × 10⁻¹⁷. Baseline tốt hơn có ý nghĩa thống kê.

| | Baseline đúng | Baseline sai |
| :--- | ---: | ---: |
| GRU đúng | 20.967 | 1.086 |
| GRU sai | 1.519 | 1.428 |

*Bảng 1.11: Bảng chéo đúng/sai của GRU và TF-IDF + LR trên test. McNemar chỉ dùng hai ô lệch nhau (1.086 và 1.519).*

Cả hai mô hình đều mắc hai chiều lỗi gần cân bằng (Bảng 1.12 và Hình 1.8), nên không lớp nào bị bỏ rơi. GRU nghiêng nhẹ về phía đoán negative: 1.516 review positive bị đoán là negative, so với 1.431 review negative bị đoán là positive. Đường ROC của GRU (Hình 1.9) có AUC 0,9487, thấp hơn baseline (0,9630). Nghĩa là baseline xếp hạng review theo mức độ tích cực tốt hơn, chứ không chỉ tốt hơn ở riêng ngưỡng 0,5.

| Mô hình | Dương tính giả | Âm tính giả | Precision neg | Recall neg | Precision pos | Recall pos |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| GRU (seed 123) | 1.431 | 1.516 | 0,880 | 0,886 | 0,885 | 0,879 |
| TF-IDF + LR | 1.303 | 1.211 | 0,902 | 0,896 | 0,897 | 0,903 |

*Bảng 1.12: Hai chiều lỗi trên test. Dương tính giả là review chê bị đoán là khen.*

![Confusion matrix GRU](../../experiments/plots/eval/gru_seed_123_test_cm.png)

*Hình 1.8: Confusion matrix của GRU trên 25.000 review test.*

![ROC GRU](../../experiments/plots/eval/gru_seed_123_test_roc.png)

*Hình 1.9: Đường ROC của GRU trên test (AUC = 0,9487).*

Có bốn lý do giải thích vì sao baseline thắng. Một, hai mô hình không nhận cùng đầu vào: TF-IDF đọc toàn bộ review, còn RNN chỉ thấy 400 token đầu. Mục 1.7 cho thấy trên các review dài hơn 600 token, GRU tụt xuống 80,8% trong khi baseline vẫn giữ 89,9%. Hai, phần lớn review IMDb có từ cảm xúc rõ ràng như "great", "worst", "boring" hay điểm "7/10", và các cụm hai từ của TF-IDF bắt được một phần phủ định như "not good". Ba, mô hình RNN phải tự học nghĩa của 25.000 từ chỉ từ 22 nghìn review, nên overfit nhanh; GloVe giúp được, nhưng GloVe chỉ học sẵn ở mức từ, không theo ngữ cảnh. Bốn, mốc DistilBERT của Lab 3 (93,0–93,4%) cho thấy phải học sẵn cả mạng theo ngữ cảnh mới vượt rõ TF-IDF trên IMDb. Cái giá là khoảng 67 triệu tham số, gấp 26 lần GRU.

Thua baseline không có nghĩa mô hình hồi quy vô ích. Trên các câu ngắn tự viết, GRU xử lý phủ định tốt hơn baseline (mục 1.7.2), và mô hình hồi quy cho phép giải thích dự đoán theo từng từ (mục 1.7.3). Tuy vậy, chính những câu khen chê lẫn lộn, nơi mô hình tuần tự được kỳ vọng làm tốt nhất, thì GRU vẫn sai nhiều.

### 1.7 Phân tích lỗi và giải thích mô hình

#### 1.7.1 Lỗi theo nhóm tình huống

GRU mắc 2.947 lỗi trên 25.000 review test (accuracy 88,21%). Để biết lỗi tập trung ở đâu, nhóm chia review theo sáu nhóm tình huống đã định nghĩa trong bản đăng ký, rồi so accuracy của GRU với baseline trên cùng các review đó (Bảng 1.13, Hình 1.10). Việc gán nhóm dùng quy tắc tự động: độ dài theo số token; số lần xuất hiện từ phủ định; có từ nối đổi ý ("but", "however", "although"…) nằm trong 30% cuối review; dấu hiệu mỉa mai qua từ khoá và dấu nháy quanh lời khen; điểm gốc sát ngưỡng (4, 7) hay cực trị (1, 10); và tỷ lệ từ ngoài vocab. Phân tích chỉ để mô tả, nhóm không quay lại sửa mô hình.

| Nhóm | Nhóm con | Số review | GRU | TF-IDF + LR | Chênh |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Độ dài (token) | < 100 | 2.290 | 88,9% | 90,8% | −1,9 |
| | 100–300 | 15.529 | 89,3% | 90,1% | −0,8 |
| | 300–600 | 5.342 | 87,4% | 89,1% | −1,7 |
| | **> 600** | 1.839 | **80,8%** | 89,9% | **−9,1** |
| Phủ định (số lần) | 0–2 | 11.207 | 89,3% | 90,5% | −1,3 |
| | 6 trở lên | 5.353 | 85,8% | 89,6% | −3,8 |
| Đổi ý cuối bài | Có | 11.795 | 86,7% | 88,6% | −1,9 |
| | Không | 13.205 | 89,6% | 91,1% | −1,6 |
| Dấu hiệu mỉa mai | Có | 590 | 88,8% | 91,5% | −2,7 |
| Điểm gốc | Cực trị (1, 10) | 10.021 | 92,4% | 94,4% | −2,0 |
| | **Sát ngưỡng (4, 7)** | 4.942 | **78,9%** | 79,3% | −0,4 |
| Tỷ lệ từ ngoài vocab | < 1% | 9.037 | 89,5% | 91,6% | −2,0 |
| | > 3% | 4.305 | 85,9% | 87,6% | −1,7 |

*Bảng 1.13: Accuracy theo nhóm tình huống trên test. Nhóm review dài là nơi khoảng cách với baseline lớn nhất.*

![Accuracy theo nhóm](../../experiments/plots/error_analysis/acc_by_group.png)

*Hình 1.10: Accuracy của GRU và baseline theo từng nhóm tình huống.*

Ba điểm nổi bật. Một, **review dài là điểm yếu riêng của mô hình hồi quy.** Khoảng cách với baseline dưới 2 điểm ở review ngắn và vừa, nhưng tăng lên 9,1 điểm ở review dài hơn 600 token. Baseline không bị cắt nên không giảm theo độ dài. Hai, **review có điểm sát ngưỡng khó với cả hai mô hình** (khoảng 79%). Review điểm 4 hoặc 7 thường tự khen chê lẫn lộn, nên đây là giới hạn của dữ liệu nhiều hơn của mô hình. Ba, **review nhiều phủ định** làm GRU kém baseline 3,8 điểm, gấp đôi mức chênh trung bình.

Để hiểu nguyên nhân cụ thể, nhóm đọc và gán nhãn tay cho 50 lỗi (Bảng 1.14). 50 lỗi này được lấy ngẫu nhiên trong nhóm lỗi có từ đổi ý cuối bài hoặc dấu hiệu mỉa mai (1.591 trên 2.947 lỗi), vì đây là các ca khó cần soi kỹ. Do đó tỷ lệ trong bảng mô tả nhóm khó này, không đại diện cho toàn bộ lỗi.

| Nguyên nhân | Số lỗi | Tỷ lệ |
| :--- | ---: | ---: |
| Khen chê lẫn lộn | 14 | 28% |
| Phủ định bị đọc theo nghĩa đen | 9 | 18% |
| Khác (nhầm phần kể chuyện với lời đánh giá, ít tín hiệu) | 8 | 16% |
| Lời khen/chê nhắm vào thứ khác bộ phim | 6 | 12% |
| Mỉa mai | 6 | 12% |
| Kết luận nằm sau token 400, bị cắt mất | 4 | 8% |
| Nhiễu nhãn: nội dung ngược với điểm người viết chấm | 3 | 6% |

*Bảng 1.14: Nguyên nhân của 50 lỗi được gán tay. Đây là giả thuyết của người đọc, được kiểm chứng một phần bằng occlusion ở mục 1.7.3.*

Ba ví dụ minh hoạ cho các nhóm lỗi chính. Review `test_neg_8319` dài 871 token, khen diễn xuất và hình ảnh ở phần đầu, còn kết luận chê ("rotten by the end", 1.5/4) nằm ở cuối, sau điểm cắt 400 token; mô hình đoán positive với xác suất 99,8%. Review `test_neg_90` viết "not given a 1 (awful) vote" rồi khen diễn xuất "superb", "lovely"; mô hình bám vào lời khen diễn viên và bỏ qua lời chê cốt truyện. Review `test_neg_3794` ghi "excellent movie… Highly Recommended: 7/10" nhưng nhãn gốc là điểm 4. Ở ví dụ này, mô hình đúng về nội dung, còn nhãn thì sai.

#### 1.7.2 Ba mươi câu tự viết

Bộ 30 câu tự viết kiểm tra mô hình trên các câu ngắn và rõ chủ đích (Bảng 1.15). Năm câu ngoài lĩnh vực phim chỉ dùng để xem dự đoán, không tính accuracy.

| Loại câu (5 câu mỗi loại) | GRU | TF-IDF + LR |
| :--- | ---: | ---: |
| Khen rõ | 3/5 | 5/5 |
| Chê rõ | 5/5 | 5/5 |
| Phủ định (ví dụ "not a bad film at all") | **5/5** | 3/5 |
| Mỉa mai | 2/5 | 1/5 |
| Khen chê lẫn lộn | **1/5** | 1/5 |
| **Tổng 25 câu được chấm** | **16/25 (64%)** | 15/25 (60%) |

*Bảng 1.15: Kết quả trên các câu tự viết. GRU hiểu phủ định trên câu ngắn tốt hơn baseline, nhưng cả hai đều gần như hỏng ở câu khen chê lẫn lộn.*

Kết quả phủ định là điểm mạnh đúng như kỳ vọng của mô hình tuần tự. Nhưng nhóm khen chê lẫn lộn cho thấy mô hình chưa nắm được trọng tâm của câu. Nhóm thử thêm cả sáu checkpoint của GRU và BiLSTM + attention trên năm câu này: mỗi checkpoint chỉ đúng 1–2 câu, và attention không xử lý đổi ý tốt hơn GRU.

#### 1.7.3 Mô hình dựa vào tín hiệu nào?

Để biết mô hình dựa vào đâu khi quyết định, nhóm dùng occlusion: lần lượt thay từng từ bằng token "không biết" và đo xác suất dự đoán thay đổi bao nhiêu. Từ làm xác suất thay đổi nhiều là từ quan trọng. Một phương pháp giải thích chỉ đáng tin nếu nó chỉ đúng những từ mô hình thực sự dùng, nên nhóm kiểm chứng bằng deletion test trên 300 review validation: bỏ k từ quan trọng nhất theo occlusion, rồi so với bỏ k từ ngẫu nhiên (Bảng 1.16, Hình 1.11).

| Số từ bị bỏ | Độ tự tin giảm (theo occlusion) | Độ tự tin giảm (ngẫu nhiên) | Đổi nhãn (theo occlusion) | Đổi nhãn (ngẫu nhiên) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0,123 | 0,002 | 17,0% | 0,7% |
| 3 | 0,252 | 0,005 | 30,0% | 1,3% |
| 5 | 0,354 | 0,015 | **39,3%** | **3,7%** |
| 10 | 0,521 | 0,032 | 59,0% | 5,3% |

*Bảng 1.16: Deletion test. Bỏ 5 từ quan trọng nhất làm 39,3% dự đoán đổi nhãn, gấp khoảng 10 lần so với bỏ 5 từ ngẫu nhiên.*

![Deletion test](../../experiments/plots/explain/deletion_test.png)

*Hình 1.11: Độ tự tin giảm theo số từ bị bỏ. Đường cam: bỏ theo thứ tự quan trọng của occlusion; đường xanh: bỏ ngẫu nhiên.*

Kết quả xác nhận occlusion chỉ đúng từ mô hình dựa vào, và cho thấy quyết định của mô hình tập trung vào một vài từ. Những từ có ảnh hưởng lớn nhất phần lớn là từ cảm xúc đúng nghĩa: "awesome", "gorgeous", "compelling", "enjoyable" đẩy về positive; "disappointing", "poorly", "laughable", "boring", "worst", "awful" đẩy về negative. Đáng chú ý, các con số "7", "8" nằm trong nhóm đẩy về positive và "4" trong nhóm đẩy về negative. Mô hình đã học dùng cả điểm người viết tự ghi trong review ("7/10", "4 out of 10"). Đây là tín hiệu có thật trong dữ liệu, nhưng là một dạng đường tắt: trên review không ghi điểm, mô hình mất tín hiệu này.

Nhóm kiểm tra thêm hai đường tắt khác. Khi che toàn bộ tên riêng (trung bình 14,9 token mỗi review), xác suất thay đổi trung bình 0,069, không lớn hơn khi che cùng số từ ngẫu nhiên (0,078). Vậy mô hình không dựa vào tên diễn viên hay tên phim. Độ dài review gần như không tương quan với xác suất positive (Spearman ρ = −0,04, p = 0,46), nhưng tương quan yếu với độ tự tin (ρ = −0,13, p = 0,02): review càng dài, mô hình càng kém chắc chắn, khớp với mục 1.7.1.

Hình 1.12 và Hình 1.13 minh hoạ hai kiểu lỗi đã nêu. Ở review `test_neg_5453`, kết luận "not very satisfying" nằm ở cuối bài: mô hình dựa gần như hoàn toàn vào "satisfying", bỏ qua "not", và đoán positive với xác suất 99,6%. Ở câu tự viết khen chê lẫn lộn, lời khen ở nửa đầu áp đảo phần chê sau "but".

![Occlusion trên một lỗi phủ định](../../experiments/plots/explain/occlusion_sample_wrong_test_neg_5453.png)

*Hình 1.12: Occlusion trên review `test_neg_5453` (nhãn negative, mô hình đoán positive). Màu xanh đậm là từ đẩy mạnh về positive.*

![Occlusion trên câu khen chê lẫn lộn](../../experiments/plots/explain/occlusion_hand_mixed_20.png)

*Hình 1.13: Occlusion trên một câu tự viết khen chê lẫn lộn. Phần chê sau "but" gần như không ảnh hưởng tới dự đoán.*

#### 1.7.4 Hướng xử lý cho từng nhóm lỗi

Mỗi nhóm lỗi gợi ý một hướng cải thiện khác nhau (Bảng 1.17). Một số hướng đã được thử trong đồ án; các hướng còn lại là đề xuất.

| Nhóm lỗi | Nguyên nhân chính | Hướng xử lý |
| :--- | :--- | :--- |
| Review dài, kết luận bị cắt | Chỉ đọc 400 token đầu | Đã thử giữ phần cuối hoặc đầu + cuối: không khác biệt rõ. Đề xuất: chia review thành đoạn rồi gộp, hoặc kết hợp với TF-IDF cho review dài |
| Khen chê lẫn lộn, đổi ý sau "but" | Biểu diễn cuối không giữ được trọng tâm câu | Đã thử attention: không cải thiện trên câu tự viết. Đề xuất: thêm dữ liệu có đổi ý; dùng mô hình học sẵn theo ngữ cảnh |
| Phủ định | Phủ định xa từ bị phủ định, nhiều tầng | Đã giữ "n't" khi tách từ. Đề xuất: tăng dữ liệu bằng câu đảo phủ định |
| Mỉa mai | Nghĩa ngược với lời, cần kiến thức ngoài câu | Vượt khả năng của mô hình mức từ; cần mô hình học sẵn lớn |
| Điểm sát ngưỡng | Bản thân review nửa khen nửa chê | Trả thêm mức "không chắc chắn" khi xác suất gần 0,5 |
| Lời đánh giá nhắm vào thứ khác | Khen hoặc chê diễn viên, nhạc, phim khác | Phân tích cảm xúc theo khía cạnh |
| Từ hiếm, từ ngoài vocab | Vocab 25.000 từ từ train | Đã thử GloVe đóng băng (+1,3 điểm). Đề xuất: tách từ con (subword) |
| Nhiễu nhãn | Người viết chọn sai điểm | Lọc review có điểm tự ghi trái với nhãn trước khi huấn luyện |

*Bảng 1.17: Hướng xử lý cho từng nhóm lỗi.*

### 1.8 Giới hạn và bài học

Kết quả của đồ án cần được đọc trong các giới hạn sau. Mô hình hồi quy tốt nhất vẫn thua một baseline đơn giản, có ý nghĩa thống kê. Muốn vượt rõ thì phải dùng mô hình học sẵn theo ngữ cảnh. Mô hình chưa nắm được cấu trúc câu: khen chê lẫn lộn, phủ định nhiều tầng và mỉa mai vẫn là nguồn lỗi chính. Việc cắt ở 400 token làm 18,7% review train mất phần cuối, và nhóm review trên 600 token chỉ đúng 80,8%. Mô hình còn dựa một phần vào điểm người viết tự ghi trong review, nên trên review không có điểm, độ chính xác có thể thấp hơn con số báo cáo.

Về dữ liệu, IMDb chỉ có review phân cực (điểm ≤ 4 hoặc ≥ 7). Mô hình chưa từng gặp review trung tính, và chỉ được huấn luyện trên review phim tiếng Anh, nên kết quả trên lĩnh vực khác chỉ mang tính tham khảo. Tập test được giữ nguyên nên còn 201 bản trùng nội bộ; các chênh lệch rất nhỏ trên test cần được đọc thận trọng. Về độ ổn định, độ lệch giữa các seed (tới ± 0,93 điểm validation) lớn hơn một số khác biệt giữa các mô hình, và thí nghiệm cách cắt chỉ chạy một seed. Phân tích lỗi bằng tay chỉ có 50 lỗi, lấy có chủ đích trong nhóm khó.

Bài học lớn nhất của đồ án là về quy trình: **thiết kế cách đánh giá trước, rồi mới tối ưu mô hình.** Chia theo phim, loại trùng và chỉ chạy test một lần khiến các con số đáng tin. Quy tắc chọn trên validation giúp nhóm giữ lựa chọn GRU, dù attention cao hơn một chút trên test. Ngược lại, việc bỏ sót bước chốt độ dài ở lần chạy đầu tiên cho thấy một bước nhỏ trong kế hoạch có thể thay đổi kết luận nhiều hơn mọi lựa chọn kiến trúc.

---

## Chương 2. Sản phẩm: mã nguồn, cài đặt và demo

### 2.1 Mã nguồn

Mã nguồn được tổ chức theo từng bước của pipeline, mỗi bước đọc đầu vào từ kết quả của bước trước và ghi kết quả ra một thư mục kết quả chung (Bảng 2.1). Mọi mô hình hồi quy dùng chung một lớp `SentimentRNN`, được tham số hoá bằng loại ô hồi quy, số chiều đọc, cách khởi tạo embedding và cách gộp thông tin. Mỗi mô hình là một file cấu hình riêng, nên thay mô hình không cần sửa code. Nhờ đó, nguyên tắc "mỗi mô hình chỉ khác một yếu tố" ở mục 1.4 được bảo đảm ngay trong cấu trúc code.

| Thành phần | Chức năng |
| :--- | :--- |
| `src/data` | Tải IMDb, làm sạch, chia theo phim, loại trùng, khảo sát dữ liệu, tách từ, vocab |
| `src/models` | Baseline (Majority, TF-IDF + LR), `SentimentRNN`, nạp GloVe |
| `src/train.py`, `src/training` | Vòng huấn luyện, dừng sớm theo validation accuracy, lưu checkpoint |
| `src/evaluate.py`, `src/eval` | Chỉ số đánh giá, bảng so sánh, McNemar, phân tích lỗi, occlusion |
| `src/predict.py`, `src/demo` | Hàm dự đoán dùng chung, ứng dụng demo, đo thời gian |
| `configs/` | Một file cấu hình cho mỗi mô hình |
| `tests/` | 98 kiểm thử tự động |
| `notebooks/` | Notebook trình bày tiếng Việt, chỉ đọc lại kết quả, không huấn luyện lại |

*Bảng 2.1: Các thành phần chính của mã nguồn.*

Bộ 98 kiểm thử chạy không cần dữ liệu thật. Các kiểm thử bảo đảm những tính chất mà kết quả phụ thuộc vào: đầu ra của mô hình đúng kích thước, mô hình học thuộc được một batch nhỏ (dấu hiệu vòng huấn luyện đúng), lưu rồi nạp lại checkpoint cho cùng dự đoán, quy tắc loại trùng và chia dữ liệu không để lọt rò rỉ, và hàm dự đoán của demo trả đúng định dạng.

### 2.2 Hướng dẫn cài đặt và chạy

Dự án chạy với Python và PyTorch. Sau khi tải repo, tạo môi trường ảo và cài các thư viện trong `requirements.txt`, trong đó các thư viện ảnh hưởng tới kết quả xử lý dữ liệu đã được cố định phiên bản. Bước huấn luyện nên chạy trên GPU (trên Kaggle T4, mỗi lần huấn luyện mất khoảng 2–4 phút); các bước còn lại chạy được trên CPU. Toàn bộ pipeline gồm sáu bước, chạy theo thứ tự từ thư mục gốc của repo (Bảng 2.2). Lệnh đầy đủ và các tuỳ chọn được ghi trong `README.md`.

| Bước | Lệnh chính | Kết quả |
| :--- | :--- | :--- |
| 1. Dữ liệu | `python -m src.data.download`, `python -m src.data.prepare`, `python -m src.data.eda` | Dữ liệu đã làm sạch, chia và loại trùng; thống kê và hình khảo sát |
| 2. Baseline | `python -m src.models.baseline` | Majority và TF-IDF + LR, chọn `C` trên validation |
| 3. Huấn luyện | `python -m src.train --config configs/gru.yaml --seed 42` | Checkpoint và lịch sử huấn luyện (lặp cho 6 mô hình × 3 seed) |
| 4. Đánh giá | `python -m src.evaluate --compare --split val`, sau đó `--split test` | Bảng so sánh validation, rồi test một lần; McNemar |
| 5. Phân tích | `python -m src.eval.error_analysis`, `python -m src.eval.explain` | Lỗi theo nhóm, ví dụ lỗi, occlusion, deletion test |
| 6. Demo | `python -m src.demo.app` | Giao diện tại địa chỉ `http://127.0.0.1:7860` |

*Bảng 2.2: Các bước chạy lại toàn bộ đồ án.*

Để kiểm tra mục tiêu tái lập (M6), nhóm tải lại repo vào một máy Kaggle sạch và làm đúng theo hướng dẫn cho GRU seed 42, từ tải dữ liệu tới đánh giá test. Lần chạy lại cho đúng validation accuracy 88,27% và test accuracy 87,96% như lần chạy chính. Mã băm nội dung của dữ liệu đã xử lý cũng trùng khớp, tức bước chuẩn bị dữ liệu cho ra cùng một bộ dữ liệu trên máy khác. Checkpoint không nằm trong repo vì dung lượng lớn. Muốn chạy demo ngay mà không huấn luyện lại, cần chép checkpoint GRU vào thư mục checkpoint của dự án.

### 2.3 Demo

Demo là một ứng dụng web viết bằng Gradio, dùng mô hình GRU seed 123. Người dùng nhập một review tiếng Anh và nhận lại nhãn dự đoán, xác suất của từng lớp, thời gian suy luận, và từng từ của review được tô màu theo occlusion: xanh là từ đẩy về positive, đỏ là từ đẩy về negative. Demo có sẵn các câu ví dụ lấy từ hai bộ dữ liệu mẫu để bấm thử. Demo không có logic dự đoán riêng mà gọi đúng hàm dự đoán dùng trong đánh giá, nên những gì người dùng thấy khớp với kết quả đã báo cáo.

![Demo: câu khen](../../experiments/plots/demo/demo_screenshot.png)

*Hình 2.1: Một câu khen rõ ràng được đoán positive với xác suất 96%. Các từ "believable", "emotional", "performance" được tô xanh.*

Hình 2.2 cho thấy demo cũng làm lộ điểm yếu của mô hình. Câu "The lead actor is excellent and the visuals are impressive, but the repetitive plot makes the overall experience exhausting" có ý chính là chê, nằm sau "but". Nhưng mô hình đoán positive với xác suất 97%: "excellent" và "impressive" kéo về positive, còn "repetitive" và "exhausting" không được tô đỏ. Đây đúng là kiểu lỗi khen chê lẫn lộn đã phân tích ở mục 1.7.

![Demo: câu đổi ý sau "but"](../../experiments/plots/demo/demo_screenshot_2.png)

*Hình 2.2: Một lỗi điển hình: câu chê sau "but" vẫn bị đoán positive.*

Mục tiêu M5 yêu cầu demo chạy trên CPU với dưới 1 giây mỗi review. Nhóm đo trên 130 review (100 review mẫu và 30 câu tự viết), trên CPU Intel với mô hình đã nạp sẵn, tính cả dự đoán, occlusion và dựng phần tô màu (Bảng 2.3). Mọi review đều xử lý xong dưới 1 giây; review dài nhất có 1.235 token.

| Chỉ số | Giá trị |
| :--- | ---: |
| Trung vị | 59,9 ms |
| Phân vị 95 | 96,1 ms |
| Chậm nhất | 199,4 ms |
| Tỷ lệ review dưới 1 giây | 100% |

*Bảng 2.3: Thời gian xử lý một review trên CPU.*

---

## Chương 3. Tổng hợp và kết luận

### 3.1 Chuỗi bằng chứng

Đồ án xây dựng một chuỗi liền mạch từ dữ liệu tới diễn giải. Khảo sát dữ liệu chỉ ra hai thách thức chính, review dài và phủ định phổ biến, và từ đó định hướng thiết kế: tách riêng "n't" khi tách từ, chọn độ dài cắt bằng thí nghiệm. Thiết kế chống rò rỉ (chia theo phim, loại 223 review trùng, giữ nguyên test) bảo đảm con số test đo khả năng tổng quát hoá chứ không đo trí nhớ. Chuỗi mô hình chỉ khác nhau một yếu tố mỗi bước cho phép quy từng khác biệt về đúng nguyên nhân. Kiểm định McNemar tách khác biệt thật khỏi dao động ngẫu nhiên. Cuối cùng, phân tích lỗi theo nhóm và occlusion nối các con số với hành vi cụ thể của mô hình: mô hình sai ở review dài vì bị cắt, sai ở câu đổi ý vì biểu diễn cuối không giữ được trọng tâm, và dựa một phần vào điểm tự ghi trong review.

Các mô hình đóng góp những bằng chứng khác nhau. GRU cho thấy cấu trúc hồi quy gọn hơn lại dễ tối ưu hơn trên dữ liệu vừa phải. GloVe đóng băng cho thấy tri thức học sẵn giúp giảm overfit, nhưng chỉ khi không bị phá bởi fine-tune. Attention cho thấy điểm nghẽn của BiLSTM nằm ở cách gộp thông tin chứ không ở lớp hồi quy. Baseline TF-IDF cho thấy với dữ liệu nhiều từ khoá như IMDb, đọc được toàn bộ review đáng giá hơn hiểu thứ tự của một phần review.

### 3.2 Kết luận

Mô hình Embedding + LSTM + Linear theo đề bài đạt 86,48% trên test IMDb. GRU, mô hình tốt nhất theo validation, đạt 88,16% với ít tham số hơn và huấn luyện nhanh hơn. Cả sáu mục tiêu đăng ký đều đạt. Tuy vậy, TF-IDF + Logistic Regression vẫn tốt hơn mọi mô hình hồi quy học từ đầu (89,94%), và khác biệt này có ý nghĩa thống kê. Các con số trên chỉ có giá trị đi kèm cách chia dữ liệu, độ dài cắt 400 token và quy tắc chọn trên validation đã nêu.

Kết luận có thể mang sang bài toán khác là cách đánh giá phải đi trước việc tối ưu mô hình. Accuracy chỉ thuyết phục khi rò rỉ đã được loại bỏ, khi các ca khó được báo riêng, và khi khác biệt giữa các mô hình được kiểm định. Trong các giới hạn đó, mô hình hồi quy là một bộ phân loại cảm xúc nhẹ và nhanh, chạy dưới 0,2 giây trên CPU. Hiểu câu đổi ý, mỉa mai và review dài vẫn là việc của các mô hình học sẵn theo ngữ cảnh, và là hướng phát triển tiếp theo của đồ án.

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
10. Nguyễn Thị Khánh Tiên. *Bài giảng Học sâu, Chương 6: Recurrent Neural Networks.* Trường Đại học Giao thông Vận tải TP.HCM.

---

## Phụ lục

### A. Bản đăng ký đề tài

| Mục đăng ký | Nội dung | Trong báo cáo |
| :--- | :--- | :--- |
| 1. Tên đề tài | Phân loại cảm xúc review phim IMDb bằng LSTM, so sánh GRU, BiLSTM, GloVe | Mục 1.1 |
| 2. Hướng chính | AI dự đoán | Mục 1.1 |
| 3. Người sử dụng và vấn đề | Nền tảng review, hãng phim, sinh viên NLP; review dài, phủ định, mỉa mai | Mục 1.1 |
| 4. Mục tiêu | M1–M6 | Bảng 1.1 |
| 5. Dữ liệu | IMDb (Maas 2011), GloVe 6B 100d; phương án thay thế trên Hugging Face | Mục 1.2 |
| 6. Phạm vi | Bắt buộc, mở rộng, ngoài phạm vi | Mục 1.1 |
| 7. Phương pháp | Baseline Majority, TF-IDF + LR; LSTM, GRU, BiLSTM, GloVe | Mục 1.4 |
| 8. Sản phẩm | Mã nguồn, mô hình, demo, dữ liệu mẫu, tài liệu, kiểm thử | Chương 2 |
| 9. Đánh giá | Accuracy, F1, ROC-AUC, confusion matrix; chia theo phim; 3 seed; nhóm tình huống | Mục 1.3, 1.6, 1.7 |
| 10. Kế hoạch và rủi ro | Rủi ro và cách xử lý | Phụ lục B |

*Bảng A.1: Đối chiếu bản đăng ký đề tài với nội dung báo cáo.*

### B. Rủi ro đã gặp

| Rủi ro | Điều đã xảy ra | Cách xử lý |
| :--- | :--- | :--- |
| Không có GPU | Máy cá nhân không đủ để huấn luyện 18 lần | Huấn luyện trên Kaggle Tesla T4; demo chạy trên CPU |
| Rò rỉ dữ liệu | 123 review train/validation trùng test; 1 phim ở cả train và test | Loại khỏi train/validation, giữ nguyên test |
| Làm sai thứ tự kế hoạch | Lần chạy 1 bỏ sót bước chốt độ dài cắt | Chạy lại toàn bộ đúng kế hoạch; giữ số lần 1 để so sánh |
| Mô hình thua baseline | TF-IDF + LR hơn mọi mô hình hồi quy | Báo cáo trung thực, kiểm định McNemar, phân tích nguyên nhân |
| File GloVe lớn | Khoảng 822 MB | Chỉ giữ các vector của từ có trong vocab |

*Bảng B.1: Rủi ro đã gặp và cách nhóm xử lý.*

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

*Bảng C.1: Kết quả từng lần huấn luyện. Các mô hình GloVe và attention đều dùng BiLSTM làm nền.*

### D. Nguồn số liệu

Mọi con số trong báo cáo được đọc từ thư mục `experiments/results/` của repo <https://github.com/pptthu/LSTM_PJ>.

| Nội dung | File nguồn |
| :--- | :--- |
| Quy mô các tập, loại trùng, rò rỉ (Bảng 1.2, 1.4) | `data_prep/prepare_stats.json` |
| Khảo sát dữ liệu (Bảng 1.3, Hình 1.1–1.3) | `eda/*.csv` |
| Tỷ lệ phủ GloVe, tỷ lệ review bị cắt | `data_prep/glove_coverage.json`, `data_prep/truncation_by_maxlen.json` |
| Chốt độ dài cắt (Bảng 1.7, Hình 1.6) | `pilot_decision.json`, `maxlen_comparison.csv` |
| Lần chạy 1 (Bảng 1.8) | `run1_maxlen250/comparison_test.csv` |
| Kết quả chính (Bảng 1.9, 1.10, Hình 1.7) | `comparison_val.csv`, `comparison_test.csv`, `<mô hình>/summary.json`, `<mô hình>/test_summary.json` |
| McNemar, hai chiều lỗi (Bảng 1.11, 1.12) | `mcnemar.json`, `gru/seed_123/test_metrics.json`, `baseline/test_metrics.json` |
| Phân tích lỗi (Bảng 1.13–1.15) | `error_analysis/by_group.csv`, `manual_label_50.csv`, `error_examples.csv`, `summary.json`, `handwritten_mixed_by_checkpoint.csv` |
| Giải thích mô hình (Bảng 1.16) | `explain/summary.json`, `explain/top_tokens_val.csv` |
| Tái lập (mục 2.2) | `repro/m6_gru_seed42.json` |
| Thời gian demo (Bảng 2.3) | `demo/latency.json` |
| Từng seed (Bảng C.1) | `<mô hình>/seed_*/metrics.json`, `test_metrics.json` |

*Bảng D.1: Nguồn của các con số trong báo cáo.*
