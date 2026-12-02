# Đồ Án Cơ Sở Ngành CNTT - Đề tài : Xây dựng Chỉ mục ngược và Xếp hạng TF-IDF / BM25

- **Trường:** Đại học Nha Trang (Nha Trang University - NTU) - Khoa Công nghệ Thông tin
- **Giảng viên hướng dẫn:** Thầy Ngô Nguyễn Tường Nghi
- **Sinh viên thực hiện:** Phan Nguyễn Ngọc Thiện – MSSV: `66133552` (Lớp `66CNPM`)

---

## 1. Cấu trúc thư mục dự án

```text
DACSN_DeTai_InvertedIndex_BM25/
├── .gitignore                  # Loại trừ __pycache__/, *.pyc và các tệp tạm khỏi kho lưu trữ Git
├── preprocessor.py             # Module 1: Tiền xử lý văn bản tiếng Việt (Normalization, Word Segmentation, Stopwords)
├── inverted_index.py           # Module 2: Cấu trúc dữ liệu Chỉ mục ngược (InvertedIndex tự cài bằng bảng băm)
├── ranker.py                   # Module 3: Bộ xếp hạng TFIDFRanker và BM25Ranker (tự cài công thức toán học + Min-Heap)
├── evaluator.py                # Module 4: Độ đo Recall@k, MRR, so sánh khác biệt xếp hạng & đo thời gian truy vấn (ms)
├── baseline_compare.py         # Module 5: Đối chứng kết quả với thư viện chuẩn scikit-learn (TfidfVectorizer)
├── query_expander.py           # Module 6: Mở rộng truy vấn bằng từ điển đồng nghĩa nhỏ miền tuyển sinh (Tuần 5)
├── test_hand_calc.py           # Unit Test tái hiện chính xác 100% ví dụ tính tay Chương 3 (Tuần 3)
├── test_evaluator_tuan5.py     # Unit Test cho compare_rankers(), measure_avg_query_time_ms() và QueryExpander (Tuần 5)
├── experiments_tuan4.py        # Thực nghiệm Tuần 4: Khảo sát index_field, lưới (k1, b), khác biệt xếp hạng & tốc độ (ms)
├── experiments_tuan5.py        # Thực nghiệm Tuần 5: Chia dev/test 3 lần, phân tích trượt Top-3 & mở rộng đồng nghĩa
├── faq_data_Tuan3.json         # Bộ dữ liệu Tuần 3 (60 tài liệu gốc & 120 truy vấn)
├── test_queries_Tuan3.json     # Tập 120 câu hỏi kiểm thử (60 từ Bạn học + 60 từ GenAI)
├── faq_data_Tuan4.json         # Bộ dữ liệu Tuần 4–5 (60 gốc + 30 gây nhiễu = 90 Docs, có URL & mục đối chiếu văn bản gốc)
└── README.md                   # Tài liệu hướng dẫn cài đặt và chạy thực nghiệm
```

---

## 2. Hướng dẫn cài đặt môi trường Python

Yêu cầu **Python 3.9 trở lên**. Mở Terminal (hoặc PowerShell trên VS Code) tại thư mục dự án và cài đặt các thư viện hỗ trợ:

```bash
pip install pyvi scikit-learn rank_bm25 pandas openpyxl
```

_(Lưu ý: Toàn bộ lõi thuật toán `InvertedIndex`, `TFIDFRanker`, `BM25Ranker`, `Evaluator`, `QueryExpander` đều được tự cài đặt bằng Python thuần và `math`/`heapq`/`re` nên có thể chạy ngay cả khi chưa cài thư viện ngoài)._

---

## 3. Hướng dẫn chạy kiểm thử & thực nghiệm

### 3.1. Chạy Unit Test tái hiện Ví dụ tính tay Chương 3 (Tuần 3)
```bash
python test_hand_calc.py
```

### 3.2. Chạy đối chứng `TFIDFRanker` tự cài vs. `scikit-learn` (`TfidfVectorizer`)
```bash
python baseline_compare.py
```

### 3.3. Chạy thực nghiệm Tuần 4 (90 tài liệu & 120 truy vấn)
```bash
python experiments_tuan4.py
```

### 3.4. Chạy thực nghiệm & Unit Test Tuần 5
- Chạy chia tập **dev (60) / test (60)** lặp 3 lần ngẫu nhiên, phân tích truy vấn trượt Top-3 và đo lại với từ điển đồng nghĩa nhỏ:
```bash
python experiments_tuan5.py
```
- Chạy bộ Unit Test cho `Evaluator.compare_rankers()`, `Evaluator.measure_avg_query_time_ms()` và `QueryExpander`:
```bash
python test_evaluator_tuan5.py
```
