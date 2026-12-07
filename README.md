# RAG_TMU — Compact Thesis Pipeline

**Một project, một corpus JSON/JSONL thống nhất, bốn cấu hình E0–E3.** Dành cho thực nghiệm RAG trong quản lý giáo dục TMU. Không fine-tune LLM; các thử nghiệm sử dụng chung embedding, dữ liệu, prompt và model API.

## Cấu trúc

```text
RAG_TMU/
├── config.yaml             # Ingestion + hybrid retrieval
├── .env.example            # Mẫu cấu hình API Qwen (không chứa key)
├── pyproject.toml          # Gói chính và các dependencies tùy chọn
├── data/
│   ├── raw/                # PDF / DOCX / XLS(X) nguồn (KHÔNG commit)
│   ├── metadata/           # registry.csv thủ công (KHÔNG commit)
│   ├── processed/          # documents.jsonl / passages.jsonl / báo cáo
│   └── index/              # Qdrant local & index manifest
├── src/rag_tmu/
│   ├── ingestion/          # bộ đọc file, metadata, structure, pipeline
│   ├── io.py               # Read config và corpus
│   ├── retrieval.py        # E0: BM25 + BGE-M3/Qdrant + RRF
│   ├── applicability.py    # Module A: applicability-aware filtering/ranking
│   ├── llm.py              # Qwen3.5-Flash API: Generator + verifier client
│   ├── experiments.py      # E0/E1/E2/E3 chỉ khác cấu hình
│   ├── evaluation.py       # Chạy QA batch, lưu kết quả và Recall@K
│   └── cli.py              # Một CLI duy nhất
├── tests/                  # Offline ingestion, Qwen mocks, E0–E3
└── results/                # Kết quả thực nghiệm (KHÔNG commit)
```

## Cài đặt Windows / PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -e ".[all]"
Copy-Item .env.example .env
# Mở .env, nhập DASHSCOPE_API_KEY và đúng QWEN_BASE_URL của khu vực sử dụng
python -m pytest tests -q
```

Nếu chỉ cần trích xuất dữ liệu, dùng `pip install -e ".[xls,test]"` (không phải tải BGE-M3). Định dạng `.xls` cần `xlrd`, PDF scan cần cài Tesseract OCR + `vie`, `eng` trên Windows. Trong `config.yaml`, điền `pdf.tesseract_cmd` nếu Tesseract chưa có trong PATH.

**Không đưa API key, danh sách sinh viên cá nhân hoặc corpus có dữ liệu nhạy cảm lên GitHub hay API ngoài nếu chưa được phép.**

## Chạy toàn bộ pipeline

Sao chép văn bản thật vào `data/raw/` và registry đã rà soát vào `data/metadata/registry.csv` (có thể copy từ `registry.example.csv`).

```powershell
# 1. PDF/DOCX/Excel -> JSON Corpus (giữ nguyên schema)
python -m rag_tmu ingest --config config.yaml

# 2. passages.jsonl -> BGE-M3 dense vectors + Qdrant index
python -m rag_tmu index --config config.yaml

# 3. Hỏi thử một câu trong mỗi cấu hình
python -m rag_tmu ask --mode E0 --question "Quy định xét tốt nghiệp là gì?"
python -m rag_tmu ask --mode E1 --question "Quy định áp dụng cho khóa 60?"
python -m rag_tmu ask --mode E2 --question "Quy định áp dụng cho khóa 60?"
python -m rag_tmu ask --mode E3 --question "Quy định áp dụng cho khóa 60?"
```

CLI viết tương đương: `rag-tmu ingest`, `rag-tmu index`, `rag-tmu ask`.

Lần đầu dùng embedding phải tải BGE-M3 về máy; **không cần tải LLM**, vì Generator/Verifier gọi Qwen3.5-Flash API. Qdrant dùng **embedded local mode** và lưu dữ liệu vào `data/index/qdrant`, không cần Docker. Không chạy song song nhiều tiến trình cùng mở Qdrant embedded path. Sau khi thay đổi corpus hoặc embedding model, **chạy `index` lại**.

## E0–E3: thí nghiệm ablation

| Mode | Hybrid BM25 + Dense + RRF | Applicability Module A | Verification Module B |
|:--|:--:|:--:|:--:|
| E0 | Có | — | — |
| E1 | Có | Có | — |
| E2 | Có | — | Có |
| E3 | Có | Có | Có |

- **E0:** kết hợp BM25 cơ bản (regex tokenizer) và dense retrieval, gộp bằng RRF.
- **E1:** giữ E0 và bổ sung Module A: chỉ loại khi **metadata đã verified có thông tin mâu thuẫn** với query; thiếu metadata vẫn được phép xếp hạng.
- **E2:** giữ E0 và bổ sung Module B: kiểm tra một lượt toàn bộ câu trả lời qua Qwen API; nếu không đủ bằng chứng, *abstain* thay vì tự sửa.
- **E3:** kết hợp Module A và B.

Đây là **prototype có thể chạy để thử nghiệm**, không phải hệ thống production hay framework verification đã được chứng minh bằng nghiên cứu. Verifier Qwen có thể tự xác nhận sai, nên phải kiểm tra độ chính xác trên tập claim gán nhãn thủ công. Cơ chế rút thông tin `cohort/program/as_of` là rule-based đơn giản; chưa phân giải văn bản sửa đổi/thay thế và chưa hiểu ngoại lệ riêng từng khoản. Chất lượng OCR và tokenization tiếng Việt cũng cần kiểm tra thực nghiệm.

## Chạy đánh giá QA E0–E3

Chuẩn bị `data/qa/test.jsonl` (không commit nếu chứa nội dung nhạy cảm), mỗi dòng ví dụ:

```json
{"qa_id":"Q001","question":"Quy định dành cho K60 có hiệu lực từ khi nào?","gold_passage_ids":["DOC_xxx_P00001"]}
```

Có thể thêm `gold_answer` và `required_facts` để chấm bằng người; runner **không gửi chúng vào LLM**.

```powershell
python -m rag_tmu evaluate --dataset data/qa/test.jsonl --output results/predictions.jsonl
```

Xuất `results/predictions.jsonl` gồm dự thảo, câu trả lời cuối, evidence IDs, verifier label, latency, token usage và **evidence Recall@K** nếu có gold IDs. Kết quả **không tự tuyên bố Answer Correctness/Verifier F1**; những chỉ số này phải được đánh giá với gold answer hoặc bộ claim độc lập.

## Di chuyển từ repo cũ (quan trọng)

1. Sao lưu riêng `data/raw/`, `data/metadata/registry.csv`, `data/processed/` và mọi `.env` hiện có. **Không xóa dữ liệu thật.**
2. Thay mã nguồn repo cũ bằng phiên bản mới, đồng thời khôi phục `data/raw` + `registry.csv` + `.env` tại chỗ. Đừng copy nguyên dữ liệu thực tế vào ZIP/GitHub công khai.
3. Cài lại package `python -m pip install -e ".[all]"`, chạy các test, sau đó `ingest` và `index`.
4. Lệnh cũ `python -m tmu_corpus build` đổi thành `python -m rag_tmu ingest`. **Đã loại bỏ package `tmu_corpus` trùng lặp** để code gọn hơn.
5. Xem `git status` trước khi commit; chỉ push source, tests, config và README. Đừng dùng `git push --force`.

## Đã cố tình loại bỏ

- Dữ liệu mẫu giả, `test_run_log.txt`, JSON sinh sẵn và các script trùng lặp.
- Hai bản package cùng chức năng (`tmu_corpus` và `rag_tmu.preprocessing`).
- Các thư mục framework/chức năng rỗng, các file tách E0/E1/E2/E3 sao chép code.
- FastAPI/Streamlit chưa sử dụng: chỉ thêm khi thật sự cần giao diện demo, không trộn vào lớp thực nghiệm.

## Kiểm tra lỗi

- Không có `DASHSCOPE_API_KEY`: tạo `.env` từ `.env.example` và dùng key đúng khu vực.
- `qdrant-client`/`sentence-transformers` thiếu: cài `pip install -e ".[rag]"`.
- `Vector index chưa tạo hoặc đã cũ`: chạy lại `python -m rag_tmu index`.
- Các file `.xls` thiếu engine: `pip install -e ".[xls]"`.
- File PDF scan thiếu text: cài Tesseract + Vietnamese language pack.
