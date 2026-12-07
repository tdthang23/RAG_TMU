# RAG_TMU — E0–E3 với Qwen3.5-4B Local

Project thí nghiệm RAG về văn bản quản lý giáo dục TMU: **một corpus JSONL**, **một Hybrid Retriever**, và **bốn cấu hình E0–E3**. LLM Generator **và** Verifier đều chạy **local** bằng Qwen3.5-4B Q4 qua Ollama. **Không dùng Qwen3.5-Flash API, không cần API key, không huấn luyện/fine-tune.**

## 1. Cấu trúc tối giản

```text
RAG_TMU_Qwen35_4B_Local/
├── config.yaml             # OCR, chunking, BGE-M3, Qdrant và Ollama
├── pyproject.toml          # Dependencies của project
├── src/rag_tmu/
│   ├── ingestion/          # PDF, Word, Excel -> metadata + JSON Corpus
│   ├── io.py               # Nạp config/passages
│   ├── retrieval.py        # BM25 + BGE-M3 + Qdrant + RRF
│   ├── applicability.py    # Module A
│   ├── llm.py              # Qwen3.5-4B Ollama: Generator và Verifier
│   ├── experiments.py      # Bật/tắt Module A/B cho E0–E3
│   ├── evaluation.py       # Batch QA và evidence Recall@K
│   └── cli.py              # Một CLI duy nhất
├── data/
│   ├── raw/                # Văn bản gốc; KHÔNG đưa lên Git
│   ├── metadata/           # registry.example.csv; giữ registry.csv của mình
│   ├── processed/          # JSON/JSONL đầu ra
│   ├── index/              # Qdrant local, embedding/index manifest
│   └── qa/                 # Bộ câu hỏi QA phục vụ đánh giá
├── tests/                  # Unit tests offline, không tải model
└── results/                # Kết quả thực nghiệm, KHÔNG commit
```

## 2. Cài đặt trên Windows 11 / PowerShell

### A. Ollama và Qwen3.5-4B

Cài **Ollama** tại https://ollama.com/download, mở ứng dụng Ollama (thường tự chạy dịch vụ cục bộ). Trong PowerShell:

```powershell
ollama --version
ollama pull qwen3.5:4b-q4_K_M
ollama list
```

Tag đã được công bố chính thức: https://ollama.com/library/qwen3.5:4b-q4_K_M (trọng số lượng tử hóa Q4_K_M khoảng 3.4 GB). **Không gõ `ollama pull qwen3.5`** nếu muốn cố định model 4B; tag `latest` có thể là kích thước khác.

Nếu không kết nối được tại `127.0.0.1:11434`, mở Ollama hoặc chạy `ollama serve` **chỉ khi dịch vụ chưa chạy**. Không chạy nhiều Ollama server trên cùng cổng.

### B. Cài thư viện Python

```powershell
cd "D:\path\to\RAG_TMU_Qwen35_4B_Local"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[all]"
python -m pytest tests -q
python -m rag_tmu doctor
```

Nếu chỉ kiểm thử local LLM/ingestion mà **chưa cần** BGE-M3, có thể cài `python -m pip install -e ".[xls,test]"`; chưa cần tải embedding model. **Ollama là phần mềm cài bên ngoài Python**, không tự cài bằng `pip`.

PDF scan cần Tesseract OCR và ngôn ngữ `vie`, `eng`. Nếu Tesseract chưa có trong PATH, chỉnh `pdf.tesseract_cmd` trong `config.yaml`. Excel `.xls` sử dụng `xlrd` (có trong extra `[all]`).

## 3. Cấu hình Qwen local

Trong `config.yaml`:

```yaml
llm:
  model: qwen3.5:4b-q4_K_M
  base_url: http://127.0.0.1:11434
  num_ctx: 8192
  temperature: 0
  think: false
  timeout: 240
  keep_alive: 5m
  generator_tokens: 900
  verifier_tokens: 650
```

- `think: false`: không tạo reasoning trace để dễ đo token/latency trên các thí nghiệm E0–E3.
- `num_ctx`: context window được **cấp phát** khi chạy local, không phải giới hạn lý thuyết 256K của model. Nếu GPU 8GB thiếu VRAM, thử `4096` và giảm số passage `retrieval.top_k`.
- `generator_tokens`/`verifier_tokens`: giới hạn token sinh từng lượt.
- `temperature: 0`: giảm tính ngẫu nhiên, **không bảo đảm** deterministic tuyệt đối.
- Có thể ghi đè `llm.base_url` và `llm.model` bằng biến môi trường `OLLAMA_HOST` và `OLLAMA_MODEL` (tuỳ chọn); không cần `.env`, không cần `DASHSCOPE_API_KEY`.
- Sử dụng API local gốc `POST /api/chat`, `think: false` và `format` JSON schema cho Verifier; thống kê từ `prompt_eval_count` và `eval_count` của Ollama.

**GPU RTX 5060 8GB:** 4B Q4 có khả năng chạy local nhưng phải thử VRAM thực tế. BGE-M3 cũng cần GPU hoặc CPU, vì vậy nên index corpus offline, không cần giữ toàn bộ embedding model trên GPU khi không cần. Không nên giả định context 256K sẽ vừa 8GB VRAM. Dùng `ollama ps` để kiểm tra model đang chạy GPU hay CPU sau một lượt hỏi.

## 4. Chạy E0–E3

Chép văn bản vào `data/raw/`; copy `data/metadata/registry.example.csv` thành `registry.csv` rồi rà soát metadata. **Bộ dữ liệu không đi kèm ZIP để tránh đưa dữ liệu thật lên GitHub.**

```powershell
# (1) PDF/Word/Excel -> JSON Corpus
python -m rag_tmu ingest --config config.yaml

# (2) BGE-M3 -> Qdrant embedded + BM25
python -m rag_tmu index --config config.yaml

# (3) Kiểm tra model local đã tải và kết nối Ollama
python -m rag_tmu doctor --config config.yaml

# (4) Chạy thử từng cấu hình
python -m rag_tmu ask --mode E0 --question "Quy định xét tốt nghiệp là gì?"
python -m rag_tmu ask --mode E1 --question "Quy định xét tốt nghiệp áp dụng cho khóa 60?"
python -m rag_tmu ask --mode E2 --question "Quy định xét tốt nghiệp áp dụng cho khóa 60?"
python -m rag_tmu ask --mode E3 --question "Quy định xét tốt nghiệp áp dụng cho khóa 60?"
```

| Mode | BM25 + BGE-M3 + RRF | Module A: applicability | Module B: verification |
|---|:---:|:---:|:---:|
| E0 | ✓ | — | — |
| E1 | ✓ | ✓ | — |
| E2 | ✓ | — | ✓ |
| E3 | ✓ | ✓ | ✓ |

**E0/E1** gọi model một lượt để sinh câu trả lời; **E2/E3** gọi thêm một lượt để kiểm chứng. Cả bốn cấu hình dùng chung tag `qwen3.5:4b-q4_K_M`, không trộn API cloud với local. Nếu verifier trả JSON lỗi hoặc trích dẫn `passage_id` không tồn tại, pipeline báo lỗi thay vì âm thầm coi là `Supported`.

## 5. Đánh giá batch QA

Tạo `data/qa/test.jsonl`, mỗi dòng ví dụ:

```json
{"qa_id":"Q001","question":"Quy định dành cho K60 có hiệu lực từ khi nào?","gold_passage_ids":["DOC_xxx_P00001"]}
```

Có thể bổ sung `gold_answer` và `required_facts` để chấm thủ công; runner không đưa chúng vào prompt:

```powershell
python -m rag_tmu evaluate --dataset data/qa/test.jsonl --output results/predictions.jsonl
```

Kết quả có draft answer, final answer, citations, verification label, token usage, latency và evidence Recall@K. `verification` là **phán đoán của Qwen**, không phải ground truth. Cần bộ claim gán nhãn thủ công để tính Verification Precision/Recall/F1. Hiện module kiểm chứng **một lượt ở mức câu trả lời**, không làm vòng lặp sửa đáp án.

## 6. Chuyển từ bản Flash API trước đó / đẩy GitHub

1. **Sao lưu** `data/raw/`, `data/metadata/registry.csv`, `data/qa/`, `results/` và corpus/index hiện tại nếu cần.
2. Thay các file mã nguồn bằng project mới; **không commit dữ liệu thật**. Không copy `.env` cũ chứa API key vào project mới.
3. Gỡ dependencies API cũ nếu muốn làm sạch môi trường: tạo `.venv` mới như ở bước 2 sẽ đơn giản hơn. `requests` thay `openai` và `python-dotenv` trong dependencies.
4. `git status` -> `git add -A` -> `git commit -m "refactor: switch Qwen to local Ollama 4B"` -> `git push` trong thư mục Git repo hợp lệ (có `.git`). Nếu đang dùng repo mới `RAG_TMU_v2`, thay mã vào đó trước rồi push.
5. Bản ZIP là source code, **không chứa trọng số Qwen**, BGE-M3, Qdrant index hoặc dữ liệu cá nhân.

## 7. Lỗi thường gặp

- `Không kết nối được Ollama`: mở ứng dụng Ollama hoặc chạy `ollama serve`, kiểm tra `http://127.0.0.1:11434/api/tags`.
- `model not found` / `doctor: installed=false`: chạy `ollama pull qwen3.5:4b-q4_K_M`.
- Máy chậm / tràn VRAM: giảm `num_ctx` xuống 4096, giảm `top_k` hoặc chuyển BGE-M3 sang CPU.
- JSON verifier bị lỗi: xem prompt/evidence và `verifier_tokens`; đừng ghi là claim Supported khi output không hợp lệ.
- Thiếu `qdrant-client` hoặc `sentence-transformers`: `python -m pip install -e ".[rag]"`.
- Không tìm thấy `passages.jsonl`: chạy `ingest` trước; thay đổi corpus hoặc embedding -> chạy lại `index`.

**Giới hạn kiểm thử:** Unit tests chạy hoàn toàn offline bằng mock HTTP. Chưa thể xác nhận tốc độ GPU RTX 5060 8GB hoặc chất lượng đáp án TMU nếu chưa chạy Ollama + model và bộ QA thực tế trên máy của m.

Tham khảo API chính thức: https://docs.ollama.com/api/chat và https://docs.ollama.com/capabilities/structured-outputs
