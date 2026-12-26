# ADR-0001: Chốt `grouped` (`v_dot4_i32_i8`) và Global Q4 KV làm cấu hình mặc định duy nhất trên MI50

**Trạng thái:** Đã chấp nhận (`2026-12-26`)

## Bối cảnh

Quá trình nghiên cứu và đo kiểm trên AMD Instinct MI50 (`gfx906`, Wave64, 32 GiB HBM2) từ `P0` đến `P7` đã đối chứng ba nhánh thực thi W4A8 cho trọng số QAT chính thức của Meta (`Meta`, `bf16_lut`, `grouped`), chế độ KV cache (`fp16` vs `q4`), hai layout đọc vocab (`mi50-v1`, `row_split_meta`) và khả năng dùng kernel persistent (`P6`):

- **`grouped` (`v_dot4_i32_i8`, `mi50-v1`)** đạt decode `29,3–29,9 tok/s` (nhanh hơn ~1,9× `bf16_lut` `15,36 tok/s` và ~2,2× `meta` `13,25 tok/s`) và prefill `380,9 tok/s` tại `M=128` (~10× `meta`/`bf16_lut`), giữ `cosine = 0,9944`, `KL = 0,0268 nat` so với `meta/off` gốc ([p7-lora-eval-mi50.json](../results/p7-lora-eval-mi50.json)).
- **KV cache Global Q4 (`--kv-mode q4`)** khớp đúng recipe QAT của Meta (`39` lớp local SWA FP16 + `13` lớp global Q4 nhóm 32, `20 B / 32` giá trị): đạt 3/3 (100%) needle recall ở `4.463` token ([p4-recall-8k-mi50.jsonl](../results/p4-recall-8k-mi50.jsonl)), giữ sát chất lượng FP16/Meta trên `code`/`tool`/`vi`, đồng thời hỗ trợ tối đa **1M token (1.048.576)** trên MI50 32 GiB (`18,65 GiB` so với `27,81 GiB` FP16) và decode nhanh hơn FP16 từ 128K trở lên.
- **`P6-01`** xác nhận chi phí điều phối giữa 577 kernel sau fusion + HIP Graphs chỉ còn `~2,8 ms/tok` (`< 9%`), nên giữ `P6-02` đóng.
- Trọng số nền giữ nguyên **Meta QAT INT4** (đã loại bỏ đối chứng Unsloth Q4_K theo yêu cầu).

## Quyết định

1. **Chốt `grouped` (`v_dot4_i32_i8`) là đường thực thi duy nhất của target W4A8** trên layout `mi50-v1`.
2. **Đặt Global Q4 KV (`--kv-mode q4`) làm chế độ KV mặc định** trong `MuseEngine`, `muse-run` và các công cụ Python (`chat.py`, `verify_gpu_trace.py`, `eval_lora_gpu.py`), vẫn giữ `--kv-mode fp16` cho nhu cầu đối chứng hoặc trích xuất chính xác ngắn hạn.
3. **Loại bỏ hoàn toàn** các nhánh nghiên cứu `meta`, `bf16_lut`, `grouped_row`, `row_split_meta` cùng các microbenchmark, công cụ tuning/comparison và bộ test riêng của chúng khỏi `src/`, `tests/`, `tools/` và `CMakeLists.txt`.
4. **Giữ nguyên và tiếp tục tối ưu 2 hướng mở rộng opt-in**:
   - **DFlash-2 drafter W4A16** (`src/w4a16*`, `src/dflash*`, `--assistant`).
   - **GPU LoRA uncensored / abliterated** (`src/lora*`, `--adapter`).

## Hệ quả

- `muse-run` chỉ chấp nhận `--mode grouped` (mặc định; truyền chế độ khác sẽ bị từ chối) và mặc định `--kv-mode q4`.
- Toàn bộ đường dẫn `grouped` + `q4`, DFlash-2 và GPU LoRA gọn hơn, dễ kiểm soát chất lượng ISA (`v_dot4_i32_i8`, 0 spill) và tối ưu tiếp mà không phải bảo trì code trùng lặp ở nhiều nhánh số học cũ.
