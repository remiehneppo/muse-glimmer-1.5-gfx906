# Vision trực tiếp trong Muse trên MI50

Gateway kiểm tra PNG/JPEG, sửa hướng EXIF, rồi chọn kích thước gần tỷ lệ gốc theo lưới bội số 28 và resize RGB bằng Lanczos, không đệm. Thuật toán tham khảo `muse_glimmer_grid_size` trong `tools/mtmd/mtmd-image.cpp` tại revision `de1146226` của llama.cpp. Engine tự chạy trên HIP.

Mỗi ảnh dùng tối đa `--vision-max-tokens` (mặc định 1024, nhận 1–4096). Đây là giới hạn trên, ảnh nhỏ không bắt buộc dùng hết ngân sách. Mỗi ô 28 × 28 gồm bốn patch 14 × 14. Sau merge, mỗi ô chiếm một token. Gateway mở rộng mỗi placeholder thành `<|image_start|>`, số token `<|patch|>` đúng bằng số ô, và `<|image_end|>`. Tổng số token ảnh, văn bản và đầu ra phải vừa context của engine.

Trong JSONL của `muse-run --serve`, trường `rgb_frames` là chuỗi hex thường của các frame nối theo thứ tự prompt. Mỗi frame gồm hai uint16 little-endian (số cột, số hàng sau merge), theo sau là RGB8 liên tiếp theo hàng, số byte bằng `cols * rows * 28 * 28 * 3`. Trường cũ `rgb` vẫn nhận ảnh 448 × 448 không có header.

## Chuẩn bị và chạy

Cần ROCm có rocBLAS cho gfx906, môi trường Python theo `requirements.txt` và `tools/requirements-server.txt`, cùng target đã convert. Gateway, CLI chat và converter vision ưu tiên `MUSE_MODEL_DIR`, kế đến là đường dẫn một dòng trong `.local/model-dir`, cuối cùng là `.local`.

```sh
export MUSE_MODEL_DIR=/mnt/skhynix/AI/models/muse-glimmer-1.5-gfx906
unset HSA_OVERRIDE_GFX_VERSION
cmake --build build-native-hip -j
.venv/bin/python -m tools.convert_vision --fetch
.venv/bin/python -m tools.server --host 127.0.0.1 --allow-anonymous \
  --vision "$MUSE_MODEL_DIR/glimmer-vision.mi50" --vision-max-tokens 1024
```

Converter kiểm SHA-256 của shard thứ tư ở cùng revision với target. Container riêng giữ nguyên mã INT4, INT8 và BF16. Với INT4, mỗi nhóm 32 cột có một cặp FP16 scale và min liền nhau. Với INT8, mỗi nhóm có một scale FP16. Converter đọc ngược 1.109 section và so với 1.309 tensor nguồn. Bỏ `--vision` khi chỉ chạy văn bản.

## Luồng HIP

`src/vision.hpp` chạy trên cùng stream HIP với target. Kernel đầu chuẩn hóa RGB về [-1, 1] và nhân đôi patch thời gian cho ảnh tĩnh. Bảng vị trí 32 × 32 được nội suy song tuyến tính theo lưới patch với thứ tự chiều cao và chiều rộng của Muse. Các patch được xếp theo cửa sổ 32 × 32, giữ tọa độ gốc cho RoPE hai chiều và phục hồi thứ tự khi merge 2 × 2. Các cửa sổ ở mép chỉ chứa patch thật. A8 xử lý tile cuối không đủ 64 hàng bằng cách giới hạn chỉ số đọc và bỏ qua hàng ghi thừa.

Trong 50 lớp, mỗi lớp thứ tư và lớp cuối chạy global attention. Các lớp còn lại tính độc lập từng cửa sổ. Lịch cố định chia truy vấn thành lát, giới hạn vùng nhớ điểm attention ở 64 MiB. Khi bật `--adaptive-split-k`, global attention trên 1.024 patch dùng `src/vision_attention.hpp` với tile 32 × 32 và online softmax FP32 trong LDS và thanh ghi. Cả hai đường đều tránh cấp phát toàn bộ ma trận điểm cho ảnh lớn. Workspace tăng theo ảnh lớn nhất đã nhận và được tái sử dụng. Adapter và projection trả về các vector 6.656 chiều. Engine áp dụng RMSNorm và chèn các vector vào từng chunk trước lớp ngôn ngữ đầu tiên.

Các lượt có ảnh bỏ qua việc khôi phục và lưu prefix KV và không dùng speculative decoding. KV trong một lượt vẫn hoạt động. Mỗi lượt tiếp theo có ảnh trong lịch sử phải chạy lại encoder. Lý do là các token placeholder giống nhau cho mọi ảnh.

## Gửi ảnh

```python
import base64
from pathlib import Path
import httpx

url = "data:image/png;base64," + base64.b64encode(Path("photo.png").read_bytes()).decode()
parts = [
    {"type": "text", "text": "Ảnh có gì?"},
    {"type": "image_url", "image_url": {"url": url}},
]
r = httpx.post("http://127.0.0.1:8000/v1/chat/completions", timeout=180,
               json={"model": "muse-glimmer-1.5-30b",
                     "messages": [{"role": "user", "content": parts}]})
r.raise_for_status()
print(r.json()["choices"][0]["message"]["content"])
```

Với `/v1/responses`, dùng `input` thay cho `messages`, phần chữ có kiểu `input_text` và phần ảnh có dạng `{"type":"input_image","image_url":url}`. Với Responses bật lưu, ảnh gốc nằm trong lịch sử RAM và `input_items` của workspace. Dùng `store: false` nếu không cần lưu.

Chỉ nhận ảnh tĩnh PNG/JPEG nhúng base64 trong tin nhắn user, tối đa 4 ảnh mỗi yêu cầu, 6 MiB và 12 triệu pixel mỗi ảnh. Giới hạn HTTP 16 MiB áp dụng cho toàn bộ JSON đã mã hóa. Giới hạn 4 ảnh bao gồm cả lịch sử. Giảm ngân sách có thể làm mất chữ nhỏ. Chưa hỗ trợ video.

## Kiểm tra ban đầu với ảnh vuông 448 × 448

Trên MI50, shard 4 có SHA-256 `6508c18bc571cbda27c20d9108741641b9ac0cf4bc180efc1cf032512650acd5`. So sánh sau RMSNorm trên một ảnh RGB giả ngẫu nhiên 448 × 448 với phép tính NumPy FP32 độc lập từ cùng shard cho cosine 0,999999996 và sai số RMS 0,0000882. Thử nghiệm chia 258 token thành hai chunk 128 và 130, giữ nguyên hai token biên. Đây là kiểm tra cục bộ của lịch tính đã chọn, chưa đánh giá trên tập ảnh holdout.

Chat Completions phân biệt đúng ảnh đỏ và xanh dương khi giữ nguyên câu hỏi. Responses định vị được hình tròn đỏ bên trái, hình vuông xanh bên phải và đọc đúng chữ “MUSE 906” bên dưới. CTest đạt 19/19. Kiểm tra ISA báo 443 kernel Wave64, không spill, bao gồm 10 kernel HIP của encoder.

## Tăng tốc W4A8 và W8A8 trên gfx906

Bật thử nghiệm bằng cách thêm `--adaptive-split-k --vision-a8` vào lệnh chạy gateway có `--vision`. Cờ `--adaptive-split-k` cũng thay đổi lịch tính của target. Khi đo riêng ảnh hưởng của A8, giữ cờ này ở cả hai lượt. Bỏ cả hai cờ để dùng lại đường tham chiếu, không cần convert lại.

16 lớp đầu giữ nguyên đường tham chiếu. Ở 34 lớp còn lại, `src/vision_a8.hpp` sắp xếp lại các nhóm mã lượng tử trong VRAM một lần khi nạp. Mỗi nhóm 32 activation dùng scale đối xứng theo trị tuyệt đối lớn nhất. Q, K và V dùng chung activation đã lượng tử. Kernel Wave64 tính tile 64 × 64 bằng `v_dot4_i32_i8`, áp dụng scale và hiệu chỉnh min của INT4 theo nhóm, tích lũy FP32. Không tạo ma trận trọng số FP32 trung gian cho các projection này. Attention, softmax, patch embedding, adapter và projection cuối vẫn dùng phép tính FP32.

Để đo encoder độc lập với thời gian sinh văn bản, chạy từ thư mục gốc với hai ảnh PNG hoặc JPEG bất kỳ. Benchmark nạp cùng lúc hai encoder, cần đủ VRAM và rocBLAS cho gfx906.

```sh
unset HSA_OVERRIDE_GFX_VERSION
.venv/bin/python -m tools.bench_vision ~/Pictures/*.png
```

Mỗi ảnh có một lượt làm nóng cho mỗi chế độ, sau đó đo ABBA hai lần. A là trung vị FP32, B là trung vị A8 kết hợp attention thích ứng, đơn vị ms. Thời gian gồm chuyển RGB lên GPU, chạy encoder và RMSNorm đầu vào LLM, không bao gồm tải model, giải mã PNG/JPEG hay sinh văn bản. Cosine toàn ảnh và cosine nhỏ nhất trong các vector ảnh được tính sau RMSNorm. Hai ảnh dùng để chọn lịch tính nên kết quả chỉ có giá trị kiểm tra nội bộ.

### Đo trên MI50 với hai ảnh PNG

Số liệu lịch sử trước khi bật độ phân giải động, cả hai ảnh đều resize về 448 × 448.

| Ảnh | FP32 (ms) | A8 hỗn hợp (ms) | Cosine toàn ảnh | Cosine thấp nhất |
|---|---:|---:|---:|---:|
| Sơ đồ tiếng Việt 3000 × 2100 | 554,63 | 397,75 | 0,998903 | 0,971253 |
| Ảnh chụp màn hình 697 × 325 | 554,77 | 397,75 | 0,998927 | 0,968818 |

Hai lượt OCR đối chiếu dùng cùng `--adaptive-split-k`, nhiệt độ 0 và reasoning low. A8 toàn bộ 50 lớp và bản giữ FP32 cho 8 lớp đầu đều sai tiêu đề sơ đồ. Giữ FP32 cho 16 lớp đầu khôi phục tiêu đề và cả ba tên tham số ở ảnh thứ hai được nhận dạng đúng. Một nhãn trong bốn nhãn sơ đồ vẫn sai ở cả FP32 và A8. Cả hai cũng đổi cách viết hoa của một nhãn khác. Chưa kiểm nghiệm trên tập holdout nên tính năng vẫn cần bật thủ công.

ISA của hai kernel W4A8 và W8A8 dùng 69 và 65 VGPR, đều Wave64 và không spill. Tổng cộng 450 kernel qua kiểm tra. Các bộ đếm lỗi RAS đọc được đều bằng 0 sau khi đo.

## Độ phân giải động trên MI50

Kết quả khi chạy `tools.bench_vision` với ngân sách 1.024 token mỗi ảnh. Thời gian chỉ tính encoder, không gồm prefill và decode của model ngôn ngữ.

| Ảnh | Resize | Token | FP32 cố định (ms) | A8 thích ứng (ms) | Cosine toàn ảnh | Cosine thấp nhất |
|---|---|---:|---:|---:|---:|---:|
| Sơ đồ 3000 × 2100 | 1064 × 728 | 988 | 2353,07 | 1804,26 | 0,998111 | 0,694665 |
| Screenshot 697 × 325 | 672 × 308 | 264 | 565,74 | 406,84 | 0,999110 | 0,948605 |

Chat Completions nhận đúng tiêu đề và bốn nhãn của sơ đồ, cùng ba tên tham số của ảnh chụp màn hình. Responses nhận đồng thời hai ảnh và trích đúng một nhãn từ mỗi ảnh. Chi phí tăng rõ rệt trên sơ đồ lớn so với bản 256 token. Cosine thấp nhất trên sơ đồ cho thấy một số vector cục bộ thay đổi đáng kể. Hai ảnh chưa đủ để kết luận về chất lượng tổng quát. Có thể giảm `--vision-max-tokens` xuống 512 hoặc 256 nếu cần ưu tiên độ trễ, vẫn giữ tỷ lệ theo lưới.

ISA kiểm tra 452 kernel Wave64, không spill. Kernel online attention dùng 79 VGPR. Trên dữ liệu giả ngẫu nhiên 1.060 patch, sai số tuyệt đối lớn nhất so với softmax CPU FP64 tại 7 hàng kiểm tra là 2,11 × 10⁻⁷.
