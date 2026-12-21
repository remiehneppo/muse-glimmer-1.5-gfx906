# ADR 0003 · Engine độc lập

Đã chọn theo yêu cầu chuyên biệt MI50 32 GiB × Muse-Glimmer 1.5 UD-Q4_K_XL. Thay quyết định tích hợp llama.cpp trước đây.

Core HIP sở hữu loader, lịch 52 block, kernel, bộ nhớ, KV và greedy. Giữ GGUF làm định dạng dữ liệu. Frontend tokenizer và bộ tạo fixture CPU tách khỏi core. llama.cpp và Furnace chỉ làm đối chứng ngoài tùy chọn. Không có cờ chuyển engine trong sản phẩm.

Đổi lại, dự án chịu trách nhiệm về tính đúng của graph, token, cache và lỗi thiết bị. T18 và T22 phải chứng minh build và chạy offline khi không có GGML/llama.cpp, kể cả dependency gián tiếp. Xem [kiến trúc](../ARCHITECTURE.md).
