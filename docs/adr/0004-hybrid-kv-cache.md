# ADR 0004 · Cache theo loại layer

Giữ 39 cửa sổ 2048 và 13 vùng global. Dành R=min(C,2048+Umax) slot cho mỗi local để ghi một lần cho cả chunk. Chi phí thêm 19,5 MiB ở FP16, Umax=512 và C≥2560. Kiểm cả biên 2048 và R theo [chứng minh](../ARCHITECTURE.md). So FP16 với Q8_0 global trước, sau đó Q8_0 toàn bộ. Chọn theo chất lượng, peak và thời gian thực.

[Cơ sở](../RESEARCH.md) · [Điều kiện bật](../BENCHMARK.md)
