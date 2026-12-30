# Chỉ mục Quyết định Kiến trúc (ADR)

| Mã | Tiêu đề | Trạng thái | Ngày | Phạm vi |
|---|---|---|---|---|
| [ADR-0001](ADR-0001-grouped-only-architecture.md) | Chốt `grouped` (`v_dot4_i32_i8`) và Global Q4 KV làm cấu hình mặc định duy nhất trên MI50 | Đã chấp nhận | 2026-12-26 | W4A8 target, Global Q4 KV, bỏ `meta`/`bf16_lut` |
| [ADR-0002](ADR-0002-tiered-kv-and-batched-decode.md) | Phân tầng KV Session Cache (L1 HBM2 VRAM + L2 Host RAM) và Continuous Batched Decode | Đã chấp nhận | 2026-12-28 | Trụ cột `P11`, `KvTransfer`, `SessionCache`, `server.py` |
| [ADR-0003](ADR-0003-prerepacked-container-v2.md) | Định dạng Container `.mi50` v2 lưu sẵn Tile 128 hàng với tương thích lùi v1 | Đề xuất | 2026-12-27 | Trụ cột `P12`, `Container`, `convert.py`, `weight_upload.hpp` |
| [ADR-0004](ADR-0004-dflash-sampling.md) | DFlash-2 với sampling trên MI50 | Thử nghiệm, mặc định tắt | 2026-12-30 | P20, selector, verify, RNG, scheduler |
| [ADR-0005](ADR-0005-multi-request.md) | Ba phiên DFlash trên MI50 | Thử nghiệm | 2026-12-30 | P21, gateway, KV, scheduler, verify |
