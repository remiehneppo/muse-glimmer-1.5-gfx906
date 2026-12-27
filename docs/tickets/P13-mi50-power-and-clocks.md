# P13 · Quản lý điện năng 178W và xung nhịp MI50

[Bảng tiến độ](README.md) · [Lộ trình MI50](../MI50_OPTIMIZATION_ROADMAP.md#trụ-cột-p13-quản-lý-điện-năng-178-w--xung-nhịp-dpm-trên-mi50-tier-t1) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — Thiết lập telemetry chuẩn theo `tok/J` và bộ đếm ECC phần cứng, đo A/B tác động của `FCLK` DPM7 (`1278 MHz`) và chuẩn hóa quy trình kiểm định undervolt an toàn dưới trần `178,0 W` (chỉ đọc mặc định, không tự ghi đè hệ thống).

## P13-01

**Bộ thu thập telemetry xung nhịp, công suất, tok/J và bộ đếm ECC**

Phụ thuộc: P0-05

- [ ] Tạo `tools/mi50_telemetry.py` lấy mẫu `20 ms` từ sysfs (`pp_dpm_sclk`, `pp_dpm_mclk`, `pp_dpm_fclk`, `power1_input` dự phòng `power1_average`, `in0_input`, `temp1/2/3` và toàn bộ `ras/*_err_count`).
- [ ] Hỗ trợ bọc lệnh chạy `muse-run` để tính công suất trung bình, `SCLK` trung vị, `J/tok`, `tok/J` và báo lỗi ngay nếu phát sinh bất kỳ lỗi ECC nào.
- [ ] Kiểm thử unit test cho bộ phân tích sysfs giả lập và chạy thử trên MI50 ghi nhận baseline `pp512` và decode `8K`.

## P13-02

**Đo đối chứng FCLK DPM7 1278 MHz và power profile theo pha tải**

Phụ thuộc: P13-01

- [ ] Tạo `tools/tune_mi50_clocks.py` với chế độ mặc định `--inspect` (chỉ đọc trạng thái `ppfeaturemask`, bảng DPM, giới hạn công suất) và cờ tường minh `--benchmark-fclk`.
- [ ] Đo A/B xen kẽ giữa `FCLK` DPM6 (`1080 MHz`) và DPM7 (`1278 MHz`) qua `muse-probe`, `pp512` và decode `8K` kèm `mi50_telemetry.py`.
- [ ] Lưu kết quả vào `docs/results/` và ghi rõ băng thông HBM2, công suất tiêu thụ và mức lợi/hại dưới ngưỡng `178,0 W`.

## P13-03

**Quy trình kiểm định undervolt an toàn dưới trần 178W trên MI50**

Phụ thuộc: P13-02

- [ ] Bổ sung mục hướng dẫn cấu hình `amdgpu.ppfeaturemask=0xffffffff` và kịch bản kiểm tra độ ổn định gồm cả `verify_optimization_gates.py --profile undervolt-sdc` (vòng lặp nhiệt bão hòa kiểm hash đầu ra chống SDC VALU + `0` lỗi ECC mới) vào `docs/BUILD.md`.
- [ ] Đánh giá mức phục hồi xung `SCLK` khi prefill `512` (`1488 -> >= 1650 MHz`) và tốc độ decode `M=1` trên máy thử nghiệm khi bật `pp_od_clk_voltage`.
- [ ] Ghi rõ ngưỡng an toàn, tiêu chí rollback và phạm vi trách nhiệm phần cứng trong `docs/MI50_OPTIMIZATION_ROADMAP.md`.
