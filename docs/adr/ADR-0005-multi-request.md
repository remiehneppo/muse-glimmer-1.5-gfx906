# ADR-0005 · Ba phiên DFlash trên MI50

Ngày 30/12/2026 · T3 · Thử nghiệm, launcher 256K mặc định 3 slot.

## Bối cảnh

[ADR-0002](ADR-0002-tiered-kv-and-batched-decode.md) phân biệt KV đang sinh với checkpoint L1/L2. Số session lưu được không quyết định số request chạy cùng lúc. [ADR-0004](ADR-0004-dflash-sampling.md) yêu cầu rollback từng hàng và khôi phục đúng trạng thái RNG.

## Quyết định

Một tiến trình giữ một bản trọng số. Gateway xếp lịch theo workspace, giữ thứ tự từng session và định tuyến token theo handle riêng của mỗi lần sinh. Mỗi slot native có luồng giữ ngăn xếp của coordinator. Các luồng lần lượt sở hữu stream HIP theo thứ tự lấy vé, nhả quyền khi chờ ACK, giữa các chunk prefill và khi đăng ký hàng verify. Chỉ chủ vé được truy cập engine và SessionCache. Luồng đọc stdin có thể hủy riêng một handle.

Slot giữ prefix, RNG, KV target, KV assistant, proposal, phân phối lấy mẫu, rollback SWA, taps và graph của assistant. Mỗi lần nhường quyền, dữ liệu cần cho bước sau phải nằm ngoài vùng scratch dùng chung. Khi nhiều slot có hàng sẵn sàng, gom các hàng thật vào một forward target gồm projection, LoRA và LM head dùng chung. Mỗi đoạn chạy RoPE, attention và ghi KV với vị trí cùng địa chỉ riêng. Chấp nhận các đoạn khác độ dài và không chèn hàng giả. Assistant giữ attention và convolution theo slot. Khi có nhiều phiên decode, các block 4 và 8 có thể gộp tối đa 15 hàng W4A16 ở LM head trước khi chọn proposal riêng. Block 16, trace và đo thời gian GPU dùng đường riêng theo slot. Mỗi slot commit số token thực sự được gateway chấp nhận.

Khởi động với S slot trừ khỏi L1 chi phí của S−1 vùng KV mới, logits lưu khi chuyển slot, bộ đệm verify và dự phòng graph. Với 256K, chunk 512, GlobalQ4 và assistant, mỗi slot bổ sung cần 1137,5 MiB target và 40 MiB assistant. L2 vẫn bị giới hạn riêng. Thiếu L1 thì từ chối cấu hình. Chế độ S=1 giữ nguyên giao thức cũ.

## Hệ quả

Bản đầu dùng slot cố định và giữ thứ tự reduction của attention từng sequence. Việc tách attention theo đoạn tăng số lần launch. Kích thước batch phụ thuộc thời điểm phản hồi ACK. Số slot đang hoạt động có thể cao hơn số sequence trong một forward. Hiệu quả phải đo bằng token đầu, khoảng cách token và tổng throughput. Theo yêu cầu triển khai, launcher 256K chuyển sang 3 slot trước khi hoàn tất [các cổng P21](../tickets/P21-multi-request.md). Dùng `--batch-slots 1` để quay về chế độ tuần tự.

## Lập lịch và kích thước đoạn

Khi tất cả các phiên đang prefill, scheduler dùng chunk đã cấu hình. Sau khi có phiên chuyển sang decode, prefill của các phiên còn lại dùng 64 hoặc 128 token theo EMA 50 ms. Đây là ngưỡng điều chỉnh, không cam kết độ trễ tối đa. Khi draft thích ứng, giới hạn kích thước đề xuất ở 8 hàng cho hai phiên decode và 4 hàng cho ba phiên để sử dụng kernel projection nhỏ đến 16 hàng. Cấu hình block cố định vẫn được tôn trọng. ACK có tối đa 1 ms trước khi slot nhường quyền, sau đó chỉ tiếp tục khi có phản hồi hoặc hủy.


## Graph và hủy request

Hai độ rộng target 2 và 3 có hai graph độc lập. Khóa gồm danh sách slot có thứ tự, số hàng và split attention từng đoạn, chế độ argmax, adaptive split-K và định danh LoRA kèm hệ số. Vị trí KV được cập nhật qua bộ nhớ thiết bị. Chỉ chụp graph sau ba lần lặp lại khóa. Dùng eager khi đổi hình dạng, vượt ranh giới split, bật trace hoặc gặp lỗi graph.

Gateway giữ thứ tự theo workspace và session từ trước bước chuẩn bị ảnh và token hóa. Khi một lượt hủy quá hạn, gateway ngừng nhận thêm việc vào worker đó và chờ các lượt khỏe kết thúc. Nếu mọi lượt còn lại đều quá hạn hủy, gateway dừng worker và chờ hệ điều hành xác nhận tiến trình đã thoát trước khi cấp lại slot. Hàng đợi được giữ lại, KV trong worker cũ bị mất.
