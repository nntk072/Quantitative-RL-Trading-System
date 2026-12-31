# Sử dụng QRL Studio

QRL Studio tập hợp màn hình giao dịch, tài khoản mô phỏng, bản nháp nghiên cứu và công cụ làm việc cục bộ trong trình duyệt. Hướng dẫn này đi từ mở không gian làm việc đến xem lại giao dịch và bằng chứng nghiên cứu. Các chức năng phụ thuộc vào dữ liệu và hồ sơ do người vận hành cung cấp.

## Mở không gian làm việc

1. Cài môi trường phù hợp với kiến trúc máy theo [hướng dẫn triển khai](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/main-native/deploy/studio/README.md).
2. Từ thư mục gốc của kho mã, chạy `bash scripts/start_studio.sh 127.0.0.1 8080` trên Linux hoặc `./scripts/start_studio.ps1 -BindHost 127.0.0.1 -Port 8080` trong PowerShell trên Windows.
3. Mở `http://127.0.0.1:8080/`. Nếu có yêu cầu xác thực, nhập mã do người vận hành cung cấp. Sau khi tải lại trang, bạn cần nhập lại mã.
4. Khi dùng máy từ xa, làm theo hướng dẫn tạo đường hầm SSH trong tài liệu triển khai. Giữ địa chỉ lắng nghe ở máy cục bộ trừ khi người vận hành đã cấu hình máy chủ trung gian theo tài liệu.

Nếu Studio báo thiếu bản giao diện, hãy khôi phục bản phát hành tương ứng hoặc làm theo hướng dẫn dựng giao diện. Quá trình dựng thay thế các tệp phân phối. Hãy lưu mọi thay đổi cục bộ trước khi thực hiện.

## Làm quen với giao diện

Thanh bên trái mở các màn hình. Di chuột lên biểu tượng để xem tên hoặc chọn **Mở rộng thanh bên**. Nhấn Ctrl+K hoặc Cmd+K để tìm nhanh màn hình theo tên. Dùng phím mũi tên và Enter để chọn, dùng Escape để đóng bảng tìm kiếm hoặc ngăn công cụ.

| Màn hình | Nội dung cần xem |
| --- | --- |
| Giao dịch | Nguồn biểu đồ, đồng hồ, tài khoản, phiếu lệnh, vị thế và nhật ký |
| Thống kê | Thống kê giao dịch mô phỏng và kết quả đã ghi |
| Kiểm toán | Trạng thái quản trị và bằng chứng |
| Huấn luyện | Phân giải bản nháp cấu hình, xem hành động đã đăng ký và các lượt chạy |
| Tính toán | Thông tin tài nguyên và trạng thái tác vụ |
| Dữ liệu | Kiểm tra tập dữ liệu và đặc trưng |
| Tệp | Duyệt tệp và ghi chú cục bộ được phép |
| Vận hành | Trạng thái vận hành và nhà cung cấp khi đã cấu hình |
| Cài đặt | Tùy chọn hiển thị, tài khoản và giới hạn rủi ro |

Thanh trên cùng hiển thị tài khoản đang chọn và các chỉ số tài khoản. Kiểm tra nhãn nguồn trước khi đọc giá. Dữ liệu minh họa là dữ liệu tổng hợp. Khi dữ liệu thiếu hoặc cũ, hãy kiểm tra nguồn của nó. Dùng **Quyền riêng tư** để che số dư và lãi lỗ trên màn hình.

## Chọn thị trường và xem lịch sử

1. Mở **Giao dịch**. Biểu đồ khôi phục lựa chọn đã lưu khi có thể. Không gian
   mới yêu cầu chỉ số Nasdaq-100 từ Yahoo.
2. Chọn một mã trong danh sách theo dõi để mở biểu đồ. Có thể tìm US100,
   NQ, ES, GC, BTC, Euro, Nvidia hoặc Apple. Nhãn cạnh mã cho biết nguồn.
   US100 và US500 mở chỉ số tham chiếu tương ứng. Yahoo có thể trễ.
   Binance cung cấp các cặp tiền mã hóa USDT trong danh sách.
3. Dùng **Đi đến ngày** để xem các nến kết thúc vào ngày UTC đã chọn.
   **Mới nhất** trở về dữ liệu mới nhất. Chọn số nến hoặc khung thời gian
   để đổi khoảng xem. Yahoo giới hạn lịch sử trong ngày theo khung thời gian.
   Có thể dùng nến ngày hoặc mở tệp cục bộ cho lịch sử cũ hơn.
4. Mở **Phát lại**, chọn **Chọn nến** rồi bấm vào nến, hoặc kéo thanh trượt.
   Dùng nút phát, bước và tốc độ để xem diễn biến.

Khi nguồn không trả dữ liệu, biểu đồ hiển thị trạng thái không khả dụng.
Có thể mở tệp từ **+ Bảng** qua **Mở dữ liệu cục bộ**. Danh sách theo dõi
chỉ hiển thị báo giá khi nguồn trả về giá. Hệ thống kiểm tra trước khi thêm mã.
Báo giá có thể thay đổi và từng khung thời gian vẫn có thể bị giới hạn.

DOM hiển thị ảnh chụp độ sâu sổ lệnh Binance giao ngay cho các cặp được hỗ trợ.
Dữ liệu làm mới khi mở bảng. Các nguồn khác hiện chưa có độ sâu sổ lệnh trong
Studio. Chọn lệnh giới hạn hoặc lệnh dừng phía trên sổ lệnh, rồi bấm mức giá
để chuẩn bị phiếu. Cũng có thể giữ Shift khi bấm để chuẩn bị lệnh dừng.
Kiểm tra phiếu trước khi gửi. Khối lượng trong DOM là lệnh đang chờ.

Bấm mã bên trái thanh công cụ biểu đồ để tìm theo thị trường và nguồn.
Mở danh sách khung thời gian để chọn khung được hỗ trợ hoặc đánh dấu
khung yêu thích. Biểu đồ theo số giao dịch và theo biên độ cần nguồn dữ liệu
giao dịch chi tiết. Bộ chọn ngày cho phép chọn năm, tháng và ngày.
Dùng các biểu tượng bên phải để mở bảng và ghim hoặc bỏ ghim trong
**Sản phẩm**. Menu **⋯** cho phép gắn bảng vào các cạnh hoặc mở cửa sổ nổi.
Kéo tiêu đề bảng đến cạnh để gắn. Dùng nút thu nhỏ, phóng to hoặc đóng trên
bảng. Mở lại biểu đồ đã đóng từ thanh công cụ bên phải.

Thanh bên trái chứa công cụ vẽ. Bấm ngôi sao để ghim vào thanh yêu thích có
thể kéo thả. Mở **Chỉ báo** để tìm, thêm, ẩn hoặc ghim chỉ báo. Thanh dưới
biểu đồ có khoảng thời gian, bộ chọn ngày, trình kiểm thử và trình tạo chiến lược.

## Thực hành với phiếu lệnh mô phỏng

1. Chọn tài khoản trên thanh trên cùng và kiểm tra mã. Tài khoản đã cấu hình
   chỉ hỗ trợ mã có chi phí được cấu hình. Với mã tham chiếu chưa được hỗ trợ,
   có thể chọn **Chuyển sang tài khoản mô phỏng 100.000 USD** khi tài khoản
   đó hỗ trợ mã đang xem.
2. Khi chọn tài khoản mô phỏng được hỗ trợ, Studio tự kết nối biểu đồ hiện
   tại với tài khoản đó. Với Yahoo và Binance, Studio dùng nến đã xác nhận
   đóng và cập nhật khi màn hình giao dịch đang mở. Kết nối cũ chặn gửi phiếu
   lệnh. Phiếu hiển thị giá đóng đã xác nhận và thời gian nến. Với Yahoo,
   thời gian là lúc mở nến khi nguồn không cung cấp lúc đóng. Lệnh giấy chưa
   được gửi đến nhà môi giới.
3. Mở **Lệnh** trong bảng thực hiện hoặc bấm mua hay bán trên biểu đồ để mở
   phiếu. Nhập giá vào, dừng lỗ và mục tiêu. Trong **Tính khối lượng vị thế**,
   chọn số lượng, phần trăm rủi ro, rủi ro USD hoặc giá trị vị thế USD.
   Khối lượng tự cập nhật và làm tròn xuống theo bước được hỗ trợ.
4. Sau khi bấm mua hoặc bán trên biểu đồ, kéo nút dừng lỗ hoặc mục tiêu
   để cập nhật phiếu. Vùng tô màu và nhãn USD thể hiện lãi, lỗ dự kiến theo
   khối lượng và giá trị hợp đồng mô phỏng, chưa tính chi phí. Mũi tên chỉ
   mức giá nằm ngoài vùng đang xem. Chọn **Hủy** để bỏ bản nháp mà không đặt
   lệnh. Có thể nhập mức thoát theo giá, điểm, bước giá hoặc USD. Bước giá
   chỉ có khi hệ thống biết thông số của công cụ. Dừng lỗ và chốt lời mô phỏng
   liên kết OCO, lệnh còn lại được hủy khi một lệnh khớp. Khi tính số lượng
   tự động, chọn giá, điểm hoặc bước giá cho mức dừng để tránh vòng lặp tính toán. Dùng menu **⋯** để
   gắn bảng hoặc mở cửa sổ nổi. Kiểm tra phiếu trước khi gửi
   và xem kết quả trong sổ giao dịch và nhật ký.

Các mã hợp đồng tương lai tham chiếu dùng hệ số CME cho
[NQ và ES](https://www.cmegroup.com/education/courses/introduction-to-equity-index-products/discover-equity-index-notional-value-and-price)
và [GC](https://www.cmegroup.com/markets/metals/precious/gold/specs).
Chuỗi hợp đồng liên tục và chỉ số tham chiếu chưa phải hợp đồng có thể đặt
lệnh tại nhà môi giới. Giới hạn và chi phí của tài khoản vẫn được áp dụng.
Với mã tương lai và cặp Binance có thông tin bước giá, giá lệnh phải đúng
bước giá. Khi kéo trên biểu đồ, điểm đặt tự căn theo bước giá. Lệnh mô phỏng
Binance mới và việc sửa lệnh cần có thông tin bước giá.

## Tạo và kiểm thử chiến lược

1. Mở **Strategy Tester** từ thanh dưới biểu đồ rồi chọn **Sửa chiến lược**
   để mở trình tạo chiến lược. Chọn mẫu hoặc sửa quy tắc vào, thoát và giới hạn rủi ro.
2. Chọn **Chạy trong trình kiểm thử** để xem kết quả trên khoảng nến hiện tại.
   Trong **Strategy Tester**, chọn bản nháp hoặc chiến lược có sẵn rồi chạy
   kiểm thử. **Sửa chiến lược** mở lại cùng bản nháp.
3. Chọn **Cảnh báo** để tạo quy tắc giá cho mã đang xem. Cảnh báo thị trường
   kiểm tra nến đã đóng khi màn hình giao dịch đang mở. Xem thông báo để
   kiểm tra kết quả.

Kết quả trên biểu đồ chưa xác nhận tính hợp lệ của nghiên cứu đã đăng ký.

## Chuẩn bị và kiểm tra nghiên cứu

1. Trong **Dữ liệu**, kiểm tra tập dữ liệu và bối cảnh đặc trưng. Xem thời điểm, nguồn và thông tin phân chia trước khi so sánh.
2. Trong **Strategy Builder**, xem quy tắc vào và thoát, lưu mẫu khi cần. Bản xem trước chưa xác nhận tính hợp lệ của nghiên cứu.
3. Trong **Huấn luyện**, chọn nghiên cứu và cấu hình đã đăng ký, rồi chọn **Phân giải bản nháp**. Xem ma trận hạt giống và các phân đoạn, lịch lưu điểm kiểm tra và tài nguyên cần thiết. Phân giải chưa khởi chạy công việc.
4. Hành động đã đăng ký cần hồ sơ xét duyệt được chuẩn bị độc lập. Xem trước và gửi đều kiểm tra lại hồ sơ cùng đầu vào hiện tại. Nếu hành động không khả dụng, nhờ người vận hành xem [hợp đồng Studio](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/main-native/qrl/studio/README.md).
5. Chọn **Làm mới** ở màn hình lượt chạy. Kiểm tra danh tính và vai trò giai đoạn trước khi chọn **So sánh mục đã chọn**. Xem **Kiểm toán** để tìm bằng chứng còn thiếu hoặc cổng đang bị chặn.

Giữ giai đoạn báo cáo đã khóa ngoài quá trình chọn mô hình và ngưỡng. Giá trị khung thời gian cao chỉ có sau khi nến đóng. Trạng thái đặc trưng đã khớp phải được học từ các hàng huấn luyện. Xem [hướng dẫn nghiên cứu](../research/README.md) để biết quy tắc về tính hợp lệ.

Trong **Kiểm toán → Kiểm tra trước**, chọn mục tiêu để xem các kiểm tra
liên quan, thời điểm quan sát và cách xử lý. Có thể sao chép lệnh chẩn đoán
khi có sẵn. Hướng dẫn này không cấp quyền chạy.
Trước khi gửi hành động đã xác minh, xem tài nguyên tối thiểu, số bước mỗi
seed và phạm vi đầu ra. Chi phí và thời gian chưa có khi chưa xác minh đơn
giá và thời gian chạy. Trong **Vận hành**, bản ghi đang chạy có thể có
tiến trình chưa xác minh sau khi khởi động lại. Ước lượng tiến độ trực tiếp
chỉ dùng tiến trình mà phiên Studio hiện tại quan sát được.
Khi bật lấy mẫu tài nguyên, lượt huấn luyện đã đăng ký quan sát mức sử dụng
trung bình của các thiết bị mà `nvidia-smi` nhìn thấy. Số đo gồm cả tác vụ
khác trên các thiết bị đó. Khi thiếu hoặc quá hạn, giá trị chuyển thành chưa
xác định. Số đo không thể hiện riêng phần GPU của tiến trình huấn luyện.

## Tiếp tục không gian mô phỏng

Sau khi khởi động lại, Studio khôi phục vị thế và lệnh chờ đã lưu.
Khi mở biểu đồ thị trường đã lưu, Studio kiểm tra nguồn và xử lý các nến
đã đóng mới có trước khi tiếp tục giao dịch giấy. Khi chuyển sang tài khoản
có vị thế hoặc lệnh chờ, Studio cũng mở biểu đồ đã lưu của tài khoản đó.
Nếu không xác minh được nguồn, Studio giữ trạng thái tài khoản và hiển thị
biểu đồ đã lưu để kiểm tra. Hãy thử kết nối lại trước khi tiếp tục.

## Mở không gian khi sổ sao chép cần phục hồi

Nếu Studio không khởi động vì sổ sao chép cần được người vận hành phục hồi,
hãy giữ nguyên cơ sở dữ liệu và mọi tệp trong `logs/studio/paper`. Từ thư mục
gốc của kho mã, người vận hành có thể mở không gian để kiểm tra bằng
`python -m qrl.studio --host 127.0.0.1 --port 8080 --allow-recovery-workspace`.
Tùy chọn này khóa các thao tác thay đổi tài khoản mô phỏng và vẫn cho phép
tạm dừng khẩn cấp. Điểm kiểm tra mức sẵn sàng trả mã 503 khi cần phục hồi.
Khôi phục sổ và hồ sơ định danh tương ứng theo quy trình ngoại tuyến trước
khi khởi động bình thường. Không tự tạo tệp định danh thay thế.

## Dùng công cụ làm việc cục bộ

1. Chọn **Công cụ không gian làm việc**. Trong **Trợ lý**, tìm tài liệu tham chiếu cục bộ và mở kết quả để xem nguồn. Khi có mô hình cục bộ, câu trả lời có thể dùng tài liệu bạn đính kèm rõ ràng.
2. Trong **Sổ làm việc**, nhập tên và chọn **Mở sổ tay**. Thêm ô văn bản, truy vấn hoặc biểu đồ. Chọn **Lưu các ô** trước khi chọn **Chạy ô đã lưu**. Mở sổ không tự chạy ô.
3. Trong **Trình chỉnh sửa**, tìm tệp nguồn được hỗ trợ và chọn **Sao chép vào bản nháp**. Sửa bản nháp riêng, xem khác biệt và kiểm tra thay đổi trước khi áp dụng. **Hoàn tác bản sửa đổi của mình** chỉ khả dụng khi bản ghi sửa đổi vẫn khớp.
4. Trong **Khôi phục**, đọc hướng dẫn trước khi sao lưu. Xuất tùy chọn trình duyệt riêng từ **Cài đặt**. Dừng mọi phiên Studio trước khi sao lưu ngoại tuyến và khôi phục vào thư mục mới theo [hướng dẫn triển khai](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/main-native/deploy/studio/README.md#offline-backup-and-recovery).

Công cụ tác vụ chỉ chạy kiểm thử đã đăng ký và được phê duyệt có thời hạn. Nếu các bản nháp đồng thời xung đột, hãy giữ bản nháp và tải phiên bản hiện tại trước khi giải quyết.

## Ngôn ngữ và khả năng tiếp cận

Trong **Cài đặt → Riêng tư và hiển thị → Ngôn ngữ**, chọn Tiếng Việt hoặc English. Tùy chọn được lưu trong trình duyệt và có trong tệp xuất cài đặt. Giao diện cập nhật mà không cần khởi động lại Studio. Ký hiệu công cụ tài chính, tên tệp, nội dung người dùng và chẩn đoán từ nhà cung cấp giữ nguyên giá trị gốc.

Dùng Tab và Shift+Tab để di chuyển tiêu điểm, Enter để kích hoạt và Escape để đóng ngăn công cụ. Khi phóng to hoặc dùng màn hình hẹp, mở rộng thanh bên nếu cần và cuộn trong bảng đang mở. Kiểm tra dấu hiệu tiêu điểm trước khi kích hoạt. Xuất cài đặt trước khi nhập bộ tùy chọn khác trên trình duyệt khác.

## Xử lý sự cố

| Dấu hiệu | Việc cần kiểm tra |
| --- | --- |
| Trình duyệt không kết nối | Kiểm tra cổng lắng nghe và đường hầm SSH theo hướng dẫn triển khai. |
| Yêu cầu xác thực xuất hiện lại | Xác nhận mã còn hiệu lực và trình duyệt chưa tải lại trang. |
| Thiếu biểu đồ hoặc bối cảnh lịch sử | Kiểm tra nhãn nguồn, giai đoạn và bản ghi dữ liệu hoặc lượt chạy tương ứng. |
| Lệnh bị từ chối | Đọc lý do và kiểm tra giới hạn rủi ro cùng vị thế hiện có. |
| Không thể chạy bản nháp | Lưu phiên bản sổ hiện tại hoặc giải quyết xung đột trước. |
| Hành động nghiên cứu không khả dụng | Kiểm tra hành động đã đăng ký và bằng chứng xét duyệt với người vận hành. |
| Khôi phục báo đang khóa | Nhờ người vận hành dừng phiên Studio sở hữu khóa và giữ nguyên trạng thái ban đầu. |

Xem [hướng dẫn gói Studio](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/main-native/qrl/studio/README.md) để biết hợp đồng cụ thể của tài khoản mô phỏng, xét duyệt và sổ làm việc. Hướng dẫn triển khai bằng tiếng Anh trình bày cách quản lý mã xác thực và lệnh sao lưu.
