#import "../../template/lib.typ": *
#import "../../assets/figures/ch2.typ": fig-seq-auth


Mỗi chức năng được trình bày gồm các mục: mục đích, giao diện, các thành phần của giao diện, dữ liệu được sử dụng, cách xử lý, hàm hoặc sự kiện quan trọng và các ràng buộc. Giao diện của ứng dụng bằng tiếng Anh nên tên các thành phần được giữ nguyên bằng tiếng Anh trong dấu nháy. Tóm tắt của phụ lục này ở @sec:fn-summary.

=== Đăng ký, đăng nhập và khóa API <sec:fn-auth>

*Mục đích:* Tạo tài khoản, duy trì phiên và cấp khóa cho chương trình bên ngoài (`REQ-AUTH-01..08`, `REQ-KEY-01..04`, `REQ-INTG-01..03`).

*Giao diện:*

#screenshot("auth-login", [Trang đăng nhập và đăng ký (chuyển qua lại bằng một nút chọn).])

*Các thành phần trong giao diện:*

#ui-table(
  [Thành phần của trang đăng nhập/đăng ký và trang khóa API],
  (
    [Nút chọn "Sign in" / "Register"],
    [Sign in],
    [Chế độ đăng ký hiện thêm hai ô; khi đổi chế độ, email đã nhập được giữ lại.],
    [Ô "Full name"],
    [Rỗng],
    [Chỉ ở chế độ đăng ký; 1-100 ký tự.],
    [Ô "Email"],
    [Rỗng (gợi ý `you@example.com`)],
    [Kiểm tra định dạng ở cả giao diện và máy chủ.],
    [Ô "Password"],
    [Rỗng],
    [8-128 ký tự; ô ẩn ký tự.],
    [Ô "Confirm password"],
    [Rỗng],
    [Chỉ ở chế độ đăng ký; phải khớp ô trên.],
    [Nút gửi],
    [Bị vô hiệu hóa khi đang gửi],
    [Sau khi thành công, chuyển tới địa chỉ `redirect` đã được kiểm tra (không cho chuyển ra ngoài hệ thống).],
    [Trang "Settings": thẻ "Account", "Integrations", "API access"],
    [Account],
    ["Integrations" có ô dán token Hugging Face, hiện tên tài khoản và vài ký tự cuối sau khi lưu, và nút ngắt kết nối.],
    [Trang "API keys": nút tạo, hộp "New API Key" (ô "Name")],
    [Rỗng (gợi ý "e.g. Production script")],
    [Khóa đầy đủ chỉ hiện một lần trong hộp "Copy this now" kèm nút sao chép.],
    [Trang "API keys": bảng khóa, nút thu hồi],
    [-],
    [Khi thu hồi, hệ thống hỏi xác nhận ("Revoke API key").],
  ),
)

*Dữ liệu được sử dụng:*

#data-used(
  [Dữ liệu của chức năng đăng ký, đăng nhập, khóa API],
  (
    ([`users`], "TSQ"),
    ([`refresh_tokens`], "TSQ"),
    ([`api_keys`], "TSQ"),
    ([`user_integrations`], "TSXQ"),
  ),
)

*Cách xử lý:* Trước khi băm hay đối chiếu bất kỳ mật khẩu nào, yêu cầu đăng nhập và đăng ký được kiểm tra qua bộ giới hạn tần suất trong bộ nhớ (`auth/rate_limit.py`, cửa sổ cố định): 20 lần thử đăng nhập mỗi phút và 5 lần đăng ký mỗi giờ cho một địa chỉ máy khách, 10 lần đăng nhập sai trong 15 phút cho một email. Lần thử theo email được tính trước rồi hoàn lại khi mật khẩu đúng, để các yêu cầu song song không cùng lọt dưới giới hạn; đổi lại, người khác có thể khiến một tài khoản bị khóa tạm thời. Địa chỉ máy khách chỉ lấy từ `X-Forwarded-For` khi yêu cầu đến từ một proxy tin cậy (`FORWARDED_ALLOW_IPS`). Đăng nhập xác minh mật khẩu bằng argon2id trên một nhóm luồng riêng (mỗi lần xác minh tốn 50-100 ms CPU, nên nếu chạy trên vòng lặp sự kiện thì một loạt đăng nhập sẽ làm nghẽn cả luồng SSE lẫn việc giao việc cho GPU). Nếu địa chỉ email chưa được đăng ký, hệ thống vẫn đối chiếu mật khẩu với một giá trị băm giả để tránh làm lộ sự tồn tại của tài khoản qua thời gian phản hồi. Khi đăng nhập thành công, hệ thống cấp hai cookie: token truy cập (JWT, `HttpOnly`, `SameSite=Lax`, 15 phút) và token làm mới (chuỗi ngẫu nhiên 32 byte, chỉ lưu SHA-256, `HttpOnly`, `SameSite=Strict`, giới hạn đường dẫn `/api/auth`, 30 ngày). Mỗi yêu cầu có phiên chỉ cần xác minh chữ ký và hạn của JWT, không truy vấn cơ sở dữ liệu; vì vậy quyền quản trị (cần hiệu lực ngay) không nằm trong JWT mà được đọc lại từ cơ sở dữ liệu mỗi lần. Khi JWT hết hạn, giao diện gọi `POST /api/auth/refresh`, thao tác này thay mới token như mô tả ở @fig:seq-auth.

Mật khẩu được băm bằng argon2id @rfc9106; việc băm và so khớp chạy trên một nhóm luồng riêng để một loạt đăng nhập không làm nghẽn vòng lặp sự kiện đang phục vụ các luồng SSE.

*Đăng nhập và làm mới phiên* (@fig:seq-auth). Token truy cập là một JWT @rfc7519 hiệu lực 15 phút, được xác minh mà không cần truy vấn cơ sở dữ liệu và nằm trong cookie HttpOnly; token làm mới là một chuỗi ngẫu nhiên hiệu lực 30 ngày, nằm trong cookie HttpOnly `SameSite=Strict`, chỉ được gửi kèm các yêu cầu tới `/api/auth`. Hệ thống chỉ lưu giá trị băm của token làm mới. Sau mỗi lần sử dụng, hệ thống thu hồi token bằng phép cập nhật có điều kiện và cấp token kế tiếp thuộc cùng họ. Nếu phép cập nhật không tác động tới dòng nào (hai yêu cầu cùng dùng một token) hoặc token đã bị thu hồi từ trước, toàn bộ họ token bị thu hồi.

#fig-seq-auth() <fig:seq-auth>

*Hàm / sự kiện:*

```python
async def rotate(session, raw):           # auth/refresh.py
    row = find_by_hash(raw)
    if row is None:                        raise InvalidRefreshToken
    if row.revoked_at is not None:         # đã dùng hoặc đã bị thu hồi: có thể bị lộ
        revoke_family(row.family_id);      raise InvalidRefreshToken("reuse")
    if row.expires_at <= now():            raise InvalidRefreshToken
    claimed = UPDATE refresh_tokens SET revoked_at = now()
              WHERE id = row.id AND revoked_at IS NULL RETURNING id
    if not claimed:                        # thua một yêu cầu làm mới đồng thời
        revoke_family(row.family_id);      raise InvalidRefreshToken("reuse")
    new_raw = issue(row.user_id, row.family_id)
    return row.user_id, new_raw
```

Khóa API gồm `thsk_` và 48 ký tự thập lục phân từ `secrets.token_hex(24)`; chỉ băm SHA-256 và sáu ký tự đầu sau tiền tố được lưu. Mỗi khóa được giới hạn 60 yêu cầu trong cửa sổ cố định 60 giây, bằng bộ đếm trong bộ nhớ (cách này đúng vì dịch vụ chỉ chạy một tiến trình); khóa của bộ đếm là giá trị băm của khóa API, không bao giờ là khóa gốc.

*Tài khoản quản trị tạo sẵn và kết nối Hugging Face:* Lúc khởi động, nếu chưa có quản trị viên nào, hệ thống tạo một tài khoản (hoặc nâng quyền tài khoản thường đang giữ địa chỉ đó); tài khoản quản trị viên đã có không bao giờ bị thay đổi, và nếu về sau tài khoản tạo sẵn bị xóa thì nó không được tạo lại, miễn là vẫn còn quản trị viên khác. Token Hugging Face được gửi tới Hub để kiểm tra (`whoami`) trước khi lưu; bản lưu là bản mã Fernet (mã hóa đối xứng), và không endpoint nào trả lại token. Khóa mã hóa là `OMNITRAIN_SECRETS_KEY`, hoặc nếu không đặt thì được dẫn xuất từ khóa ký JWT bằng HKDF với nhãn riêng.

*Các ràng buộc:* Mật khẩu 8-128 ký tự; email duy nhất không phân biệt hoa thường; mọi yêu cầu ghi dùng cookie phải qua `verify_origin` (so sánh header `Origin` với `Host`/`X-Forwarded-Host` hoặc danh sách `ALLOWED_ORIGINS`; yêu cầu không có `Origin` được coi là không đến từ trình duyệt); đăng nhập vào tài khoản bị vô hiệu hóa trả về mã 403.

=== Quản lý dự án <sec:fn-project>

*Mục đích:* Tạo, xem, sửa, xóa dự án (`REQ-PROJ-01..04`).

*Giao diện:*

#screenshot("projects", [Danh sách dự án; nút "New project" mở hộp thoại tạo dự án.])

*Các thành phần trong giao diện:*

#ui-table(
  [Thành phần của trang danh sách dự án và tổng quan dự án],
  (
    [Nút "New project" mở hộp thoại],
    [-],
    [Hộp thoại gồm hai bước chọn bằng thẻ: loại dữ liệu, rồi tác vụ.],
    [Ô "Project name"],
    [Rỗng (gợi ý "e.g. Defect Detection Model")],
    [Bắt buộc.],
    [Ô "Description"],
    [Rỗng],
    [Tùy chọn.],
    [Thẻ "Modality" rồi thẻ "Task"],
    [Chưa chọn],
    [Năm loại dữ liệu; tác vụ chỉ chọn được nếu có backend khả dụng hỗ trợ và chưa bị quản trị viên tắt; tác vụ thử nghiệm có nhãn riêng.],
    [Dòng dự án],
    [-],
    [Mỗi dự án một dòng (hoặc thẻ): tên, loại dữ liệu, số liệu, điểm tốt nhất, trạng thái lần chạy cuối và một nút cho bước tiếp theo; dự án đang có lần chạy được đưa lên đầu; bấm để vào tổng quan.],
    [Thanh công cụ danh sách dự án],
    [Sắp xếp theo hoạt động gần nhất; dạng danh sách],
    [Tìm kiếm theo tên, lọc theo loại dữ liệu, sắp xếp, chuyển giữa dạng danh sách và dạng thẻ (lựa chọn được ghi nhớ).],
    [Tổng quan: "Pool items", "Snapshots", "Runs"],
    [-],
    [Số liệu của dự án.],
    [Tổng quan: bốn bước của quy trình (dữ liệu, bản chụp, huấn luyện, dùng mô hình)],
    [-],
    [Mỗi bước hiện trạng thái và lối vào; bước huấn luyện bị chặn kèm lý do nếu tác vụ cần lớp mà chưa đủ lớp; hiện lần chạy tốt nhất theo điểm đánh giá.],
    [Nút sửa, nút xóa dự án],
    [-],
    [Khi xóa, hệ thống hỏi xác nhận ("Delete project").],
  ),
)

*Dữ liệu được sử dụng:*

#data-used(
  [Dữ liệu của chức năng quản lý dự án],
  (
    ([`projects`], "TSXQ"),
    ([`datasets`], "TXQ"),
    ([`dataset_versions`], "TXQ"),
    ([`training_runs`], "XQ"),
    ([`dataset_items`, `dataset_version_items`, `annotations`, `label_classes`], "XQ"),
    ([`plugin_settings` (kiểm tra tác vụ có bật)], "Q"),
  ),
)

*Cách xử lý:* Khi tạo dự án, hệ thống kiểm tra xem tác vụ còn được bật và có backend hỗ trợ hay không. Sau đó, hệ thống tạo dự án, bộ dữ liệu phù hợp với tác vụ và bản nháp trong cùng một giao dịch. Nếu một bước thất bại, giao dịch được hoàn tác để tránh tạo dự án thiếu bộ dữ liệu hoặc bộ dữ liệu thiếu bản nháp. Khi xóa dự án, hệ thống lần lượt: hủy các lần huấn luyện đang chờ hoặc đang chạy (và chờ bộ ghi sự kiện ghi xong, để không có luồng nào còn ghi sự kiện cho một dòng sắp biến mất), xóa đối tượng S3 theo các khóa lấy từ chính các dòng sắp xóa, xóa các dòng thành viên bản chụp (khóa `RESTRICT`), rồi xóa dự án để cơ sở dữ liệu xóa theo tầng phần còn lại.

*Các ràng buộc:* Tác vụ không đổi sau khi tạo; chỉ sửa được tên và mô tả; người dùng chỉ thấy dự án của mình.

=== Tải lên dữ liệu <sec:fn-upload>

*Mục đích:* Đưa dữ liệu vào kho dữ liệu của dự án và bản nháp (`REQ-DATA-01..09`).

*Giao diện:*

Việc tải lên nằm trong ngăn "Add data" của trang Dữ liệu.

#screenshot("upload-files", [Ngăn "Add data" cho tác vụ dạng tệp: cây thư mục lớp và tập.], height: 7.5cm)
#screenshot(
  "upload-text",
  [Ngăn "Add data" cho tác vụ văn bản: bên trái nhập mẫu, bên phải xem trước hàng chờ.],
  height: 7.5cm,
)

*Các thành phần trong giao diện:*

#ui-table(
  [Thành phần của ngăn "Add data"],
  (
    [Vùng thả (tác vụ tệp)],
    [Trống],
    [Thả tệp, thư mục hoặc tệp nén (`.zip`, `.tar`, `.tar.gz`, `.tgz`, `.gz`) vào bất kỳ đâu; bố cục (lớp, tập) được *suy đoán* từ đường dẫn rồi hiển thị cho người dùng thay vì áp dụng ngầm. Khi thả vào một cột lớp hay một thư mục, cấp tương ứng được cố định.],
    [Thẻ tóm tắt ("ImportSummary")],
    [Ẩn khi chưa có gì],
    [Số tệp, cân bằng giữa các lớp (thanh tỉ lệ, để dễ thấy lớp quá ít mẫu hoặc mất cân bằng), tập của mỗi tệp được xác định từ đâu, và các tệp lỗi; nút đọc lại bố cục, đặt một tập cố định cho tệp chưa có tập, bỏ tệp lỗi.],
    [Ba cách xem: cột theo lớp ("ClassLanes"), cây thư mục ("FolderTree"), bảng ("ReviewTable")],
    [Cột theo lớp],
    [Cột theo lớp: mỗi lớp một dải ảnh xem trước (lấy mẫu đều trước, mở rộng khi cần) để thấy ngay ảnh nằm sai thư mục; kéo ảnh giữa các cột để đổi lớp; thả tệp từ máy vào một cột để đưa thẳng vào lớp đó. Cây thư mục cho thấy các lớp sẽ được tạo. Bảng cho phép lọc, chọn nhiều và sửa hàng loạt tập và lớp. Cả ba cách xem đều thao tác trên cùng tập tệp đang chờ.],
    [Ô chọn tập của mỗi mẫu],
    [`auto` nếu tệp không nằm trong thư mục tập],
    [`auto` nghĩa là chưa quyết định: lúc bấm Upload, mẫu `auto` được chia ở trình duyệt (mặc định 80/10/10, phân tầng theo lớp nếu bật); mẫu đã có trong bản nháp giữ tập cũ.],
    [Thẻ "Type or paste" (tác vụ văn bản)],
    [Mở sẵn],
    [Ô "Text" nhiều dòng, nút "Add item" (bị vô hiệu hóa khi ô trống); mẫu được đưa vào cùng bảng rà soát.],
    [Thẻ "Import files" (tác vụ văn bản)],
    [-],
    [Vùng thả nhận `.txt`, `.md`, `.csv`, `.tsv`, `.jsonl` (tối đa 1 MB mỗi tệp văn bản); chọn cột văn bản và cột nhãn; xem trước 5 dòng.],
    [Nhập CSV dạng bảng: "Target column", "Split"],
    [Rỗng (gợi ý "Select the label column")],
    [Cột mục tiêu bắt buộc; giá trị nhãn không khớp lớp nào được báo ở hộp "Unmatched class names".],
    ["Import a YOLO dataset" (dự án phát hiện đối tượng)],
    [-],
    [Thả thư mục hoặc tệp nén có ảnh, tệp nhãn `.txt` và tên lớp (`data.yaml` hoặc `classes.txt`); xem trước số ảnh, số hộp, các lớp sẽ được tạo và các tệp bị bỏ qua kèm lý do. Cách nhập này vẫn dùng đường tải lên riêng (chưa qua khay tải lên và bước hỏi trước).],
    [Thanh dưới ("CommitBar")],
    [Cố định ở đáy],
    [Số mẫu mỗi tập sẽ được tạo; các vấn đề (lỗi, trùng, thiếu lớp) chưa được liệt kê ở nơi khác; nút Upload.],
    [Khay tải lên ("UploadTray")],
    [Ẩn khi không có công việc],
    [Mỗi lần tải là một công việc nền: tiến độ, thời gian còn lại, nút hủy; khi xong, khay hiện thẻ kết quả (đã thêm, đã có sẵn, lỗi kèm nút chỉ thử lại các tệp lỗi, phân bố lớp, bước nên làm tiếp). Khay chỉ tồn tại trong bộ nhớ: tải lại trang sẽ kết thúc công việc, nên trình duyệt hỏi xác nhận trước.],
  ),
)

*Dữ liệu được sử dụng:*

#data-used(
  [Dữ liệu của chức năng tải lên],
  (
    ([`dataset_items` (kho dữ liệu chung)], "TSQ"),
    ([`vision_features`, `audio_features`, `video_features`, `text_features`, `tabular_features`], "TQ"),
    ([`annotations`], "TQ"),
    ([`dataset_version_items` (bản nháp)], "TQ"),
    ([Kho đối tượng: `pool/{projectId}/...`], "TQ"),
  ),
)

*Cách xử lý:* Quy trình thêm dữ liệu có ba bước, chia làm hai phần. Phía trình duyệt: (1) *đặt chỗ*: Khi người dùng thả dữ liệu vào, trình duyệt liệt kê các tệp và giải nén tệp nén trên một luồng riêng. Trình duyệt loại bỏ và đếm các tệp rác hoặc các mục có đường dẫn không an toàn. Ở bước này, dữ liệu vẫn nằm trên máy người dùng; (2) *rà soát*: bố cục được suy đoán và hiển thị, người dùng sửa lớp và tập; trước khi gửi, trình duyệt băm từng tệp (SHA-256, cùng mã băm mà kho dữ liệu dùng để định địa chỉ) rồi gửi `POST /projects/{id}/items/preflight` để hỏi máy chủ: tệp mà bản nháp đã có, hoặc trùng nội dung với một tệp khác đang chờ, không được gửi, vì máy chủ cũng giữ tập đầu tiên và không gán lại nhãn, nên bỏ qua các tệp này không làm thay đổi kết quả (bước này chỉ là gợi ý: tệp nào không băm hoặc không hỏi được vẫn được gửi, và máy chủ loại trùng thêm một lần); (3) *công việc nền*: khi bấm Upload, các mẫu `auto` được chia tập ở trình duyệt theo cùng thuật toán với `plan_split` của máy chủ (xáo từng nhóm, cắt theo tỉ lệ, tập kiểm thử nhận phần dư, phân tầng theo lớp nếu bật), rồi được gom thành một công việc nền gửi từng đơn vị qua hai bộ gửi (một cho tệp, một cho mẫu inline), giữ lại những gì lỗi hoặc chưa gửi để thử lại. Phần thuần (chia tập, lọc theo hàng đợi, tạo đơn vị gửi) không dùng API trình duyệt nên kiểm thử được bằng `bun test`. Phía máy chủ, với tệp: máy chủ đọc từng tệp (tối đa 50 MB; video tối đa 200 MB và đọc từng tệp một), tải lên kho đối tượng đồng thời tối đa bốn tệp và *ngoài* mọi giao dịch (I/O mạng chậm không được giữ giao dịch mở; một đối tượng thừa sau lỗi cơ sở dữ liệu là vô hại vì địa chỉ theo nội dung, lần thử lại dùng lại nó). Sau đó, với mỗi tệp trong một điểm lưu riêng: tìm mẫu gốc cùng `content_hash`; nếu chưa có thì tạo mẫu, ghi kích thước ảnh và gán lớp (chỉ cho mẫu *mới tạo*, vì mẫu trùng là nội dung đã có trong kho, có thể đã được gán nhãn khác); nếu có và đang bị xóa mềm thì khôi phục; cuối cùng thêm vào bản nháp với tập đã chọn (bỏ qua nếu đã có). Kết quả trả về theo từng tệp (thành công, trùng, bị từ chối kèm lý do). Với video, tệp được mở bằng OpenCV để xác nhận giải mã được, đo khung hình và thời lượng, và trích một khung đại diện làm ảnh thu nhỏ. Với phát hiện đối tượng, mỗi tệp đi kèm danh sách hộp của nó (hoặc dấu không có đối tượng, hoặc không có gì), được kiểm tra bằng cùng mô-đun với việc gán nhãn thủ công; trình nhập YOLO ở giao diện chỉ là một hàm thuần đổi định dạng rồi dùng chính đường tải lên này. Với mẫu inline (văn bản, dạng bảng): ghi theo lô trong một điểm lưu; nếu lô vi phạm ràng buộc thì ghi lại từng mẫu một, để một mẫu lỗi không ảnh hưởng tới các mẫu khác.

*Hàm / sự kiện:*

```python
async def upload_to_pool(project_id, data, ext, content_type):   # services/storage.py
    h = sha256(data).hexdigest()
    key = f"pool/{project_id}/{h[:2]}/{h}{ext}"
    existed = file_exists(BUCKET_DATASETS, key)
    if not existed: put_object(BUCKET_DATASETS, key, data, content_type)
    return PoolObject(key=key, hash=h, byte_size=len(data), is_duplicate=existed)
```

*Các ràng buộc:* Mọi đường tải lên mới phải dùng `upload_to_pool`. Nếu bỏ qua hàm này, hệ thống có thể tiếp nhận tệp trùng qua đường tải lên đó mà không báo lỗi; loại nội dung do tác vụ quy định; tệp vượt giới hạn (50 MB, video 200 MB) bị từ chối riêng; dự án phát hiện đối tượng nhận `boxes` theo tệp và từ chối `classId` chung.

=== Quản lý lớp và gán nhãn <sec:fn-classes>

*Mục đích:* Tạo lớp, gán nhãn cho mẫu, theo dõi số mẫu của từng lớp theo từng tập (`REQ-LBL-01..08`).

*Giao diện:*

Lớp và nhãn nằm ở trang Dữ liệu: thẻ lớp, và ngăn chi tiết của từng mẫu ở thẻ duyệt.

#screenshot("classes", [Trang Dữ liệu, thẻ lớp: bảng lớp kèm số mẫu theo từng tập.])
#screenshot("box-labelling", [Gán nhãn hộp bao: vẽ, kéo và đổi lớp của hộp trên ảnh.], height: 7.5cm)

*Các thành phần trong giao diện:*

#ui-table(
  [Thành phần của trang lớp và công cụ gán nhãn],
  (
    [Ô nhập tên lớp mới],
    [Rỗng ("New class name, then Enter")],
    [Nhấn Enter để thêm lớp vào danh sách chờ lưu.],
    [Hộp "Add several classes"],
    [Rỗng ("One per line, or comma-separated")],
    [Thêm nhiều lớp một lúc.],
    [Bảng lớp: màu, tên, mô tả, số mẫu theo tập (thanh tỉ lệ), menu của hàng],
    [Màu tự gán],
    [Sửa tại chỗ; mô tả tùy chọn; cảnh báo ("attention badge") với lớp quá ít mẫu.],
    [Ô "Search classes", ô "Sort classes"],
    [Rỗng; thứ tự tạo],
    [Lọc và sắp xếp phía giao diện.],
    [Hộp xóa lớp ("Items of this class")],
    [-],
    [Cho phép chọn lớp sẽ nhận các mẫu của lớp bị xóa (gộp).],
    [Hộp "Discard unsaved class changes?"],
    [-],
    [Hiện khi rời trang mà còn thay đổi chưa lưu; mọi thay đổi được lưu một lần bằng nút lưu.],
    [Trang Dataset: thanh công cụ thao tác hàng loạt],
    [-],
    [Gán lớp, đổi tập, xóa cho các mẫu được chọn hoặc cho mọi mẫu khớp bộ lọc.],
    [Trình sửa nhãn của mẫu ("GroundTruthEditor", "CaptionEditor")],
    [Theo loại tác vụ],
    [Lớp, giá trị số, chuỗi tự do; với phân loại token, trình sửa nhãn theo từ ("TagEditor") cho phép chọn một nhãn trong các lớp của dự án rồi bấm từng từ (giữ Shift để chọn một khoảng) và chỉ lưu khi mọi từ đã có nhãn.],
    [Khung vẽ hộp bao ("BoxLabelling", "BoxCanvas")],
    [Lớp đang chọn],
    [Kéo để vẽ; kéo hộp hoặc tay nắm để dời và đổi cỡ; đổi lớp và xóa từng hộp; nút đánh dấu "không có đối tượng" (ảnh nền).],
  ),
)

*Dữ liệu được sử dụng:*

#data-used(
  [Dữ liệu của chức năng lớp và nhãn],
  (
    ([`label_classes`], "TSXQ"),
    ([`annotations`], "TSXQ"),
    ([`dataset_items`, `dataset_version_items`], "Q"),
  ),
)

*Cách xử lý:* Xóa lớp là xóa mềm (`is_active = false`) để các nhãn đang trỏ tới nó giữ khóa ngoại hợp lệ; khi người dùng chọn gộp, các nhãn của lớp bị xóa được chuyển sang lớp đích. Hệ thống dùng một truy vấn nhóm để đếm mẫu trong bản nháp theo lớp và theo tập, kể cả mẫu chưa gán lớp và lớp chưa có mẫu. Chi phí xử lý thấp cho phép cập nhật thống kê mỗi khi người dùng mở trang. Báo cáo chất lượng dữ liệu cần nhiều tài nguyên hơn. Với phân loại token, nhãn nằm trong dữ liệu có cấu trúc mà truy vấn đếm theo lớp không đọc được, nên trang báo "không đếm được" thay vì hiện số 0 gây hiểu nhầm rằng mọi lớp đều trống. Với phát hiện đối tượng, tọa độ trên khung vẽ được đổi sang tỉ lệ của ảnh trước khi gửi, nên hộp không phụ thuộc cỡ hiển thị; mỗi hộp là một dòng nhãn riêng, và thống kê lớp đếm *ảnh có ít nhất một hộp của lớp*. Gán lớp hàng loạt tạo hoặc cập nhật nhãn phân loại của từng mẫu, theo lô; điều kiện của chỉ mục duy nhất từng phần (partial unique index) được viết dưới dạng hằng trong câu lệnh `ON CONFLICT`.

*Các ràng buộc:* Tên lớp duy nhất trong dự án (tối đa 100 ký tự); một nhãn phân loại cho mỗi mẫu; ít nhất 3 mẫu mỗi lớp để phân tầng tự động và không bị cảnh báo; với tác vụ không dùng lớp, thao tác gán lớp bị từ chối bằng mã 400; dự án phát hiện đối tượng từ chối gán lớp hàng loạt; một ảnh không vừa có hộp vừa có dấu không có đối tượng.

=== Duyệt bản nháp, chia tập và báo cáo chất lượng dữ liệu <sec:fn-draft>

*Mục đích:* Chuẩn bị bản nháp trước khi chốt: duyệt, lọc, chia tập, dọn dẹp và kiểm tra chất lượng (`REQ-DRAFT-01..05`).

*Giao diện:*

#screenshot("dataset-browse", [Trang Dữ liệu, thẻ duyệt: mẫu của bản nháp với bộ lọc và thao tác hàng loạt.])

*Các thành phần trong giao diện:*

#ui-table(
  [Thành phần của trang Dữ liệu (thẻ duyệt và thẻ phân bố)],
  (
    [Tab "Browse"],
    [Mở sẵn],
    [Lưới (ảnh, âm thanh, video) hoặc bảng (văn bản, dạng bảng), cuộn ảo; chọn nhiều bằng chuột và bàn phím. Ảnh của dự án phát hiện đối tượng được vẽ chồng các hộp bao.],
    [Thanh lọc: ô "Search filename"],
    [Rỗng],
    [Tìm không phân biệt hoa thường; ký tự đại diện được coi là ký tự thường.],
    [Thanh lọc: lọc theo tập, lớp, "Labeled" (All/Labeled/Unlabeled), "Original" / "Augmented"],
    [All],
    [Số đếm theo lớp không phụ thuộc bộ lọc lớp.],
    [Thanh lọc: sắp xếp "Newest first", "Oldest first", "Filename"],
    [Mới nhất trước],
    [-],
    [Thanh phân trang và chân trang],
    [-],
    [Số mẫu mỗi trang, tổng số.],
    [Thanh thao tác hàng loạt],
    [Ẩn khi chưa chọn],
    [Nút xóa lựa chọn "Clear selection"; menu gán lớp, đổi tập, xóa.],
    [Biểu mẫu chia tự động ("AutoSplitForm")],
    [Tỉ lệ Train/Validation/Test],
    [Nút bật/tắt "Stratify by label class" (khuyến nghị); gợi ý rằng chia không phân tầng có thể khiến một lớp vắng hẳn ở tập kiểm định hoặc kiểm thử.],
    [Thẻ phân bố ("DatasetHealthPanel")],
    [-],
    [Các ô số liệu "Items", "Labeled", "Unlabeled"; phân bố lớp; lớp quá ít mẫu; số mã băm trùng; thống kê riêng theo loại dữ liệu (rộng, cao, thời lượng, số token...).],
    [Nút "Create snapshot"],
    [-],
    [Chuyển sang trình tạo bản chụp.],
  ),
)

*Dữ liệu được sử dụng:*

#data-used(
  [Dữ liệu của chức năng duyệt và chia tập],
  (
    ([`dataset_items`], "XQ"),
    ([`dataset_version_items` (bản nháp)], "SXQ"),
    ([`annotations`, `label_classes`], "Q"),
    ([`vision_features`, `audio_features`, `video_features`, `text_features`, `tabular_features`], "Q"),
  ),
)

*Cách xử lý:* Danh sách mẫu được truy vấn có phân trang, với bộ lọc được chuyển thành điều kiện SQL; thao tác hàng loạt nhận hoặc danh sách mã mẫu tường minh, hoặc một bộ lọc mà máy chủ tự phân giải thành các mẫu khớp *ngay lúc đó* (nên "chọn tất cả mẫu khớp" tác động cả tới các trang không hiển thị), và xử lý chúng theo lô để không chiếm một giao dịch kéo dài. Hai bộ lọc “theo lớp” và “đã gán nhãn” tra bảng đăng ký tác vụ để xác định kiểu nhãn nào chứa thông tin về lớp. Nhờ đó, cả hai bộ lọc đều áp dụng được cho nhãn dạng hộp bao. Khi chia tự động, hệ thống gom mẫu theo lớp (nếu phân tầng) rồi chia từng nhóm theo tỉ lệ; lớp có ít hơn 3 mẫu không được phân tầng. Khi nhận yêu cầu xóa mẫu, hệ thống thử xóa hẳn bản ghi. Nếu một bản chụp còn tham chiếu đến mẫu và ràng buộc `RESTRICT` ngăn thao tác này, hệ thống ghi thời điểm xóa vào trường `deleted_at`.

*Các ràng buộc:* Thao tác sửa hàng loạt chỉ tác động tới bản nháp; mẫu bị xóa mềm được ẩn khỏi danh sách nhưng vẫn có mặt trong các bản chụp cũ.

=== Tạo bản chụp dữ liệu <sec:fn-snapshot>

*Mục đích:* Chốt bản nháp thành bản chụp bất biến, tùy chọn kèm tiền xử lý và tăng cường, và tải bản chụp về thành bộ dữ liệu (`REQ-SNAP-01..11`).

*Giao diện:*

#screenshot(
  "snapshot-builder",
  [Trình tạo bản chụp: các phần tiền xử lý và tăng cường (phía trên là chia tập, phía dưới là ước tính số mẫu và nhãn phiên bản).],
  height: 7.5cm,
)

*Các thành phần trong giao diện:*

#ui-table(
  [Thành phần của trang tạo bản chụp],
  (
    [Ô "Snapshot tag"],
    [Rỗng (gợi ý "e.g. v1.0, baseline-aug")],
    [Bắt buộc; 1-50 ký tự; duy nhất trong dự án.],
    [Nút bật/tắt "Preprocess the dataset"],
    [Tắt],
    [Khi bật, trang hiện danh sách thao tác phù hợp với tác vụ; mỗi thao tác có ô chọn tập (train/validation/test) và các ô tham số được tạo từ mô tả của thao tác.],
    [Nút bật/tắt "Augment the training split"],
    [Tắt],
    [Khi bật, trang hiện các thao tác tăng cường và ô "Copies per training item" (1-10).],
    [Bảng chia tập hiện tại và thanh tỉ lệ],
    [Từ bản nháp],
    [Ước tính "train x số bản sao"; màu riêng cho mẫu đã tiền xử lý và mẫu tăng cường.],
    [Hộp thoại chia tự động],
    [-],
    [Cho phép chia lại trước khi chốt.],
    [Cảnh báo "Unlabeled items", "The draft is empty"],
    [-],
    [Chặn hoặc cảnh báo khi mẫu chưa gán nhãn hay bản nháp rỗng.],
    [Nút tạo],
    [-],
    [Gửi cấu hình; sau đó chuyển về danh sách bản chụp, nơi `BuildStatus` theo dõi trạng thái xây dựng.],
    [Trang chi tiết bản chụp: khung "Export dataset"],
    [Định dạng đầu tiên phù hợp],
    [Ô chọn định dạng được tạo từ `GET /api/dataset-export-formats?versionId=`; ô chọn đưa cả mẫu tăng cường vào gói chỉ hiện khi bản chụp có mẫu tăng cường (mặc định tắt); nút "Export"; danh sách các bản xuất kèm trạng thái, dung lượng và nút tải.],
  ),
)

*Dữ liệu được sử dụng:*

#data-used(
  [Dữ liệu của chức năng tạo bản chụp],
  (
    ([`dataset_versions`], "TSXQ"),
    ([`dataset_version_items`], "TXQ"),
    ([`dataset_items` (mẫu tiền xử lý, tăng cường)], "TXQ"),
    ([`annotations`, `label_classes`, `*_features`], "TQ"),
    ([`dataset_exports`], "TSXQ"),
    ([Kho đối tượng: `snapshots/{versionId}/...`], "TXQ"),
  ),
)

*Cách xử lý:* Xem @fig:seq-snapshot. Bước đồng bộ của yêu cầu kiểm tra cấu hình (thao tác có tồn tại, phù hợp tác vụ, đang bật, tham số hợp lệ, số lượng trong giới hạn), chèn dòng bản chụp ở trạng thái `building`, sao chép toàn bộ phép chia tập của bản nháp bằng một câu `INSERT ... SELECT` và trả về mã 202. Công việc nền `build_snapshot` gồm hai pha:

+ *Pha dẫn xuất (chỉ khi được yêu cầu):* Tiền xử lý chạy trước và thay mẫu ở các tập mà mỗi thao tác chọn; sau đó tăng cường thêm bản sao của mẫu huấn luyện, tạo từ kết quả tiền xử lý. Hệ thống giao các bước tải xuống, giải mã, biến đổi, mã hóa và tải mẫu lên cho các luồng xử lý riêng. Tối đa bốn mẫu được xử lý đồng thời. Riêng video, hệ thống xử lý từng mẫu vì phải giải mã toàn bộ đoạn phim vào bộ nhớ. Vòng lặp sự kiện đảm nhiệm việc ghi cơ sở dữ liệu, mỗi lô 16 mẫu dùng một giao dịch. Pha này cũng lập công thức áp dụng lại (các thao tác của tập huấn luyện cùng giá trị đã học), được ghi vào `dataset_versions.preprocessing_replay` khi bản chụp chuyển sang `ready`.
+ *Pha tệp:* Tải thành viên, nhãn và lớp; suy ra các cột từ bảng đăng ký tác vụ (thêm các cột đặc trưng suy ra từ khóa của dữ liệu dạng bảng và hai cột tổng hợp: chỉ số tập dạng số nguyên và mã mẫu); ghi Parquet và `manifest.json`; rồi chuyển trạng thái từ `building` sang `ready` bằng `UPDATE ... WHERE status = 'building'`.

*Hàm / sự kiện:*

```python
def resolve_column_value(col, member, class_name_by_id):             # services/snapshot.py
    match col.kind:
        case "storage_uri": return f"s3://{BUCKET_DATASETS}/{member.storage_url}"
        case "inline_text": return member.raw_text
        case "split":       return member.split_type
        case "split_index": return {"train": 0, "validation": 1, "test": 2}[member.split_type]
        case "item_id":     return str(member.item_id)
        case "label":       return class name, hoặc giá trị số nếu là hồi quy
        case "scalar":      return member.features_json.get(col.name)
        case "boxes":       return JSON các hộp; "[]" nếu ảnh nền; None nếu chưa gán nhãn
```

*Xuất bộ dữ liệu:* `POST /api/versions/{id}/exports` kiểm tra bản chụp đã sẵn sàng, định dạng tồn tại, phù hợp tác vụ và đang bật, chèn một dòng `pending` vào `dataset_exports` rồi đánh thức kênh riêng. Công việc (`jobs/dataset_export.py`) đọc Parquet và `manifest.json`, bỏ các mẫu tăng cường nếu không được chọn, kiểm tra dung lượng đĩa (khoảng 2,1 lần tổng dung lượng tệp), rồi giao cho lớp định dạng: lớp này chỉ quyết định bố cục và lần lượt sinh các mục của tệp zip, còn các tệp mẫu được tải trước vài tệp bằng 8 luồng và xóa ngay sau khi đã nén. Gói được tải lên `snapshots/{versionId}/exports/{exportId}.zip`, rồi dòng được chuyển trạng thái có điều kiện từ `assembling` sang `ready`. Năm định dạng: `table` (mỗi tập một tệp CSV và một tệp JSON Lines), `yolo` (phát hiện đối tượng: `images/`, `labels/` và `data.yaml`; phân loại ảnh: mỗi lớp một thư mục; cả hai bố cục nhập lại được vào nền tảng), `coco`, `huggingface` (thư mục ảnh hoặc âm thanh kèm tệp siêu dữ liệu; văn bản và dạng bảng là Parquet theo tập) và `raw`. Tên lớp được đổi thành tên thư mục an toàn (không có dấu gạch chéo hay `..`, tên trùng được đánh số).

Cột chỉ số tập dạng số nguyên (`_split_idx`) vẫn được ghi vào mọi bản chụp nhưng hiện không backend nào đọc nó: các backend dùng cột chuỗi `split`. Hạt giống của bản sao tăng cường là hàm của (cấu hình tăng cường, mẫu gốc, thứ tự bản sao), không phụ thuộc mã bản chụp, nên hai bản chụp có cùng dữ liệu và cùng cấu hình chứa cùng các bản sao (`plugins/augmentation/pipeline.seed_for`).

*Các ràng buộc:* Tối đa 20 thao tác mỗi cấu hình; 200.000 mẫu tiền xử lý; 20.000 mẫu tăng cường; 1-10 bản sao; bản chụp lỗi thì các dòng và tệp dẫn xuất dở dang được dọn; phép cần học tham số (chuẩn hóa) luôn fit trên tập huấn luyện; clip dẫn xuất luôn là WebM (VP8); thao tác không làm thay đổi gì thì trả lại chính mẫu gốc; chỉ bản chụp sẵn sàng mới xuất được thành bộ dữ liệu, và khi xóa bản chụp, các bản xuất của nó cũng bị xóa.
