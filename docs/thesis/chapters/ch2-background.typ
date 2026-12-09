#import "../template/lib.typ": *
#import "../meta.typ": meta

= Cơ sở lý thuyết <ch:background>

Chương này trình bày các kiến thức nền tảng mà thiết kế của #meta.product dựa vào: những rào cản mà quy trình học máy đặt ra cho người không chuyên (@sec:bg-pipeline), các hướng tiếp cận học máy không cần mã (@sec:bg-nocode), học máy tự động, các framework huấn luyện và việc triển khai mô hình (@sec:bg-automl đến @sec:bg-deploy), và những quyết định kỹ thuật mà một nền tảng không cần mã phải thực hiện đúng thay cho người dùng (@sec:bg-hidden). Cuối chương, các giải pháp hiện có được so sánh theo một bộ tiêu chí cố định (@sec:related) để xác định khoảng trống mà đề tài nhắm tới (@sec:gap).

== Quy trình học máy và rào cản đối với người không chuyên <sec:bg-pipeline>

Một dự án học máy có giám sát thường đi qua các bước sau: thu thập và gán nhãn dữ liệu; chia dữ liệu thành tập huấn luyện, kiểm định và kiểm thử; tiền xử lý và tăng cường dữ liệu; huấn luyện; đánh giá; và triển khai. Sculley và cộng sự @sculley2015debt chỉ ra rằng, trong các hệ thống học máy thực tế, phần mã của mô hình chỉ chiếm một tỉ lệ nhỏ, còn phần lớn công sức và rủi ro nằm ở dữ liệu, cấu hình và các khâu nối giữa các bước. Đối với một người có dữ liệu và có mục đích rõ ràng nhưng không có kỹ năng lập trình, mỗi bước đặt ra một loại rào cản riêng:

- *Dữ liệu:* mỗi framework đòi hỏi một bố cục riêng (thư mục theo lớp, tệp CSV có cột nhãn, tệp chú thích hộp bao theo định dạng YOLO hay COCO). Người dùng phải tự sắp xếp tệp, tự loại mẫu trùng và tự viết mã chia tập, trong khi công cụ gán nhãn thường là một phần mềm riêng.
- *Cấu hình huấn luyện:* người dùng phải chọn kiến trúc mạng, hàm mất mát, bộ tối ưu và hàng chục siêu tham số, rồi diễn đạt chúng bằng mã hoặc tệp cấu hình theo cú pháp của từng framework. Một lựa chọn sai thường chỉ lộ ra khi việc huấn luyện đã chạy, sau khi đã tốn thời gian và tài nguyên tính toán.
- *Đánh giá:* người dùng phải tự viết mã tính độ đo, tự chọn độ đo phù hợp với tác vụ, và phải nhớ đánh giá trên dữ liệu mô hình chưa từng gặp.
- *Triển khai:* mô hình đã huấn luyện chưa dùng được ngay. Người dùng phải viết một dịch vụ phục vụ hoặc chuyển mô hình sang định dạng khác, cài đặt lại bước tiền xử lý ở môi trường đích và ánh xạ chỉ số đầu ra về tên lớp.

Một nền tảng không cần mã giải quyết các rào cản này bằng cách đảm nhận các quyết định kỹ thuật thay cho người dùng. Cách làm đó có một hệ quả: khi một quyết định đã được ẩn, người dùng không còn kiểm tra được nó, nên nền tảng phải thực hiện quyết định đó đúng. @sec:bg-hidden xét những quyết định như vậy.

== Học máy không cần mã và học máy cho người không chuyên <sec:bg-nocode>

=== Các mức trừu tượng của công cụ học máy

Các công cụ học máy có thể được sắp xếp theo mức trừu tượng mà chúng đặt giữa người dùng và framework:

+ *Viết mã:* người dùng gọi trực tiếp thư viện như PyTorch @pytorch hay scikit-learn @pedregosa2011sklearn. Mọi quyết định thuộc về người dùng và mọi khâu nối do người dùng tự viết.
+ *Ít mã, khai báo:* người dùng mô tả mô hình bằng một tệp cấu hình thay vì viết mã, chẳng hạn Ludwig @molino2019ludwig. Số quyết định giảm nhờ giá trị mặc định, nhưng người dùng vẫn phải biết tên và ý nghĩa của các tùy chọn, và vẫn chạy công cụ bằng dòng lệnh.
+ *Lập trình trực quan:* người dùng xây dựng một quy trình (workflow) bằng cách kéo thả và nối các khối (đọc dữ liệu, tiền xử lý, mô hình, đánh giá) trên màn hình, như Orange @demsar2013orange và KNIME @berthold2008knime. Người dùng không viết mã nhưng vẫn phải tự thiết kế quy trình, nên vẫn cần hiểu các khái niệm của học máy và biết khối nào nối với khối nào.
+ *Không cần mã theo mục đích:* người dùng chỉ nêu mục đích (phân loại ảnh, dự đoán một cột) và cung cấp dữ liệu; công cụ tự xây dựng quy trình và đưa ra các quyết định kỹ thuật. Thuộc nhóm này có Teachable Machine @carney2020teachable, AutoTrain Advanced @thakur2024autotrain, các dịch vụ AutoML đám mây và nền tảng thị giác máy tính Roboflow @roboflow.

Luận văn dùng thuật ngữ *không cần mã (No-Code)* theo nghĩa của mức thứ tư: người dùng đi từ dữ liệu đến mô hình được phục vụ hoặc được xuất ra mà không viết mã, không viết hay đọc tệp cấu hình và không phải tự thiết kế quy trình. Định nghĩa này được phân tách thành ba điều kiện kiểm thử được ở @sec:rq.

=== Học máy tương tác và người dùng không chuyên

Lĩnh vực học máy tương tác nghiên cứu cách để chính người dùng, thay vì kỹ sư, xây dựng mô hình. Amershi và cộng sự @amershi2014power tổng kết rằng người dùng xây dựng mô hình hiệu quả nhất qua những vòng lặp nhanh "cung cấp dữ liệu, xem kết quả, sửa dữ liệu", và một công cụ như vậy phải cho người dùng thấy được mô hình đang làm gì để họ biết sửa ở đâu. Yang và cộng sự @yang2018grounding quan sát người không chuyên tự xây dựng mô hình và nhận thấy khó khăn của họ tập trung ở khâu *đánh giá*: họ dễ tin vào con số kết quả mà không kiểm tra nó được tính trên dữ liệu nào, và không nhận biết những sai sót mà người có kinh nghiệm tránh theo thói quen. Teachable Machine @carney2020teachable là một ví dụ thiết kế theo hướng này: người dùng thu mẫu ngay trên trình duyệt, mô hình được huấn luyện cục bộ và có thể xuất ra; đổi lại, số loại tác vụ và khả năng kiểm soát việc chia tập hay đánh giá bị giới hạn.

=== Yêu cầu đối với một nền tảng không cần mã

Từ các công trình trên, luận văn rút ra ba yêu cầu đối với một nền tảng không cần mã, được dùng làm cơ sở cho nguyên lý N1 (@sec:p1):

+ Mọi quyết định kỹ thuật phải có giá trị mặc định hợp lý để người dùng có thể bỏ qua, và người dùng bắt đầu từ mục đích của mình thay vì từ framework.
+ Các lựa chọn nâng cao phải được ẩn cho đến khi người dùng cần, thay vì xuất hiện ngay từ đầu; lựa chọn sai phải bị phát hiện trước khi tốn tài nguyên.
+ Những sai sót mà người không chuyên không tự nhận biết, đặc biệt là đánh giá trên chính dữ liệu huấn luyện, phải được nền tảng chặn hoặc đánh dấu thay cho người dùng.

=== Khả năng mở rộng của công cụ không cần mã <sec:bg-extensibility>

Một công cụ không cần mã chỉ cho người dùng làm được những gì nó đã có sẵn: một tác vụ, một framework hay một định dạng triển khai chưa có trong công cụ thì người dùng không có cách nào tự thêm, vì thêm nó đòi hỏi viết mã. Khả năng mở rộng vì thế quyết định công cụ theo kịp các framework và loại dữ liệu mới đến đâu. Các công cụ ở @sec:bg-nocode mở rộng theo hai cách khác nhau. Ở cách thứ nhất, mỗi khả năng có giao diện và phần xử lý viết riêng; công cụ chỉ có thêm khả năng khi nhà phát triển viết thêm trang giao diện, và giao diện có thể lệch khỏi những gì phía huấn luyện thực sự hỗ trợ. Ở cách thứ hai, khả năng mới là một *phần mở rộng* tự mô tả mình, và công cụ tạo giao diện từ mô tả đó: Orange @demsar2013orange và KNIME @berthold2008knime thêm khối mới vào bảng khối qua các gói tiện ích mở rộng, còn Ludwig @molino2019ludwig cho phép đăng ký bộ mã hóa và bộ giải mã mới bằng mã Python.

Từ đó, luận văn rút ra yêu cầu thứ tư, làm cơ sở cho nguyên lý N4 (@sec:p4): khả năng mới của nền tảng (tác vụ, framework huấn luyện, định dạng xuất, thao tác trên dữ liệu) phải được thêm bằng một đơn vị tự mô tả, và giao diện không cần mã phải tự cập nhật theo mô tả đó, để người dùng không phải chờ giao diện được viết lại và không bao giờ được đưa ra một lựa chọn mà phía máy chủ không thực hiện được.

== Học máy tự động <sec:bg-automl>

*Lựa chọn mô hình và siêu tham số:* Auto-WEKA @autoweka phát biểu bài toán chọn thuật toán kết hợp với tối ưu siêu tham số (CASH) và giải bài toán này bằng tối ưu Bayes; Auto-sklearn @autosklearn bổ sung meta-learning để khởi tạo tốt hơn và kết hợp nhiều mô hình. H2O AutoML @h2oautoml và AutoGluon-Tabular @autogluon theo hướng xếp chồng nhiều mô hình để đạt độ chính xác cao trên dữ liệu dạng bảng với rất ít cấu hình.

*Tìm kiếm kiến trúc mạng:* Đối với học sâu, tìm kiếm kiến trúc mạng (NAS) do Zoph và Le @nas khởi xướng cho phép tự động thiết kế mạng nhưng đòi hỏi tài nguyên tính toán rất lớn. AutoKeras @autokeras đưa ý tưởng này vào một thư viện dễ sử dụng hơn.

*Tinh chỉnh mô hình huấn luyện trước:* Khi dữ liệu cho tác vụ đích còn ít, một cách tiếp cận phổ biến là tinh chỉnh mô hình đã được huấn luyện trước trên một tập dữ liệu lớn, chẳng hạn một mô hình trong thư viện Transformers @transformers. Khi đó, với người dùng không chuyên, "AutoML" chủ yếu là việc chọn một mô hình nền và một vài siêu tham số hợp lý.

AutoML trả lời câu hỏi "thuật toán và siêu tham số nào", nhưng các thư viện AutoML vẫn là thư viện: người dùng vẫn phải viết mã để đọc dữ liệu, gọi thư viện và dùng mô hình. Đối với một nền tảng không cần mã, AutoML là một cách để có giá trị mặc định tốt; rào cản còn lại nằm ở toàn bộ quy trình xung quanh việc huấn luyện. Đề tài không nghiên cứu thuật toán AutoML mới mà dùng các mô hình và giá trị mặc định đã được kiểm chứng của từng framework.

== Các framework huấn luyện được sử dụng <sec:bg-frameworks>

*PyTorch và scikit-learn (huấn luyện định nghĩa bằng mã):* Backend PyTorch @pytorch xây dựng kiến trúc mạng và vòng lặp huấn luyện tường minh bằng mã Python, áp dụng một đặc tả đầu vào thống nhất cho từng loại dữ liệu và hỗ trợ xuất trực tiếp đồ thị mạng sang định dạng ONNX. Trong khi đó, scikit-learn @pedregosa2011sklearn đảm nhận vai trò backend mặc định cho dữ liệu dạng bảng chỉ với một lần gọi phương thức fit trên CPU, dùng các mô hình như HistGradientBoosting (gradient boosting dùng kỹ thuật chia khoảng giá trị đặc trưng), rừng ngẫu nhiên, hồi quy logistic hoặc Naive Bayes kết hợp TF-IDF. Hai backend này áp dụng cơ chế đánh chỉ số lớp khác nhau: PyTorch mã hóa nhãn theo đúng thứ tự danh sách lớp từ bản chụp dữ liệu, còn scikit-learn tự động sắp xếp theo thứ tự chữ cái và lưu trong thuộc tính `classes_` của mô hình sau huấn luyện.

*Tinh chỉnh mô hình ngôn ngữ bằng LoRA:* LoRA @hu2022lora đóng băng trọng số của một mô hình đã huấn luyện trước và chỉ huấn luyện các ma trận dùng để biểu diễn phần cập nhật hạng thấp cho trọng số gốc, nên số tham số cần huấn luyện và bộ nhớ giảm mạnh; sau huấn luyện các ma trận này có thể được gộp vào trọng số gốc. Backend mô hình ngôn ngữ của nền tảng dùng cách này (kèm lượng tử hóa 4 hoặc 8 bit của trọng số gốc khi thiếu bộ nhớ) cho các tác vụ sinh văn bản.

*YOLO: phát hiện đối tượng một giai đoạn:* YOLO @redmon2016yolo xem phát hiện đối tượng là một bài toán hồi quy duy nhất từ ảnh đến các hộp bao và xác suất lớp, do đó nhanh hơn các phương pháp hai giai đoạn. Thư viện Ultralytics @ultralytics cung cấp các biến thể hiện đại (YOLO11) cho cả phân loại ảnh và phát hiện đối tượng, theo giấy phép AGPL-3.0. Thư viện này chỉ đọc tệp cục bộ, đặt tên lớp theo tên thư mục và tiền xử lý ảnh phân loại bằng cách co cạnh ngắn rồi cắt phần giữa thay vì kéo giãn ảnh về hình vuông.

Các framework nêu trên có giao diện lập trình rất khác nhau: một lần huấn luyện (`fit`) trên bảng dữ liệu trong bộ nhớ (scikit-learn), lời gọi hàm trên thư mục tệp cục bộ (Ultralytics) và vòng huấn luyện tự viết (PyTorch, các mô hình video của torchvision, LoRA). Người dùng của nền tảng không thấy sự khác biệt này: việc che giấu chúng sau cùng một giao diện là phép thử đối với nguyên lý mở rộng ở @ch:principles.

== Triển khai mô hình <sec:bg-deploy>

Một mô hình đã huấn luyện được đưa vào sử dụng theo hai cách. Cách thứ nhất là *phục vụ* (serving): mô hình được nạp sẵn trong một dịch vụ và trả lời các yêu cầu dự đoán qua một endpoint HTTP; chương trình gọi chỉ cần gửi đầu vào và một khóa xác thực, không cần cài đặt framework, đổi lại mỗi dự đoán phụ thuộc vào dịch vụ và đường truyền. Cách thứ hai là *xuất* mô hình ra một định dạng độc lập để chạy trên thiết bị của người dùng. ONNX @onnx là định dạng trao đổi mô tả mô hình dưới dạng đồ thị tính toán độc lập với framework; ONNX Runtime thực thi đồ thị đó từ Python, JavaScript (kể cả trong trình duyệt), C\# và Java, và từ Dart thông qua các gói do cộng đồng duy trì. Tùy backend, một số bước tiền xử lý hoặc giải mã đầu ra nằm ngoài đồ thị ONNX, chẳng hạn giải mã và đổi kích thước ảnh hoặc ánh xạ chỉ số đầu ra sang tên lớp, và phải được cài đặt lại bằng ngôn ngữ của môi trường đích. Một cách kiểm chứng thực tiễn là sử dụng *mẫu chuẩn* (golden sample), tức một đầu vào thật cùng kết quả mà hệ thống gốc tạo ra, để bản cài đặt lại có thể tự đối chiếu.

Đối với người không chuyên, triển khai thường là rào cản cuối cùng và khó vượt qua nhất, vì nó đòi hỏi viết phần mềm chứ không chỉ chạy một công cụ. Một nền tảng không cần mã do đó cần cung cấp sẵn cả hai cách: một API dự đoán dùng được ngay và các gói xuất kèm mã nguồn hoàn chỉnh.

Bên cạnh đó, các tệp trọng số còn đặt ra rủi ro về an toàn. Định dạng pickle của Python (các tệp `.bin`, `.pt`, `.pth`, v.v.) có thể thực thi mã tùy ý trong quá trình nạp mô hình, trong khi định dạng safetensors @safetensors chỉ chứa tensor và siêu dữ liệu nên có thể nạp một cách an toàn.

== Những quyết định nền tảng phải thực hiện thay người dùng <sec:bg-hidden>

Khi người dùng không còn viết mã, các quyết định ở khâu nối giữa các bước của quy trình được chuyển sang nền tảng. Nhiều quyết định trong số đó có chung một đặc điểm: nếu bị thực hiện sai, hệ thống vẫn chạy, vẫn cho ra một con số hay một dự đoán, nhưng con số hay dự đoán đó sai và không có thông báo lỗi nào. Một kỹ sư có kinh nghiệm phòng tránh các *lỗi ngầm* (silent errors) này bằng quy trình riêng; người không chuyên thường không biết chúng tồn tại @yang2018grounding. Vì vậy, khi đã ẩn một quyết định, nền tảng phải bảo đảm quyết định đó đúng. Luận văn xét ba nhóm quyết định như vậy, chọn theo câu hỏi: người dùng một nền tảng không cần mã, vốn không viết dòng mã nào, có thể bị ảnh hưởng bởi sai sót này hay không?

*L1. Dữ liệu huấn luyện được cố định:* Pineau và cộng sự @pineau2021reproducibility cho rằng một kết quả học máy chỉ có thể tái lập khi dữ liệu, mã nguồn, cấu hình và các nguồn ngẫu nhiên đều được cố định. Đối với người dùng của một nền tảng, hai nguồn sai lệch thường gặp là dữ liệu huấn luyện thay đổi sau khi thử nghiệm đã chạy (thêm mẫu, sửa nhãn, chia lại tập) và việc tăng cường dữ liệu ngẫu nhiên khi không cố định hạt giống. Khi đó, hai lần huấn luyện không thể so sánh với nhau và không ai biết mô hình đã thực sự học từ dữ liệu nào.

*L2. Đánh giá trên dữ liệu mô hình chưa từng gặp:* Kaufman và cộng sự @kaufman2012leakage định nghĩa rò rỉ (leakage) là hiện tượng thông tin không có sẵn khi mô hình được sử dụng thực tế lại lọt vào quá trình huấn luyện hoặc đánh giá; Kapoor và Narayanan @kapoor2023leakage cho thấy hiện tượng này phổ biến trong hàng trăm công bố khoa học. Người dùng có thể gây ra rò rỉ chỉ bằng cách tải dữ liệu lên (cùng một mẫu ở cả tập huấn luyện và tập kiểm thử, hoặc không có tập nào được tách riêng để đánh giá). Một kiểu rò rỉ khác chỉ nền tảng hoặc framework mới gây ra được: các phép biến đổi cần học tham số từ dữ liệu (trung bình và độ lệch chuẩn khi chuẩn hóa) lại được ước lượng trên cả tập kiểm định và tập kiểm thử.

*L3. Mô hình được dùng đúng như lúc huấn luyện (training-serving skew):* Breck và cộng sự @breck2017mltestscore xếp việc kiểm soát sai lệch giữa giai đoạn huấn luyện và vận hành vào nhóm kiểm tra bắt buộc của mọi hệ thống học máy thực tiễn. Ở chiều đầu ra, bộ phân loại trả về một vector điểm chứ không phải tên lớp; ánh xạ từ chỉ số sang tên lớp do framework ấn định lúc huấn luyện (theo thứ tự chữ cái hoặc theo thứ tự xuất hiện). Nếu nơi triển khai tự tạo lại danh sách lớp từ một nguồn khác, chẳng hạn từ cơ sở dữ liệu, tên lớp bị gán lệch trong khi mô hình vẫn trả về độ tin cậy cao. Ở chiều đầu vào, mô hình đòi hỏi đúng phép biến đổi kích thước ảnh, đúng công thức chuẩn hóa và đúng các bước tiền xử lý đã áp dụng cho dữ liệu huấn luyện.

Nhóm L3 gắn trực tiếp với mục tiêu không cần mã: chính vì người dùng không tự viết dịch vụ phục vụ hay mã máy khách nên nền tảng phải tự bảo đảm rằng dịch vụ và mã đó dùng mô hình đúng cách.

=== Phạm vi các lỗi được xét <sec:taxonomy>

Các lỗi cụ thể thuộc ba nhóm trên, gồm tám kiểu rò rỉ trong phân loại của Kapoor và Narayanan @kapoor2023leakage (nhóm L2), lỗi tái lập (nhóm L1) và ba lỗi của khâu triển khai (nhóm L3), cùng mức xử lý của đề tài đối với từng lỗi, được liệt kê ở @tab:taxonomy (@app:taxonomy). Trong 12 lỗi, đề tài ngăn chặn bằng thiết kế 6 lỗi, ngăn chặn một phần 1 lỗi, không ngăn chặn 4 lỗi và 1 lỗi không áp dụng. Hệ thống ngăn chặn lỗi của nhóm L1 và cả ba lỗi của nhóm L3; nhóm L2 mới chỉ được giải quyết một phần, vì phần lớn các kiểu rò rỉ của nó (theo nhóm, theo thời gian, đặc trưng mang thông tin về nhãn) đòi hỏi hiểu biết về ý nghĩa của dữ liệu mà một nền tảng không có. Các cơ chế ngăn chặn được kiểm thử ở @sec:test-model.

== Khảo sát các giải pháp liên quan <sec:related>

*Phương pháp khảo sát:* Các giải pháp được chọn để đại diện cho từng mức trừu tượng ở @sec:bg-nocode và cho những sản phẩm mà người dùng mục tiêu của đề tài có thể cân nhắc. Việc khảo sát dựa trên tài liệu kỹ thuật công khai và bài báo giới thiệu của từng giải pháp, tra cứu ngày 16/10/2026; khảo sát không đo lường định lượng các công cụ này. Sáu tiêu chí được định nghĩa độc lập với sản phẩm của đề tài:

+ *Không cần viết mã:* người dùng thao tác hoàn toàn trên giao diện, không viết mã hay tệp cấu hình và không phải tự thiết kế quy trình.
+ *Tự lưu trữ:* dữ liệu và mô hình ở lại hệ thống của người dùng, không phụ thuộc vào dịch vụ trả phí.
+ *Nhiều loại dữ liệu:* các loại dữ liệu mà công cụ tiếp nhận.
+ *Gán nhãn trong công cụ:* người dùng không phải sử dụng phần mềm gán nhãn riêng.
+ *Đến sản phẩm không cần mã:* mô hình được phục vụ qua API hoặc được đóng gói thành bộ mã nguồn hay ứng dụng mà người dùng cuối dùng được, không cần công cụ gốc và không cần viết thêm mã.
+ *Quyết định ẩn L1-L3:* theo tài liệu công khai, công cụ có cơ chế bảo đảm ba nhóm quyết định ở @sec:bg-hidden hay không. Các công cụ đòi hỏi viết mã được xếp loại là "Người dùng tự làm", vì cả ba khâu đều phụ thuộc vào mã do người dùng tự viết.

#landscape[
#tbl(
  [So sánh các nhóm giải pháp (theo tài liệu công khai, tra cứu ngày 16/10/2026)],
  (4.2cm, 3.2cm, 2.6cm, 3.4cm, 1.7cm, 3.6cm, 1fr),
  ([Nhóm giải pháp], [Không cần mã], [Tự lưu trữ], [Nhiều loại dữ liệu], [Gán nhãn], [Đến sản phẩm], [Quyết định ẩn L1-L3 (theo tài liệu)]),
  (
    [Thư viện AutoML dòng lệnh (Auto-sklearn, H2O AutoML, AutoGluon)], [Không], [Có], [Chủ yếu dạng bảng], [Không], [Một phần], [Người dùng tự làm],
    [Tìm kiếm kiến trúc mạng (AutoKeras)], [Không], [Có], [Ảnh, văn bản, bảng], [Không], [Một phần], [Người dùng tự làm],
    [Học sâu khai báo, ít mã (Ludwig @molino2019ludwig)], [Không (tệp cấu hình YAML, dòng lệnh)], [Có], [Bảng, văn bản, ảnh, âm thanh, chuỗi thời gian, LLM], [Không], [Một phần: `ludwig serve`, xuất TorchScript], [L1 một phần: hạt giống chia tập cố định, nhưng dữ liệu không có phiên bản. L2 có: mặc định tách tập kiểm thử. L3 có: siêu dữ liệu tiền xử lý và ánh xạ nhãn được lưu cùng mô hình và dùng lại khi dự đoán],
    [Lập trình trực quan (Orange @demsar2013orange, KNIME @berthold2008knime)], [Một phần: kéo thả khối, người dùng tự xây dựng quy trình], [Có (ứng dụng trên máy tính)], [Chủ yếu dạng bảng; ảnh và văn bản qua tiện ích mở rộng], [Không], [Một phần: lưu mô hình; phục vụ cần thêm sản phẩm máy chủ], [Người dùng tự làm (theo quy trình tự xây dựng)],
    [Dịch vụ AutoML đám mây (Vertex AI, SageMaker Autopilot, Azure AutoML)], [Có], [Không], [Tùy dịch vụ], [Có], [Một phần], [L1 một phần: bộ dữ liệu được đăng ký theo phiên bản. L2 có: tự tách tập và báo số đo trên tập kiểm thử. L3 có: endpoint kèm các phép biến đổi đặc trưng],
    [Công cụ trực quan cho người mới (Teachable Machine)], [Có], [Một phần (huấn luyện trong trình duyệt)], [Ảnh, âm thanh, tư thế], [Có], [Có], [L1 không: dữ liệu chỉ nằm trong phiên trình duyệt. L2 một phần: dành riêng một phần mẫu để tính độ chính xác theo lớp. L3 phần lớn: gói xuất kèm danh sách nhãn, thư viện của công cụ tự đổi kích thước ảnh],
    [Nền tảng thị giác máy tính (Roboflow)], [Có], [Không], [Chủ yếu ảnh và video], [Có], [Có], [L1 có: phiên bản bộ dữ liệu cố định, kể cả phép chia. L2 có: tăng cường chỉ áp dụng cho tập huấn luyện. L3 phần lớn: dịch vụ suy luận của nhà cung cấp áp dụng tiền xử lý của phiên bản],
    [Framework dùng riêng (PyTorch, scikit-learn, Ultralytics)], [Không], [Có], [Tùy framework], [Không], [Một phần], [Người dùng tự làm],
    [Ghép công cụ rời (Label Studio, MLflow, ONNX...)], [Không], [Có], [Tùy công cụ], [Có], [Một phần], [Người dùng tự làm],
    [AutoTrain Advanced @thakur2024autotrain], [Có (giao diện)], [Có (chế độ cục bộ)], [Văn bản, ảnh, bảng, LLM, VLM], [Không], [Một phần: mô hình lên Hub], [L1 không: dùng nguyên bộ dữ liệu được đưa vào. L2 một phần: dùng tập kiểm định do người dùng cung cấp. L3 phần lớn: `config.json` chứa ánh xạ nhãn, bộ tách từ được lưu cùng mô hình],
    [H2O LLM Studio @h2ollmstudio], [Có (giao diện)], [Có (Docker)], [Chỉ văn bản (LLM)], [Không], [Một phần: mô hình lên Hub], [L1 không. L2 một phần: tập kiểm định tách theo tỉ lệ từ tập huấn luyện. L3 một phần: định dạng lời nhắc được lưu cùng thí nghiệm],
    [*#meta.product (đề tài)*], [Có], [Có], [5 loại], [Có], [Có: API dự đoán, 8 định dạng xuất], [6 trong 12 lỗi ngăn chặn bằng thiết kế, 1 một phần (@tab:taxonomy)],
  ),
) <tab:compare>
]

_Ghi chú:_ Đánh giá đối với các giải pháp bên ngoài dựa trên tài liệu công khai và bài báo giới thiệu của từng giải pháp. Cột cuối ghi các cơ chế mà tài liệu công khai của từng công cụ mô tả cho ba nhóm quyết định; các cơ chế này chưa được kiểm thử như các cơ chế của đề tài ở @ch:evaluation và có thể thay đổi theo phiên bản. "Một phần" nghĩa là có hỗ trợ nhưng người dùng phải tự làm thêm hoặc chịu giới hạn. Dòng cuối thể hiện mục tiêu thiết kế cùng kết quả kiểm thử của @ch:evaluation, không phải điểm số tuyệt đối.

*Học sâu khai báo:* Ludwig @molino2019ludwig là framework mã nguồn mở do Uber công bố năm 2019. Thay vì viết mã, người dùng mô tả các đặc trưng đầu vào, đầu ra và kiểu của chúng trong một tệp cấu hình YAML; Ludwig tự chọn bộ mã hóa phù hợp với từng kiểu, tự tiền xử lý dữ liệu và lưu thống kê tiền xử lý cùng mô hình để dùng lại khi dự đoán. Đây là cách tiếp cận *ít mã* chứ không phải *không cần mã*: người dùng không viết mã Python nhưng vẫn phải viết cấu hình, hiểu tên và ý nghĩa của các tùy chọn và chạy dòng lệnh, và không có giao diện web để tải lên, gán nhãn hay quản lý dữ liệu.

*Lập trình trực quan:* Orange @demsar2013orange và KNIME @berthold2008knime cho phép người dùng xây dựng quy trình phân tích dữ liệu bằng cách nối các khối trên màn hình, nên không cần viết mã. Tuy nhiên, người dùng phải tự quyết định quy trình gồm những khối nào và nối chúng theo thứ tự nào, tức vẫn phải biết quy trình học máy; hai công cụ này cũng thiên về dữ liệu dạng bảng và không có chức năng gán nhãn hay phục vụ mô hình trong bản cài đặt trên máy tính.

*Công cụ trực quan cho người mới:* Teachable Machine @teachablemachine @carney2020teachable rất dễ sử dụng, huấn luyện ngay trong trình duyệt nên dữ liệu không phải rời khỏi máy người dùng, và cho phép xuất mô hình; tuy nhiên công cụ bị giới hạn ở một vài loại tác vụ, không có máy chủ để lưu dự án hay phục vụ mô hình qua API, và cho người dùng ít khả năng kiểm soát việc chia tập, tiền xử lý hay đánh giá.

*Nền tảng thị giác máy tính:* Roboflow @roboflow là nền tảng thương mại có quy trình gần gũi nhất với #meta.product về hình thức: một giao diện web tích hợp các chức năng tải dữ liệu, gán nhãn, tạo phiên bản bộ dữ liệu kèm tiền xử lý và tăng cường, huấn luyện và triển khai. Theo tài liệu công khai của nhà cung cấp, sự khác biệt gồm ba điểm: (1) đây là dịch vụ chạy trên hạ tầng của nhà cung cấp nên không cho phép tự lưu trữ; (2) trọng tâm là thị giác máy tính, trong khi đề tài hướng đến cả văn bản, âm thanh và dữ liệu dạng bảng; (3) đây là sản phẩm thương mại nên người dùng không thể tự bổ sung framework huấn luyện hay định dạng xuất. Điểm chung đáng ghi nhận là cả hai đều áp dụng tiền xử lý và tăng cường khi tạo *phiên bản bộ dữ liệu* chứ không phải khi huấn luyện, và đề tài kế thừa ý tưởng này.

*Công cụ không cần mã, mã nguồn mở:* Trong nhóm mã nguồn mở tự triển khai, AutoTrain Advanced @thakur2024autotrain là giải pháp tương đồng nhất về mô hình hoạt động: mã nguồn mở, chạy ở chế độ cục bộ hoặc trên máy đám mây, có giao diện không cần mã, tích hợp các mô hình trên Hugging Face Hub và hỗ trợ dữ liệu văn bản, ảnh và dạng bảng (cùng với tinh chỉnh LLM và mô hình thị giác-ngôn ngữ). Bài báo giới thiệu AutoTrain Advanced không nêu khả năng gán nhãn trực tiếp hay hỗ trợ dữ liệu âm thanh và video, và đầu ra là mô hình đã huấn luyện (thường được đẩy lên Hub) chứ không phải một API hay ứng dụng dùng được ngay. H2O LLM Studio @h2ollmstudio có giao diện không cần mã chạy bằng Docker nhưng chỉ dành cho việc tinh chỉnh mô hình ngôn ngữ lớn. Cả hai công cụ là phản ví dụ cho mệnh đề "không có công cụ tự lưu trữ nào không cần mã"; do đó đề tài không dựa vào mệnh đề này (@sec:gap).

*Khả năng mở rộng:* @tab:compare-ext so sánh cách các nhóm giải pháp nhận thêm khả năng mới (@sec:bg-extensibility), cũng theo tài liệu công khai. Tiêu chí được tách khỏi @tab:compare vì nó liên quan đến người phát triển nền tảng hơn là người dùng cuối, dù kết quả của nó là những gì người dùng cuối được chọn.

#tbl(
  [Cách các nhóm giải pháp nhận thêm khả năng mới (theo tài liệu công khai)],
  (3.6cm, 1fr, 1fr),
  ([Nhóm giải pháp], [Cách thêm khả năng mới], [Giao diện có tự cập nhật theo không]),
  (
    [Thư viện AutoML, framework dùng riêng], [Viết mã gọi thư viện, hoặc lớp mô hình mới theo giao diện lập trình của thư viện], [Không có giao diện],
    [Ludwig], [Đăng ký bộ mã hóa, bộ giải mã mới bằng mã Python], [Không có giao diện; tệp cấu hình nhận tên mới],
    [Orange, KNIME], [Gói tiện ích mở rộng thêm khối mới], [Có: khối mới xuất hiện trong bảng khối; người dùng vẫn tự xây dựng quy trình],
    [Dịch vụ AutoML đám mây, Roboflow, Teachable Machine], [Chỉ nhà cung cấp thêm; huấn luyện tùy biến (nếu có) đòi hỏi viết mã hoặc đóng gói container], [Chỉ với khả năng do nhà cung cấp thêm],
    [AutoTrain Advanced, H2O LLM Studio], [Tài liệu không mô tả cơ chế mở rộng dành cho bên thứ ba; thêm tác vụ là sửa mã nguồn của công cụ], [Không được mô tả],
    [*#meta.product (đề tài)*], [Chín nhóm plugin tự đăng ký: tác vụ, backend, định dạng xuất mô hình và bộ dữ liệu, tiền xử lý, tăng cường, nguồn mô hình, chỉ số đại diện, chiến lược quét], [Có với 8/9 nhóm, đo ở @sec:test-extension],
  ),
) <tab:compare-ext>

Đề tài tập trung đối sánh với các công cụ học máy mã nguồn mở và nền tảng quốc tế tiêu biểu có công bố công khai tài liệu kỹ thuật; việc chưa mở rộng khảo sát các đề tài nội bộ của Trường hay các sản phẩm trong nước là một giới hạn của phần khảo sát.

== Khoảng trống của các giải pháp hiện có <sec:gap>

Kết quả khảo sát tại @tab:compare cho thấy các công cụ vừa hỗ trợ tự triển khai vừa cung cấp giao diện không cần mã đã xuất hiện trên thực tế, tiêu biểu là AutoTrain Advanced và H2O LLM Studio. Vì vậy, khoảng trống không nằm ở sự thiếu vắng hoàn toàn của phân khúc công cụ này, mà ở bốn khía cạnh cụ thể hơn:

+ *Độ bao phủ của quy trình không cần mã:* trong nhóm công cụ tự triển khai không cần mã được khảo sát, tác giả chưa ghi nhận công cụ nào vừa có chức năng gán nhãn, vừa hỗ trợ nhiều loại dữ liệu, kể cả âm thanh và video, vừa bao quát cả quy trình từ dữ liệu thô đến mô hình được dùng mà người dùng không phải rời khỏi giao diện.
+ *Triển khai không cần mã:* các công cụ không cần mã tự triển khai dừng ở mô hình đã huấn luyện. Bước đưa mô hình vào một ứng dụng (API dự đoán có xác thực, bộ mã nguồn máy khách cho nhiều ngôn ngữ, ứng dụng độc lập) vẫn đòi hỏi người dùng viết mã, tức là rào cản lớn nhất đối với người không chuyên (@sec:bg-deploy) vẫn còn nguyên.
+ *Các quyết định ẩn được bảo đảm:* nhiều nền tảng đám mây (Roboflow, Vertex AI) đã xử lý tốt cả ba nhóm quyết định ở @sec:bg-hidden, nhưng các công cụ tự triển khai không cần mã hiện có (AutoTrain Advanced, H2O LLM Studio) chưa cố định phiên bản dữ liệu huấn luyện (L1). Về phía đề tài, nhóm L2 mới được giải quyết một phần (@tab:taxonomy).
+ *Giao diện không cần mã tự cập nhật theo khả năng mới:* công cụ lập trình trực quan mở rộng được và giao diện tự cập nhật theo phần mở rộng, nhưng người dùng vẫn phải tự xây dựng quy trình; công cụ không cần mã theo mục đích thì chỉ có những gì nhà phát triển đã viết sẵn giao diện (@tab:compare-ext). Chưa có công cụ được khảo sát kết hợp hai điều này: người dùng chỉ nêu mục đích, và mỗi tác vụ, framework hay định dạng mới là một phần mở rộng tự mô tả mà giao diện tự cập nhật theo.

Đề tài nhắm tới việc thu hẹp đồng thời bốn khoảng trống này trong một nền tảng tự lưu trữ. Các nhận định trên được rút ra từ tài liệu công khai của các công cụ tại thời điểm tra cứu; phần kiểm thử ở @ch:evaluation đánh giá #meta.product chứ không đối sánh định lượng với các công cụ khác.
