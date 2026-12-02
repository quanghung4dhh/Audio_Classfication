## Reference

Chen et al. (2023), BEATs: Audio Pre-Training with Acoustic Tokenizers

==========================================================================================================

# BEATs?

## 1. BEATs là gì?

- Viết tắt của Bidirectional Encoder representation from Audio Transformers (Biểu diễn bộ mã hóa hai chiều từ bộ biến đổi âm thanh)

- Đây là mô hình học biểu diễn âm thanh (Audio Representation Learning) sử dụng kiến trúc Transformer và phương pháp Self-Supervised Learning

### 1.1 Audio Representation Learning

- Là quá trình học cách chuyển đổi một tín hiệu âm thanh thành những vector đặc trưng có khả năng chứa thông tin hữu ích về âm thanh đó

### 1.2 Transformer:

- Là kiến trúc mạng học sâu sử dụng cơ chế Attention để mô hình hóa mối quan hệ giữa các phần tử trong một chuỗi dữ liệu
- Cơ chế Attention là cơ chế giúp mô hình xác định mức độ liên quan giữa các phần tử (như từ hoặc token) trong dữ liệu để tập trung vào thông tin quan trọng nhất khi xử lý và tạo đầu ra.

### 1.3. Self-Supervised Learning

- Là phương pháp học mà trong giai đoạn training, mô hình tự nhận mục tiêu học từ cấu trúc dữ liệu, không cần con người gán nhãn lớp cho từng mẫu
- Kết hợp lại, BEATs là một mô hình Transformer được pretrained bằng SSL nhằm học những biểu diễn có ý nghĩa từ tín hiệu âm thanh

## 2. Tại sao lại BEATs?

- Âm thanh khác văn bản ở điềm: âm thanh là tín hiệu liên tục và có sự đa dạng rất lớn
- Một tập dữ liệu âm thanh tổng quát có thể chứa nhiều loại âm thanh khác nhau. Ví dụ như ở tập UrbanSound8K, có các lớp âm thanh như tiếng chó sủa, tiếng động cơ, tiếng âm thanh xe cộ...
- Các mô hình SSL dành cho Speech không nhất thiết phải hoạt động tốt khi thực chuyển trực tiếp sang General Audio. Bài báo cũng chỉ ra rằng việc áp dụng trực tiếp những mô hình SSL dành cho Speech sang General Audio chưa mang lại kết quả
- Speech(tiếng nói) là dạng âm thanh tiếng nói con người, có thể biểu diễn bằng từ ngữ, ngôn ngữ
- Còn General Audio (âm thanh tổng quát) là âm thanh có phạm vi rộng hơn, không nhất thiết có thể được biểu diễn bằng từ ngữ, ví dụ như tiếng chó sủa, tiếng còi xe...
- Trước BEATs, một số phương pháp Audio SSL sử dụng phương pháp tái tạo đặc trưng âm thanh (Acoustic Feature Reconstruction):
  - Che một phần Spectrogram
  - Yêu cầu mô hình khôi phục phần bị che
  - Tính sai số giữa đặc trưng khôi phục và đặc trưng ban đầu
- Cách này có thể học được thông tin về cấu trúc tín hiệu. Tuy nhiên, BEATs đặt ra một vấn đề: tái tạo chính xác chi tiết thời gian - tần số chưa chắc đồng nghĩa với việc học được đặc trưng âm thanh tốt
- Ví dụ như một mô hình có thể rất giỏi trong việc khôi phục lại năng lượng phổ nhưng chưa chắc đã học được những đặc trưng giúp phân biết tiếng chó sủa với loại âm thanh khác
- Vì vậy BEATs đề xuất một mục tiêu học mới: Thay vì tái tạo đặc trưng âm thanh, hãy học dự đoán nhãn âm thanh mang thông tin ngữ nghĩa
- Để làm được điều đó, BEATs cần Ascoustic Tokenizer (Bộ phân tách âm thanh)

## 2.1. Cấu trúc của BEATs:

Audio waveform -> Preprocessing -> FBank -> Patch Embedding -> Masking -> Transformer Encoder -> Predictor

| Khối                | Chức năng                                       |
| ------------------- | ----------------------------------------------- |
| Audio waveform      | Tín hiệu âm thanh đầu vào                       |
| Preprocessing       | Chuẩn hóa định dạng và tần số lấy mẫu           |
| FBank               | Biểu diễn âm thanh theo miền thời gian - tần số |
| Patch Embedding     | Chuyên đặc trưng FBank thành chuỗi vector       |
| Masking             | Che một phần patch để tạo nhiệm vụ học dự đoán  |
| Transformer Encoder | Học mối quan hệ giữa các patch âm thanh         |
| Predictor           | Dự đoán nhãn của các patch bị che               |

## 3. Ascoustic Tokenizer:

- Ascoustic Tokenizer là bộ chuyển đổi âm thanh thành một chuỗi token rời rạc (Discrete tokens). Nó giúp BEATs tạo ra mục tiêu để học trong giai đoạn SSL
- Đối với âm thanh ngôn ngữ, ta có thể chia câu nói thành các từ hay token: "hello", "world"
- Tuy nhiên đối với âm thanh tổng quát, các lớp âm thanh như tiếng chó sủa, còi xe không thể biểu diễn bằng các từ ngữ. Vì vậy BEATs sử dụng cơ chế Ascoustic Tokenizer để tạo ra những nhãn rời rạc từ âm thanh

### 3.1 Cách hoạt động:

- BEATs không đưa trực tiếp sóng âm tho vào Ascoustic Tokenizer đơn thuần mà âm thanh phải được chuyển thành đặc trưng Mel Filter Bank (Fbank). Sau đó, đặc trưng được chia thành những vùng nhỏ gọi là patches
- Khi đó ta sẽ được ma trận đặc trưng âm thanh

```math
\begin{bmatrix}
patch 1 & patch 2 & patch 3 \\
patch 4 & patch 5 & patch 6
\end{bmatrix}
```

- Trong bài báo sử dụng Fbank 128 chiều, cửa sổ 25ms, bước dịch 10ms và chia đặc trưng thành các patch 16 x 16
- Sau đó, chuyển mỗi patch thành một Ascoustic Token. Đây là nhiệm vụ của Tokenizer
- Patch A -> Tokenizer -> Ascoustic Token
- Để có thể chuyển Patch thành Ascoustic Token, BEATs sử dụng một tập hợp các vector gọi là Codebook
- Codebook là tập vector đại diện cho một vùng không gian đặc trung. Trong bài báo, tác giả sử dụng codebook với 1024 vector, mỗi vector có 256 chiều
- Khi đó, Tokenizer tìm vector Codebook gần nhất:

```math
\hat{\mathbf{z}}_t = argmin_t ||v_i - Wx_t||_2^2
```

## 4. Khác nhau giữa BEATs và CNN:

- Sự khác biệt cốt lõi nằm ở cách mô hình biểu diễn âm thanh

| Tiêu chí             | CNN baseline                        | BEATs                                           |
| -------------------- | ----------------------------------- | ----------------------------------------------- |
| Kiến trúc            | CNN                                 | Transformer                                     |
| Đầu vào              | Log-Mel Spectrogram                 | Waveform, sau đó tự trích xuất FBank            |
| Cách học chính       | Supervised Learning                 | Self-Supervised Learning                        |
| Nhãn trong pretrain  | Có                                  | Không cần nhãn lớp thủ công                     |
| Mục tiêu học         | Dự đoán lớp âm thanh                | Dự đoán discrete ascoustic labels               |
| Đặc trưng            | Học từ đầu trên UrbanSound8K        | Đã học trước trên AudioSet                      |
| Output chính         | Logits 10 lớp                       | Chuỗi embedding                                 |
| Tham số              | 24.058                              | Khoảng 90 triệu trong cấu hình của bài báo      |
| Khả năng tái sử dụng | Cần huấn luyện lại khi đổi nhiệm vụ | Embedding có thể tái sử dụng cho nhiều nhiệm vụ |

## 5. Khối FBank:
- FBank (Filter Bank Features) là đặc trưng âm thanh được tạo ra bằng cách phân tích tín hiệu âm thanh qua một tập hợp các bộ lọc thông dải được phân bố theo thang Mel