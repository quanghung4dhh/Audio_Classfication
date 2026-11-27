## 1. Chuẩn hóa quá trình huấn luyện:

- Trong quá trình huấn luyện, sẽ có nhiều tham số điều khiển quá trình huấn luyện như:

| Tham số       | Giá trị ban đầu | Ý nghĩa                               |
| ------------- | --------------- | ------------------------------------- |
| BATCH_SIZE    | 32              | Số mẫu trong một batch                |
| LEARNING_RATE | 0.001           | Tốc độ cập nhật trọng số              |
| NUM_EPOCHS    | 30              | Số vòng huấn luyện tối đa             |
| PATIENCE      | 7               | Số epoch chờ trước khi Early Stopping |

- Những tham số này hiện tại đang nằm rải rác trong nhiều file, vì vậy việc tái lập thực nghiệm cũng như là kiểm thử những cấu hình khác nhau sẽ trở nên khó khăn
- Vì vậy, ta sẽ gom những tham số này vào một file config.py giúp:
  - Có một nơi để quản lý tất cả tham số
  - Các file Python khác trong dự án có thể dùng chung cấu hình
  - Dễ dàng thay đổi tham số để thực nghiệm
  - Dễ dàng ghi lại tham số cấu hình tương ứng với kết quả huấn luyện

### 1.1 Traning configuration

- Đây là những tham số điều khiển quá trình huấn luyện.

| Tham số       | Giá trị ban đầu | Ý nghĩa                               |
| ------------- | --------------- | ------------------------------------- |
| BATCH_SIZE    | 32              | Số mẫu trong một batch                |
| LEARNING_RATE | 0.001           | Tốc độ cập nhật trọng số              |
| NUM_EPOCHS    | 30              | Số vòng huấn luyện tối đa             |
| PATIENCE      | 7               | Số epoch chờ trước khi Early Stopping |

### 1.2 Dataset Configuration

- Các thông số này liên quan đến dữ liệu đầu vào và tiền xử lý.

| Tham số     | Giá trị ban đầu | Ý nghĩa                         |
| ----------- | --------------- | ------------------------------- |
| NUM_CLASSES | 10              | Số lớp âm thanh                 |
| SAMPLE_RATE | 16000           | Tần số lấy mẫu                  |
| DURATION    | 4.0             | Thời lượng file âm thanh (giây) |
| N_MELS      | 64              | Số Mel frequency bins           |

### 1.3 Model Configuration

- Thông số này liên quan đến kiến trúc CNN.

| Tham số | Giá trị ban đầu | Ý nghĩa                                           |
| ------- | --------------- | ------------------------------------------------- |
| DROPOUT | 0.3             | Tỷ lệ neuron bị bỏ qua trong quá trình huấn luyện |

### 1.4 Reproducibility Configuration

| Tham số | Giá trị ban đầu | Ý nghĩa                     |
| ------- | --------------- | --------------------------- |
| SEED    | 42              | Giá trị khởi tạo ngẫu nhiên |

- Đây là tham số Random Seed
- Trong Deep Learning, có nhiều hoạt động sử dụng số ngẫu nhiên:
  - Khởi tạo trọng số ban đầu của CNN
  - Xáo trộn dữ liệu trước mỗi epoch
  - Dropout lựa chọn neuron để loại bỏ
  - Các phép biến đổi ngẫu nhiên nếu có
- Do đó, dẫn đến việc cùng một kiến trúc và cùng một dữ liệu huấn luyện nhưng kết quả huấn luyện có thể khác nhau
- Random Seed giúp kiểm soát những yếu tố ngẫu nhiên này

## 2. Đánh giá kêt quả quá trình huấn luyện:

- Sau khi đã quản lý được các tham số ảnh hưởng đến quá trình huấn luyện, tiếp theo sẽ là quy trình đánh giá mô hình trên tập test
- Sau khi đã huấn luyện, mô hình tốt nhất được lưu checkpoints ở outputs/checkpoints/best_cnn.pth
- Nếu Validation Loss tại epoch hiện tại thấp hơn giá trị tốt nhất đã ghi nhận trước đó, trạng thái mô hình sẽ được lưu vào checkpoint. Do đó, checkpoint cuối cùng chứa mô hình có Validation Loss thấp nhất trong quá trình huấn luyện.
- Checkpoint này sẽ lưu toàn bộ tham số đã học của CNN, validation loss và validation accuracy của mô hình sau vòng lặp huấn luyện, cũng như là các tham số ảnh hưởng đến quá trình huấn luyện
- Để đánh giá mô hình đã được huấn luyện, ta sử dụng các chỉ số:

### 2.1 Accuracy - Độ chính xác tổng thể

- Accuracy sẽ cho biết tỷ lệ số mẫu được mô hình phân loại đúng trên tổng số mẫu:

```math
\text{Accuracy} = \frac{\text{Số dự đoán đúng}}{\text{Tổng số mẫu}}
```

- Ở kết quả huấn luyện hiện tại của dự án, Accuracy = 0.6989 = 69.89%. Như vậy có nghĩa là mô hình có thể phân loại đúng khoảng 70 trong mỗi 100 mẫu âm thanh kiểm tra
- Hạn chế: Accuracy có thể không đáng tin cậy khi các lớp có số lượng mẫu không cân bằng. Ở đây, UrbanSound8K có số mẫu giữa các lớp khác nhau, vì vậy cần phải có thêm các chỉ số đánh giá khác

### 2.2. Precision - Độ chính xác của dự đoán theo lớp:

- Precision sẽ cho biết trong tất cả những mẫu mô hình dự đoán thuộc 1 lớp, có bao nhiêu mẫu thực sự thuộc lớp đó.

```math
\text{Precision} = \frac{Số mẫu dự đoán đúng}{Số mẫu dự đoán đúng + Số mẫu dự đoán sai}
```

- Precision cao nghĩa là mô hình ít gán nhầm âm thanh của các lớp khác thành lớp đang xét

### 2.3. Recall - Khả năng nhận diện đầy đủ

- Recall cho biết trong tất cả những mẫu thuộc 1 lớp, mô hình dự đoán đúng được bao nhiêu mẫu

```math
\text{Recall} = \frac{TP}{TP + FN}
```

- Trong đó:
  - TP: True Positive (nhãn là dog_bark, mô hình dự đoán đúng dog_bark)
  - FP: False Positive (nhãn không là dog_bark, nhưng mô hình dự đoán là dog_bark)
  - FN: False Negative (nhãn là dog_bark, nhưng mô hình dự đoán sang lớp khác)
  - TN: True Negative (nhãn không là dog_bark và mô hình không đoán là dog_bark)

- Recall cao có nghĩa là mô hình ít bỏ sót những mẫu thực sự thuộc lớp đó

### 2.4. F1-score - Sự cân bằng giữa Precision và Recall

- F1-score là trung bình điều hòa giữa Precision và Recall

```math
\text{F1} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}
```

- F1-score giúp chúng ta đánh giá đồng thời khả năng hạn chế dự đoán nhầm và hạn chế bỏ sót

### 2.5. Macro-F1 và Weighted-F1:

- Macro-F1 là trung bình cộng F1-score của từng lớp:

```math
\text{Macro-F1} = \frac{1}{C} \sum_{i=1}^{C} \text{F1}_i
```

- Macro-F1 giúp đánh giá công bằng trên toàn bộ lớp, tránh việc những lớp nhiều mẫu chi phối kết quả

- Weighted-F1 là trung bình F1-score có trọng số theo số mẫu của từng lớp

```math
\text{Weighted-F1} = \frac{\sum_{i=1}^{C} n_i \, \text{F1}_i}{\sum_{i=1}^{C} n_i}
```

- Weighted-F1 phản ánh hiệu suất trung bình có xét đến phân bố mẫu thực tế

### 2.6. Confusion matrix - Ma trận nhầm lẫn:

- Đây chính là công cụ giúp ta hiểu rõ mô hình đang phân loại sai như thế nào<br>

  ![Confusion Matrix](../outputs/figures/cnn_confusion_matrix.png)

  <br>

- Hàng: Nhãn thực tế (True Labels)
- Cột: Nhãn dự đoán (Predicted Labels)
- Đường chéo chính: Số lượng dự đoán chính xác
- Các ô ngoài đường chéo chính: Số lượng dự đoán nhầm
- Confusion Matrix giúp chúng ta tìm ra những cặp âm thanh dễ nhầm lẫn, từ đó đưa ra hướng cải thiện tiền xử lý hoặc kiến trúc mô hình.

### 2.7. Learning curves - Đường cong học tập

- Đây là biểu đồ thể hiện thay đổi của các chỉ số huấn luyện và validation qua từng vòng lặp huấn luyện<br>

  ![Learning Curves](../outputs/figures/cnn_learning_curves.png)
  <br>

- Ta có 2 biểu đồ:
  - Biểu đồ 1: Training Loss và Validation Loss
  - Biểu đồ 2: Training Accuracy và Validation Accuracy

#### 2.7.1 Mô hình underfitting - mô hình chưa học đủ

- Đặc điểm của learning curve:
  - Training Loss còn cao.
  - Validation Loss cũng cao.
  - Training Accuracy thấp.
  - Validation Accuracy thấp.
  - Hai đường Accuracy thường chưa đạt mức tốt.
- Nguyên nhân có thể:
  - Kiến trúc mô hình chưa đủ khả năng biểu diễn.
  - Huấn luyện chưa đủ lâu.
  - Learning Rate chưa phù hợp.
  - Đặc trưng đầu vào chưa đủ tốt.

#### 2.7.2 Mô hình good fit - mô hình học và tổng quát hóa tốt

- Đặc điểm của learning curve:
  - Training Loss giảm.
  - Validation Loss giảm và dần ổn định.
  - Training Accuracy tăng.
  - Validation Accuracy tăng và tương đối ổn định.
  - Khoảng cách giữa hai đường không quá lớn.
- Đây là trạng thái mà chúng ta mong muốn

#### 2.7.3 Mô hình overfitting - mô hình học thuộc dữ liệu huấn luyện

- Đặc điểm của learning curve:
  - Training Loss tiếp tục giảm.
  - Validation Loss bắt đầu tăng.
  - Training Accuracy tiếp tục tăng.
  - Validation Accuracy dừng tăng hoặc giảm.
  - Khoảng cách giữa hai đường ngày càng lớn.
- Nguyên nhân có thể:
  - Mô hình quá phức tạp so với dữ liệu.
  - Thiếu dữ liệu huấn luyện.
  - Thiếu các kỹ thuật Regularization.
  - Huấn luyện quá lâu.
- Trong trường hợp này, chúng ta có thể xem xét Dropout, Data Augmentation, giảm độ phức tạp mô hình hoặc Early Stopping.

### 2.8. Quy trình đánh giá thực tế trong mã nguồn

![Evaluate](../assets/Evaluate_model.png) <br>

### 2.9 Kết quả đánh giá

- Sau quá trình huấn luyện, mô hình CNN tốt nhất được lưu ở outputs/checkpoints/best_cnn.pth

- Checkpoint này được lưu ở epoch 18, với Validation Loss thấp nhất đạt 0.7845. Mô hình này được sử dụng để đánh giá trên tập Test thuộc Fold10 của UrbanSound8K

- Kết quả đánh giá tổng thể trên tập Test:

| Chỉ số                        | Giá trị |
| ----------------------------- | ------- |
| Test Accuracy                 | 69.89%  |
| Macro-F1                      | 71.71%  |
| Weighted-F1                   | 69.61%  |
| Số lượng mẫu dùng để kiểm tra | 837     |

- Kết quả cho tháy mô hình CNN đã huấn luyện có khả năng phân loại đúng khoảng 69.89% số mẫu âm thanh trong tập Test.
- Macro-F1 cao hơn Weighted-F1 cho thấy hiệu suất giữa các lớp có sự khác biệt và kết quả trung bình không hoàn toàn phụ thuộc vào lớp có nhiều mẫu

#### 2.9.1. Kết quả phân loại theo từng lớp:

| Lớp âm thanh     | Precision | Recall | F1-score | Số mẫu trong tập Test |
| ---------------- | --------- | ------ | -------- | --------------------- |
| air_conditioner  | 62.18%    | 74.00% | 67.58%   | 100                   |
| car_horn         | 95.65%    | 66.67% | 78.57%   | 33                    |
| children_playing | 55.91%    | 71.00% | 62.56%   | 100                   |
| dog_bark         | 64.29%    | 72.00% | 67.92%   | 100                   |
| drilling         | 80.00%    | 80.00% | 80.00%   | 100                   |
| engine_idling    | 63.25%    | 79.57% | 70.48%   | 93                    |
| gun_shot         | 84.21%    | 100%   | 91.43%   | 32                    |
| jackhammer       | 95.24%    | 62.50% | 75.47%   | 96                    |
| siren            | 64.89%    | 73.49% | 68.93%   | 83                    |
| street_music     | 88.64%    | 39.00% | 54.17%   | 100                   |

- Nhận xét:
  - Lớp gun_shot đạt F1-score cao nhất với 91,43%, đồng thời Recall đạt 100%. Điều đó cho thấy mô hình đã nhận diện đúng toàn bộ 32 mẫu trong tập kiểm tra
  - Lớp drilling cả ba chỉ số F1-score, Precision và Recall đều đạt 80%, thể hiện khả năng nhận dạng tương đối cân bằng
  - Lớp car_horn có Precision cao nhất trong các lớp, đạt 95.65%, tuy nhiên Recall chỉ đạt 66.67%. Điều này cho thấy mô hình dự đoán một mẫu là car_horn thì khả năng dự đoán đúng khá cao, nhưng vẫn bỏ sót một số mẫu thực tế thuộc lớp này
  - Lớp street_music có F1-score thấp nhất, đạt 54.17%. Mặc dù Precision đạt 88.64%, Recall chỉ đạt 39%. Điều này cho thấy mô hình thường xuyên bỏ sót nhiều mẫu street_music mặc dù những mẫu được dự đoán thuộc lớp này thường có độ chính xác cao
  - Lớp children_playing có chỉ số F1-score chỉ đạt 62.56%, cần cải thiện thêm
- Như vậy, nhin chung mô hình CNN đã nhận dạng tốt một số lớp âm thanh, tuy nhiên hiệu suất phân loại giữa các lớp chưa đồng đều

#### 2.9.2. Phân tích Confusion Matrix:

![Confusion Matrix](../outputs/figures/cnn_confusion_matrix.png)
<br>

- Ma trận Confusion matrix là ma trận trực quan hóa mối quan hệ giữa nhãn thực tế và dự đoán của mô hình trên tập Test
- Trong ma trận này thì:
  - Các hàng biểu diễn nhãn thực tế
  - Các cột biểu diễn nhãn dự đoán
  - Các phần tử nằm trên đường chéo chính biểu diễn số mẫu được phân loại chính xác
  - Các phần tử nằm ngoài đường chéo chính biểu diễn số mẫu bị phân loại nhầm
- Nhận xet:
  - Lớp street_music có Recall thấp nhất, chỉ đạt 39%, cho thấy nhiều mẫu thuộc lớp này bị phân loại sang các lớp khác.
  - Lớp gun_shot đạt Recall 100%, cho thấy toàn bộ mẫu thực tế thuộc lớp này được nhận diện đúng.
  - Những khác biệt này cho thấy khả năng phân biệt đặc trưng âm thanh giữa các lớp của CNN chưa đồng đều.
- Confusion Matrix giúp xác định những trường hợp phân loại sai cụ thể, từ đó hỗ trợ phân tích nguyên nhân nhầm lẫn giữa các loại âm thanh.

#### 2.9.3. Kết luận:

- Kết quả thực nghiệm trên tập test cho thấy mô hình CNN đã học được những đặc trưng và có khả năng phân biệt các loại âm thanh trong bộ dữ liệu UrbanSound8K
- Tuy nhiên, hiệu suất phân loại vẫn còn hạn chế ở một số lớp. Đặc biệt, các lớp như street_music và children_playing có F1-score tương đối thấp. Một nguyên nhân khác có thể là đặc trưng phổ của các loại âm thanh này có sự tương đồng với những lớp khác, khiến mô hình khó phân biệt
- Bên cạnh đó, số lượng mẫu của một số lớp trong tập kiểm tra tương đối ít, chẳng hạn car_horn có 33 mẫu và gun_shot có 32 mẫu. Vì vậy, việc đánh giá khả năng tổng quát hóa vẫn còn hạn chế
- Những kết quả này cho thấy CNN baseline đã có thế được sử dụng để làm mô hình tham chiếu và so sánh với các phương pháp huấn luyện khác trong giai đoạn tiếp theo

## 3. Phân tích quá trình huấn luyện

- Bên cạnh kết quả đánh gía trên tập Test, quá trình huấn luyện mô hình cần được phân tích nhằm xác định khả năng học và tổng quát hóa của mô hình, đồng thời giúp tối ưu hóa quá trình huấn luyện

### 3.1 Kết quả sau mỗi epoch:

- Trong quá trình huấn luyện, các chỉ số Training Loss, Training Accuracy, Validation Loss và Validation Accuracy sau mỗi epoch được lưu lại. Kết quả như sau:

| Chỉ số                            | Kết quả |
| --------------------------------- | ------- |
| Tổng số epoch thực tế             | 25      |
| Training Loss tại epoch 1         | 1.7315  |
| Training Loss tại epoch 25        | 0.6661  |
| Training Accuracy tại epoch 1     | 36.83%  |
| Training Accuracy tại epoch 25    | 78.68%  |
| Best Validation Loss              | 0.7845  |
| Epoch có Best Validation Loss     | 18      |
| Best Validation Accuracy          | 76.72%  |
| Epoch có Best Validation Accuracy | 13      |

- Ở đây, quá trình huấn luyện kết thúc tại epoch 25 do cơ chế Early Stopping.
- Checkpoint được lưu là epoch 18 do có Validation Loss tốt nhất

### 3.2 Phân tích Learning Curves

![Learning Curves](../outputs/figures/cnn_learning_curves.png)
<br>

- Nhận xét:
  - Training Loss giảm từ 1.7315 xuống 0.6661 trong 25 epoch, cho thấy mô hình đã cải thiện khả năng dự đoán trên tập huấn luyện
  - Training Accuracy tăng từ 36.83% lên 78.68%, cho thấy mô hình học được các đặc trưng hữu ích từ dữ liệu đầu vào
  - Validation Loss có xu hướng giảm trong giai đoạn đầu nhưng dao động ở các epoch tiếp theo. Giá trị thấp nhất đạt 0.7845 tại epoch 18
  - Validation Accuracy đạt giá trị cao nhất tại 76.72% tại epoch 13, sau đó dao động nhưng không duy trì được mức cao nhất này
  - Training Loss tỉếp tục giảm trong khi Validation Loss dao động và không cải thiện hay ổn định. Điều này cho thấy khả năng tỏng quát hóa của mô hình chưa thực sự ổn định
  - Tuy nhiên, vẫn chưa đủ để kết luận mô hình bị Overfitting nghiêm trọng. Vẫn phải xem xét thêm khoảng cách giữa các đường Training và Validatoin, cũng như đánh giá trên tập Test

## 4. Kết luận

- Trong tuần 3, mô hình CNN baseline đã được hoàn thiện các thành phần phục vụ huấn luyện, theo dõi và đánh giá.
- Các công việc đã thực hiện:
  - Chuẩn hóa các tham số huấn luyện và cấu hình mô hình trong src/config.py.
  - Bổ sung cơ chế thiết lập Random Seed nhằm tăng khả năng tái lập thực nghiệm.
  - Triển khai lưu Training History dưới dạng JSON.
  - Xây dựng biểu đồ Learning Curves để theo dõi Training Loss, Validation Loss, Training Accuracy và Validation Accuracy.
  - Triển khai cơ chế lưu checkpoint tốt nhất dựa trên Validation Loss và Early Stopping.
  - Xây dựng quy trình đánh giá trên tập kiểm tra bằng Accuracy, Precision, Recall, F1-score và Confusion Matrix.
  - Hoàn thành báo cáo kết quả thực nghiệm của mô hình CNN baseline.
- Kết quả cuối cùng, mô hình CNN đạt Test Accuracy 69.89%, Macro-F1 71.71% và Weighted-F1 69.61% trên tập kiểm tra gồm 837 mẫu.
- Mặc dù mô hình đã nhận dạng tốt một số lớp âm thanh, hiệu suất giữa các lớp vẫn chưa đồng đều. Đây là cơ sở để tiếp tục nghiên cứu các phương pháp cải thiện mô hình.

=================================================================================================

# Reference:

1. scikit-learn – Classification metrics: Precision, Recall, F1-score và Confusion Matrix. Documentation.
2. PyTorch – Saving and Loading Models. Documentation.
3. Prechelt, L. (1998). Early Stopping – But When? Neural Networks: Tricks of the Trade, 55–69.
4. Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep Learning. MIT Press.
