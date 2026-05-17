# Giải thích chi tiết các file trong `Master/`

Tài liệu này mô tả vai trò của các file lõi trong dự án segmentation lá. Mục tiêu là giúp đọc code nhanh hơn và hiểu luồng xử lý từ dữ liệu, mô hình, loss, metric đến các tiện ích hỗ trợ.

## Tổng quan luồng hoạt động

Các file này phối hợp theo chuỗi sau:

`dataset.py` -> cung cấp ảnh/mask
`archs.py` và `base_networks.py` -> định nghĩa kiến trúc mô hình
`losses.py` -> tính loss khi train
`metrics.py` -> tính chỉ số đánh giá khi validate/test
`utils.py` -> các hàm tiện ích dùng chung

## 1. `Master/dataset.py`

File này định nghĩa lớp `Dataset` kế thừa từ `torch.utils.data.Dataset`. Đây là lớp chịu trách nhiệm đọc ảnh đầu vào và mask theo từng sample.

### Vai trò chính

- Nhận danh sách `img_ids`, đường dẫn ảnh, đường dẫn mask, phần mở rộng file và số lớp.
- Đọc ảnh bằng `cv2.imread`.
- Đọc mask theo từng lớp từ thư mục `mask_dir/<class_index>/`.
- Hỗ trợ xử lý khi thiếu mask bằng `missing_mask_strategy`.
- Áp dụng transform nếu được truyền vào.
- Chuẩn hóa ảnh và mask về kiểu `float32`, chia cho 255 và đổi sang định dạng `CHW`.

### Điểm đáng chú ý

- Hàm `_resolve_sample()` cho phép mỗi phần tử trong `img_ids` là chuỗi đơn giản hoặc một dict chứa metadata như `img_dir`, `mask_dir`, `img_ext`, `mask_ext`.
- Mask được nhị phân hóa bằng cách lấy mọi giá trị lớn hơn 0 thành foreground. Điều này giúp đồng nhất các mask có nhãn như 38 hoặc 255.
- Nếu `missing_mask_strategy='zeros'`, file mask bị thiếu sẽ được thay bằng mask rỗng cùng kích thước ảnh.

### Đầu ra của `__getitem__`

- `img`: tensor/array ảnh đã chuẩn hóa, shape `(C, H, W)`.
- `mask`: mask nhiều lớp, shape `(num_classes, H, W)`.
- `{'img_id': ...}`: metadata phục vụ lưu kết quả hoặc debug.

## 2. `Master/losses.py`

File này chứa các hàm loss dùng trong huấn luyện segmentation.

### `BCEDiceLoss`

Đây là loss kết hợp giữa:

- `binary_cross_entropy_with_logits`
- Dice loss

Luồng tính toán:

1. Tính BCE trực tiếp trên logits đầu ra.
2. Dùng `torch.sigmoid()` để đưa prediction về xác suất.
3. Flatten prediction và target theo batch.
4. Tính Dice score từ phần giao nhau giữa prediction và target.
5. Trả về tổng: `0.5 * BCE + DiceLoss`.

Loss này phù hợp cho segmentation nhị phân hoặc đa lớp kiểu one-vs-all, đặc biệt khi dữ liệu mất cân bằng foreground/background.

### `LovaszHingeLoss`

Đây là wrapper cho `lovasz_hinge` nếu package `LovaszSoftmax` có sẵn.

- Bỏ chiều channel đơn lẻ bằng `squeeze(1)`.
- Gọi `lovasz_hinge(..., per_image=True)` để tối ưu gần trực tiếp IoU.

### Ghi chú

- Nếu không cài `LovaszSoftmax`, import sẽ bị bỏ qua và chỉ các loss khác dùng được.

## 3. `Master/metrics.py`

File này chứa các metric phục vụ đánh giá chất lượng segmentation.

### `iou_score(output, target)`

- Nếu đầu vào là tensor, output được đưa qua sigmoid rồi chuyển về numpy.
- Ngưỡng nhị phân là `0.5`.
- Tính IoU bằng giao trên hợp.
- Từ IoU suy ra Dice theo công thức `dice = 2 * iou / (iou + 1)`.

### `iou_score_m(output, target)`

Hàm này dùng cho trường hợp nhiều kênh mask, đặc biệt kiểu bài toán multi-class / multi-region.

- Tính chỉ số tổng trên toàn bộ channel để ra `wt`.
- Tính riêng channel đầu tiên để ra `tc`.
- Tính riêng channel thứ ba để ra `et`.

Hàm này khá đặc thù cho bộ dữ liệu/bài toán đang dùng, không phải metric tổng quát cho mọi segmentation task.

### `dice_brats(output, target)`

Logic gần giống `iou_score_m`, cũng trả về ba chỉ số `wt`, `et`, `tc`.

### `dice_coef(output, target)`

- Dùng sigmoid trên output.
- Flatten toàn bộ tensor.
- Tính Dice coefficient truyền thống.

## 4. `Master/base_networks.py`

File này chứa các khối mạng nền tảng để xây dựng encoder/decoder và các biến thể kiến trúc khác.

### Các block chính

#### `ConvBlock`

- Một lớp `Conv2d` có thể đi kèm normalization và activation.
- Hỗ trợ `batch`, `instance`, hoặc không dùng normalization.
- Hỗ trợ nhiều activation: `relu`, `prelu`, `lrelu`, `tanh`, `sigmoid`.

#### `DeconvBlock`

- Tương tự `ConvBlock` nhưng dùng `ConvTranspose2d` để upsample.
- Phù hợp cho decoder hoặc các nhánh phục hồi feature map.

#### `Encoder_MDCBlock1` và `Decoder_MDCBlock1`

- Đây là các block fusion nhiều mức feature theo kiểu iterative.
- `Encoder_MDCBlock1` xử lý từ mức thấp lên mức cao.
- `Decoder_MDCBlock1` xử lý từ mức cao xuống mức thấp.
- Mỗi block hỗ trợ nhiều chế độ `mode` như `iter1`, `iter2`, `iter3`, `iter4` để thay đổi chiến lược cộng/trừ feature giữa các mức.

#### `RDB` và `make_dense`

- `RDB` là residual dense block.
- `make_dense` tạo một dense layer nhỏ gồm conv + ReLU + concat.
- `RDB` gom nhiều dense layer, chiếu lại bằng `1x1 conv`, rồi cộng residual input.

#### Các lớp còn lại

- `ConvLayer`: wrapper đơn giản cho `Conv2d`.
- `UpsampleConvLayer`: wrapper cho `ConvTranspose2d`.
- `ResidualBlock`: block residual 2 conv, dùng `0.1` scale cho nhánh residual trước khi cộng lại.

### Hàm tiện ích cho khởi tạo trọng số

- `init_linear(linear)`: khởi tạo Xavier cho linear.
- `init_conv(conv, glu=True)`: khởi tạo Kaiming cho conv.

### `EqualLR` và `equal_lr`

- Cài đặt equalized learning rate cho weight của layer.
- `equal_lr(module, name='weight')` gắn hook để weight được scale theo fan-in tại forward.

### Vai trò trong dự án

File này là nơi gom các khối xây dựng kiến trúc, và được `archs.py` import để tạo ra model hoàn chỉnh.

## 5. `Master/archs.py`

File này định nghĩa các kiến trúc segmentation chính của dự án.

### `VGGBlock`

- Gồm 2 lớp conv 3x3 liên tiếp với ReLU.
- Là block cơ bản để xây encoder/decoder trong UNet.

### `UNet`

Đây là bản UNet dạng encoder-decoder cổ điển.

- Encoder gồm 5 mức feature: từ `32` đến `512` channels.
- Dùng `MaxPool2d` để giảm kích thước.
- Dùng `Upsample` bilinear để tăng kích thước ở decoder.
- Các skip connection được nối bằng `torch.cat`.
- Lớp cuối là `1x1 conv` để đưa về số lớp `num_classes`.

Khi `mode='const'`, model trả về thêm danh sách feature trung gian `[x1_0, x2_0, x3_0, x4_0]` để phục vụ các pipeline cần feature cố định.

### `NestedUNet`

Đây là biến thể UNet lồng nhau, gần với UNet++.

- Có nhiều nhánh skip connection hơn UNet thường.
- Feature được tái sử dụng ở nhiều mức lồng nhau như `x0_1`, `x0_2`, `x0_3`, `x0_4`.
- Hỗ trợ `deep_supervision`.
- Nếu `deep_supervision=True`, model tạo nhiều head đầu ra trung gian `final1` đến `final4`.

### `BasicBlock`, `conv3x3`, `conv1x1`

- Đây là các helper theo phong cách residual block.
- `BasicBlock` sử dụng 2 conv 3x3 với residual connection.

### Vai trò trong dự án

Đây là nơi chọn và định nghĩa kiến trúc để train source model hoặc làm đầu vào cho pipeline adaptation.

## 6. `Master/utils.py`

File này chứa các hàm và class tiện ích nhỏ, dùng chung cho nhiều script.

### `qkv_transform`

- Là một subclass của `nn.Conv1d`.
- Được khai báo như một lớp riêng để dùng cho các biến thể transformer hoặc attention cần QKV projection.

### `str2bool(v)`

- Chuyển chuỗi sang boolean.
- Chấp nhận `true`/`false` và cả `1`/`0`.
- Ném `argparse.ArgumentTypeError` nếu giá trị không hợp lệ.

### `count_params(model)`

- Đếm số tham số trainable của model.

### `AverageMeter`

- Lưu giá trị hiện tại, tổng, số mẫu và trung bình cộng.
- Thường dùng để theo dõi loss/metric trong quá trình train hoặc validate.

## 7. Ghi chú sử dụng thực tế

- Nếu muốn hiểu pipeline train từ đầu đến cuối, hãy đọc theo thứ tự: `dataset.py` -> `archs.py` -> `losses.py` -> `metrics.py` -> `utils.py`.
- `base_networks.py` là file nền tảng, thường không gọi trực tiếp từ script chính mà được `archs.py` sử dụng.
- Một số hàm trong `metrics.py` được viết theo cấu trúc mask rất cụ thể của bài toán hiện tại, nên không nên xem là metric tổng quát cho mọi dự án segmentation.
