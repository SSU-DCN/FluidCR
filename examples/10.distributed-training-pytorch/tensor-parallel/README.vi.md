# FluidCR với PyTorch tensor parallel

[English](README.md)

FluidCR checkpoint và resume quá trình huấn luyện tensor parallel (TP) thông
thường của PyTorch
([`torch.distributed.tensor.parallel`](https://docs.pytorch.org/docs/stable/distributed.tensor.parallel.html))
mà không cần sửa script huấn luyện. Ví dụ này chạy một job 4 rank, mỗi pod một
rank, và chỉ migrate một phần job: rank 2 và 3 được checkpoint, CRIU dump rồi
restore, còn rank 0 và 1 ở trạng thái paused và giữ nguyên state trong bộ nhớ
GPU. Một vòng đầy đủ, khi mọi rank đều được checkpoint, cũng chạy theo cách
tương tự.

Yêu cầu fluidcr >= 0.3.24.

## Mỗi rank lưu gì

Mỗi rank chỉ lưu phần mà nó đang giữ. `parallelize_module` biến mỗi tham số của
một `nn.Linear` được song song hóa thành một DTensor: `ColwiseParallel` chia
weight theo chiều 0, `RowwiseParallel` theo chiều 1. State của AdamW được chia
theo tham số. FluidCR gọi `model.state_dict()` và `optimizer.state_dict()` trên
chính các object đang chạy rồi `torch.save` theo từng rank, kèm state của LR
scheduler, RNG và vị trí dữ liệu. Đây cũng là đường đi của FSDP2: lúc lưu cũng
như lúc restore đều không có collective nào.

| | |
|---|---|
| Model | 101.8M tham số, tất cả đều là DTensor |
| Mỗi rank giữ | 25.5M tham số cùng state AdamW tương ứng |
| Mỗi rank lưu | phần của chính nó (khoảng 290 MB), không gom thành model đầy đủ |

Khi restore, worker mới dựng lại model và optimizer, rồi FluidCR nạp lại phần đó
bằng `load_state_dict`. Vì vậy phần đó phải quay về **đúng rank đó, trong một
world có cùng số rank**. FluidCR ghi rank và world size vào payload và từ chối
nạp state đã chia trên một rank khác. Muốn đổi số rank TP thì phải chia lại qua
`torch.distributed.checkpoint`, ví dụ này không làm việc đó.

## Các file

| File | Nội dung |
|---|---|
| `training-script.yaml` | ConfigMap chứa `train.py`: một MLP với các residual block trên mesh TP 1 chiều gồm 4 rank. Trong mỗi block, `fc1` là `ColwiseParallel` và `fc2` là `RowwiseParallel`; lớp đầu vào và đầu ra cũng được chia. Dữ liệu giả cố định, AdamW, OneCycleLR, grad clipping. Không có code FluidCR. |
| `training-pods.yaml` | 4 pod `fluidcr-tp-{0..3}`, mỗi pod một rank và một `fluidcr-launcher`, `FLUIDCR_DISTRIBUTED=1`, dùng chung `FLUIDCR_CHECKPOINT_DIR` và mỗi rank một `FLUIDCR_CHECKPOINT_PATH` |
| `resource-claim-template.yaml` | Mỗi pod một V100 nguyên (HAMi DRA) |
| `service.yaml` | Địa chỉ rendezvous của rank 0, chọn theo label để pod được restore vẫn giữ tên |
| `checkpoint-restore.sh` | Một vòng migrate một phần (hoặc toàn bộ), có kiểm tra kết quả |

Image: `anhvt/deepspeed:0.19.9-torch2.10.0-cu128` (torch 2.10.0). Các pod cài
wheel FluidCR từ `/checkpoint/fluidcr-tp/dist/` trên PVC dùng chung
`fluidcr-checkpoint-shared`.

Tham số của script, đặt qua env của pod: `EPOCHS` (50), `BATCH` (32), `SAMPLES`
(8192), `HIDDEN` (2048), `LAYERS` (6), `STEP_DELAY` (0.05 s), `LOG_EVERY` (20).
`DEVICE=cpu` chạy cùng script trên gloo, để kiểm tra nhanh khi không có GPU.

Tensor parallel chia model, không chia dữ liệu: mọi rank phải thấy cùng một
batch. Script dùng `DistributedSampler(num_replicas=1)`, nên thứ tự xáo trộn
giống nhau trên mọi rank và vẫn đổi theo từng epoch.

Vòng lặp huấn luyện không tự gọi collective nào ngoài model, grad clipping và
bước optimizer; loss được log giống nhau trên mọi rank. Một survivor tiếp tục
ngay sau `scheduler.step()`, còn một rank được restore bắt đầu một vòng lặp mới,
nên nếu thêm một `all_reduce` vào vòng lặp thì hai bên sẽ không khớp nhau.

## Chạy

```bash
# Đưa wheel lên PVC (từ thư mục gốc của repo)
pip wheel --no-deps . -w /tmp/whl
cp /tmp/whl/fluidcr-*.whl <PVC>/fluidcr-tp/dist/

kubectl apply -f resource-claim-template.yaml -f service.yaml \
  -f training-script.yaml -f training-pods.yaml
kubectl wait --for=condition=Ready pod -l app=fluidcr-tp -n fluidcr-demo --timeout=10m

./checkpoint-restore.sh                 # rank 2,3 migrate, rank 0,1 paused
TARGETS=all ./checkpoint-restore.sh     # mọi rank đều được checkpoint
DEST=<node>:<claim template> ./checkpoint-restore.sh   # restore các target trên node khác
```

Các pod được gắn vào một node bằng `nodeSelector` theo hostname (không dùng
`nodeName`, vì nó bỏ qua bước cấp phát DRA). Mỗi pod yêu cầu 1 CPU và 8 GiB.

## Một vòng, từng bước

1. `fluidcr-ctrl checkpoint --rank 2,3`, gửi tới rank 0 (survivor luôn truy cập
   được). Lệnh này tăng migration generation dùng chung, ghi manifest các
   target và gửi tín hiệu cho worker.
2. Ở ranh giới bước optimizer kế tiếp (sau khi LR scheduler đã step), mọi rank
   thống nhất yêu cầu qua một lần `all_reduce`, rồi đọc manifest:
   - **target (2, 3):** lưu phần của mình, có đánh dấu là target của một
     partial migration, rồi thoát; launcher dừng chờ;
   - **survivor (0, 1):** hủy process group NCCL và chờ ở `pause-lock`, phần
     model và optimizer vẫn nằm trong VRAM.
3. Script CRIU dump các container target qua kubelet checkpoint API, xóa pod
   target rồi tạo lại chúng từ archive (annotation
   `checkpoint-restore.crio.io/trainer`).
4. `fluidcr-ctrl resume --all` xóa mọi lock và pause-lock trong thư mục dùng
   chung. Target khởi động worker mới, dựng lại model và nạp phần của mình.
   Survivor dựng lại process group trên các khóa rendezvous của generation mới.
5. Kiểm tra: mọi target resume từ đúng step đã lưu, mọi survivor rejoin trong
   cùng pod (cùng UID), và mọi rank log cùng một step tiếp theo.

Với `TARGETS=all`, mọi rank đều lưu rồi thoát, mọi container đều được dump và
restore, và mọi rank đều dựng lại model rồi nạp phần của mình.

Kết quả mong đợi (rút gọn):

```
targets saved at steps: 222 222
survivors paused: ['.../rank0/pause-lock', '.../rank1/pause-lock']
fluidcr-tp-2 (target) saved 222, resumed 222
fluidcr-tp-3 (target) saved 222, resumed 222
fluidcr-tp-0 (survivor) rejoined=1 same_pod=yes
fluidcr-tp-1 (survivor) rejoined=1 same_pod=yes
rank 0..3 first step after the round: Epoch 0 | Step 240/256 | global 241
OK
```

## Vì sao survivor ở đây không cần rebind

FSDP2 giữ object process group mà nó lấy lúc gọi `fully_shard`, nên survivor
phải gắn lại group đó sau khi dựng lại NCCL (`rebind_fsdp2_process_groups`).
Tensor parallel thì không: mesh 1 chiều trên toàn bộ world dùng process group
mặc định, DeviceMesh chỉ lưu tên của nó, và DTensor tìm group theo tên ở mỗi
collective. Group mặc định dựng lại được đăng ký dưới cùng tên đó, nên survivor
tự nhận group mới mà không cần sửa gì.

## FluidCR 0.3.24 đã thay đổi gì cho ví dụ này

Đường lưu, đường restore và việc survivor dựng lại đều đã chạy được từ trước.
Chỉ có các target được restore trong partial migration là không khởi động được.

| Vấn đề | Cách sửa |
|---|---|
| Target được restore bị treo ngay sau `init_process_group`. `parallelize_module` mặc định `src_data_rank=0`, nên `distribute_tensor` scatter mọi weight từ rank 0 trong lúc chia. Target dựng lại model trong khi survivor đã train tiếp, nên lệnh scatter đó không bao giờ được đáp lại. FSDP2 không bị ảnh hưởng vì `fully_shard` chia cục bộ. | Target của một partial migration ghi điều đó vào payload. Khi một worker sắp nạp payload như vậy, FluidCR gọi `parallelize_module` với `src_data_rank=None`: mỗi rank tự cắt phần của mình từ bản cục bộ, và checkpoint ghi đè các giá trị đó ngay sau. Start mới và restore toàn bộ vẫn giữ mặc định của torch. Payload đã đọc được giữ lại cho bước restore, nên chỉ deserialize một lần. |
| Thông báo từ chối khi nạp sai rank chỉ nhắc đến FSDP2 | Giờ ghi "DTensor shards (FSDP2/tensor parallel)" |

## Đã kiểm chứng

Trên gpu-1 với 4 V100, một job đi qua hai vòng: partial migration (rank 2 và 3)
ở step 222, rồi một vòng đầy đủ (mọi rank) ở step 546. Loss và learning rate
được log trên mọi rank được so với một run không gián đoạn của cùng job, mỗi 20
step từ global step 1 đến 613: **giống hệt nhau trên cả 4 rank**.

## Giới hạn

- Restore phải về đúng rank, cùng world size (xem ở trên).
- Chỉ hỗ trợ mesh TP 1 chiều trên toàn bộ world. Mesh 2 chiều (data parallel x
  tensor parallel) dùng các sub-group không còn tồn tại sau khi survivor dựng
  lại NCCL, giống HSDP với FSDP2. Chưa hỗ trợ.
- `src_data_rank=None` chỉ bỏ lệnh scatter bên trong `parallelize_module`. Một
  model dựng trên meta device rồi mới khởi tạo sau khi song song hóa (kiểu
  torchtitan) chạy các phép ngẫu nhiên trên DTensor, mà RNG tracker của DTensor
  broadcast seed từ rank 0 ở lần đầu; target được restore của một partial
  migration cũng sẽ treo ở đó. Chưa hỗ trợ.
- Buffer đăng ký với `persistent=False` và các tensor được phân tán ngoài model
  không nằm trong checkpoint. Trên target được restore, chúng giữ giá trị mà
  rank tự tính cục bộ, nên không được phụ thuộc vào rank.
- Mỗi vòng để lại một archive CRIU cho mỗi target trong
  `/var/lib/kubelet/checkpoints/` trên node (ở đây khoảng 320 MB mỗi file).
