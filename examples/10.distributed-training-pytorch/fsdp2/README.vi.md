# FluidCR với PyTorch FSDP2

[English](README.md)

FluidCR checkpoint và resume quá trình huấn luyện PyTorch FSDP2 thông thường
([`torch.distributed.fsdp.fully_shard`](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html))
mà không cần sửa script huấn luyện. Ví dụ này chạy một job 4 rank, mỗi pod một
rank, và chỉ migrate một phần job: rank 2 và 3 được checkpoint, CRIU dump rồi
restore, còn rank 0 và 1 ở trạng thái paused và giữ nguyên state trong bộ nhớ GPU.

Yêu cầu fluidcr >= 0.3.23.

## Mỗi rank lưu gì

Mỗi rank chỉ lưu phần mà nó đang giữ. `fully_shard` biến mỗi tham số thành một
DTensor được chia theo chiều 0, và state của AdamW (`exp_avg`, `exp_avg_sq`)
được chia theo tham số. FluidCR gọi `model.state_dict()` và
`optimizer.state_dict()` trên chính các object đang chạy rồi `torch.save` theo
từng rank, kèm state của LR scheduler, RNG và vị trí dữ liệu. Lúc lưu cũng như
lúc restore đều không có collective nào.

| | |
|---|---|
| Model | 101.8M tham số |
| Mỗi rank giữ | 25.4M tham số cùng state AdamW tương ứng |
| Mỗi rank lưu | shard của chính nó, không gom thành model đầy đủ |

Khi restore, worker mới dựng lại model và optimizer, rồi FluidCR nạp lại shard
bằng `load_state_dict`. Vì vậy shard phải quay về **đúng rank đó, trong một world
có cùng số rank**. FluidCR ghi rank và world size vào payload và từ chối nạp một
payload dạng shard vào rank khác: shard của mọi rank có cùng shape, nên nạp nhầm
sẽ không báo lỗi gì. Muốn restore sang world size khác thì phải reshard bằng
`torch.distributed.checkpoint`, ví dụ này không làm phần đó.

## Các file

| File | Nội dung |
|---|---|
| `training-script.yaml` | ConfigMap chứa `train.py`: FSDP2 trên một MLP có các block residual (`fully_shard` từng block và cả root), dữ liệu giả cố định, `DistributedSampler`, AdamW, OneCycleLR, grad clipping. Không có code FluidCR. |
| `training-pods.yaml` | 4 pod `fluidcr-fsdp2-{0..3}`, mỗi pod một rank và một `fluidcr-launcher`, `FLUIDCR_DISTRIBUTED=1`, dùng chung `FLUIDCR_CHECKPOINT_DIR`, mỗi rank một `FLUIDCR_CHECKPOINT_PATH` |
| `resource-claim-template.yaml` | Mỗi pod một V100 trọn vẹn (HAMi DRA) |
| `service.yaml` | Địa chỉ rendezvous của rank 0, chọn theo label nên pod restore vẫn giữ được tên này |
| `checkpoint-restore.sh` | Chạy một vòng migrate từng phần (hoặc toàn bộ) và kiểm tra kết quả |

Image: `anhvt/deepspeed:0.19.9-torch2.10.0-cu128` (torch 2.10.0). Các pod cài
wheel FluidCR từ `/checkpoint/fluidcr-fsdp2/dist/` trên PVC dùng chung
`fluidcr-checkpoint-shared`.

Cấu hình script qua biến môi trường của pod: `EPOCHS` (50), `BATCH` (32),
`SAMPLES` (8192), `HIDDEN` (2048), `LAYERS` (6), `STEP_DELAY` (0.05 s),
`LOG_EVERY` (20).

Vòng lặp huấn luyện không tự gọi collective nào ngoài model và bước optimizer;
loss in ra là loss local. Survivor chạy tiếp ngay sau `scheduler.step()`, còn
rank được restore bắt đầu một vòng lặp mới, nên nếu vòng lặp có thêm một
`all_reduce` thì hai bên sẽ lệch nhau.

## Cách chạy

```bash
# Đưa wheel lên PVC (chạy từ thư mục gốc của repo)
pip wheel --no-deps . -w /tmp/whl
cp /tmp/whl/fluidcr-*.whl <PVC>/fluidcr-fsdp2/dist/

kubectl apply -f resource-claim-template.yaml -f service.yaml \
  -f training-script.yaml -f training-pods.yaml
kubectl wait --for=condition=Ready pod -l app=fluidcr-fsdp2 -n fluidcr-demo --timeout=10m

./checkpoint-restore.sh                 # rank 2,3 migrate, rank 0,1 paused
TARGETS=all ./checkpoint-restore.sh     # checkpoint tất cả các rank
DEST=<node>:<claim template> ./checkpoint-restore.sh   # restore các rank target sang node khác
```

Các pod được ghim vào một node bằng `nodeSelector` theo hostname (không dùng
`nodeName`, vì `nodeName` bỏ qua bước cấp phát DRA). Mỗi pod request 1 CPU và
8 GiB.

## Một vòng migrate, từng bước

1. Gửi `fluidcr-ctrl checkpoint --rank 2,3` tới rank 0 (gửi cho survivor vì nó
   luôn còn chạy). Lệnh này tăng migration generation dùng chung, ghi manifest
   các rank target, rồi gửi tín hiệu cho worker.
2. Ở ranh giới optimizer step kế tiếp (sau khi LR scheduler đã step), tất cả các
   rank thống nhất yêu cầu qua một `all_reduce`, rồi đọc manifest:
   - **target (2, 3):** lưu shard và thoát; launcher park lại;
   - **survivor (0, 1):** hủy NCCL process group và chờ ở `pause-lock`, shard
     của model và optimizer vẫn nằm trong VRAM.
3. Script CRIU dump các container target qua kubelet checkpoint API, xóa các pod
   target, rồi tạo lại chúng từ archive (annotation
   `checkpoint-restore.crio.io/trainer`).
4. `fluidcr-ctrl resume --all` xóa mọi lock và pause-lock trong thư mục dùng
   chung. Target khởi động worker mới, dựng lại model và nạp shard của mình.
   Survivor dựng lại process group trên key rendezvous của generation mới và
   gắn lại các mesh FSDP2 vào process group đó.
5. Kiểm tra: mỗi target resume đúng step đã lưu, mỗi survivor chạy tiếp trong
   đúng pod cũ (cùng UID) và đã gắn lại mesh FSDP2, và tất cả các rank in ra
   cùng một step tiếp theo.

Output mẫu (rút gọn):

```
targets saved at steps: 94 94
survivors paused: ['.../rank0/pause-lock', '.../rank1/pause-lock']
fluidcr-fsdp2-2 (target) saved 94, resumed 94
fluidcr-fsdp2-3 (target) saved 94, resumed 94
fluidcr-fsdp2-0 (survivor) rejoined=1 same_pod=yes Rebound 7 FSDP2 mesh
fluidcr-fsdp2-1 (survivor) rejoined=1 same_pod=yes Rebound 7 FSDP2 mesh
rank 0..3 first step after the round: Epoch 1 | Step 40/64 | global 105
OK
```

## Đã kiểm chứng

Trên gpu-1 với 4x V100, migrate rank 2 và 3 tại step 94. Kết quả được so với
một lần chạy không gián đoạn của cùng job, dùng fingerprint của từng step trên
mọi rank (checksum batch, loss, checksum shard tham số, checksum state
optimizer, optimizer step) từ global step 60 đến 120: **253/253 trùng khớp**.

## FluidCR 0.3.23 đã thay đổi gì cho ví dụ này

Phần lưu checkpoint đã chạy được từ trước; phần migrate từng phần thì chưa.

| Vấn đề | Cách sửa |
|---|---|
| Survivor crash sau khi dựng lại NCCL: FSDP2 lưu sẵn process group lúc gọi `fully_shard` ("Process group ... is not initialized in the world group map") | `rebind_fsdp2_process_groups()` trong `fluidcr/distributed.py` resolve lại process group của từng mesh FSDP2 sau khi dựng lại. Hỗ trợ mesh trên default process group. |
| Survivor bỏ qua bước kiểm tra đồng thuận step (chỉ chạy một lần mỗi tiến trình), nên rank restore phát thêm hai all-reduce mà survivor không phát | Survivor bật lại bước kiểm tra này khi dựng lại process group |
| Checkpoint đồng bộ chạy trước `scheduler.step()`: rank restore chạy tiếp với LR chậm một step so với survivor | Điểm hẹn chờ scheduler step xong |
| Update đầu tiên sau restore dùng momentum của step 0 (OneCycleLR còn điều chỉnh cả `betas[0]`) | Áp lại các hyperparameter đã lưu của param_groups sau khi scheduler được dựng lại |
| Shard có thể bị nạp vào nhầm rank mà không báo lỗi | Payload dạng shard mang theo rank và world size, và bị từ chối ở rank khác |

## Giới hạn

- Khi restore phải là cùng rank, cùng world size (xem ở trên).
- Việc gắn lại mesh cho survivor chỉ áp dụng cho mesh FSDP 1 chiều trên toàn bộ
  world (mặc định của `fully_shard`). HSDP hoặc mesh có sub-group chưa được hỗ
  trợ và sẽ báo lỗi rõ ràng.
- Mỗi vòng để lại một archive CRIU cho mỗi target trong
  `/var/lib/kubelet/checkpoints/` trên node (ở đây khoảng 320 MB mỗi archive).
