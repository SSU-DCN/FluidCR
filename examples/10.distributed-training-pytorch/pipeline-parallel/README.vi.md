# FluidCR với PyTorch pipeline parallel

[English](README.md)

FluidCR checkpoint và resume quá trình huấn luyện pipeline parallel (PP) thông
thường của PyTorch
([`torch.distributed.pipelining`](https://docs.pytorch.org/docs/main/distributed/pipelining.html))
mà không cần sửa script huấn luyện. Ví dụ này chạy một job 4 stage, mỗi rank một
stage và mỗi pod một rank, và chỉ migrate một phần job: rank 2 và 3 được
checkpoint, CRIU dump rồi restore, còn rank 0 và 1 ở trạng thái paused và giữ
nguyên state trong bộ nhớ GPU. Một vòng đầy đủ, khi mọi rank đều được
checkpoint, và việc restore một rank sang node khác có GPU khác loại cũng chạy
theo cách tương tự.

Yêu cầu fluidcr >= 0.3.25.

## Mỗi rank lưu gì

Mỗi rank chỉ lưu stage của chính nó. Model được chia tay thành 4 stage, mỗi rank
dựng stage của mình như một `nn.Module` thông thường và tạo AdamW riêng cho nó.
FluidCR gọi `model.state_dict()` và `optimizer.state_dict()` trên chính các
object đang chạy rồi `torch.save` theo từng rank, kèm state của LR scheduler,
RNG và vị trí dữ liệu. Lúc lưu cũng như lúc restore đều không có collective nào.

| | |
|---|---|
| Model | 135.4M tham số: lớp input, 8 block residual, lớp output |
| Mỗi rank giữ | 2 block (33.6M tham số), rank 0 giữ thêm lớp input, rank 3 thêm lớp output |
| Mỗi rank lưu | stage của nó cùng state AdamW tương ứng (khoảng 384 MB) |

Vì vậy một stage phải quay về **đúng rank đó, trong một world có cùng số
rank**. FluidCR ghi rank và world size vào payload. Muốn đổi số stage thì phải
chia lại model, ví dụ này không làm việc đó.

## Các file

| File | Nội dung |
|---|---|
| `training-script.yaml` | ConfigMap chứa `train.py`: một MLP gồm các block residual, chia thành `WORLD_SIZE` stage qua `PipelineStage` thủ công (shape suy ra lúc chạy), `Schedule1F1B` hoặc `ScheduleGPipe` với 4 microbatch, dữ liệu giả cố định, AdamW, OneCycleLR. Không có code FluidCR. |
| `training-pods.yaml` | 4 pod `fluidcr-pp-{0..3}`, mỗi pod một rank và một `fluidcr-launcher`, `FLUIDCR_DISTRIBUTED=1`, một `FLUIDCR_CHECKPOINT_DIR` dùng chung và một `FLUIDCR_CHECKPOINT_PATH` cho mỗi rank |
| `resource-claim-template.yaml` | Mỗi pod một V100 nguyên chiếc (HAMi DRA), và `fluidcr-pp-gpu-5090` để restore trên gpu-3 |
| `service.yaml` | Địa chỉ rendezvous của rank 0, chọn theo label để pod được restore vẫn giữ tên |
| `checkpoint-restore.sh` | Một vòng migrate một phần (hoặc đầy đủ), kèm các bước kiểm tra |

Image: `anhvt/deepspeed:0.19.9-torch2.10.0-cu128` (torch 2.10.0). Các pod cài
wheel FluidCR từ `/checkpoint/fluidcr-pp/dist/` trên PVC dùng chung
`fluidcr-checkpoint-shared`.

Các thiết lập của script, đặt qua biến môi trường của pod: `SCHEDULE` (`1f1b`
hoặc `gpipe`), `EPOCHS` (50), `BATCH` (32), `MICROBATCHES` (4, không nhỏ hơn số
stage), `SAMPLES` (8192), `HIDDEN` (2048), `LAYERS` (8, là bội của số stage),
`STEP_DELAY` (0.05 s), `LOG_EVERY` (20). `DEVICE=cpu` chạy cùng script đó trên
gloo, để kiểm tra nhanh khi không có GPU.

Mọi rank đi qua cùng các batch: rank 0 đưa input vào schedule, rank cuối đưa
label, các rank giữa chỉ đi cùng nhịp, nên vị trí dữ liệu giống nhau trên mọi
rank. Chỉ rank cuối tính loss và ghi log loss.

Vòng lặp huấn luyện không tự gọi collective nào ngoài schedule. Survivor resume
ngay sau `scheduler.step()`, còn rank được restore bắt đầu một vòng lặp mới, nên
một collective thêm vào sau bước optimizer sẽ không khớp giữa hai bên. Một
collective đặt trước `optimizer.step()` (ví dụ clip theo global grad norm) thì
vẫn khớp.

## Cách chạy

```bash
# Đưa wheel lên PVC (chạy từ thư mục gốc của repository)
pip wheel --no-deps . -w /tmp/whl
cp /tmp/whl/fluidcr-*.whl <PVC>/fluidcr-pp/dist/

kubectl apply -f resource-claim-template.yaml -f service.yaml \
  -f training-script.yaml -f training-pods.yaml
kubectl wait --for=condition=Ready pod -l app=fluidcr-pp -n fluidcr-demo --timeout=10m

./checkpoint-restore.sh                 # rank 2,3 migrate, rank 0,1 paused
TARGETS=all ./checkpoint-restore.sh     # mọi rank đều được checkpoint

# Rank 1 được restore trên gpu-3 (RTX 5090), các rank khác paused trên gpu-1.
# Archive được copy qua ssh.
export SSHPASS=...  SSH="sshpass -e ssh" SSH_gpu_3=ubuntu@<địa chỉ gpu-3>
TARGETS=1 DEST=gpu-3:fluidcr-pp-gpu-5090 ./checkpoint-restore.sh
```

Các pod được ghim vào một node bằng `nodeSelector` theo hostname (không bao giờ
dùng `nodeName`, vì nó bỏ qua bước cấp phát DRA). Mỗi pod yêu cầu 1 CPU và 8 GiB.

## Từng bước của một vòng

1. `fluidcr-ctrl checkpoint --rank 2,3` gửi tới rank 0 (survivor vẫn luôn liên
   lạc được). Lệnh này tăng migration generation dùng chung, ghi manifest các
   target và gửi tín hiệu cho worker.
2. Ở ranh giới bước optimizer kế tiếp, mọi rank thống nhất về yêu cầu này qua
   một `all_reduce`, rồi đọc manifest:
   - **target (2, 3):** lưu stage của mình rồi thoát; launcher park lại;
   - **survivor (0, 1):** hủy process group NCCL và chờ ở `pause-lock`, stage và
     state optimizer vẫn nằm trong VRAM.
3. Script CRIU dump các container target qua API checkpoint của kubelet, xóa các
   pod target, rồi tạo lại chúng từ archive (annotation
   `checkpoint-restore.crio.io/trainer`).
4. `fluidcr-ctrl resume --all` xóa mọi lock và pause-lock trong thư mục dùng
   chung. Target khởi động worker mới, dựng stage, một schedule mới và nạp
   checkpoint. Survivor dựng lại process group trên các key rendezvous của
   generation mới và reset pipeline schedule của mình (xem bên dưới).
5. Kiểm tra: mọi target resume từ đúng step nó đã lưu, mọi survivor rejoin trong
   cùng pod (cùng UID), và mọi rank ghi log cùng một step tiếp theo.

Kết quả mong đợi (rút gọn):

```
targets saved at steps: 231 231
survivors paused: ['.../rank0/pause-lock', '.../rank1/pause-lock']
fluidcr-pp-2 (target) saved 231, resumed 231
fluidcr-pp-3 (target) saved 231, resumed 231
fluidcr-pp-0 (survivor) rejoined=1 same_pod=yes
fluidcr-pp-1 (survivor) rejoined=1 same_pod=yes
rank 0..3 first step after the round: Epoch 0 | Step 240/256 | global 241
OK
```

## FluidCR 0.3.25 đã thay đổi gì cho trường hợp này

Với 0.3.24, việc lưu, restore và nạp checkpoint đều chạy được, vòng đầy đủ cũng
chạy được. Sau một lần migrate một phần, cả bốn rank bị treo ngay ở step đầu
tiên.

Ở lần `step()` đầu tiên, một pipelining schedule tự khởi tạo cùng các stage kề
bên: một cặp send/recv warm-up với stage trước và stage sau
(`_get_init_p2p_neighbors_ops`), rồi với stage được dựng không có `input_args`
thì trao đổi shape của activation (`_shape_inference`, `send_object_list` /
`recv_object_list`). Target được restore dựng schedule mới nên chạy bước trao
đổi đó. Schedule của survivor đã làm việc này từ đầu job, nên đi thẳng vào gửi
activation. Hai bên chờ nhau: `py-spy` cho thấy target nằm trong
`_initialize_stage`, survivor nằm trong `_step_microbatches`, cả hai đều kẹt
trong `batch_isend_irecv`.

| Thay đổi | Ở đâu |
|---|---|
| Theo dõi mọi schedule (`_PipelineSchedule.__init__`), và mỗi `PipelineStage` ghi lại việc nó có suy ra shape lúc chạy hay không | `fluidcr/backends/pytorch.py` |
| `reset_pipeline_schedules()`, gọi khi survivor dựng lại process group: xóa các cờ khởi tạo của schedule và shape mà stage đã suy ra lúc chạy, để survivor chạy cùng bước trao đổi đầu tiên như target được restore. Tham số và state optimizer không bị đụng tới. | `fluidcr/distributed.py` |
| Một test gloo 4 rank dùng `torch.distributed.pipelining` thật: không có reset thì treo, có reset thì loss giống một lần chạy không gián đoạn | `tests/test_pipeline_parallel_restore.py` |

Khi được dựng với `group=None`, stage không giữ object process group nào: mỗi
lần gửi đều tra default group, nên group mới dựng lại được dùng luôn mà không cần
rebind.

## Đã kiểm chứng

Trên gpu-1 với 4x V100, mỗi schedule chạy một job qua hai vòng: migrate một phần
(rank 2 và 3), rồi một vòng đầy đủ. Loss và learning rate trong log của mọi rank
được so với một lần chạy không gián đoạn của cùng job, cứ 20 step một lần, từ
global step 1 đến 989.

| Schedule | Vòng một phần | Vòng đầy đủ | Loss và LR, 4 rank |
|---|---|---|---|
| 1F1B | step 231 | step 657 | giống hệt |
| GPipe | step 243 | step 661 | giống hệt |

Giữa hai node, với 1F1B: rank 1, một stage ở giữa có cả hai stage kề bên đều là
survivor, được migrate ở step 230 từ một V100 trên gpu-1 sang RTX 5090 trên
gpu-3, trong khi rank 0, 2 và 3 paused trên gpu-1. Nó resume từ step 230, các
survivor rejoin, và NCCL chạy giữa hai node. Learning rate giống hệt lần chạy
không gián đoạn đến step 1009. Loss giống hệt đến step 357, sau đó lệch ở mức
sai số làm tròn số thực (khoảng 1e-6, do kiến trúc GPU khác). Job có một cú tăng
vọt loss gần step 553, cả ở lần chạy không gián đoạn (không clip gradient, max
LR 1e-3), và cú tăng vọt đó khuếch đại độ lệch: từ đó hai lần chạy lệch nhau
theo từng batch tới 2 lần, nhưng ở mức tương đương (loss trung bình từ step 750
đến 1000: 0.91 so với 0.80).

## Giới hạn

- Khi restore phải đúng rank, cùng world size (xem ở trên).
- Đã kiểm chứng với mỗi rank một stage (`Schedule1F1B`, `ScheduleGPipe`). Bản
  reset cũng áp dụng cho các schedule nhiều stage mỗi rank
  (`ScheduleInterleaved1F1B` và các schedule khác có `_stages`), nhưng chưa chạy
  thử.
- Stage được dựng với process group riêng (`group=dist.new_group(...)`) giữ object
  đó, và object này không sống sót qua lần dựng lại NCCL của survivor. Chỉ
  `group=None` (default group) được hỗ trợ, giống FSDP2 và tensor parallel.
- Trên torch 2.10, việc suy ra shape lúc chạy chạy stage một lần trên tensor 0
  với `no_grad`. Bản reset khiến survivor chạy lại bước đó, như một stage mới.
  Module nào đổi state trong lần forward đó (running statistics của BatchNorm)
  cũng sẽ đổi state trên survivor.
- Đã kiểm chứng trên cluster với torch 2.10. Torch 2.12 viết lại phần suy ra
  metadata; test gloo qua trên bản đó, nhưng chưa chạy lại trên cluster.
- Chưa thử restore ngược từ gpu-3 về gpu-1 trong ví dụ này.
- Mỗi vòng để lại một archive CRIU cho mỗi target trong
  `/var/lib/kubelet/checkpoints/` trên node (ở đây khoảng 400 MB mỗi file).
