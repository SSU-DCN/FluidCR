# FluidCR với DeepSpeed

[English](README.md)

FluidCR checkpoint và resume được training DeepSpeed mà không cần sửa script
training. Một script DeepSpeed bình thường, chạy bằng

```bash
fluidcr-launcher python train.py                      # một rank
fluidcr-launcher deepspeed --num_gpus 2 train.py      # nhiều rank trong một pod
```

hoặc mỗi pod một `fluidcr-launcher python train.py` (mỗi pod một rank), sẽ lưu
DeepSpeed engine khi có yêu cầu ở optimizer step kế tiếp, park lại để CRIU
checkpoint container, và sau khi restore thì chạy tiếp từ đúng global step,
epoch và batch, kèm optimizer, LR scheduler, loss scaler và RNG state.

Đang hỗ trợ (cần fluidcr >= 0.3.12): ZeRO stage 0, 1, 2 và 3, fp16 và bf16,
ZeRO-Offload optimizer sang CPU, gradient accumulation, engine tạo bằng
`deepspeed.initialize`, launcher `deepspeed` và `torchrun` làm Worker của
launcher, và job trải trên nhiều pod.

## Các ví dụ

| Thư mục | Job | Cách chạy |
|---|---|---|
| `single-training/` | 1 V100 (gpu-1), ZeRO-2 fp16 | `fluidcr-launcher python train.py` |
| `distributed-training/` | 2 V100 trong một pod, ZeRO-2, NCCL | `fluidcr-launcher deepspeed --num_gpus 2 train.py` |
| `multi-pod-training/` | 2 pod x 1 V100, ZeRO-2, NCCL qua mạng pod | Mỗi pod một `fluidcr-launcher python train.py`, `RANK`/`WORLD_SIZE`/`MASTER_ADDR` khai báo trong pod spec |
| `Dockerfile` | Image `anhvt/deepspeed:0.19.9-torch2.10.0-cu128` | DeepSpeed 0.19.9 trên `kernel-pytorch-gpu:3.2.3-cu128` (torch 2.10.0, sm_70 + sm_120) |
| `checkpoint-restore.sh` | Một vòng park, CRIU dump, restore, resume, có kiểm tra step và epoch | xem [Chạy](#chạy) |

Mọi ví dụ chạy cùng một script (trong từng `training-script.yaml`): một MLP
trên dữ liệu giả cố định, `DistributedSampler`, optimizer `Adam` của DeepSpeed
(FusedAdam, đã build sẵn trong image), `WarmupDecayLR` và 2 bước gradient
accumulation. Script không chứa code FluidCR nào. Tham số của script, đặt bằng
env của pod:

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `ZERO_STAGE` | `2` | ZeRO stage 0 đến 3 |
| `PRECISION` | `fp16` | `fp16` hoặc `bf16` (bf16 cần Ampere trở lên mới nhanh) |
| `OFFLOAD` | `none` | `cpu`: ZeRO-Offload optimizer (DeepSpeedCPUAdam, compile ở lần dùng đầu) |
| `EPOCHS`, `MICRO_BATCH`, `GRAD_ACCUM`, `HIDDEN`, `SAMPLES`, `STEP_DELAY`, `LOG_EVERY` | | Kích thước và tốc độ của lần chạy |

## Yêu cầu

- CRIU và CRI-O bản đã patch trong [README](../../README.md) chính, HAMi DRA
  driver, và namespace `fluidcr-demo` có claim RWX `fluidcr-checkpoint-shared`.
- Wheel fluidcr đặt sẵn trên claim ở `/checkpoint/fluidcr-deepspeed/dist/` (pod
  tự cài khi khởi động). Image chạy với uid 1000; các thư mục dưới
  `/checkpoint/fluidcr-deepspeed/` phải ghi được với uid này.
- Mọi rank của một job phải thấy cùng một thư mục DeepSpeed checkpoint
  (`FLUIDCR_DEEPSPEED_DIR`, xem bên dưới). Các rank dưới cùng một launcher dùng
  chung thư mục này theo mặc định; các pod của một job cần nó nằm trên claim
  dùng chung.
- `NCCL_CUMEM_HOST_ENABLE=0` trong mọi pod, kể cả khi chỉ có một rank:
  DeepSpeed luôn tạo NCCL process group, và hook `cuMemCreate` của HAMi-core bị
  crash với buffer host-memory của NCCL.
- Một emptyDir tại `/dev/shm` đủ lớn cho NCCL (mặc định 64 MiB là quá nhỏ).
- Để restore trên gpu-3 một archive chụp trên gpu-1, cần giới hạn CPU ở AVX2
  (`GLIBC_TUNABLES`, `ATEN_CPU_CAPABILITY`, `MKL_ENABLE_INSTRUCTIONS`,
  `OPENBLAS_CORETYPE`, `NPY_DISABLE_CPU_FEATURES`), đặt ngay khi tạo pod như
  trong manifest.
- Pod mới xoá thư mục checkpoint của nó trước khi train (`FRESH_START=1`, mặc
  định); container được CRIU restore không chạy lại command của pod. Đặt
  `FRESH_START=0` để pod mới resume từ file của một pod trước đó.

## Chạy

```bash
cd examples/fluidcr-deepspeed
kubectl apply -f single-training/                     # claim template, script, pod

# Chỉ park: các rank lưu ở engine step kế tiếp, launcher chờ ở lock
kubectl exec -n fluidcr-demo fluidcr-ds-single -- fluidcr-ctrl checkpoint --rank all --wait
kubectl exec -n fluidcr-demo fluidcr-ds-single -- fluidcr-ctrl status   # deepspeed_rank_steps
kubectl exec -n fluidcr-demo fluidcr-ds-single -- fluidcr-ctrl resume --all

# Một vòng đầy đủ có CRIU dump, restore trên cùng node
./checkpoint-restore.sh single-training/training-pod.yaml
./checkpoint-restore.sh distributed-training/training-pod.yaml
./checkpoint-restore.sh multi-pod-training/rank0-pod.yaml multi-pod-training/rank1-pod.yaml

# Restore sang gpu-3 (archive được copy qua ssh, xem đầu script);
# nếu đăng nhập bằng mật khẩu thì export SSHPASS và dùng sshpass
SSH="sshpass -e ssh" SSH_gpu_3=ubuntu@<địa chỉ gpu-3> \
  DEST=gpu-3:fluidcr-ds-single-gpu-5090 ./checkpoint-restore.sh single-training/training-pod.yaml
```

Đọc archive trên một node không có sudo không mật khẩu thì cần
`SUDO="echo <mật khẩu> | sudo -S -p ''"`. Job có các pod giữ loại GPU khác nhau
(ví dụ rank 0 trên V100, rank 1 trên RTX 5090) được restore với claim template
riêng của từng pod.

Với `multi-pod-training/`, apply `resource-claim-template.yaml`,
`training-script.yaml`, `service.yaml` và cả hai file pod. Yêu cầu checkpoint
chỉ cần gửi tới một pod; mọi pod đều park, và script chờ tất cả.

Tham số của FluidCR:

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `FLUIDCR_DEEPSPEED_DIR` | `deepspeed/` cạnh `FLUIDCR_CHECKPOINT_PATH` | Nơi lưu engine checkpoint; mọi rank của job dùng chung |
| `FLUIDCR_DEEPSPEED_POLL_STEPS` | `1` | Số optimizer step giữa hai lần kiểm tra yêu cầu (mỗi lần kiểm tra với hơn một rank là một all-reduce 4 byte); mọi rank phải cùng giá trị |
| `FLUIDCR_DEEPSPEED_SAVE_TIMEOUT` | `900` | Watchdog của một lần lưu, tính bằng giây; hết hạn thì rank thoát 99 và checkpoint hoàn chỉnh trước đó vẫn là bản được nạp |
| `FLUIDCR_AGENT_CHECKPOINT_TIMEOUT` | `1800` | Thời gian một process launcher (`deepspeed`, `torchrun`) chờ các rank lưu xong và thoát |
| `FLUIDCR_AGENT_STARTUP_WAIT` | `30` | Thời gian chờ rank nạp xong FluidCR khi yêu cầu tới lúc đang khởi động |

## Kiến trúc

### FluidCR thay đổi gì so với cách DeepSpeed tự checkpoint

DeepSpeed không bị sửa. Lúc import, FluidCR bọc ba điểm vào
(`deepspeed.initialize`, `DeepSpeedEngine.__init__`, `DeepSpeedEngine.step`) và
gọi chính `save_checkpoint` và `load_checkpoint` của DeepSpeed, nên file trên
đĩa là checkpoint DeepSpeed bình thường (`zero_to_fp32.py` dùng được). Phần
FluidCR thêm vào là: lưu lúc nào, ai kích hoạt, lưu kèm những gì, và job quay
lại ra sao. Màu xanh ngọc là phần của FluidCR.

```mermaid
flowchart TB
    subgraph FCR["DeepSpeed có FluidCR"]
        direction LR
        FC["fluidcr-ctrl"]:::fcr -- "SIGUSR1" --> FW["Worker: python train.py<br/>hoặc deepspeed / torchrun"]
        FL["fluidcr-launcher"]:::fcr -- "spawn, respawn" --> FW
        FW -- "chuyển tới mọi rank" --> FR["Các rank: DeepSpeedEngine"]
        FR -- "thống nhất ở engine.step() kế tiếp,<br/>engine.save_checkpoint + RNG + vị trí dữ liệu,<br/>không cần code người dùng" --> FS[("PVC dùng chung<br/>fluidcr-latest -> fluidcr-step&lt;N&gt;")]:::fcr
        FS -. "sau khi park và CRIU restore:<br/>nạp bên trong deepspeed.initialize,<br/>vòng epoch và DataLoader chạy tiếp" .-> FR
    end
    subgraph DS["DeepSpeed nguyên bản"]
        direction LR
        RD["deepspeed train.py"] --> RR["Các rank: DeepSpeedEngine"]
        RR -- "engine.save_checkpoint(dir)<br/>mỗi N step, do người dùng viết" --> RS[("save_dir<br/>latest -> global_step&lt;N&gt;")]
        RS -. "sau sự cố: code người dùng gọi load_checkpoint,<br/>tự bỏ qua dữ liệu, mất các step từ lần lưu cuối" .-> RR
    end
    classDef fcr fill:#d8efec,stroke:#00756d,stroke-width:2px,color:#10302d
    linkStyle 0,1,2,3,4 stroke:#00756d,stroke-width:2px
```

FluidCR gắn vào đâu:

| Thành phần DeepSpeed | Nguyên bản | Có FluidCR | Cách FluidCR gắn vào |
|---|---|---|---|
| `deepspeed.initialize` | Tạo engine | Đồng thời nhận engine và, nếu có `fluidcr-latest`, gọi `engine.load_checkpoint` trước khi trả về; đặt vòng epoch, số batch cần bỏ qua của DataLoader và RNG state | Wrapper cài khi `deepspeed` được import |
| `DeepSpeedEngine.__init__` | Tạo optimizer gốc và lớp bọc ZeRO / fp16 / bf16 của nó | Optimizer tạo trong lúc này thuộc về engine: optimizer tracking, bộ đếm step và auto-load chung của FluidCR bỏ qua chúng | Wrapper đặt cờ "đang tạo engine" theo từng thread |
| `DeepSpeedEngine.step` | Step optimizer ở ranh giới gradient accumulation (bỏ qua khi fp16 overflow) | Khi `global_steps` tăng: kiểm tra yêu cầu; nếu hơn một rank thì all-reduce để mọi rank cùng chọn step này; rồi lưu và thoát 99 | Wrapper |
| `engine.save_checkpoint` | Do code người dùng gọi | FluidCR gọi với tag `fluidcr-step<N>` và `save_latest=False`; FluidCR thêm `fluidcr-rank<r>.pt` và, khi mọi rank đã xong, `fluidcr-latest` | API công khai |
| Runner `deepspeed`, `deepspeed.launcher.launch`, `torchrun` | Giết mọi rank ngay khi một rank thoát khác 0 | Khi nhận SIGUSR1 thì chuyển tới các rank và chờ tất cả, rồi thoát 99 | `fluidcr.agent`, từ SIGUSR1 handler mà mọi process có FluidCR đều có |
| Process group, NCCL | Không đổi | Thêm một all-reduce 4 byte mỗi optimizer step khi world size > 1 | Default process group |
| File checkpoint, `zero_to_fp32.py`, universal checkpoint | Không đổi | Không đổi | Không |

### Các thành phần

Pod `distributed-training`. Trong `single-training`, Worker chính là rank; trong
`multi-pod-training`, mỗi pod là một pod `single-training` và các rank gặp nhau
qua mạng pod.

```mermaid
flowchart LR
    subgraph POD["Pod training"]
        CTRL["fluidcr-ctrl :8298<br/>checkpoint / resume / status"]:::fcr
        L["fluidcr-launcher (PID 1)<br/>lock, park, respawn"]:::fcr
        R["deepspeed runner (Worker)<br/>agent: chuyển tiếp + chờ"]:::hooked
        LA["deepspeed.launcher.launch<br/>agent: chuyển tiếp + chờ"]:::hooked
        subgraph RANKS["Các rank (mỗi GPU một rank)"]
            R0["rank 0<br/>DeepSpeedEngine<br/>+ hook initialize / step"]:::hooked
            R1["rank 1<br/>DeepSpeedEngine<br/>+ hook initialize / step"]:::hooked
        end
    end
    PVC[("PVC dùng chung<br/>job/lock<br/>job/deepspeed/fluidcr-latest<br/>job/deepspeed/fluidcr-step&lt;N&gt;/")]:::fcr

    L -- "spawn, respawn khi resume" --> R
    R -- "spawn" --> LA
    LA -- "spawn" --> R0
    LA -- "spawn" --> R1
    CTRL -- "SIGUSR1" --> R
    R -- "SIGUSR1" --> LA
    LA -- "SIGUSR1" --> R0
    LA -- "SIGUSR1" --> R1
    R0 <-- "NCCL: gradient, ZeRO,<br/>thống nhất checkpoint" --> R1
    R0 -- "lưu / nạp" --> PVC
    R1 -- "lưu / nạp" --> PVC
    L -- "lock" --> PVC
    CTRL -- "status, resume" --> PVC

    classDef fcr fill:#d8efec,stroke:#00756d,stroke-width:2px,color:#10302d
    classDef hooked fill:#fff4d6,stroke:#a06a00,stroke-width:1px,color:#3a2a00
```

Vai trò của mỗi process được quyết định trong SIGUSR1 handler của nó:

- Process có engine đã được nhận là **rank**: nó chỉ ghi nhận yêu cầu.
- Process không theo dõi model, optimizer hay engine nào nhưng có khởi động
  process khác là **agent** (runner `deepspeed`, `deepspeed.launcher.launch`,
  torchrun): nó gửi tín hiệu tới các process con gần nhất có xử lý SIGUSR1 (đọc
  từ `SigCgt` trong `/proc/<pid>/status`), nhìn xuyên qua shell, không bao giờ
  gửi tới bản fork của chính nó (DataLoader worker) hay helper của
  multiprocessing, rồi đứng chờ trong handler. Trong lúc đó vòng monitor của
  nó không chạy, nên nó không thể giết một rank còn đang lưu.
- Mọi process khác đi theo đường xử lý chung của FluidCR.

### Checkpoint và resume

```mermaid
sequenceDiagram
    autonumber
    participant C as fluidcr-ctrl
    participant L as fluidcr-launcher
    participant A as deepspeed / launch (agent)
    participant R0 as rank 0
    participant R1 as rank 1
    participant P as PVC dùng chung

    C->>A: SIGUSR1 (tới Worker)
    A->>R0: SIGUSR1
    A->>R1: SIGUSR1
    Note over A: chờ trong handler đến khi mọi rank thoát
    Note over R0,R1: handler chỉ bật cờ yêu cầu
    R0->>R0: engine.step() làm tăng global_steps
    R1->>R1: engine.step() làm tăng global_steps
    R0->>R1: all-reduce(MAX) cờ yêu cầu, mọi rank cùng một step
    R0->>P: fluidcr-stepN/fluidcr-rank0.pt (RNG, micro_steps, epoch, step trong epoch)
    R1->>P: fluidcr-stepN/fluidcr-rank1.pt
    R0->>P: engine.save_checkpoint: model state + ZeRO partition 0
    R1->>P: engine.save_checkpoint: ZeRO partition 1
    R0->>P: rank0/latest.pt.meta.json, rồi fluidcr-latest = fluidcr-stepN
    R0->>R1: barrier (sau đó không ghi gì nữa)
    R0-->>A: thoát 99
    R1-->>A: thoát 99
    A-->>L: thoát 99 (chỉ khi mọi rank thoát 99)
    L->>P: lock, park
    Note over C,L: fluidcr-ctrl checkpoint --wait trả về, CRIU dump container,<br/>pod được tạo lại từ archive (cùng node hoặc node khác)
    C->>P: resume: xoá lock
    L->>A: respawn deepspeed train.py
    A->>R0: khởi động
    A->>R1: khởi động
    R0->>P: deepspeed.initialize: nạp fluidcr-latest, fluidcr-rank0.pt của mình
    R1->>P: deepspeed.initialize: nạp fluidcr-latest, fluidcr-rank1.pt của mình
    Note over R0,R1: range() của vòng epoch bắt đầu ở epoch đã lưu,<br/>DataLoader bỏ qua các batch đã chạy trong epoch đó
```

File con trỏ là thứ làm cho một lần lưu trở nên nguyên tử: rank 0 chỉ ghi
`fluidcr-latest` sau khi file DeepSpeed và file FluidCR của mọi rank đã có, và
lúc nạp thì đọc tag từ file này. Một lần lưu bị cắt ngang (watchdog, một rank bị
giết) để nguyên tag trước đó là bản được nạp; các tag cũ hơn bị xoá sau khi con
trỏ đã chuyển.

Cấu trúc trên đĩa của một job:

```
<FLUIDCR_CHECKPOINT_DIR>/            generation, manifest (fluidcr-ctrl)
  job/lock                           lock của launcher, cạnh FLUIDCR_CHECKPOINT_PATH
  job/deepspeed/                     FLUIDCR_DEEPSPEED_DIR
    fluidcr-latest                   tag của checkpoint hoàn chỉnh gần nhất
    fluidcr-step<N>/
      mp_rank_00_model_states.pt     DeepSpeed (module, scheduler, bộ đếm)
      zero_pp_rank_<r>_mp_rank_00_optim_states.pt   DeepSpeed, mỗi rank một file
      fluidcr-rank<r>.pt             FluidCR: RNG, micro_steps, vị trí epoch
    rank<r>/latest.pt.meta.json      step đã lưu, fluidcr-ctrl status đọc file này
    zero_to_fp32.py                  DeepSpeed
```

State nào được resume, và từ đâu:

| State | Lưu bởi | Khôi phục bởi |
|---|---|---|
| Trọng số module, fp32 master weights, optimizer state (theo từng ZeRO partition), loss scaler, LR scheduler, `global_steps`, `skipped_steps`, `global_samples` | `engine.save_checkpoint` | `engine.load_checkpoint` |
| `micro_steps` (số batch rank này đã dùng) | `fluidcr-rank<r>.pt` | FluidCR, sau khi nạp |
| Epoch, batch trong epoch, dòng của vòng epoch | `fluidcr-rank<r>.pt` (tính từ `micro_steps` và độ dài DataLoader) | Patch `range()` và DataLoader của FluidCR |
| RNG của torch CPU/CUDA, Python, NumPy | `fluidcr-rank<r>.pt` | FluidCR, sau khi nạp |

### Thay đổi trong FluidCR (0.3.12)

| File | Thay đổi |
|---|---|
| `fluidcr/deepspeed_integration.py` (mới) | Nhận engine, thống nhất ở ranh giới step, lưu kèm con trỏ, nạp trong `initialize`; một backend được đăng ký trước backend PyTorch khi còn engine sống |
| `fluidcr/agent.py` (mới) | Các process launcher làm Worker: chuyển SIGUSR1, chờ mọi rank, thoát theo kết quả của các rank |
| `fluidcr/__init__.py` | SIGUSR1 handler: rank DeepSpeed ghi nhận yêu cầu, agent chuyển tiếp; watchdog có timeout theo từng lần gọi |
| `fluidcr/backends/pytorch.py` | Optimizer tạo bên trong engine không bị theo dõi; không rendezvous chung khi còn engine sống; `resume_position_fields` / `apply_resume_position` dùng chung với DeepSpeed |
| `fluidcr/backends/__init__.py` | `register(..., first=True)` |
| `fluidcr/_config.py` | `inherited_fd` chỉ nhận memfd của launcher: rank dưới `deepspeed`/torchrun thừa hưởng biến môi trường nhưng không thừa hưởng descriptor, và số fd đó có thể trỏ tới file khác |
| `fluidcr/ctrl.py` | `status`: `deepspeed_rank_steps`, và `own_global_step` lấy từ đó |
| `tests/test_deepspeed_integration.py` (mới) | Engine DeepSpeed giả chạy end to end dưới launcher thật (trọng số cuối giống lần chạy không bị ngắt), agent chuyển tiếp dưới một monitor giết rank, kiểm tra descriptor handover |

## Trạng thái

Đã kiểm chứng ngày 2026-11-12, image `anhvt/deepspeed:0.19.9-torch2.10.0-cu128`, fluidcr 0.3.12:

| Trường hợp | Ở đâu | Kết quả |
|---|---|---|
| `single-training`, ZeRO-2 fp16, CRIU cùng node | gpu-1 V100, cluster | Lưu ở global step 281, resume ở epoch 2 step 50, LR schedule liên tục; chạy lại với wheel cuối (step 74) |
| `distributed-training`, 2 rank, ZeRO-2 fp16, CRIU cùng node, ba vòng liên tiếp (restore của restore) | gpu-1 2x V100, cluster | Cả hai rank lưu và resume ở 188, 451, 641, epoch khớp |
| `multi-pod-training`, 2 pod, ZeRO-2 fp16, yêu cầu chỉ gửi tới pod rank 0 | gpu-1, cluster | Cả hai pod park; cả hai rank resume ở 171 (epoch 2 step 86) và train tiếp đồng bộ |
| ZeRO-0, ZeRO-1, ZeRO-3, 2 rank qua `deepspeed --num_gpus 2`, park và resume | gpu-1 2x V100, docker | Resume đúng step đã lưu, chạy tới step cuối dự kiến |
| bf16 với ZeRO-1 (BF16_Optimizer) và ZeRO-2 | gpu-1 2x V100, docker | Như trên |
| ZeRO-2 với `offload_optimizer: cpu` (DeepSpeedCPUAdam) | gpu-1 2x V100, docker | Như trên |
| Một rank chạy bằng `python train.py` | gpu-1 V100, docker | Như trên, LR liên tục |
| `single-training`, ZeRO-2 fp16, CRIU cùng node, rồi thêm một vòng trên pod đã restore | gpu-3 RTX 5090, cluster | Resume ở 130 (epoch 1 step 4); vòng hai ở 388 (epoch 3 step 8) |
| `single-training`, ZeRO-2 bf16, CRIU cùng node | gpu-3 RTX 5090, cluster | Resume ở 75 (epoch 0 step 150) |
| `single-training`, restore chéo node gpu-1 -> gpu-3 | V100 -> RTX 5090, cluster | Resume ở 111 (epoch 0 step 222) trên RTX 5090, LR liên tục |
| Cùng pod đó chuyển ngược gpu-3 -> gpu-1 (thế hệ CRIU thứ ba) | RTX 5090 -> V100, cluster | Resume ở 644 (epoch 5 step 8) trên V100 |
| `multi-pod-training` trải trên hai node và hai loại GPU: rank 0 trên V100 của gpu-1, rank 1 trên RTX 5090 của gpu-3 | cluster | Cả hai pod park và dump trên node của mình; cả hai rank resume ở 24 và train tiếp đồng bộ |

gpu-3 chỉ có một RTX 5090, nên `distributed-training` (hai GPU trong một pod)
chỉ chạy trên gpu-1. Lần restore gpu-3 -> gpu-1 ở trên là của một container
được tạo lần đầu trên gpu-1: CRIU dựng lại các mount /proc và /sys bị mask của
node đã tạo container, và gpu-1 thiếu một số mount mà gpu-3 có, nên một
container tạo lần đầu trên gpu-3 dự kiến sẽ không restore được trên gpu-1.

## Hạn chế đã biết và hướng phát triển

Ưu tiên cao:

1. **Hugging Face Trainer / Accelerate với DeepSpeed.** Hook của engine vẫn
   hoạt động (Accelerate gọi `deepspeed.initialize`, và `backward` gọi
   `engine.step()`), nhưng vị trí của chính Trainer không được resume: với
   transformers 4.57, `Trainer._init_training_state` (hàm mà
   `fluidcr/hf_integration.py` patch) không còn tồn tại, nên patch đó không bao
   giờ được cài (lỗi này ảnh hưởng cả Trainer không dùng DeepSpeed). Trainer chỉ
   tính lại `epochs_trained` khi có `resume_from_checkpoint`, `range()` của vòng
   epoch nằm trong site-packages, nơi cơ chế tìm vòng epoch của FluidCR không
   xét tới, và `state.global_step` bắt đầu từ 0. Cần một cơ chế resume hiểu
   Trainer (đặt `state.global_step`, số epoch và số batch cần bỏ qua từ engine),
   và cần cài transformers/accelerate vào image (hiện chưa có).
2. **Script đã tự checkpoint.** Phần lớn script DeepSpeed thực tế
   (Megatron-DeepSpeed, DeepSpeedExamples) gọi `engine.load_checkpoint(dir)`
   ngay sau `initialize` và tự giữ vị trí trong `client_state`. FluidCR chỉ bọc
   `initialize`, nên lời gọi đó thay state FluidCR vừa nạp bằng checkpoint cũ
   hơn của script, trong khi vòng epoch và DataLoader vẫn nhảy tới step của
   FluidCR. Cần hook `engine.load_checkpoint` để khi FluidCR đã resume engine
   thì trả về tag và `client_state` của FluidCR thay vì nạp lại (và lưu
   `client_state` gần nhất của script cùng mỗi lần FluidCR lưu).
3. **Multi-node launcher của DeepSpeed.** `deepspeed --hostfile` khởi động rank
   trên node khác qua PDSH, OpenMPI, MPICH, Intel MPI, MVAPICH hoặc Slurm, và
   MPIJob của Kubeflow qua `mpirun`. Các rank đó không phải process con của
   launcher local, nên agent không với tới hay chờ được chúng, và pod của chúng
   không có `fluidcr-launcher` để park. Cơ chế thống nhất step đã cho phép chỉ
   cần gửi yêu cầu tới một rank; còn thiếu là một `fluidcr-launcher` bao quanh
   mỗi rank ở xa (ví dụ một wrapper trong lệnh launch của hostfile) và một
   `mpirun`/`pdsh` không huỷ job khi rank thoát 99. Cách chạy được hôm nay là
   `multi-pod-training/`: mỗi pod một `fluidcr-launcher`, rank khai báo bằng
   biến môi trường.

Ưu tiên trung bình:

4. **PipelineEngine.** `train_batch()` step optimizer qua `_take_model_step`,
   không qua `engine.step()`, nên yêu cầu không bao giờ được xử lý; engine loại
   này được báo ra log và để cho hook chung xử lý. Cần một hook trên pipeline
   schedule và resume vòng `for step in range(...)` của người dùng bao quanh
   `train_batch`.
5. **Đổi world size khi restore.** Checkpoint giữ một ZeRO partition cho mỗi
   rank, nên job phải quay lại với đúng số rank đó. Universal checkpoint của
   DeepSpeed (`ds_to_universal`, `load_universal_checkpoint`) sẽ cho phép chạy
   với ít hoặc nhiều GPU hơn sau khi migrate.
6. **Tensor parallel và sequence parallel.** AutoTP training
   (`"tensor_parallel": {"autotp_size": N}`), `mpu` của Megatron, và sequence
   parallel Ulysses / FPDT / AutoSP (`deepspeed.sequence`) chưa được test.
   DeepSpeed ghi một file `mp_rank_XX` cho mỗi tensor-parallel rank, còn file
   phụ của FluidCR theo global rank, nên phần lưu có lẽ khớp; cần kiểm tra vị
   trí DataLoader khi chỉ nhóm data-parallel chia dữ liệu, và all-reduce thống
   nhất chạy trên toàn bộ world.
7. **Nhiều engine trong một process (RLHF).** Job kiểu DeepSpeed-Chat giữ các
   engine actor, critic, reference và reward, trong đó actor là
   `DeepSpeedHybridEngine`. FluidCR lưu mỗi engine đã nhận vào `engine<i>/` theo
   thứ tự nhận, thứ tự này phải giữ nguyên sau khi khởi động lại; vị trí resume
   chỉ lấy từ engine 0. Chưa test.
8. **Lưu nhanh hơn.** Mỗi file được lưu bằng `torch.save` thông thường lên NFS,
   và job bị park suốt thời gian đó. FastPersist của DeepSpeed
   (`FastCheckpointEngine`, cần `async_io`/libaio) và DataStates
   (`DataStatesCheckpointEngine`, cần package `datastates`) ghi nhanh hơn;
   decoupled engine được commit trước khi ghi con trỏ nhưng chưa test.
9. **Handover qua bộ nhớ.** Engine được lưu lên PVC dùng chung; memfd handover
   của launcher (dùng cho script PyTorch thường) không được dùng, nên một model
   lớn đi qua NFS hai lần mỗi vòng.
10. **DDP thường dưới torchrun.** Agent chuyển tiếp hoạt động với mọi launcher,
    nhưng các rank DDP thường (không có DeepSpeed) đều dùng chung
    `FLUIDCR_CHECKPOINT_PATH` của launcher; cần đường dẫn riêng cho từng rank
    thì `fluidcr-launcher torchrun ...` mới chạy được khi không có DeepSpeed.
11. **Operator.** Resource `FluidCRCheckpoint`/`FluidCRRestore` chưa được thử
    với các pod này; các ví dụ dùng `checkpoint-restore.sh`.

Ưu tiên thấp:

12. NVMe offload (`async_io` chưa được build: image không có libaio), ZeRO-3
    parameter offload, MoE / AutoEP, `deepspeed.initialize(training_data=...)`
    (DeepSpeedDataLoader, state `data_sampler` của curriculum thì DeepSpeed tự
    lưu), và gradient accumulation không qua DeepSpeed (khi đó `micro_steps`
    đếm số lần gọi `step()`, không phải số batch).
13. CUDA RNG tracker của activation checkpointing (`deepspeed.checkpointing`)
    không được lưu; chỉ RNG state toàn cục được lưu.
14. All-reduce mỗi step tốn một lần đồng bộ device mỗi optimizer step;
    `FLUIDCR_DEEPSPEED_POLL_STEPS` đánh đổi chi phí này với độ trễ xử lý yêu
    cầu.
15. `engine.compile()`: Worker được respawn phải compile lại sau mỗi lần
    resume. Đặt cache TorchInductor trên claim dùng chung
    (`TORCHINDUCTOR_CACHE_DIR`) sẽ rút ngắn việc này. Chưa test.
16. Chỉ tag mới nhất được giữ lại (tag cũ bị xoá khi con trỏ chuyển). Giữ vài
    tag gần nhất sẽ cho phép quay lại sau một step hỏng.
