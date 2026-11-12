# FluidCR với Ray

[English](README.md)

FluidCR checkpoint và restore được các job training của Ray mà không cần sửa
script training. Script vẫn chạy dưới `fluidcr-launcher` như bình thường; khi
script import Ray, FluidCR tự nhận ra và tự mở rộng sang mọi Ray worker của
job.

Đang hỗ trợ:

- Ray Train V2 `TorchTrainer`, một hoặc nhiều GPU worker (DDP).
- Ray Core: một task `@ray.remote` train bằng PyTorch.
- RLlib trên new API stack (`Algorithm.train()` chạy trong driver).
- Ray instance local do `ray.init()` khởi động ngay trong pod, hoặc một KubeRay
  `RayCluster` có driver chạy trong head pod.

Không nhắm tới Ray Train V1 (upstream đã deprecated).

## Các ví dụ

| Thư mục | Workload | Đường dẫn checkpoint (trên PVC dùng chung) |
|---|---|---|
| [single-training/](single-training/) | Ray Train V2, 1 GPU worker, Ray local trong một pod | `/checkpoint/fluidcr-ray/single` |
| [distributed-training/](distributed-training/) | Ray Train V2, 2 GPU worker (DDP/NCCL), Ray local trong một pod | `/checkpoint/fluidcr-ray/distributed` |
| [raycluster-training/](raycluster-training/) | Ray Train V2 trên KubeRay RayCluster: driver ở head, GPU worker ở hai worker group V100 (gpu-1) và RTX 5090 (gpu-3) | `/checkpoint/fluidcr-ray/raycluster` |
| [ray-core/](ray-core/) | Một task `@ray.remote(num_gpus=1)` train model với DataLoader | `/checkpoint/fluidcr-ray/core` |
| [rllib-training/](rllib-training/) | RLlib PPO trên CartPole-v1, 2 env runner, 1 GPU learner | `/checkpoint/fluidcr-ray/rllib` |
| [checkpoint-restore.sh](checkpoint-restore.sh) | Một vòng đầy đủ cho các ví dụ một pod: park, CRIU dump, tạo lại pod (có thể trên node khác), resume, kiểm tra step sau resume | |
| [raycluster-training/migrate.sh](raycluster-training/migrate.sh) | Một vòng cho RayCluster: park, đổi số replica của các worker group, resume, kiểm tra step và epoch | |

Mọi ví dụ đều dùng dữ liệu giả (`TensorDataset` sinh tensor ngẫu nhiên) hoặc
môi trường Gym, image `192.168.40.246:30080/anhvt/raytrain_base:v8`
(Ray 2.50.1, torch 2.9.0+cu128, Python 3.12) và namespace `fluidcr-demo`.

## Yêu cầu

- Wheel `fluidcr` (từ 0.3.11) nằm ở `/checkpoint/fluidcr-ray/dist/` trên PVC
  `fluidcr-checkpoint-shared`. Mỗi pod tự cài wheel khi khởi động; Ray worker ở
  pod khác chỉ cần cài wheel, phần còn lại driver truyền sang.
- Mọi Ray node mount PVC checkpoint ở cùng một đường dẫn. Các rank lưu vào đó
  và nạp lại từ bất kỳ node nào chúng được xếp vào sau khi restore.
- `FLUIDCR_CHECKPOINT_PATH` phải nằm sâu hơn `FLUIDCR_CHECKPOINT_DIR` một cấp
  thư mục (`<dir>/job/latest.pt`), vì `fluidcr-ctrl resume --all` tìm lock
  trong thư mục con.
- `RAY_TRAIN_V2_ENABLED=1`.
- `NCCL_CUMEM_HOST_ENABLE=0` trên GPU HAMi (libvgpu crash trong
  `cuMemCreate` của NCCL).
- Volume `/dev/shm` dạng memory cho object store của Ray.
- Ghim node bằng nodeSelector `kubernetes.io/hostname`, không dùng `nodeName`
  (`nodeName` bỏ qua bước cấp phát DRA claim).
- Để restore từ gpu-1 sang gpu-3, các biến giới hạn tập lệnh CPU
  (`GLIBC_TUNABLES`, `ATEN_CPU_CAPABILITY`, `MKL_ENABLE_INSTRUCTIONS`,
  `OPENBLAS_CORETYPE`, `NPY_DISABLE_CPU_FEATURES`) phải có trong pod spec ngay
  từ đầu: gpu-3 không có AVX-512, và process sau restore giữ nguyên môi trường
  lúc checkpoint.

## Cách chạy

Các ví dụ một pod:

```bash
cd examples/fluidcr-ray
kubectl apply -f single-training/resource-claim-template.yaml \
              -f single-training/training-script.yaml \
              -f single-training/training-pod.yaml

# Chỉ park (các rank lưu, Ray instance dừng, launcher chờ ở lock)
kubectl exec -n fluidcr-demo fluidcr-ray-single -- fluidcr-ctrl checkpoint --rank all --wait
kubectl exec -n fluidcr-demo fluidcr-ray-single -- fluidcr-ctrl status
kubectl exec -n fluidcr-demo fluidcr-ray-single -- fluidcr-ctrl resume --all

# Vòng đầy đủ có CRIU dump, restore trên cùng node
./checkpoint-restore.sh single-training/training-pod.yaml

# Restore sang gpu-3 (cần có claim template cho RTX 5090 của node này)
kubectl apply -f single-training/resource-claim-template-5090.yaml
export SSHPASS=...  SSH="sshpass -e ssh" SSH_gpu_3=ubuntu@192.168.40.209
DEST=gpu-3:fluidcr-ray-single-gpu-5090 ./checkpoint-restore.sh single-training/training-pod.yaml
```

`distributed-training`, `ray-core` và `rllib-training` chạy tương tự với
manifest riêng của từng thư mục. Với RLlib, "step" được báo cáo là số training
iteration.

RayCluster:

```bash
cd examples/fluidcr-ray/raycluster-training
kubectl apply -f resource-claim-template-v100.yaml -f resource-claim-template-5090.yaml \
              -f training-script.yaml -f raycluster.yaml
./migrate.sh 1 1   # một rank trên V100, một rank trên RTX 5090
./migrate.sh 2 0   # cả hai rank quay lại V100
```

Luồng này không CRIU dump head pod: driver park ở lock ngay trong head, các
worker pod không còn giữ trạng thái gì sau khi rank đã lưu, và RayCluster được
đổi kích thước trong lúc job đang park.

Các biến tinh chỉnh (đặt trong môi trường của pod training):

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `FLUIDCR_RAY_CHECKPOINT_TIMEOUT` | `FLUIDCR_CHECKPOINT_WATCHDOG_TIMEOUT` hoặc 120 s | Thời gian driver chờ mọi worker báo đã lưu |
| `FLUIDCR_RAY_POLL_INTERVAL` | 0.5 s | Chu kỳ worker kiểm tra yêu cầu trong Ray KV store |
| `FLUIDCR_RAY_TEARDOWN_GRACE` | 5 s | Thời gian từ SIGTERM tới SIGKILL khi dừng Ray instance local của driver |
| `FLUIDCR_RAY_REGISTRY_DIR` | `/tmp/fluidcr-ray` | Registry và marker yêu cầu cục bộ trên node |
| `FLUIDCR_RLLIB_ITERATION_TIMEOUT` | 600 s | Thời gian tối đa để driver RLlib hoàn tất iteration đang chạy |

## Kiến trúc

### FluidCR thay đổi gì so với thiết kế gốc của Ray

Bản thân Ray không bị sửa: các package Ray 2.50.1 trong image giữ nguyên và
không API nào của Ray bị thay thế. FluidCR gắn vào lúc chạy, từ bên trong chính
các process mà Ray đã khởi động, thông qua các điểm mở rộng công khai của Ray
(`runtime_env`, internal KV store) và một vài patch có chủ đích.

Khác biệt lộ rõ khi job bị gián đoạn. Màu teal đánh dấu phần FluidCR thêm vào.

```mermaid
flowchart TB
    subgraph FCR["Ray có FluidCR"]
        direction LR
        FC["fluidcr-ctrl"]:::fcr -- "SIGUSR1" --> FD["Driver<br/>python train.py"]
        FL["fluidcr-launcher"]:::fcr -- "spawn, spawn lại" --> FD
        FD -- "ray.init, fit()" --> FG["GCS + raylet"]
        FG -- "khởi động worker" --> FW["Train worker"]
        FD -- "yêu cầu qua KV store" --> FW
        FW -- "lưu ở optimizer step kế tiếp,<br/>không cần code người dùng" --> FS[("PVC dùng chung, mỗi rank một file")]:::fcr
        FS -. "sau khi park, CRIU restore hoặc resize<br/>mỗi rank nạp lại ở optimizer đầu tiên<br/>và chạy tiếp từ step đã lưu" .-> FW
    end
    subgraph RAY["Ray nguyên bản"]
        direction LR
        RD["Driver<br/>python train.py"] -- "ray.init, fit()" --> RG["GCS + raylet"]
        RG -- "khởi động worker" --> RW["Train worker"]
        RW -- "ray.train.report(checkpoint)<br/>code lưu do người dùng viết" --> RS[("storage_path")]
        RS -. "khi lỗi: cả worker group khởi động lại,<br/>code người dùng gọi get_checkpoint(),<br/>mất phần đã train từ lần report cuối" .-> RW
    end
    classDef fcr fill:#d8efec,stroke:#00756d,stroke-width:2px,color:#10302d
    linkStyle 0,1,4,5,6 stroke:#00756d,stroke-width:2px
```

Những chỗ FluidCR can thiệp vào Ray:

| Thành phần Ray | Ray nguyên bản | Khi có FluidCR | FluidCR gắn vào bằng cách |
|---|---|---|---|
| Container head của KubeRay | `ray start --head --block` là process chính | `ray start` không có `--block`, rồi `exec fluidcr-launcher python train.py`: driver chạy trong head, dưới launcher | Manifest của pod (`ray.io/overwrite-container-cmd`) |
| `ray.init()` trong driver | Dùng `runtime_env` do script truyền vào | Như cũ, cộng thêm `PYTHONPATH` tới bootstrap của FluidCR, các biến `FLUIDCR_*` và id của driver trong `runtime_env.env_vars` (key do script đặt được ưu tiên) | Wrapper cài khi script import `ray` |
| Khởi động Ray worker process | Chạy vòng lặp worker của Ray với `runtime_env` của job | Python import `sitecustomize` của FluidCR từ thư mục bootstrap, nên FluidCR được nạp trước mọi code người dùng | `runtime_env` (tính năng của Ray) |
| Internal KV store (GCS) | Dùng cho nội bộ Ray và các thư viện | Chở thêm yêu cầu checkpoint, xác nhận đã lưu và mã nguồn script của driver, trong namespace `fluidcr` | `ray.experimental.internal_kv` |
| Ray Train worker (thread chạy hàm training) | Chỉ checkpoint khi code người dùng gọi `ray.train.report(checkpoint=...)` | Kiểm tra yêu cầu ở mỗi `optimizer.step()`; các rank thống nhất một step bằng một all-reduce trên process group của Ray Train, mỗi rank lưu một file rồi thoát | Hook optimizer PyTorch của FluidCR |
| SIGUSR1 trong driver | Ray Tune (bên dưới Train V1) cài handler riêng để dừng run | SIGUSR1 luôn nghĩa là "checkpoint" | Chặn `signal.signal` trong driver |
| Kết thúc driver | `ray.shutdown()` khi thoát | Chỉ dừng các Ray process do nó khởi động, exit 99, rồi launcher park | Vòng checkpoint của driver trong FluidCR |
| Ray process mất process cha | Bị gán lại cho PID 1 | Launcher (chính là PID 1) dọn chúng | Launcher |
| RLlib `Algorithm` | Chỉ được lưu khi script gọi `save_to_path` | Lưu giữa hai iteration khi có yêu cầu, restore trong `__init__`, vòng iteration chạy tiếp | Patch `Algorithm.__init__` và `Algorithm.train` |
| RLlib `TorchLearner._set_optimizer_state` | Biến hyperparameter của optimizer thành tensor khi restore, làm Adam trên GPU lỗi | Gán lại các giá trị số đã lưu sau khi nạp | Patch |
| Checkpoint của Ray Train (`report`, `get_checkpoint`), `FailureConfig`, Ray Data, Ray Tune, GCS | Giữ nguyên | Giữ nguyên (xem [hướng phát triển](#hạn-chế-đã-biết-và-hướng-phát-triển)) | Không |

### Các thành phần

Khi chạy `fluidcr-launcher python train.py`, Worker của launcher chính là Ray
*driver*, nhưng model và optimizer lại nằm trong các Ray worker process do
raylet fork ra, có thể ở pod khác. Vì vậy FluidCR chạy với hai vai trò.

```mermaid
flowchart LR
    subgraph HEAD["Pod training / head pod của RayCluster"]
        CTRL["fluidcr-ctrl :8298<br/>checkpoint / resume / status"]:::fcr
        L["fluidcr-launcher (PID 1)<br/>lock, park, dọn process mồ côi"]:::fcr
        D["Ray driver: python train.py<br/>+ bọc ray.init<br/>+ vòng checkpoint khi có SIGUSR1<br/>+ patch RLlib Algorithm"]:::hooked
        GCS["GCS + raylet"]:::ray
    end

    subgraph WORKERS["Ray worker node (cùng pod nếu Ray chạy local)"]
        RL["raylet"]:::ray
        W["Ray Train worker rank N<br/>hoặc task @ray.remote<br/>+ hook optimizer.step<br/>+ thread theo dõi KV"]:::hooked
        LRN["RLlib Learner actor<br/>+ sửa lỗi restore của TorchLearner"]:::hooked
    end

    KV[("Ray internal KV<br/>+ namespace fluidcr")]:::hooked
    PVC[("PVC dùng chung<br/>job/ray/rankN/latest.pt<br/>job/rllib/, job/lock")]:::fcr

    D -- "ray.init, submit job" --> GCS
    GCS -- "lập lịch" --> RL
    RL -- "khởi động worker process" --> W
    RL -- "khởi động actor" --> LRN
    CTRL -- "SIGUSR1" --> D
    L -- "spawn, spawn lại khi resume" --> D
    D -. "runtime_env: PYTHONPATH tới bootstrap,<br/>biến FLUIDCR_*, id của driver" .-> W
    D -- "yêu cầu, mã nguồn script" --> KV
    KV -- "yêu cầu" --> W
    W -- "đăng ký, đã lưu" --> KV
    W -- "lưu / nạp theo rank" --> PVC
    D -- "RLlib save_to_path /<br/>restore_from_path" --> PVC

    classDef fcr fill:#d8efec,stroke:#00756d,stroke-width:2px,color:#10302d
    classDef hooked stroke:#00756d,stroke-width:2px,stroke-dasharray:5 3
    classDef ray fill:#eef1f5,stroke:#8a94a3,color:#1a212c
    linkStyle 4,5,6,7,8,9,10,11 stroke:#00756d,stroke-width:2px
```

- Nền teal: process và file của riêng FluidCR.
- Viền teal nét đứt: process hoặc store của Ray mà FluidCR gắn vào lúc chạy;
  các dòng `+` liệt kê những gì FluidCR thêm vào đó.
- Hộp và mũi tên xám: Ray nguyên bản. Mũi tên teal: do FluidCR thêm vào.

Hai vai trò:

- **Driver**: process đầu tiên trong cây process của launcher import `ray`.
  Nó đặt `FLUIDCR_RAY_DRIVER=<host>:<pid>`, bọc `ray.init` để `runtime_env`
  của job mang FluidCR tới mọi worker, publish mã nguồn script lên KV store, và
  tự khai báo với `fluidcr-ctrl` (driver trong head của RayCluster không giữ
  GPU nhưng vẫn phải được checkpoint).
- **Ray process**: mọi worker của job do driver tạo. Một training worker đăng
  ký khi tạo optimizer đầu tiên, nạp checkpoint của rank mình nếu có, và kiểm
  tra yêu cầu ở mỗi `optimizer.step()`.

Ray Train chạy hàm training trong một thread, trong khi Python chỉ giao signal
cho main thread, nên yêu cầu checkpoint không được gửi bằng signal. Nó là một
key trong internal KV store của Ray (node nào cũng đọc được), kèm một marker
file cho các worker nằm cùng node với driver.

### Checkpoint và resume (Ray Train, Ray Core)

Các bước tô nền là do FluidCR thêm vào; các bước còn lại là hành vi gốc của Ray.

```mermaid
sequenceDiagram
    actor Op as Operator / script
    participant C as fluidcr-ctrl
    participant L as Launcher
    participant D as Ray driver
    participant KV as Ray KV store
    participant W as Training worker (mọi rank)
    participant S as PVC dùng chung

    D->>W: ray.init(), trainer.fit() khởi động worker group
    W->>W: vòng training, DDP all-reduce gradient qua NCCL

    rect rgba(0, 117, 109, 0.15)
    Op->>C: checkpoint --rank all --wait
    C->>D: SIGUSR1
    D->>KV: put job/request (các worker đã đăng ký lúc này)
    KV-->>W: thread watcher thấy yêu cầu
    W->>W: optimizer.step() kế tiếp: all-reduce(MAX) thống nhất một step
    W->>S: lưu rankN/latest.pt (model, optimizer, step, epoch, batch)
    W->>KV: put job/saved/host:pid
    D->>D: mọi rank đã lưu: dừng Ray instance của mình
    D-->>L: exit 99
    L->>L: tạo lock, dọn process mồ côi, park
    end

    Note over Op,S: CRIU dump và tạo lại pod, hoặc đổi kích thước RayCluster

    rect rgba(0, 117, 109, 0.15)
    Op->>C: resume --all
    C->>L: xoá lock
    L->>D: spawn lại python train.py
    end
    D->>W: ray.init(), trainer.fit() lần nữa
    rect rgba(0, 117, 109, 0.15)
    W->>S: optimizer đầu tiên: nạp rankN/latest.pt
    W->>W: nhảy tới batch đã lưu, vòng epoch range() chạy tiếp
    end
```

Chi tiết:

- Mọi rank lưu ở cùng một optimizer step nên các bản sao DDP luôn nhất quán.
  Khi chỉ có một rank thì bỏ qua all-reduce.
- Mỗi rank ghi vào `<dirname(FLUIDCR_CHECKPOINT_PATH)>/ray/rank<N>/latest.pt`.
  `fluidcr-ctrl status` báo các step này trong `ray_rank_steps`.
- Để resume đúng epoch, cần vòng `range()` bao quanh DataLoader. Worker pod
  không có file script, nên driver publish mã nguồn qua KV store và worker nạp
  nó vào `linecache` để dò vòng lặp.
- Driver chỉ dừng các Ray process do chính nó khởi động. Trên RayCluster,
  cluster vẫn chạy; chỉ job kết thúc.

### RLlib

Các bước tô nền là do FluidCR thêm vào; các bước còn lại là hành vi gốc của RLlib.

```mermaid
sequenceDiagram
    participant C as fluidcr-ctrl
    participant L as Launcher
    participant D as Driver (Algorithm)
    participant R as Env runner + Learner actor
    participant S as PVC dùng chung

    D->>R: algo.train(): thu thập episode, cập nhật learner

    rect rgba(0, 117, 109, 0.15)
    C->>D: SIGUSR1: bật cờ yêu cầu
    Note over D,R: algo.train() đang chạy kết thúc, code của script sau đó chạy xong
    D->>S: algo.train() kế tiếp: save_to_path(job/rllib) + iteration
    D->>R: dừng Ray instance
    D-->>L: exit 99, launcher park
    end

    Note over C,S: CRIU dump và restore, có thể sang GPU khác

    rect rgba(0, 117, 109, 0.15)
    L->>D: spawn lại khi resume
    D->>S: Algorithm.__init__: restore_from_path(job/rllib)
    D->>R: TorchLearner: nạp optimizer state, giữ hyperparameter là số thường
    D->>D: for i in range(N) chạy tiếp từ iteration đã lưu
    end
    D->>R: algo.train() tiếp tục
```

RLlib giữ những trạng thái mà cơ chế theo dõi chung của FluidCR không thấy
được (bộ đếm env step, connector filter, metrics, bộ đếm iteration), nên driver
checkpoint bằng chính `save_to_path` / `restore_from_path` của RLlib. Nếu không
có iteration nào kết thúc trong `FLUIDCR_RLLIB_ITERATION_TIMEOUT`, driver thoát
mà không lưu bản mới.

`TorchLearner._set_optimizer_state` của RLlib 2.50 biến `betas`, `eps`, ...
thành tensor khi restore, và Adam trên GPU sẽ báo lỗi ("beta1 as a Tensor is
not supported"). FluidCR gán lại các giá trị số đã lưu sau khi RLlib nạp xong.

### Những thay đổi trong FluidCR

| File | Thay đổi |
|---|---|
| `fluidcr/ray_integration.py` (mới) | Vai trò driver/worker, bọc `ray.init` và truyền qua `runtime_env`, kênh yêu cầu/xác nhận qua KV, vòng checkpoint của driver và teardown, đường dẫn checkpoint theo rank, publish mã nguồn script |
| `fluidcr/rllib_integration.py` (mới) | Patch `Algorithm.__init__`/`train`, lưu giữa hai iteration, restore khi khởi tạo, resume vòng iteration, sửa optimizer của `TorchLearner` |
| `fluidcr/__init__.py` | SIGUSR1 được chuyển tới vòng checkpoint của driver hoặc thành yêu cầu ở worker; báo kết quả lưu về driver; range proxy dạng class (`isinstance(x, range)` vẫn đúng); nhận diện cả subclass của DataLoader |
| `fluidcr/backends/pytorch.py` | Kiểm tra yêu cầu ở `optimizer.step()`; lưu phối hợp không cần NCCL khi world size 1; worker đăng ký trước khi nạp checkpoint; bỏ vị trí vòng epoch đã cũ |
| `fluidcr/_config.py` | Resolver đường dẫn checkpoint có thể thay thế (dùng cho đường dẫn theo rank) |
| `fluidcr/ctrl.py` | Checkpoint Ray driver kể cả khi không giữ GPU; `status` trả về `ray_rank_steps` |
| `fluidcr/launcher.py` | Dọn các Ray process mồ côi bị gán lại cho PID 1 |

## Trạng thái

Đã kiểm chứng trên cluster (gpu-1: 4x V100, gpu-3: 1x RTX 5090, HAMi DRA):

| Ví dụ | Vòng thử | Kết quả |
|---|---|---|
| single-training | CRIU dump trên gpu-1 (V100), restore trên gpu-3 (RTX 5090) | Resume đúng step và epoch đã lưu |
| distributed-training | CRIU dump và restore trên gpu-1, 2 rank | Cả hai rank resume cùng một step |
| raycluster-training | Park, chuyển V100+V100 sang V100+RTX 5090, rồi chuyển ngược lại | Step và epoch chạy tiếp trên GPU mới |
| ray-core | CRIU dump và restore trên gpu-1 | Resume đúng step đã lưu |
| rllib-training | Park và resume trên V100; CRIU từ gpu-1 sang gpu-3 | Iteration, env step và return chạy tiếp (không tụt về reward ban đầu) |

Ngoài ra đã test trong Docker trên CPU (Ray Train V2, Ray Core, RLlib với
learner local và learner remote) và bằng unit test
(`tests/test_ray_integration.py`, `tests/test_rllib_integration.py`).

## Hạn chế đã biết và hướng phát triển

| Ưu tiên | Hạng mục | Hiện trạng | Hướng xử lý |
|---|---|---|---|
| Cao | Nạp dữ liệu bằng Ray Data (`get_dataset_shard`, `iter_torch_batches`) | Model và optimizer được khôi phục, nhưng epoch chạy lại từ batch đầu và bộ đếm epoch về 0, vì FluidCR chỉ theo dõi vị trí của `torch.utils.data.DataLoader` | Theo dõi iterator batch của dataset shard và epoch của nó, bỏ qua các batch đã dùng khi resume |
| Cao | Ray Tune (trial của Tuner, RLlib chạy qua Tune) | Checkpoint chỉ phân biệt theo rank nên các trial chạy song song ghi đè lên nhau; algorithm trong trial actor không được patch | Phân biệt checkpoint theo trial, hoặc điều khiển cơ chế lưu/khôi phục experiment sẵn có của Tune từ driver |
| Cao | KubeRay RayJob và hỗ trợ trong FluidCR operator | Mới hỗ trợ RayCluster có driver trong head pod; driver của RayJob (`ray job submit`, JobSupervisor) chưa test; vòng migrate RayCluster mới là script `migrate.sh` | Chạy entrypoint của RayJob dưới `fluidcr-launcher`; thêm CR hiểu RayCluster vào operator |
| Trung bình | Nhiều actor/task train trong cùng một job (parameter server, các task độc lập) | Tất cả cùng báo là rank 0 và dùng chung một file; trạng thái nằm ngoài torch module và optimizer (mảng numpy, dict) không được lưu | Phân biệt theo danh tính actor/task; hook cho trạng thái của người dùng |
| Trung bình | Số worker khác đi khi resume (elastic) | Rank mới không có file nên optimizer state bắt đầu lại; giảm số rank làm thay đổi cách chia dữ liệu | Phân phối lại file của các rank, dựng lại vị trí sampler từ global step |
| Trung bình | Tự kích hoạt khi bị preempt hoặc drain node (SIGTERM, KubeRay scale-down) | Chỉ bắt đầu checkpoint từ `fluidcr-ctrl` hoặc CR của operator | Chuyển SIGTERM của pod hoặc sự kiện drain thành yêu cầu checkpoint |
| Trung bình | Checkpoint riêng của Ray Train (`ray.train.report(checkpoint=...)`, `get_checkpoint()`) | Chưa phối hợp: script tự nạp checkpoint Ray cũ có thể đè lên trạng thái mới hơn mà FluidCR vừa khôi phục | Phát hiện restore qua `get_checkpoint()` và giữ bản mới hơn |
| Trung bình | Import Ray trong kernel ở notebook mode (`FLUIDCR_NOTEBOOK=1`, ví dụ [notebook-eg](../notebook-eg/)), trực tiếp hoặc qua một thư viện | Chưa test. Kernel tự nhận vai trò Ray driver, và nhánh Ray của handler SIGUSR1 chạy trước nhánh notebook: namespace của người dùng không được pickle, cơ chế từ chối khi có tiến trình con dùng CUDA (0.3.9) bị bỏ qua, và cơ chế giữ SIGUSR1 của driver chặn các handler cài sau. Notebook không import Ray thì không bị ảnh hưởng | Đơn giản: không nhận vai trò driver ở notebook mode, và từ chối checkpoint khi đang có Ray instance chạy. Đầy đủ: chạy vòng checkpoint Ray trước rồi mới pickle namespace; cell re-run gọi lại `ray.init()` |
| Trung bình | Worker là shell wrapper bọc một process dùng GPU | `fluidcr-ctrl` giờ tính cả GPU của các process con (cần cho Ray driver). Một bash wrapper có process con giữ GPU trước đây bị bỏ qua (`skipped-no-gpu`), giờ lại nhận SIGUSR1, và bash không có handler sẽ chết | Chỉ gửi signal cho wrapper khi nó chạy FluidCR (hoặc là Ray driver); còn lại vẫn bỏ qua |
| Cao | Job không liên quan nạp nhầm file rank cũ | File rank (`ray/rank<N>/latest.pt`, `rllib/`) là file thật trên PVC và không bao giờ bị xoá, kể cả khi job exit 0. Ở chỗ launcher đặt đường dẫn theo PID của nó (`<FLUIDCR_CHECKPOINT_DIR>/<launcher pid>/`, như [vscode-server](../vscode-server/) và [normal-terminal](../normal-terminal/)), một job mới trùng PID, ví dụ sau khi tạo lại pod với cùng workspace PVC, sẽ âm thầm nạp model, optimizer, step và epoch của job trước. Với đường dẫn cố định của các ví dụ ở đây, chạy lại cũng bị như vậy. Job không dùng Ray giữ state trong memfd của launcher nên không bị ảnh hưởng | (a) Xoá `ray/` và `rllib/` khi job exit 0; không xử lý được job bị crash. (b) Gắn vào mỗi checkpoint một id của job do launcher sinh ra (giữ qua CRIU restore nhờ biến môi trường) và chỉ nạp file có id khớp. (c) Thay đường dẫn theo PID bằng tên duy nhất; giải quyết luôn việc trùng đường dẫn khi nhiều pod dùng chung PVC, nhưng đổi cấu trúc thư mục mà `fluidcr-ctrl` và operator đang dựa vào |
| Trung bình | `ray.init()` kết nối vào một Ray instance đang chạy sẵn | Khi không có address, `ray.init()` kết nối vào instance có sẵn (`RAY_ADDRESS`, hoặc instance khởi động gần nhất) trước khi tự khởi động cái mới. Nếu người dùng đã chạy `ray start --head` trong terminal, GCS, raylet và worker nằm ngoài cây process của launcher, vẫn chạy sau khi park và bị CRIU dump theo (kết nối gRPC, shared memory), khó dump hoặc restore được. Nếu hai job Ray chạy trong cùng một pod, job thứ hai kết nối vào instance của job đầu, và checkpoint job đầu sẽ tắt luôn instance mà job thứ hai đang dùng. `fluidcr.bashrc` của normal-terminal chỉ cho chạy một job một lúc (trừ khi dùng `command python`); vscode-server không có gì chặn | (a) Driver cảnh báo khi Ray instance không phải process con của nó. (b) Ép mỗi job dùng instance riêng khi script không truyền address và không đặt `RAY_ADDRESS`; làm hỏng trường hợp cố ý dùng `ray start` |
| Thấp | Chạy Ray trong các pod terminal ([vscode-server](../vscode-server/), [normal-terminal](../normal-terminal/)) | Chưa test ở đây. Các pod vẫn để `/dev/shm` 64 MiB mặc định (object store của Ray chuyển sang `/tmp`; NCCL nhiều GPU có thể lỗi); image `kernel-huggingface-gpu` có thể chưa có Ray, và mới test với Ray 2.50.1; log session ở `/tmp/ray` làm rootfs diff của CRIU to thêm; idle worker của Ray theo số CPU tốn RAM (nên đặt `num_cpus`); normal-terminal chỉ bọc `python x.py`, không bọc `python -m`, `python -c` hay `ray job submit` | `/dev/shm` dạng memory trong pod spec, cài Ray vào image, thêm ví dụ đã test |
| Thấp | FSDP hoặc DeepSpeed trong Ray Train; RLlib nhiều learner | Dự kiến chạy được theo từng rank nhưng chưa test; optimizer của DeepSpeed ZeRO không phải optimizer `torch.optim` | Test, sau đó mở rộng hook optimizer |
| Thấp | Migrate head pod | Không CRIU dump được head (GCS) khi còn worker node kết nối tới | GCS fault tolerance của KubeRay (Redis ngoài) |
| Ngoài phạm vi | Ray Serve, Ray Client (`ray://`) | Serve không có trạng thái training; driver qua Ray Client chạy ngoài cluster | |
