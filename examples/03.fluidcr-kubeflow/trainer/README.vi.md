# FluidCR với Kubeflow Trainer

[English](README.md)

FluidCR checkpoint và restore các TrainJob của Kubeflow Trainer v2 bằng CRIU,
không cần sửa script training: job đang chạy được park, các node pod được
dump, và TrainJob chạy lại từ các archive trên cùng node, trên node khác, hoặc
với các node pod chia ra nhiều node và nhiều loại GPU, tiếp tục từ đúng step
đã lưu.

- Kubeflow Trainer **v2.4.0** (TrainJob, TrainingRuntime, JobSet v0.13.0).
  Training Operator v1 (PyTorchJob, MPIJob, ...) không nằm trong phạm vi.
- Runtime torch (torchrun trên mọi node), PyTorch DDP thuần trong script.
- FluidCR **0.3.17** trở lên (hỗ trợ torchrun có từ 0.3.16; 0.3.17 thêm quy
  tắc chung cho thời điểm một process dừng, xem
  [Khi nào lưu](#khi-nào-lưu)).

## Ví dụ

| File | Nội dung |
|---|---|
| [training-runtime.yaml](training-runtime.yaml) | TrainingRuntime `fluidcr-torch-distributed`: runtime torch với lệnh node là `fluidcr-launcher torchrun`, đường dẫn FluidCR theo từng TrainJob và từng node, thiết lập NCCL và giới hạn AVX2 |
| [resource-claim-templates.yaml](resource-claim-templates.yaml) | Claim template HAMi DRA: `fluidcr-kf-gpu` (một V100 hoặc RTX 5090, runtime dùng), `-v100`, `-v100x2`, `-5090` |
| [training-script.yaml](training-script.yaml) | ConfigMap chứa `train.py`: MLP trên dữ liệu giả cố định, DistributedSampler, AdamW, LR cosine; không có code FluidCR |
| [trainjob-single.yaml](trainjob-single.yaml) | TrainJob `fluidcr-kf-single`: 1 node x 1 process, ghim vào gpu-1 |
| [trainjob-multi-node.yaml](trainjob-multi-node.yaml) | TrainJob `fluidcr-kf-multi`: 2 node x 1 process, DDP qua NCCL giữa các pod, ưu tiên gpu-1 |
| [fluidcr-kubeflow.sh](fluidcr-kubeflow.sh) | Chạy `fluidcr-kubeflow` từ bản checkout này trong namespace `fluidcr-demo` |
| [without-fluidcr/training-runtime.yaml](without-fluidcr/training-runtime.yaml) | TrainingRuntime `torch-distributed-plain`: runtime torch gốc, không có FluidCR, để so sánh |
| [without-fluidcr/trainjob.yaml](without-fluidcr/trainjob.yaml) | TrainJob `plain-kf-ddp`: 2 node x 1 process trên gpu-1, lệnh `torchrun /workspace/train.py` |

Phần chạy ngoài cụm nằm trong package FluidCR (`fluidcr/kubeflow/`, lệnh
`fluidcr-kubeflow`); chỉ cần `kubectl`, và `ssh` để chuyển archive.

## Yêu cầu

- Kubeflow Trainer v2.4.0 kèm JobSet. Trên cụm này nó chạy độc lập trong
  `kubeflow-system`, cài từ overlay manager của repo trainer (không cài các
  ClusterTrainingRuntime mặc định; Kubeflow platform 1.10 và Training
  Operator v1 trong `kubeflow` giữ nguyên):

  ```bash
  git clone --depth 1 --branch v2.4.0 https://github.com/kubeflow/trainer.git
  kubectl apply --server-side -k trainer/manifests/overlays/manager
  ```

- CRIU và CRI-O đã patch theo [README](../../../README.md) chính, driver HAMi
  DRA, namespace `fluidcr-demo` với claim RWX `fluidcr-checkpoint-shared`.
- Wheel fluidcr, duy nhất một bản, trong `/checkpoint/fluidcr-kubeflow/dist/`
  trên claim đó (mỗi node pod cài nó khi khởi động; có hai wheel thì `pip`
  báo lỗi).
- GPU qua claim template, không qua limit `nvidia.com/gpu`: `fluidcr-demo`
  được loại khỏi webhook HAMi. Claim nằm trong runtime; TrainJob không patch
  được claim nếu feature gate alpha `TrainJobDynamicResourceAllocation` của
  Trainer chưa bật (ở đây đang tắt), nên TrainJob chọn GPU thông qua node nó
  chạy.
- `NCCL_CUMEM_HOST_ENABLE=0` (hook `cuMemCreate` của HAMi-core crash trên
  buffer host của NCCL), và giới hạn AVX2 (`GLIBC_TUNABLES`,
  `ATEN_CPU_CAPABILITY`, ...) để restore archive của gpu-1 trên gpu-3 (gpu-3
  không có AVX-512). Cả hai đã có trong runtime: process được restore giữ
  nguyên môi trường lúc bị dump.
- Ghim node bằng `nodeSelector` hostname (hoặc node affinity dạng preferred),
  không dùng `nodeName`: nó bỏ qua bước cấp phát DRA.
- Để restore sang node khác: ssh được tới các node từ nơi chạy
  `fluidcr-kubeflow`, và đọc được archive thuộc root ở đó (`sudo`).

## Cách chạy

```bash
cd examples/fluidcr-kubeflow/trainer
kubectl apply -f resource-claim-templates.yaml -f training-script.yaml \
              -f training-runtime.yaml -f trainjob-single.yaml

./fluidcr-kubeflow.sh status fluidcr-kf-single        # pod, đã park chưa, step đã lưu
./fluidcr-kubeflow.sh checkpoint fluidcr-kf-single    # park và dump; pod vẫn ở trạng thái park
./fluidcr-kubeflow.sh resume fluidcr-kf-single        # chạy tiếp tại chỗ
./fluidcr-kubeflow.sh restore fluidcr-kf-single       # tạo lại pod từ checkpoint gần nhất
./fluidcr-kubeflow.sh migrate fluidcr-kf-single       # checkpoint rồi restore (cùng node)

# Sang node khác; nếu đăng nhập bằng mật khẩu thì export SSHPASS và dùng sshpass
export SSHPASS=...
NODES=(--ssh "sshpass -e ssh" --ssh-host gpu-3=ubuntu@192.168.40.209
       --sudo "gpu-3=echo \$SSHPASS | sudo -S -p ''")
./fluidcr-kubeflow.sh migrate fluidcr-kf-single --to gpu-3 "${NODES[@]}"
./fluidcr-kubeflow.sh migrate fluidcr-kf-single --to gpu-1 "${NODES[@]}"

# Hai node pod; chỉ node pod 1 sang RTX 5090, rồi cả hai về lại
kubectl apply -f trainjob-multi-node.yaml
./fluidcr-kubeflow.sh migrate fluidcr-kf-multi --place 1=gpu-3 "${NODES[@]}"
./fluidcr-kubeflow.sh migrate fluidcr-kf-multi --to gpu-1 "${NODES[@]}"

# Chỉ park, trong một pod (việc `checkpoint` yêu cầu ở mọi node pod)
kubectl exec -n fluidcr-demo <node pod> -c node -- fluidcr-ctrl checkpoint --rank all --wait
kubectl exec -n fluidcr-demo <node pod> -c node -- fluidcr-ctrl resume --all
```

`restore` kiểm tra mỗi container được restore quay lại ở trạng thái park tại
lock của nó (một container chạy từ image thì không), thả các launcher, rồi
đợi tới khi mọi rank báo đúng step đã lưu. `fluidcr-kubeflow` cài từ wheel
cũng dùng như vậy (`fluidcr-kubeflow migrate fluidcr-kf-single -n fluidcr-demo ...`).

Tuỳ chọn của `fluidcr-kubeflow`:

| Tuỳ chọn | Ý nghĩa |
|---|---|
| `-n`, `--namespace` | Namespace của TrainJob (`NAMESPACE`; script bọc đặt `fluidcr-demo`) |
| `--to NODE` | Restore mọi node pod trên NODE (mặc định: node nơi lấy từng archive) |
| `--place POD=NODE` | Node cho một node pod, theo node index (`1=gpu-3`) hoặc hostname của pod; lặp được |
| `--ssh CMD`, `--ssh-host NODE=DEST` | Lệnh ssh và đích ssh dùng để copy archive giữa các node |
| `--sudo NODE=CMD` | Cách đọc file thuộc root trên một node (mặc định `sudo -n`; NODE có thể là `*`) |
| `--no-resume` | Để các launcher đã restore ở trạng thái park |
| `--replicated-job`, `--container` | Tên ReplicatedJob và container training (mặc định `node`, `node`) |

Thiết lập FluidCR trong runtime (container `node`):

| Biến | Giá trị | Ý nghĩa |
|---|---|---|
| `FLUIDCR_CHECKPOINT_DIR` | `/checkpoint/fluidcr-kubeflow/jobs/$(TRAINJOB_NAME)` | Dùng chung giữa các node pod của một TrainJob: manifest yêu cầu, generation |
| `FLUIDCR_CHECKPOINT_PATH` | `.../$(TRAINJOB_NAME)/node$(NODE_INDEX)/latest.pt` | Mỗi node pod một thư mục và một lock của launcher |
| `TRAINJOB_NAME`, `NODE_INDEX` | downward API: label `jobset.sigs.k8s.io/jobset-name`, annotation `batch.kubernetes.io/job-completion-index` | Dùng trong hai đường dẫn trên |
| `FLUIDCR_DISTRIBUTED` | `1` | Nhiều rank thống nhất tại step boundary; một process thì dừng ngay |
| `FRESH_START` | `1` (mặc định) | Node pod mới xoá thư mục node của nó; container được restore không chạy lại lệnh. `0`: pod mới chạy tiếp từ file của pod trước |
| `FLUIDCR_IMMEDIATE_CHECKPOINT` | `1` (mặc định) | `0`: một process cũng đợi tới optimizer step kế tiếp |

## Kubeflow Trainer không có FluidCR

[without-fluidcr/](without-fluidcr/) chạy cùng script trên runtime torch của
chính Trainer, để xem Trainer hoạt động thế nào trước khi thêm FluidCR.
Runtime theo đúng `torch-distributed` gốc; chỉ khác image (image PyTorch
CUDA 13 gốc không có bản cho V100), claim HAMi và thiết lập NCCL.

```bash
cd examples/fluidcr-kubeflow/trainer
kubectl apply -f resource-claim-templates.yaml -f training-script.yaml \
              -f without-fluidcr/training-runtime.yaml -f without-fluidcr/trainjob.yaml
L=jobset.sigs.k8s.io/jobset-name=plain-kf-ddp

# Những gì Trainer dựng từ TrainJob
kubectl get trainjob,jobset -n fluidcr-demo
kubectl get jobs,pods,svc -n fluidcr-demo -l $L -o wide
kubectl get jobset -n fluidcr-demo plain-kf-ddp -o yaml     # runtime + TrainJob + PET_* đã gộp

# Bên trong một node pod: hostname, biến PET_*, torchrun và rank của nó
P0=$(kubectl get pods -n fluidcr-demo -l $L,batch.kubernetes.io/job-completion-index=0 -o name)
kubectl exec -n fluidcr-demo $P0 -c node -- bash -c 'hostname; env | grep ^PET_; ps -eo pid,ppid,cmd'
kubectl logs -n fluidcr-demo $P0 -f

# Suspend rồi resume: pod bị xoá, pod mới train lại từ epoch 0
kubectl patch trainjob -n fluidcr-demo plain-kf-ddp --type=merge -p '{"spec":{"suspend":true}}'
kubectl get pods -n fluidcr-demo -l $L
kubectl patch trainjob -n fluidcr-demo plain-kf-ddp --type=merge -p '{"spec":{"suspend":false}}'

# Mất một node pod: Job thay pod đó, rank còn lại chờ trong NCCL
kubectl delete -n fluidcr-demo $(kubectl get pods -n fluidcr-demo -l $L,batch.kubernetes.io/job-completion-index=1 -o name)
kubectl get job -n fluidcr-demo plain-kf-ddp-node-0 -o jsonpath='{.status}'

kubectl delete trainjob -n fluidcr-demo plain-kf-ddp
```

Kết quả quan sát ngày 2026-11-30 (Trainer v2.4.0):

| Bước | Kết quả |
|---|---|
| Tạo | TrainJob -> JobSet `plain-kf-ddp` -> Job `plain-kf-ddp-node-0` (Indexed, 2 completion, `backoffLimit: 6`, `restartPolicy: OnFailure`) -> pod `node-0-0`, `node-0-1`; headless Service `plain-kf-ddp` (port 29500) |
| Node pod | Hostname `plain-kf-ddp-node-0-0`; `PET_NNODES=2`, `PET_NPROC_PER_NODE=1`, `PET_NODE_RANK=0`, `PET_MASTER_ADDR=plain-kf-ddp-node-0-0.plain-kf-ddp`, `PET_MASTER_PORT=29500`; torchrun là PID 1, rank là process con |
| Suspend ở epoch 6, rồi resume | Pod bị xoá, JobSet bị suspend; sau khi resume, pod mới train từ epoch 0 step 0. Condition của TrainJob là `Suspended=False, Resumed` |
| Xoá node pod 1 | Job tính một lần lỗi và tạo pod 1 mới, container của nó restart một lần (`OnFailure`); rank 0 đứng trong collective của rank đã mất, không tiến thêm. Timeout của NCCL (mặc định 10 phút, ở đây không đợi) sẽ làm nó lỗi, rồi các rank chạy lại từ lệnh của image |

Cũng ba tình huống đó với FluidCR: chạy `fluidcr-kubeflow checkpoint` trước,
và restore tiếp tục từ step đã lưu (xem [Có FluidCR](#có-fluidcr)).

## Kiến trúc

### Kubeflow Trainer nguyên bản

TrainJob chỉ ra runtime và các thiết lập trainer (số node, số process mỗi
node, image, command, args, env); Trainer controller gộp chúng với JobSet
template của runtime và các `runtimePatches`, rồi tạo một JobSet. Plugin torch
chèn các biến `PET_*` mà torchrun đọc. JobSet tạo một Job dạng Indexed cho mỗi
ReplicatedJob và một headless Service mang tên TrainJob, nên node pod 0 có địa
chỉ `<trainjob>-node-0-0.<trainjob>`.

```mermaid
flowchart TB
    U["Người dùng, kubectl hoặc Kubeflow SDK<br/>TrainerClient().train()"] -- "tạo" --> TJ["TrainJob<br/>runtimeRef, trainer: numNodes, numProcPerNode,<br/>image, command, args, env<br/>runtimePatches, suspend"]
    RT["TrainingRuntime /<br/>ClusterTrainingRuntime<br/>mlPolicy.torch + JobSet template"]
    TC["Trainer controller<br/>(kubeflow-system)<br/>plugin torch: PET_NNODES, PET_NPROC_PER_NODE,<br/>PET_NODE_RANK, PET_MASTER_ADDR/PORT"]
    TJ --> TC
    RT -. "template" .-> TC
    TC -- "dựng, apply" --> JS["JobSet &lt;trainjob&gt;<br/>(jobset-controller)"]
    JS --> SVC["headless Service &lt;trainjob&gt;"]
    JS --> J["Job &lt;trainjob&gt;-node-0<br/>Indexed, parallelism = numNodes"]
    J --> P0["Pod node-0-0<br/>torchrun → rank"]
    J --> P1["Pod node-0-1<br/>torchrun → rank"]
    P0 <-- "c10d rendezvous tại node-0-0.&lt;trainjob&gt;:29500,<br/>collective NCCL" --> P1
```

Trainer xử lý một job đang chạy như sau:

| Sự kiện | Nguyên bản |
|---|---|
| Một node pod lỗi | Job tính vào `backoffLimit`; JobSet fail, hoặc khởi động lại mọi Job từ đầu nếu có `failurePolicy.maxRestarts`. Training chạy lại từ đầu trừ khi script tự checkpoint |
| `spec.suspend: true` (người dùng hoặc Kueue) | Các Job bị suspend và pod bị xoá; khi resume, pod mới chạy từ lệnh của image |
| Chuyển sang node hoặc GPU khác | Chỉ bằng cách suspend, sửa `runtimePatches` (được phép khi đang suspend và không còn Job active) rồi resume: chạy lại từ đầu |
| Checkpoint | Do script tự làm (hoặc các tính năng status/initializer của TrainJob), lưu mỗi N step; các step từ lần lưu cuối bị mất |

### Có FluidCR

Trainer, JobSet và script đều giữ nguyên. FluidCR thêm một cây process bên
trong mỗi node pod và một client chạy cạnh `kubectl`. Màu xanh ngọc là
FluidCR, màu vàng là các process FluidCR hook vào.

```mermaid
flowchart TB
    CLI["fluidcr-kubeflow<br/>(cạnh kubectl)"]:::fcr
    TJ["TrainJob<br/>+ runtime patch fluidcr.dcnlab.com/restore<br/>(scheduling gate, node)<br/>+ annotation fluidcr.dcnlab.com/checkpoint<br/>(archive, node, step đã lưu)"]
    TC["Trainer controller"] --> JS["JobSet"] --> J["Job node-0 (Indexed)"]
    TJ --> TC
    subgraph POD["Node pod i, container node"]
        L["fluidcr-launcher (PID 1)<br/>lock, park, chạy lại"]:::fcr
        T["torchrun (Worker)<br/>agent: chuyển tiếp, chờ"]:::hooked
        R["rank<br/>hook optimizer.step,<br/>mỗi rank một file"]:::hooked
        C["fluidcr-ctrl :8298"]:::fcr
        L -- "spawn, chạy lại khi resume" --> T -- "spawn" --> R
        C -- "SIGUSR1" --> T -- "SIGUSR1" --> R
    end
    J --> POD
    PVC[("PVC dùng chung<br/>jobs/&lt;trainjob&gt;/node&lt;i&gt;/lock<br/>jobs/&lt;trainjob&gt;/node&lt;i&gt;/torchrun/rank&lt;r&gt;/latest.pt")]:::fcr
    R -- "lưu / nạp" --> PVC
    L -- "lock" --> PVC
    K["kubelet checkpoint API<br/>CRIU dump"]
    CRIO["CRI-O: restore container từ<br/>checkpoint-restore.crio.io/node"]
    CLI -- "exec: checkpoint --wait, status, resume" --> C
    CLI -- "POST /checkpoint/ns/pod/node" --> K
    CLI -- "suspend, runtime patch, resume,<br/>ghi lại checkpoint" --> TJ
    CLI -- "với mỗi pod bị gate: annotation restore,<br/>node, gỡ gate" --> POD
    CRIO -. "container được restore" .-> POD
    classDef fcr fill:#d8efec,stroke:#00756d,stroke-width:2px,color:#10302d
    classDef hooked fill:#fff4d6,stroke:#a06a00,stroke-width:1px,color:#3a2a00
```

FluidCR gắn vào đâu:

| Thành phần | Nguyên bản | Có FluidCR | Cách gắn |
|---|---|---|---|
| TrainingRuntime | Lệnh node là `torchrun ...` | `fluidcr-launcher torchrun "$@"`; TrainJob chỉ cần `args` | Một runtime riêng (`fluidcr-torch-distributed`) |
| torchrun | Kill mọi rank khi một rank thoát với mã khác 0 | Khi có yêu cầu, chuyển SIGUSR1 tới các rank, chờ tất cả, thoát với mã 99 | `fluidcr.agent` (handler SIGUSR1 có trong mọi process FluidCR) |
| Rank | Train | Lưu tại điểm thống nhất step (nhiều rank) hoặc ngay lập tức (một process), mỗi rank một file, rồi thoát 99; nạp lại từ file đó trong torchrun được chạy lại | Hook optimizer và `init_process_group`, `fluidcr.torchrun`, `fluidcr._safepoint` |
| Node pod | Kết thúc cùng job | PID 1 là launcher: park tại lock sau khi các rank thoát, GPU đã giải phóng, sẵn sàng cho CRIU dump | `fluidcr-launcher` |
| Suspend / resume | Pod bị xoá, pod mới chạy từ image | Dùng để thay pod; pod mới bị scheduling gate giữ lại cho tới khi từng pod được trỏ tới archive của nó | Runtime patch có `schedulingGates`, annotation của pod, `nodeSelector` của pod |
| JobSet, Job, headless Service, PET_* | Giữ nguyên | Giữ nguyên: pod được restore có cùng hostname, torchrun của nó rendezvous lại tại node-0-0 | Không có |

#### Checkpoint

```mermaid
sequenceDiagram
    autonumber
    participant F as fluidcr-kubeflow
    participant C as fluidcr-ctrl (mọi node pod)
    participant T as torchrun
    participant R as các rank
    participant L as fluidcr-launcher
    participant K as kubelet (CRIU)
    participant TJ as TrainJob

    F->>C: checkpoint --rank all --wait (mọi node pod cùng lúc)
    C->>T: SIGUSR1
    T->>R: SIGUSR1, rồi chờ các rank
    Note over R: một process: lưu ngay (sau optimizer step đang chạy)<br/>nhiều rank: all-reduce tại step boundary kế tiếp, rồi lưu
    R->>R: lưu torchrun/rankR/latest.pt, thoát 99
    T-->>L: thoát 99 khi mọi rank đã thoát 99
    L->>L: lock, park (GPU đã giải phóng)
    C-->>F: đã park
    F->>C: status (step đã lưu của từng rank)
    F->>K: POST /checkpoint/ns/pod/node, cho từng node pod
    K-->>F: đường dẫn archive trên node đó
    F->>TJ: annotation fluidcr.dcnlab.com/checkpoint (archive, node, step theo hostname của pod)
    Note over F,TJ: các pod vẫn park; resume để chạy tiếp, restore để thay pod
```

#### Restore

```mermaid
sequenceDiagram
    autonumber
    participant F as fluidcr-kubeflow
    participant TJ as TrainJob / Trainer
    participant JS as JobSet / Job
    participant P as node pod mới
    participant N as node đích (CRI-O)

    F->>TJ: suspend
    JS->>JS: Job bị suspend, node pod bị xoá
    F->>N: copy archive của pod đổi node (ssh)
    F->>TJ: runtime patch fluidcr.dcnlab.com/restore:<br/>scheduling gate (+ node khi TrainJob tự ghim node)
    Note over F,JS: Job còn hostname từ lần restore trước trong pod template<br/>bị xoá; JobSet tạo lại nó từ template của mình
    F->>TJ: resume
    JS->>P: tạo node pod, bị gate giữ lại
    loop mỗi pod bị gate, ghép với archive theo hostname
        F->>P: annotation checkpoint-restore.crio.io/node = archive<br/>nodeSelector hostname = node đích, gỡ gate
    end
    P->>N: được schedule; kubelet tạo container
    N->>P: CRI-O restore container từ archive: launcher park tại lock
    F->>P: status: đã park? rồi resume --all
    P->>P: torchrun chạy lại, các rank nạp file của mình,<br/>rendezvous lại tại node-0-0
    F->>P: đợi "resuming from global step N" từ mọi rank
```

Vì sao cần gate: Job controller sở hữu các node pod. Một pod tạo bằng tay sẽ
bị nó nhận về hoặc xoá đi, còn pod do Job tạo thì chạy từ image ngay. Khi bị
scheduling gate giữ lại, chính pod của Job nhận annotation restore và node
trước; annotation được đọc khi kubelet tạo container, tức là sau khi
schedule.

Quy tắc chọn node:

- Một đích cho mọi pod (mặc định: nơi lấy archive, hoặc `--to`): mỗi pod bị
  gate nhận node của nó.
- Pod trên các node khác nhau (`--place`): TrainJob không được tự ghim
  hostname trong pod template (dùng node affinity dạng preferred như
  `trainjob-multi-node.yaml`). Pod bị gate chấp nhận thêm key
  `nodeSelector` mới, không cho đổi key đã có.
- TrainJob tự ghim hostname (`trainjob-single.yaml`) di chuyển nguyên khối:
  runtime patch của FluidCR thay hostname trong template.
- Khi resume, JobSet gộp nodeSelector của template vào các Job nhưng không bao
  giờ bỏ key, và Job đã chạy thì pod template không đổi được nữa. Vì vậy Job
  còn ghi node của lần restore trước sẽ bị xoá khi đang suspend, và JobSet tạo
  lại nó (không tính là restart).

#### Khi nào lưu

Đơn vị tiến độ là một lần cập nhật trọng số (`optimizer.step()`). Checkpoint
luôn nằm giữa hai lần cập nhật, nên trọng số, trạng thái optimizer và vị trí
dữ liệu khớp nhau; phần việc từ lần cập nhật cuối được làm lại sau resume.

| Job | Thời điểm phục vụ yêu cầu | Đo được (park, trong pod) |
|---|---|---|
| 1 node x 1 process | Ngay lập tức, ở lệnh Python kế tiếp của rank (lời gọi CUDA đang chạy hoàn tất trước); nếu đang trong `optimizer.step()` thì ngay khi step đó xong | Park trong 1,0-1,2 s với step 2 s và 5 s; từ yêu cầu tới lưu xong 0,34-0,39 s |
| Nhiều rank | Mọi rank thống nhất bằng all-reduce 4 byte tại ranh giới `optimizer.step()` kế tiếp, rồi cùng lưu; dừng một rank ở chỗ khác sẽ để các rank còn lại kẹt trong collective | Park trong 1,6-2,8 s với 2 x 1 (step khoảng 50 ms) |

Yêu cầu được gửi tới mọi node pod; nếu nó chỉ tới được một node, các rank ở
node khác biết qua all-reduce và báo cho torchrun của mình trước khi lưu, nên
torchrun chờ chúng thay vì coi mã thoát 99 là lỗi.

### Cấu trúc trên đĩa

```
/checkpoint/fluidcr-kubeflow/
  dist/fluidcr-<version>-py3-none-any.whl
  jobs/<trainjob>/                      FLUIDCR_CHECKPOINT_DIR
    migration-manifest.json             yêu cầu (fluidcr-ctrl), xoá khi resume
    migration-generation                generation của rendezvous
    node<i>/                            mỗi node pod một thư mục (thư mục của FLUIDCR_CHECKPOINT_PATH)
      lock                              launcher park tại đây
      torchrun/rank<r>/latest.pt        model, optimizer, RNG, số step, vị trí epoch
      torchrun/rank<r>/latest.pt.meta.json   step đã lưu, fluidcr-ctrl status đọc
```

Archive: `/var/lib/kubelet/checkpoints/` trên node nơi pod bị dump, và
`~/fluidcr-archives/` của tài khoản ssh trên node được copy tới. Chúng không
tự bị xoá.

## Trạng thái

Kiểm chứng ngày 2026-11-25 trên gpu-1 (4x V100) và gpu-3 (RTX 5090),
Kubernetes 1.35, CRI-O 1.35 (đã patch), Trainer v2.4.0, image
`anhvt/kernel-pytorch-gpu:3.2.3-cu128`. Mọi vòng đều resume đúng step đã lưu;
job nhiều node vẫn train đồng bộ.

| Trường hợp | fluidcr | Các vòng (resume tại global step) |
|---|---|---|
| 1 x 1, CRIU trên gpu-1, rồi gpu-1 -> gpu-3 (V100 -> RTX 5090), rồi về lại | 0.3.16 | 1106, 1480, 1876 |
| Như trên | 0.3.17 | 157, 199, 235 |
| Restore của container đã restore, bốn thế hệ CRIU liên tiếp (gpu-1, gpu-1, gpu-3, gpu-1) | 0.3.16 | 723, 4324, 4503, 4997 |
| 2 x 1 trên gpu-1; rồi rank 0 trên V100 của gpu-1 và rank 1 trên RTX 5090 của gpu-3 (DDP giữa hai node và hai loại GPU); rồi cả hai về gpu-1 | 0.3.16 | 2522, 2819, 2910 (epoch 22 batch 94) |
| Như trên | 0.3.17 | 222, 239, 244 |
| 1 x 1 với step 5 s: park tại chỗ, resume | 0.3.16 | park trong 1,2 s, resume tại step 9 |
| Restore khi một Job còn hostname từ lần restore trước | 0.3.16 | Job được tạo lại, pod chia ra gpu-1 và gpu-3, resume tại 888 |

Nhiều rank trong một node pod (`numProcPerNode: 2`) đã chạy dưới
`fluidcr-launcher torchrun --nproc_per_node 2` cục bộ trên CPU (gloo): yêu cầu
gửi tới một rank làm cả hai park tại cùng step trong 0,4 s và cả hai resume từ
file của mình. Trên cụm, trường hợp này cần claim 2 GPU cho mỗi pod, mà
TrainJob chỉ xin được khi bật feature gate alpha (xem bên dưới).

## Hạn chế đã biết và hướng phát triển

Ưu tiên cao:

1. **Gate restore còn lại trong TrainJob.** Runtime patch chỉ đổi được khi
   TrainJob đang suspend, nên sau một lần restore, patch của FluidCR (scheduling
   gate) vẫn còn. Node pod mà Job tạo sau này (người dùng hoặc Kueue suspend
   rồi resume, JobSet restart) sẽ đứng ở `SchedulingGated` thay vì âm thầm
   chạy lại từ đầu; lần checkpoint kế tiếp thay patch này. Một controller nhỏ
   thả các pod đó (hoặc restore chúng từ archive gần nhất, ví dụ sau khi Kueue
   preempt) sẽ giải quyết việc này.
2. **Claim GPU theo TrainJob.** Khi `TrainJobDynamicResourceAllocation` tắt,
   TrainJob không đổi được claim của runtime: loại GPU đi theo node, và nhiều
   GPU mỗi pod cần runtime riêng. Khi bật gate, `resourceClaimsPerNode` và
   patch claim làm được việc này, và restore có thể đổi claim template theo
   node đích.
3. **Runtime khác.** Chỉ runtime torch được hỗ trợ. `deepspeed-distributed`
   và `mlx` khởi động rank qua `mpirun` từ một launcher pod (rank không phải
   process con của launcher trong node pod); `jax`, `xgboost` và `torchtune`
   (fine-tune LLM với dataset và model initializer) chưa được thử.
   ReplicatedJob initializer không được checkpoint.
4. **LR scheduler.** PyTorch thuần không lưu scheduler; một schedule dạng
   chuỗi như CosineAnnealingLR chỉ trông liền mạch sau resume. Đây là lỗ hổng
   chung của FluidCR, lộ ra ở đây vì ví dụ Trainer dùng scheduler.

Ưu tiên trung bình:

5. **`kubectl get trainjob` hiện STATE `Suspended` sau restore.** Cột này là
   type của condition cuối; sau resume nó là `Suspended` với status False và
   reason `Resumed`. `fluidcr-kubeflow status` cho thấy trạng thái thật.
6. **Tích hợp với Kubeflow platform.** Trainer chạy độc lập; overlay
   `kubeflow-platform` (TrainJob từ namespace profile và notebook, sidecar
   Istio, RBAC gộp) chưa được thử. CRIU dump một pod có sidecar Envoy là một
   vấn đề riêng.
7. **Kueue.** Admission, preempt (suspend) và resume một TrainJob có gate của
   FluidCR chưa được thử.
8. **Dọn và chuyển archive.** Archive nằm lại trên node; việc copy đi qua ssh
   từ nơi chạy `fluidcr-kubeflow`.
9. **Python SDK.** `TrainerClient().train()` tự dựng lệnh; dùng runtime
   FluidCR từ SDK (chỉ `args`, hoặc hàm `CustomTrainer`) chưa được thử.

Ưu tiên thấp:

10. `status.trainerStatus` của TrainJob (tiến độ, metric) chưa lấy từ step
    FluidCR đã lưu.
11. Annotation của TrainJob chỉ ghi checkpoint gần nhất.
