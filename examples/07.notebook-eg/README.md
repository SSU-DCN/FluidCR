# Notebook kernel pod theo kiến trúc Enterprise Gateway

Dựng lại pod kernel notebook theo
[z-notebook-vitu.yaml](z-notebook-vitu.yaml) (pod do Enterprise Gateway tạo ở
cluster gốc), có FluidCR ở notebook mode để checkpoint/restore. Kernel nằm
trong pod riêng; JupyterLab và bên nhận connection info nằm ở pod khác, giống
bản gốc.

Cách cài và chạy FluidCR giống hệt [../notebook/notebook.yaml](../notebook/notebook.yaml);
cơ chế checkpoint, những gì được lưu và giới hạn của notebook mode xem
[../notebook/README.md](../notebook/README.md).

## Kiến trúc

```
Bản gốc:   trình duyệt -> JupyterHub / JupyterLab -> Enterprise Gateway -> pod kernel
Ở đây:     trình duyệt -> notebook-eg-gateway (JupyterLab + receiver)  -> pod kernel
```

Process tree của container `k` trong pod kernel:

```
PID 1  tini -g -- fluidcr-launcher --debug python launch_ipykernel.py ...
        `- fluidcr-launcher                          (giữ snapshot, chờ lock)
            `- python launch_ipykernel.py ...        (kernel = Worker)
                `- python launch_ipykernel.py ...    (server_listener)
```

Luồng kết nối:

1. Pod gateway chạy JupyterLab (cổng 8888) và receiver (cổng 8877, Service
   `notebook-eg-gateway`).
2. Kernel khởi động, mã hoá connection info bằng `PUBLIC_KEY` và gửi tới
   `RESPONSE_ADDRESS=notebook-eg-gateway:8877`, như gửi tới cổng response của
   EG.
3. Receiver giải mã bằng private key, ghi lại kèm IP nguồn của kết nối (IP pod
   kernel). JupyterLab nối vào kernel theo IP đó.
4. Sau checkpoint/restore, pod kernel có IP mới và kernel spawn lại có cổng
   mới; kernel tự gửi lại connection info, receiver cập nhật, Lab nối lại.

## Các file

| File | Nội dung |
|---|---|
| [z-notebook-vitu.yaml](z-notebook-vitu.yaml) | Pod gốc (tham khảo, không apply) |
| [notebook.yaml](notebook.yaml) | Pod kernel `k-cb2591c7-...`, bố cục theo pod gốc, có FluidCR |
| [restore-notebook.yaml](restore-notebook.yaml) | `notebook.yaml` + annotation `checkpoint-restore.crio.io/k` |
| [lab.yaml](lab.yaml) | Deployment `notebook-eg-gateway`, Service response 8877, NodePort 30894 |
| [lab/](lab/) | Script của pod gateway; `install.sh` tạo Secret `notebook-eg-key` và ConfigMap `notebook-eg-lab` |

## notebook.yaml khác pod gốc ở đâu

Giữ nguyên: tên pod và container `k`, label, annotation, danh sách biến
`KERNEL_*` (cùng thứ tự), hai init container `stage-gpu-enforcer` và
`stage-kernel-launcher` (cùng script, cùng kiểm tra sha256), uid/gid
1000/100, `fsGroup: 100`, tolerations, `restartPolicy: Never`.

Đổi để chạy được ở đây:

- Image Harbor `anhvt/kernel-pytorch-gpu:3.2.3-cu128` và `anhvt/curl:8.11.1`.
- Namespace `anhvt-cr`; ghim node bằng `nodeSelector`. `nodeName` bỏ qua
  scheduler nên claim HAMi không được cấp phát.
- GPU khai báo bằng limits HAMi (`nvidia.com/gpu: 1`, `gpumem: 6144`,
  `gpucores: 25`), webhook HAMi tự tạo ResourceClaim; pod gốc dùng claim tạo
  sẵn.
- ServiceAccount `default`, bỏ `imagePullSecrets`: `enterprise-gateway-sa` và
  `harbor-registry-pull` không có trong `anhvt-cr`.
- `RESPONSE_ADDRESS` trỏ tới pod gateway, `PUBLIC_KEY` lấy từ Secret
  `notebook-eg-key`.

Thêm cho FluidCR (giống `../notebook/notebook.yaml`):

- `command`: cài wheel FluidCR từ `/home/jovyan/work/dist/` (PVC
  `notebook-workspace`) rồi
  `exec tini -g -- fluidcr-launcher --debug python launch_ipykernel.py ...`.
  Không bọc `bootstrap-kernel.sh` được vì SIGUSR1 sẽ rơi vào bash.
- `FLUIDCR_NOTEBOOK=1`, `FLUIDCR_NOTEBOOK_RERUN=0`, `FLUIDCR_CHECKPOINT_DIR`,
  `FLUIDCR_REGISTRY_DIR`.
- `IPYTHONDIR=/opt/custom_kernels/ipython_config`: nạp profile do
  `stage-gpu-enforcer` ghi, tắt history sqlite.
- Các biến giới hạn CPU ở AVX2 (`GLIBC_TUNABLES`, ...), để checkpoint lấy trên
  gpu-1 restore được trên gpu-3.

## Pod gateway

Bản sao của sidecar trong [../notebook/lab](../notebook/lab), tách thành pod
riêng. Khác ở hai chỗ: receiver nghe trên `0.0.0.0:8877` thay vì `127.0.0.1`,
và lưu IP nguồn của kết nối làm IP kernel; provisioner nối tới IP đó thay vì
`127.0.0.1`.

Nó chỉ thay EG ở vai trò bên kết nối vào một kernel có sẵn:

- Không tạo pod kernel; pod kernel được tạo bằng `kubectl`.
- Chỉ phục vụ một kernel. Mọi notebook mở trong Lab đều nối vào cùng kernel
  đó, nên dùng chung namespace.
- EG thật (bản 3.2.3 gốc) từ chối connection info của kernel id đã khởi chạy
  xong ("has not been registered and will not be processed"), nên với EG gốc
  bước 4 của luồng kết nối chưa chạy được.

## Cơ chế hoạt động

### Các thành phần

| Thành phần | Ở đâu | Vai trò |
|---|---|---|
| Trình duyệt | máy người dùng | Giao diện JupyterLab. HTTP (REST) để mở notebook, tạo session; WebSocket `/api/kernels/<id>/channels` để gửi cell và nhận output đẩy về |
| JupyterLab | pod gateway, cổng 8888 | Chuyển message giữa WebSocket và ZMQ của kernel. `AttachProvisioner` (kernelspec `attached`) đọc connection info từ `/var/run/attach/kernel.json`; không tạo, không xoá pod |
| Receiver | pod gateway, cổng 8877 | Nhận connection info kernel gửi, giải mã, ghi `kernel.json` kèm IP nguồn |
| Launcher | pod kernel, `fluidcr-launcher` | Spawn kernel, giữ snapshot (memfd), park chờ lock |
| Kernel (Worker) | `launch_ipykernel.py` | Chạy code của cell; bind 5 cổng ZMQ |
| server_listener | process con của kernel | Nghe `comm_port`: `{"signum": N}` thì `kill(kernel, N)` (2 = interrupt, 0 = kiểm tra còn sống), `{"shutdown": 1}` |
| Controller | `fluidcr-ctrl` qua `kubectl exec` | Gửi SIGUSR1, gỡ lock; không nằm trong cây process bị dump |

`lab/kernel.json` là kernelspec, không phải connection info.

### Connection info và comm_port

- Connection info gồm 5 cổng ZMQ (shell, iopub, stdin, control, hb), key
  HMAC, `signature_scheme`, pid, pgid, `kernel_id`, `comm_port`. Kernel gửi
  một lần lúc khởi động, qua một kết nối TCP ngắn tới `RESPONSE_ADDRESS`, mã
  hoá bằng `PUBLIC_KEY` (RSA + AES). Đây là lần duy nhất kernel chủ động kết
  nối.
- Sau đó chiều kết nối ngược lại: kernel bind, Lab (hay EG) connect vào ZMQ
  và `comm_port` của kernel.
- `comm_port` có vì kernelspec dùng `interrupt_mode: signal`: kernel ở pod
  khác nên gateway không gửi signal trực tiếp được.

Một cell `a = 1`: trình duyệt -> WebSocket -> Lab -> ZMQ shell
(`execute_request`) -> kernel. Output đi ngược lại qua ZMQ iopub -> Lab ->
WebSocket.

### EG thật

Lab chạy với `--gateway-url` và chỉ chuyển tiếp. EG (`KubernetesProcessProxy`)
render `kernel-pod.yaml`, tạo pod kernel qua API Kubernetes, chờ connection
info tối đa `KERNEL_LAUNCH_TIMEOUT`, giữ client ZMQ và key trong bộ nhớ, xoá
pod khi shutdown hoặc cull. Pod gateway ở đây gộp Lab và phần nhận connection
info của EG, nhưng không quản lý vòng đời pod kernel.

Chưa test với EG thật: EG xử lý thế nào khi kernel park (có thể restart hoặc
xoá pod), connection info lần hai từ IP mới (bản 3.2.3 từ chối, xem trên),
cull trong lúc checkpoint.

### Các lớp trong process kernel

```
1 Python interpreter        sys.modules, threads, signal handler, env
2 Jupyter kernel layer      IPKernelApp/IPythonKernel, 5 socket ZMQ, key HMAC
3 IPython InteractiveShell  execution_count, In/Out, hook pre/post_run_cell
4 User namespace            shell.user_ns: dict tên -> object, là globals() của cell
5 CUDA / GPU                context, allocator, /dev/nvidia*, shrreg HAMi (UID pod)
6 FluidCR In-process Runtime  patch torch, weakref model/optimizer, đếm step, memfd SAVE
```

Lớp 6 không phải process: là thư viện nạp qua sitecustomize, chạy trên main
thread của kernel. Code train do interpreter chạy; lớp 6 chỉ theo dõi và lưu.

Lúc checkpoint, thông tin lấy từ đâu:

| Thông tin | Tìm qua | Dữ liệu nằm ở |
|---|---|---|
| Biến (`a`, `b`, `dataloader`, ...) | 4 | RAM |
| Model weights, optimizer state | 6 (weakref) và 4 (`model`, `optimizer`) | 5, copy GPU -> CPU khi `torch.save` |
| step, epoch, step_in_epoch | 6 | 6 |
| RNG | torch, `random`, numpy, CUDA | RAM, GPU |
| Cell đang chạy, `execution_count` | 3 | 3 |
| (không có) | 2 | Không lưu; tạo mới khi restore |

Lớp 6 tìm được cả model là biến cục bộ (ví dụ trong `main()`), không có trong
lớp 4. Model có ở cả hai lớp chỉ được ghi một lần: `torch.save` khử trùng lặp
theo storage.

### Checkpoint

1. `fluidcr-ctrl checkpoint --wait` gửi SIGUSR1 tới kernel. Handler chạy trên
   main thread giữa hai bytecode, nên train dừng ở trạng thái nhất quán.
2. Kiểm tra GPU: còn process trong container giữ GPU mà không phải con cháu
   của kernel thì kernel từ chối và chạy tiếp; không có bước nào sau đó.
3. Lưu namespace, state_dict model/optimizer và step/epoch của cell đang
   chạy, RNG, cell đang chạy, `execution_count` bằng một lần `torch.save` vào
   memfd SAVE do launcher giữ (RAM, không phải đĩa). Không đủ bộ nhớ thì từ
   chối.
4. Kill con cháu của kernel, kernel `os._exit(99)`. CUDA context đi theo
   kernel.
5. Launcher thấy mã 99: giữ memfd làm snapshot, tạo lock, chờ. `--wait` in
   "Safe to take the container checkpoint".
6. Kubelet checkpoint container `k`: CRIU dump tini, launcher và memfd. Kernel
   không có trong ảnh.

Ví dụ bước kiểm tra GPU:

| Process giữ GPU | Kết quả |
|---|---|
| `subprocess.Popen` từ cell, kể cả process cháu | Con cháu của kernel: bị kill sau khi lưu |
| `os.system("nohup python x.py &")` | Mồ côi, cha là tini: từ chối |
| `kubectl exec ... -- sh -c "python x.py &"` | Mồ côi dưới tini: từ chối |
| `kubectl exec -it ... python` đang mở | PPID 0, ngoài cây bị dump: bỏ qua |

### Restore

1. Tạo pod từ `restore-notebook.yaml`: CRIU khôi phục tini, launcher (vẫn
   park) và memfd. Pod mới có UID mới, IP mới, có thể khác node, khác GPU.
2. `fluidcr-ctrl resume --all` gỡ lock. Launcher spawn kernel mới (PID mới,
   CUDA context mới), truyền snapshot cũ (`FLUIDCR_RESUME_FD`) và một memfd
   SAVE rỗng.
3. `launch_ipykernel.py` chọn cổng, mở `comm_port`, gửi connection info tới
   receiver, fork server_listener. Lab nối lại từ đây.
4. `IPKernelApp.initialize()`: FluidCR đọc snapshot (tensor đưa lên `cuda:0`
   của GPU hiện tại), import lại module, đổ biến vào `user_ns`, khôi phục RNG
   và `execution_count`. State_dict và step/epoch của cell bị ngắt được giữ
   chờ, chưa nạp.
5. `app.start()`: kernel bắt đầu trả lời Lab, ở trạng thái idle.

Lab có thể nối ZMQ trước khi bước 4 xong; request chờ tới bước 5.

### Vì sao phải chạy lại cell

Snapshot chứa object, không chứa trạng thái thực thi của cell (vòng `for`
đang ở đâu, biến cục bộ trong frame). Kernel mới không có vòng lặp nào đang
chạy dở. Chạy lại đúng cell cũ (so khớp theo nội dung) thì FluidCR tua nhanh:

- `optimizer = AdamW(...)`: patch `Optimizer.__init__` nạp state_dict đã giữ
  vào model và optimizer vừa tạo.
- `range(epochs)` bắt đầu từ epoch đã lưu.
- `enumerate(dataloader)` bỏ các batch đã train trong epoch dở.

Với `FLUIDCR_NOTEBOOK_RERUN=1` kernel tự chạy lại cell sau bước 4, nhưng
không có request nào từ trình duyệt nên output chỉ ra log container; vì vậy
`notebook.yaml` đặt `0`.

## Chuẩn bị (một lần)

- CRIU, CRI-O, HAMi DRA và ServiceAccount `checkpoint-sa` (namespace
  `default`) như mục 1 của
  [../normal-terminal/installation-guilde.md](../normal-terminal/installation-guilde.md).
- PVC `notebook-workspace` có wheel FluidCR >= 0.3.8 trong `dist/`, tạo theo
  [../notebook/workspace-pvc.yaml](../notebook/workspace-pvc.yaml). Pod cài file
  xếp cuối theo tên.
## Các bước chạy

Chạy từ `examples/notebook-eg`. Đặt sẵn:

```bash
NS=anhvt-cr
K=k-cb2591c7-188a-449e-b26e-895bb1eb15a2
```

### 1. Dựng pod gateway

```bash
sh lab/install.sh
kubectl apply -f lab.yaml
kubectl -n $NS rollout status deploy/notebook-eg-gateway
kubectl -n $NS logs deploy/notebook-eg-gateway | grep attach
# [attach] listening on 0.0.0.0:8877
```

Phải dựng gateway trước pod kernel: launcher chỉ gửi connection info một lần
lúc khởi động, không retry.

### 2. Tạo pod kernel

```bash
kubectl create -f notebook.yaml
kubectl -n $NS wait --for=condition=Ready pod/$K --timeout=300s
kubectl -n $NS logs $K -c k | grep -E "startup|FluidCR"
# [startup] installing /home/jovyan/work/dist/fluidcr-0.3.8-py3-none-any.whl
# [FluidCR] Notebook mode enabled (pid 60).
kubectl -n $NS logs deploy/notebook-eg-gateway | grep "attach\] kernel"
# [attach] kernel cb2591c7-... pid 60 at <IP pod kernel> comm_port ...
```

### 3. Mở notebook

```
http://<node-ip>:30894/lab
```

Tạo notebook mới, chọn kernel "PyTorch GPU (Quarter — 25%)". Lab không có
token: ai vào được cổng này đều chạy được code trong kernel.

Ví dụ cell để thử (cell train nên chạy vài chục giây để kịp checkpoint giữa
chừng):

```python
import torch
a = 1
w = torch.arange(6, dtype=torch.float32, device="cuda").reshape(2, 3) * 10
g = (i for i in range(3))   # generator: không lưu được, để xem thông báo
print(a, w.device, torch.cuda.get_device_name(0))
```

### 4. Checkpoint

Trong lúc một cell đang train:

```bash
# Park: kernel lưu namespace vào bộ nhớ launcher rồi thoát
kubectl -n $NS exec $K -c k -- fluidcr-ctrl checkpoint --rank all --wait
# PID 60: checkpoint-ready
# Safe to take the container checkpoint.
```

`--wait` returns once the launcher is parked and checks that no process in `k`
still holds the GPU. If the kernel declines (another GPU process, not enough
memory for the snapshot, a failed save), it keeps running, `--wait` prints
`Do NOT take the container checkpoint` with the reason and exits 1; do not
dump. See "Declined checkpoints" in [../notebook/README.md](../notebook/README.md).
[checkpoint-pod-jupyter-notebook-eg.sh](checkpoint-pod-jupyter-notebook-eg.sh)
runs this step and the kubelet call below, and dumps only on success.

Chạy script một mình, không gọi `fluidcr-ctrl checkpoint` tay trước. Kernel đã
park thì lần gọi thứ hai không còn worker nào, in `No GPU-using workers
detected` và exit 1, script dừng trước bước curl (chưa có tar). Kiểm tra bằng
`fluidcr-ctrl status`: `workers: []`, `gpu_holders: []` và có `locks` là đã
park, an toàn để dump; chỉ cần chạy bước curl bên dưới.

Cell đang chạy in ra:

```
[FluidCR] SIGUSR1 received (while a cell was running). Saving the notebook namespace...
[FluidCR] These variables cannot be saved: g (generator). They will be missing after restore.
[FluidCR] Notebook namespace saved (508.0 MB). Kernel exiting for checkpoint; it comes back on resume.
```

Lab hiện "Kernel Restarting" và chờ kernel quay lại (tối đa 900 s); không cần
bấm gì. Đợi launcher park:

```bash
kubectl -n $NS logs $K -c k --tail=3
# [Launcher] Lock at /home/jovyan/checkpoints/58/lock. Waiting for controller...
```

Checkpoint container `k` qua kubelet của node chạy pod:

```bash
TOKEN=$(kubectl create token checkpoint-sa -n default --duration=1h)
curl -sk -XPOST -H "Authorization: Bearer $TOKEN" \
  "https://<node-ip>:10250/checkpoint/$NS/$K/k?timeout=600" -d '{}'
# {"items":["/var/lib/kubelet/checkpoints/checkpoint-k-cb2591c7-..._anhvt-cr-k-<time>.tar"]}
```

Chỉ checkpoint sau khi đã park: dump lấy lúc kernel đang giữ GPU sẽ không
restore được.

Dump xong, pod nguồn vẫn park: không có gì tự resume, notebook không chạy được
cho tới khi kernel quay lại theo một trong hai đường:

- checkpoint rồi chạy tiếp: `fluidcr-ctrl resume --all` ngay trên pod nguồn
  (bỏ qua bước 5). Launcher spawn kernel mới, nạp lại namespace từ memfd.
- migration: restore sang pod mới (bước 5) rồi resume ở đó. Không resume pod
  nguồn, nếu không hai kernel cùng báo về gateway.

Phải resume trong vòng 900 s kể từ lúc kernel thoát (`ATTACH_LAUNCH_TIMEOUT`
trong [lab/attach_kernel.py](lab/attach_kernel.py)); quá hạn thì Lab đánh dấu
kernel chết, xem "Lưu ý".

### 5. Restore

Ghi đường dẫn tar vừa in vào annotation `checkpoint-restore.crio.io/k` trong
[restore-notebook.yaml](restore-notebook.yaml), rồi:

```bash
kubectl -n $NS delete pod $K
kubectl create -f restore-notebook.yaml
kubectl -n $NS wait --for=condition=Ready pod/$K --timeout=300s
kubectl -n $NS exec $K -c k -- ls /home/jovyan/checkpoints/58/lock
```

Còn lock ngay sau khi Ready nghĩa là CRIU restore thật (launcher vẫn park);
pod tạo mới sẽ không có lock. Pod gateway giữ nguyên, không cần khởi động lại.

Sang node khác: chép tar sang cùng đường dẫn trên node đích và đổi
`nodeSelector` trong `restore-notebook.yaml` (chưa test với bộ manifest này).

### 6. Resume

```bash
kubectl -n $NS exec $K -c k -- fluidcr-ctrl resume --all
kubectl -n $NS logs deploy/notebook-eg-gateway | grep -E "attach" | tail -2
# [attach] kernel cb2591c7-... pid 112 at <IP pod mới> comm_port ...
# ... attach: connected to kernel cb2591c7-... pid 112 at <IP pod mới>
```

Sau resume kernel ở trạng thái idle, chưa chạy gì.

### 7. Chạy lại cell bị dừng

Chạy lại đúng cell đang train lúc checkpoint, không sửa nội dung. Cell in ra:

```
[FluidCR] Notebook restored: 19 variable(s).
[FluidCR] These variables could not be saved at checkpoint: g (generator). To get them back, run the cells that create them again.
[FluidCR] A cell was paused by the checkpoint (first line: 'import os'). Run it again without editing it to continue from where it stopped.
...
[FluidCR] Resuming from epoch 2 (step 26/50)
[FluidCR] Resuming dataloader -- skipping 26 batches.
```

rồi train tiếp từ vị trí đó. Biến tạo ở các cell trước (`a`, tensor CUDA,
hàm, class) vẫn còn; `g` không còn. Sửa cell trước khi chạy lại thì nó chạy
như cell mới (xem mục "Sau `fluidcr-ctrl resume`" trong
[../notebook/README.md](../notebook/README.md)).

## Dọn dẹp

```bash
kubectl -n $NS delete pod $K
kubectl delete -f lab.yaml
kubectl -n $NS delete secret notebook-eg-key
kubectl -n $NS delete configmap notebook-eg-lab
```

PVC `notebook-workspace` dùng chung với `../notebook`, không xoá ở đây. Tar
checkpoint nằm trên node ở `/var/lib/kubelet/checkpoints/`, xoá tay khi không
cần.

## Lưu ý

- Nút "Restart kernel" trong Lab, khi Lab đang nối với kernel sống, làm kernel
  thoát bình thường; launcher coi là đã xong, pod kết thúc
  (`restartPolicy: Never`). Phải tạo lại pod kernel.
- Kernel vắng quá 900 s (park chưa resume, pod bị xoá, restore chậm) thì lần
  launch của Lab thất bại và kernel trong Lab bị đánh dấu chết vĩnh viễn. Kernel
  quay lại sau đó vẫn báo về gateway (`[attach] kernel ... pid ...`) và đã nạp
  biến (`Notebook restored: N variable(s)` trong log pod `k`), nhưng Lab không
  nối lại: notebook không thấy biến, log gateway lặp `500 GET
  /api/kernels/<id>/channels ... no live kernel has reported to 0.0.0.0:8877
  yet` vài ms mỗi lần. Gỡ bằng Kernel → Restart Kernel: lúc này provisioner
  không còn kernel nên Lab không gửi `shutdown_request`, chỉ launch lại và nối
  vào kernel đang sống. Cell bị dừng vẫn chạy lại được như bước 7.
- `notebook.yaml` tạo kernel mới, không mang biến cũ; khôi phục từ tar thì
  dùng `restore-notebook.yaml`.
- Gateway khởi động lại (pod mới) thì mất connection info đã nhận; kernel chỉ
  gửi lại khi khởi động hoặc sau resume. Khi đó tạo lại pod kernel.
- Bật lại `checkpoint-backup-controller` thì phải bỏ label `component: kernel`
  khỏi pod restore, hoặc controller phải bỏ qua pod FluidCR.

## Kết quả test (2026-10-29, gpu-1, V100)

Cell chạy qua websocket của JupyterLab như trình duyệt:

- cell tạo biến chạy trên GPU;
- cell train checkpoint ở epoch 2, cell hiện đủ ba dòng thông báo;
- kubelet checkpoint -> xoá pod -> CRIU restore: Ready sau 4 s, còn lock, IP
  pod đổi từ `.241` sang `.242`;
- resume: gateway nhận kernel mới từ IP mới, Lab tự nối lại;
- chạy lại cell train: "Resuming from epoch 2 (step 26/50)", train xong;
  `a`, `b`, tensor CUDA, lambda, class còn nguyên, `g` được báo là không lưu
  được.
