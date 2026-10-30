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

- Nút "Restart kernel" trong Lab làm kernel thoát bình thường; launcher coi là
  đã xong, pod kết thúc (`restartPolicy: Never`). Phải tạo lại pod kernel.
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
