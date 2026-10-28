# Pod kernel notebook chạy độc lập

`notebook.yaml` chạy pod kernel notebook của nền tảng (`z-notebook-vitu.yaml`,
pod do Enterprise Gateway tạo ở một cluster khác) trên cluster này mà không cần
Enterprise Gateway, để dùng và checkpoint kernel bằng FluidCR.

| File | Mục đích |
|---|---|
| `z-notebook-vitu.yaml` | Chỉ để tham khảo: pod gốc dump từ nền tảng. Không apply. |
| `notebook.yaml` | Pod: container kernel `k` và sidecar `lab`. |
| `workspace-pvc.yaml` | PVC `notebook-workspace`, mount vào `/home/jovyan/work`. |
| `service.yaml` | NodePort 30889 tới JupyterLab trong sidecar `lab`. |
| `lab/` | Code của sidecar: bộ nhận connection info và attach provisioner, xem [Sidecar JupyterLab](#sidecar-jupyterlab). |

## Cách pod gốc hoạt động

Pod gốc là pod kernel, không phải notebook server. Nó không có cổng HTTP hay
Service; link người dùng mở là của JupyterHub/JupyterLab:

```
trình duyệt -> JupyterHub / JupyterLab (có URL)
               -> Enterprise Gateway (EG)
                   -> pod kernel (z-notebook-vitu.yaml)
```

Trong container kernel, entrypoint của image chạy
`tini -g -- bash bootstrap-kernel.sh`, script này khởi động `launch_ipykernel.py`.
Launcher chọn 5 cổng kernel ngẫu nhiên, mã hoá connection info bằng
`PUBLIC_KEY` rồi gửi tới EG ở `RESPONSE_ADDRESS` (cổng 8877 của EG). Chỉ khi gửi
thành công nó mới fork `server_listener` (nhận signal và shutdown từ EG qua cổng
"comm") và đăng ký handler SIGUSR1 để gửi lại connection info sau khi CRIU
restore. Nếu `RESPONSE_ADDRESS` không kết nối được thì launcher crash; nếu để
trống thì bỏ qua cả hai bước trên.

Init container:

- `stage-gpu-enforcer`: ghi IPython profile vào `/opt/custom_kernels` (startup
  script giới hạn bộ nhớ GPU cho PyTorch/TensorFlow, và
  `HistoryManager.enabled = False`). Không liên quan tới EG.
- `stage-kernel-launcher`: thay `launch_ipykernel.py` bằng bản hỗ trợ migration
  (gửi lại khi nhận SIGUSR1). Chỉ có ý nghĩa khi có EG.

## notebook.yaml khác pod gốc ở đâu

Process tree của `k` giống kernel do EG khởi chạy:

```
PID 1  tini -g -- /bin/bash -o pipefail -c /usr/local/bin/bootstrap-kernel.sh
        `- bash bootstrap-kernel.sh
            `- python launch_ipykernel.py ...        (kernel)
                `- python launch_ipykernel.py ...    (server_listener)
```

Giữ nguyên: hai init container, file launcher override, `PORT_RANGE`, uid/gid
1000/100, entrypoint tini của image.

Bắt buộc phải khác:

- Image: `docker.io/vitu1/kernel-pytorch-gpu:3.2.3-cu121` ->
  `192.168.40.246:30080/anhvt/kernel-pytorch-gpu:3.2.3-cu128`,
  `curlimages/curl:8.11.1` -> `192.168.40.246:30080/anhvt/curl:8.11.1`.
- Namespace `anhvt-cr`, tên pod `notebook-gpu`, ghim vào gpu-1 (pod gốc ở
  dcn-gpu-0: CRI-O, CRIU, kernel, driver đều khác).
- `RESPONSE_ADDRESS=127.0.0.1:8877` (sidecar `lab`) thay cho IP pod EG;
  `PUBLIC_KEY` là khoá riêng, lấy từ Secret.
- GPU khai báo bằng limits HAMi (`nvidia.com/gpu: 1`, `gpumem: 6144`,
  `gpucores: 25`), webhook tự đổi thành ResourceClaim; pod gốc có claim tạo sẵn.

Thêm vào `k` (đã cân nhắc bỏ để giống bản gốc hơn, nhưng quyết định giữ):

- `command` bọc ngoài: cài wheel FluidCR từ `/home/jovyan/work/dist/` vào
  writable layer, `mkdir checkpoints logs`, rồi `exec` đúng lệnh tini gốc nên
  tini vẫn là PID 1. Hệ quả: patch FluidCR có cả trong process kernel.
- `IPYTHONDIR=/opt/custom_kernels/ipython_config`. Image và launcher đều không
  đặt biến này, nên ở pod gốc profile không được nạp, lịch sử IPython vẫn bật
  và kernel giữ `history.sqlite` mở (có thể gây lỗi sqlite lock sau restore).
  Ở đây không bị, nên lỗi đó bị che đi.
- `FLUIDCR_CHECKPOINT_DIR`, `FLUIDCR_REGISTRY_DIR`. Pod gốc không có FluidCR
  (chỉ có biến `KERNEL_FLUIDCR_PAYLOAD_IMAGE`, không có init container hay mount).
- Sáu biến giới hạn CPU ở AVX2 như `../normal-terminal/pod-gpu-v2.yaml`, để
  checkpoint lấy trên gpu-1 restore được trên gpu-3 (không có AVX-512).
- PVC `notebook-workspace` mount vào `/home/jovyan/work`. Kernel gốc không có
  volume dữ liệu nào.

Lược bỏ so với pod gốc: khoảng 30 biến `KERNEL_*` mà kernel không đọc
(`KERNEL_GATEWAY`, `KERNEL_SSH_*`, `KERNEL_VSCODE_*`, ...), requests/limits
`ephemeral-storage`, token của SA `enterprise-gateway-sa` (thay bằng SA
`default`).

`KERNEL_GPU_MEMORY` để trống như pod gốc (pod gốc đặt `KERNEL_GPU_MEM`, tên mà
enforcer không đọc). Nếu đặt, enforcer import torch và khởi tạo CUDA trong
kernel ngay cell đầu, đúng điều checkpoint phải tránh; `gpumem` của HAMi đã
giới hạn bộ nhớ.

Không dùng `exec tini -s -- sleep infinity` (như pod-gpu-v2): ở đó nó giữ
container sống khi cnlab-sshd thoát, còn ở đây kernel chính là workload, và đổi
như vậy sẽ làm process tree khác bản gốc.

Zombie: tini là PID 1 nên reap mọi process mồ côi (đã thử: `sleep` mồ côi được
gán cho PID 1 và được reap). Nó không reap được zombie còn cha sống, ví dụ
`subprocess.Popen` mà kernel không `wait()`; chúng nằm `<defunct>` dưới PID
kernel.

## Những gì sidecar không mô phỏng được

Sidecar `lab` chỉ thay EG ở vai trò bên kết nối vào kernel. Phía EG thật chưa
được test:

- EG ở pod khác, nối vào kernel qua IP pod. Restore sang pod mới thì IP đổi, EG
  phải nhận lại connection info (SIGUSR1) và kết nối lại. Sidecar dùng
  `127.0.0.1` nên không gặp chuyện đổi IP.
- EG xử lý ra sao khi kernel bị đóng băng hoặc mất kết nối (tự restart, cull,
  xoá pod) và nền tảng restore thế nào đều chưa rõ.
- Dựng lại EG chỉ có ý nghĩa nếu có image EG và template `kernel-pod.yaml` của
  nền tảng; phần xử lý restore nằm trong bản EG đã sửa của họ.

## Cách dùng

```bash
kubectl apply -f workspace-pvc.yaml
D=$(ls -d /nfs/checkpoints/anhvt-cr-notebook-workspace-*)
mkdir -p "$D/dist" && cp ../../dist/fluidcr-*.whl "$D/dist/"
sudo chown -R 1000:100 "$D"

./lab/install.sh            # Secret notebook-lab-key + ConfigMap notebook-lab
kubectl apply -f notebook.yaml
kubectl apply -f service.yaml
# http://192.168.40.246:30889/lab
# (hoặc: kubectl port-forward -n anhvt-cr pod/notebook-gpu 8888:8888)
```

JupyterLab không có token: ai truy cập được NodePort đều chạy được code trong
kernel. Service giữ nguyên khi tạo lại pod. Sửa file trong `lab/` thì chạy lại
`lab/install.sh` rồi tạo lại pod.

Không qua sidecar, có thể nối vào kernel từ gpu-1 bằng console:

```bash
IP=$(kubectl get pod notebook-gpu -n anhvt-cr -o jsonpath='{.status.podIP}')
kubectl exec -n anhvt-cr notebook-gpu -c k -- sh -c 'cat /tmp/kernel-*.json' \
  | sed "s/\"0.0.0.0\"/\"$IP\"/" > ~/notebook-kernel.json
/usr/local/bin/jupyter-console --existing ~/notebook-kernel.json
```

## Sidecar JupyterLab

JupyterLab tự nó không gắn được vào kernel đang chạy sẵn; đó là việc EG làm.
Sidecar `lab` làm việc đó ngay trong pod:

1. Bộ nhận ở `127.0.0.1:8877`: giải mã payload của launcher bằng khoá riêng
   trong Secret `notebook-lab-key` (khoá công khai tương ứng truyền cho `k` qua
   `PUBLIC_KEY`) và lưu connection info.
2. JupyterLab ở cổng 8888 với một kernelspec duy nhất dùng provisioner
   `attach`: "start kernel" là nối vào kernel trong `k` chứ không tạo kernel
   mới. Interrupt, poll đi qua cổng comm như EG.

JupyterLab và các file sqlite của nó nằm trong sidecar, ngoài container được
checkpoint.

Lưu ý khi dùng:

- Chọn kernel "Kernel in container k". Mỗi pod chỉ có một kernel, mọi notebook
  dùng chung.
- Không bấm "Shut down", "Shut Down All" hay "Restart kernel": kernel thoát,
  `k` dừng và pod kết thúc, giống pod kernel của EG. Đóng tab notebook thì
  không sao.
- Thư mục làm việc của kernel là `/home/jovyan` (WorkingDir của image), còn file
  browser hiển thị `/home/jovyan/work`. Đường dẫn tương đối ghi vào writable
  layer; dùng đường dẫn tuyệt đối hoặc `%cd ~/work` để ghi vào PVC.
- Cell đầu tiên đôi khi không hiện output (gặp khi test qua websocket thô); chạy
  lại cell.
- Sau restore, handler SIGUSR1 của launcher gửi lại connection info cho sidecar:
  `kubectl exec -n anhvt-cr notebook-gpu -c k -- sh -c 'kill -USR1 $(cat /tmp/.eg_kernel_launcher.pid)'`

## Lưu ý về checkpoint

- FluidCR checkpoint bằng cách "park" worker CUDA chạy dưới `fluidcr-launcher`.
  Kernel đã tự dùng CUDA thì giữ CUDA context và fd shrreg của HAMi, FluidCR
  không park được; chạy việc GPU thành job tách riêng, ví dụ
  `!setsid -f fluidcr-launcher python train.py > ~/logs/train.log 2>&1`.
- Khi đã cài wheel, `[FluidCR] Patches applied` cũng xuất hiện trong chính
  process kernel, không chỉ trong worker của launcher.
- Không restart kernel được nếu không tạo lại pod; tạo lại pod để có kernel
  sạch trước khi test checkpoint.

## Các lỗi đã gặp

- Image "đã có trên máy" nhưng vẫn bị pull: `docker images` và CRI-O
  (`sudo crictl images`) là hai kho riêng; kubelet dùng CRI-O.
- `kubectl apply --dry-run=server` với pod này khiến webhook HAMi tạo thật một
  ResourceClaim `anhvt-cr-notebook-gpu-k` không có owner; lần apply thật sau đó
  báo "already exists". Dùng `--dry-run=client`, hoặc xoá claim pending đó trước.
- Phần tử list YAML kết thúc bằng `:` (`--NotebookNotary.db_file=:memory:`) bị
  hiểu thành mapping; phải đặt trong dấu nháy.
