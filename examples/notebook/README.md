# Pod kernel notebook chạy độc lập

`notebook.yaml` chạy pod kernel notebook của nền tảng (`z-notebook-vitu.yaml`,
pod do Enterprise Gateway tạo ở một cluster khác) trên cluster này mà không cần
Enterprise Gateway, để dùng và checkpoint kernel bằng FluidCR ở notebook mode
(xem [Checkpoint/restore](#checkpointrestore-notebook-mode)).

| File | Mục đích |
|---|---|
| `z-notebook-vitu.yaml` | Chỉ để tham khảo: pod gốc dump từ nền tảng. Không apply. |
| `notebook.yaml` | Pod: container kernel `k` và sidecar `lab`. |
| `workspace-pvc.yaml` | PVC `notebook-workspace`, mount vào `/home/jovyan/work`. |
| `service.yaml` | NodePort 30889 tới JupyterLab trong sidecar `lab`. |
| `lab/` | Code của sidecar: bộ nhận connection info và attach provisioner, xem [Sidecar JupyterLab](#sidecar-jupyterlab). |
| `cr.sh` | `checkpoint`, `restore TAR [NODE]`, `resume` cho container `k`. |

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

Process tree của `k`:

```
PID 1  tini -g -- fluidcr-launcher --debug python launch_ipykernel.py ...
        `- fluidcr-launcher                          (giữ snapshot, chờ lock)
            `- python launch_ipykernel.py ...        (kernel = Worker)
                `- python launch_ipykernel.py ...    (server_listener)
```

Khác kernel do EG khởi chạy ở hai chỗ: không còn `bash bootstrap-kernel.sh`, và
`fluidcr-launcher` đứng giữa tini và kernel. `launch_ipykernel.py` nhận đúng
các tham số mà `bootstrap-kernel.sh` truyền.

Giữ nguyên: hai init container, file launcher override, `PORT_RANGE`, uid/gid
1000/100, tini là PID 1.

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

- `command` bọc ngoài: cài wheel FluidCR (>= 0.3.8) từ `/home/jovyan/work/dist/`
  vào writable layer, `mkdir checkpoints logs`, rồi
  `exec tini -g -- fluidcr-launcher --debug python launch_ipykernel.py ...`.
- `FLUIDCR_NOTEBOOK=1`: bật notebook mode, kernel chính là Worker của FluidCR.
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

- EG ở pod khác, nối vào kernel qua IP pod. Ở notebook mode, kernel sau resume
  là process mới: nó tự gửi connection info mới (cổng mới, cùng `KERNEL_ID`)
  lúc khởi động, không cần SIGUSR1. EG phải chấp nhận connection info mới cho
  một kernel id đã có và kết nối lại. Sidecar dùng `127.0.0.1` nên không gặp
  chuyện đổi IP.
- EG xử lý ra sao khi kernel bị đóng băng hoặc mất kết nối (tự restart, cull,
  xoá pod) và nền tảng restore thế nào đều chưa rõ.
- Dựng lại EG chỉ có ý nghĩa nếu có image EG và template `kernel-pod.yaml` của
  nền tảng; phần xử lý restore nằm trong bản EG đã sửa của họ.

## Cách dùng

```bash
kubectl apply -f workspace-pvc.yaml
D=$(ls -d /nfs/checkpoints/anhvt-cr-notebook-workspace-*)
# Wheel >= 0.3.8 (notebook mode). Pod cài file xếp cuối theo tên trong dist/.
(cd ../.. && python3 -m pip wheel . --no-deps --no-build-isolation -w /tmp/fluidcr-dist && rm -rf build)
mkdir -p "$D/dist" && cp /tmp/fluidcr-dist/fluidcr-*.whl "$D/dist/"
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
kubectl exec -n anhvt-cr notebook-gpu -c k -- sh -c 'cat $(ls -t /tmp/kernel-*.json | head -1)' \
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
- Sau checkpoint, connection file cũ vẫn trỏ tới kernel đã thoát. Provisioner chỉ
  nối vào kernel trả lời được trên cổng comm, và chờ tối đa 900 s
  (`ATTACH_LAUNCH_TIMEOUT`) cho kernel mới báo về. Trong lúc đó JupyterLab hiện
  kernel đang restart/connecting; nếu nó bỏ cuộc thì reload trang.

## Checkpoint/restore (notebook mode)

### Cách hoạt động

Mọi cell chạy trong cùng một kernel, nên biến tạo ở cell CPU dùng được ở cell
GPU. CUDA context không gỡ được khỏi một process đang sống (đã đo: sau
`cuDevicePrimaryCtxReset` process vẫn giữ `/dev/nvidia*` và fd shrreg của
HAMi, torch không dùng lại CUDA được nữa). Vì vậy checkpoint kết thúc chính
process kernel:

1. `fluidcr-ctrl checkpoint` gửi SIGUSR1 cho kernel. Kernel pickle toàn bộ
   namespace (cloudpickle qua `torch.save`; tensor CUDA được lưu thành bytes,
   không phụ thuộc loại GPU) vào memfd của `fluidcr-launcher`, giết
   `server_listener`, rồi thoát với code 99. Launcher tạo lock và chờ.
2. Kubelet checkpoint container `k`. Lúc này trong `k` chỉ còn tini và launcher,
   không process nào giữ CUDA, nên tar không gắn với driver hay loại GPU của
   node nguồn.
3. Restore (cùng node hoặc node khác), rồi `fluidcr-ctrl resume`. Launcher
   spawn kernel mới. Kernel nạp namespace, đưa mọi tensor CUDA lên GPU của nó
   rồi chờ. Người dùng chạy lại cell bị ngắt (giữ nguyên nội dung); các patch
   `range`/`enumerate` của FluidCR bỏ qua những epoch/batch đã xong và output
   hiện ngay trong cell đó.

Được lưu:

- Mọi biến pickle được trong namespace, kể cả lambda, hàm và class định nghĩa
  trong cell. Module (`import torch`, ...) được import lại theo tên.
- Model và optimizer do cell đang chạy tạo ra, kể cả biến cục bộ trong hàm
  (`main()` của `a.ipynb`): lưu state_dict như checkpoint của script và nạp vào
  các object mà lần chạy lại tạo ra, khớp theo thứ tự tạo trong cell đó.
- Số step của optimizer, RNG (torch/CUDA/Python/NumPy), vị trí epoch/batch của
  vòng train trong cell.

Không lưu được (cloudpickle không pickle được), bị bỏ qua: generator, iterator
đang chạy dở (`iter(loader)` với `num_workers > 0`), file/socket/kết nối DB đang
mở, `subprocess.Popen`, thread, `Lock`, `queue.Queue`, `multiprocessing.Pool`,
CUDA stream/event/graph, hàm hoặc model đã `torch.compile`, và mọi object chứa
những thứ đó bên trong (vd. `SummaryWriter`): cả biến bị bỏ. Lúc checkpoint cell
in `[FluidCR] These variables cannot be saved: g (generator), f (TextIOWrapper). They will be
missing after restore.`; cell đầu tiên chạy sau restore in

```
[FluidCR] These variables could not be saved at checkpoint: g (generator), f (TextIOWrapper). To get them back, run the cells that create them again.
```

Danh sách đầy đủ, kèm lý do, có trong `fluidcr.notebook.last_restore`.

Giới hạn:

- Cell bị ngắt chỉ được nối tiếp khi chạy lại với đúng nội dung cũ (so từng ký
  tự, kể cả khoảng trắng). Cell chạy đầu tiên sau restore in
  `[FluidCR] A cell was paused by the checkpoint (first line: '<dòng đầu>').
  Run it again without editing it to continue from where it stopped.`
  Sửa cell rồi chạy thì nó chạy như cell mới: vòng epoch bắt đầu lại từ 0,
  không bỏ batch nào; model/optimizer cục bộ của cell (vd. trong `main()`)
  khởi tạo mới, không nạp state đã lưu. Model/optimizer nằm trong namespace
  vẫn giữ weight đã khôi phục, chỉ có vị trí epoch/batch là mất. Trạng thái
  resume vẫn được giữ: chạy lại đúng nội dung cũ sau đó vẫn nối tiếp được.
- `notebook.yaml` đặt `FLUIDCR_NOTEBOOK_RERUN=0`. Với `1`, kernel tự chạy lại
  cell ngay khi spawn, nhưng lần chạy đó không có request nào từ trình duyệt
  đứng sau nên output chỉ nằm ở `kubectl logs -n anhvt-cr notebook-gpu -c k`
  và kernel bận, các cell khác phải chờ.
- Bỏ qua batch đã xong chỉ áp dụng cho vòng lặp qua DataLoader, như FluidCR với
  script. Vòng `for step in range(n)` thuần chạy lại từ đầu.
- Không bấm "Restart kernel": lệnh shutdown làm kernel thoát với code 0,
  launcher coi là xong việc và pod kết thúc.

### Sau `fluidcr-ctrl resume`

Với `FLUIDCR_NOTEBOOK_RERUN=0`, resume và train tiếp là hai bước tách rời. Job
chỉ chạy tiếp khi cell bị ngắt được chạy lại.

Ngay sau `kubectl -n anhvt-cr exec notebook-gpu -c k -- fluidcr-ctrl resume --all`:

- Launcher spawn kernel mới; kernel nạp namespace, tensor CUDA lên GPU hiện tại.
- Model/optimizer nằm trong namespace được khôi phục ngay. Model/optimizer cục
  bộ của cell bị ngắt (vd. trong `main()`) chờ ở dạng state_dict.
- Kernel idle: không có bước train nào chạy, GPU chỉ giữ bộ nhớ của các tensor
  trong namespace.

Khi chạy lại cell bị ngắt, giữ nguyên nội dung:

- FluidCR nạp state vào model/optimizer mà cell vừa tạo, đặt lại epoch, bỏ qua
  các batch đã xong. Job chạy tiếp từ đó, output hiện trong cell.

Trong khoảng giữa:

- Chạy cell khác được, không bị chặn. Thông báo `[FluidCR] Notebook restored
  ...` chỉ in một lần, ở cell đầu tiên được chạy. Trạng thái resume giữ nguyên
  cho tới khi cell bị ngắt được chạy lại; cell khác không dùng mất nó.
- Cell khác nên tránh đụng vào thứ cell bị ngắt dùng (gọi `opt.step()` trên
  optimizer trong namespace, sửa weight, chiếm thêm GPU memory), vì job chạy
  tiếp trên trạng thái đó.
- Không chạy lại cell bị ngắt thì job không tiếp tục; namespace vẫn dùng bình
  thường.
- Checkpoint lần nữa trước khi chạy lại cell bị ngắt: kernel đang idle nên
  snapshot không còn thông tin cell đang chạy, bản restore sau không train tiếp
  được từ chỗ cũ.

### Test từng bước

Các lệnh chạy trong thư mục này, trên node chạy pod (cần `sudo` để đọc tar).

1. Tạo pod mới (kernel sạch):

   ```bash
   kubectl delete pod notebook-gpu -n anhvt-cr --ignore-not-found
   kubectl create -f notebook.yaml
   kubectl wait -n anhvt-cr --for=condition=Ready pod/notebook-gpu --timeout=300s
   kubectl logs -n anhvt-cr notebook-gpu -c k | grep FluidCR
   # [FluidCR] Notebook mode enabled (pid ...)
   ```

2. Mở JupyterLab, chọn kernel "Kernel in container k", chạy các cell:

   ```python
   import torch
   a = 1
   w = torch.arange(6.0, device="cuda") * 10
   g = (i for i in range(3))          # cố ý không pickle được
   print(torch.cuda.get_device_name(0))
   ```

   rồi cell train (ví dụ cell trong `a.ipynb`, có `DataLoader` và vòng
   `for epoch in range(...)`). Đợi vài step.

3. Checkpoint khi cell train đang chạy:

   ```bash
   ./cr.sh checkpoint
   # PID ...: checkpoint-signalled
   # /home/jovyan/checkpoints/<pid>/lock
   # {"items":["/var/lib/kubelet/checkpoints/checkpoint-notebook-gpu_anhvt-cr-k-<time>.tar"]}
   kubectl logs -n anhvt-cr notebook-gpu -c k | grep -E 'SIGUSR1|cannot be saved|held'
   # SIGUSR1 received (while a cell was running) ...
   # These variables cannot be saved: g (generator). They will be missing after restore.
   # Checkpoint held in memory (... MB).
   ```

   JupyterLab báo "Kernel Restarting ... appears to have died": đúng như thiết
   kế, kernel đã tự thoát. Bấm Ok; Lab kết nối lại khi kernel mới được spawn
   (sau resume).

   Kiểm tra trong `k` không còn process nào giữ GPU:

   ```bash
   kubectl exec -n anhvt-cr notebook-gpu -c k -- ps -eo pid,ppid,cmd
   # chỉ còn tini (PID 1) và fluidcr-launcher
   ```

4. Restore. Giữ dấu nháy quanh đường dẫn tar (có dấu `:`):

   ```bash
   T="/var/lib/kubelet/checkpoints/checkpoint-notebook-gpu_anhvt-cr-k-<time>.tar"
   ./cr.sh restore "$T"            # cùng node trong notebook.yaml
   ./cr.sh restore "$T" <node>     # node khác, sau bước 4b
   kubectl exec -n anhvt-cr notebook-gpu -c k -- sh -c 'ls /home/jovyan/checkpoints/*/lock'
   ```

   Có file lock nghĩa là restore thật: pod khởi động mới thì đã spawn kernel và
   không có lock.

   4b. Restore sang node khác: tar là file local của node đã checkpoint. Copy
   sang cùng đường dẫn trên node đích, chủ sở hữu root, quyền 600, rồi so
   checksum:

   ```bash
   sudo cat "$T" | ssh <user>@<node-ip> "cat > /tmp/ckpt.tar"
   ssh -t <user>@<node-ip> "sudo mv /tmp/ckpt.tar $T && sudo chmod 600 $T && sudo sha256sum $T"
   sudo sha256sum "$T"
   ```

5. Resume:

   ```bash
   ./cr.sh resume
   kubectl logs -n anhvt-cr notebook-gpu -c k | grep FluidCR
   # Notebook restored: N variable(s). These variables could not be saved at checkpoint: g (generator) ...
   # Interrupted cell resumes at {'cell_steps': .., 'epoch': .., 'step_in_epoch': .., ...}
   # Notebook mode enabled (pid ...).
   ```

   Kernel không tự train tiếp; nó chờ cell được chạy lại.

6. Reload JupyterLab (hoặc chờ Lab tự kết nối lại sau "Kernel Restarting"),
   chạy lại cell train, không sửa gì. Output của cell:

   ```
   [FluidCR] Notebook restored: N variable(s).
   [FluidCR] These variables could not be saved at checkpoint: g (generator). To get them back, run the cells that create them again.
   [FluidCR] A cell was paused by the checkpoint (first line: '...'). Run it again without editing it to continue from where it stopped.
   [FluidCR] Restored model[0] (...) / Restored optimizer[0] (...)
   [FluidCR] Resuming from epoch E (step S/..)
   [FluidCR] Patching epoch range: range(5) -> range(E, 5, 1)
   [FluidCR] Resuming dataloader -- skipping S batches.
   Epoch E | Step ...
   ```

   Epoch/step đầu tiên phải nối tiếp chỗ checkpoint, không bắt đầu lại từ epoch
   0. Sau đó chạy một cell mới:

   ```python
   print(a, w, w.device, torch.cuda.get_device_name(0))
   ```

   `w` nằm trên `cuda:0` của GPU hiện tại (sau migrate là GPU của node đích).

7. Thế hệ thứ hai: trên pod vừa restore, tạo thêm biến (`c = 3`), chạy lại cell
   train, rồi lặp lại bước 3 đến 6. Biến của cả hai thế hệ (`a`, `w`, `c`) phải
   còn. Tar của lần này có `"restored": true`:

   ```bash
   sudo tar -xOf "$T" config.dump | python3 -c "import json,sys; print(json.load(sys.stdin)['restored'])"
   ```

Biến thể không qua CRIU: sau bước 3 chạy luôn `./cr.sh resume` (không restore).
Kernel được spawn lại ngay trong pod cũ, cùng đường nạp namespace.

## Các lỗi đã gặp

- Image "đã có trên máy" nhưng vẫn bị pull: `docker images` và CRI-O
  (`sudo crictl images`) là hai kho riêng; kubelet dùng CRI-O.
- `kubectl apply --dry-run=server` với pod này khiến webhook HAMi tạo thật một
  ResourceClaim `anhvt-cr-notebook-gpu-k` không có owner; lần apply thật sau đó
  báo "already exists". Dùng `--dry-run=client`, hoặc xoá claim pending đó trước.
- Phần tử list YAML kết thúc bằng `:` (`--NotebookNotary.db_file=:memory:`) bị
  hiểu thành mapping; phải đặt trong dấu nháy.
- Từ thế hệ thứ hai, biến đã khôi phục bị mất ở lần checkpoint sau: khi nạp
  namespace trong `init_kernel`, `init_code` của IPython chạy sau đó và thêm mọi
  biến đang có vào `user_ns_hidden`. Notebook mode nạp snapshot sau
  `IPKernelApp.initialize()` và không bao giờ coi biến đến từ snapshot là biến
  ẩn.
- `fluidcr-launcher` không bọc được `bash bootstrap-kernel.sh`: `fluidcr-ctrl`
  gửi SIGUSR1 cho Worker, và Worker khi đó là bash (SIGUSR1 làm bash thoát,
  kernel mồ côi chạy tiếp). Vì vậy launcher gọi thẳng `launch_ipykernel.py`.
