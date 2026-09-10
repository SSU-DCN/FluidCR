# code-server workspace: checkpoint/restore

Checkpoint một job training do người dùng khởi động từ IDE trên trình duyệt,
chạy trên `gpu-1` (CRI-O 1.35, kernel 5.15, Tesla V100 qua DRA).

Bản Coder-hosted của cùng bài toán (Coder agent + VS Code Remote, hai chướng
ngại MPTCP và io_uring) nằm ở [`../coder/README.md`](../coder/README.md).

## Các file

| File | Vai trò |
| --- | --- |
| `vscode-clean.yaml` | Một container: code-server và job training chung chỗ. **Không checkpoint được** — xem bên dưới. |
| `vscode-split.yaml` | Hai container: `vscode` (IDE) và `trainer` (job). Chỉ checkpoint `trainer`. Đây là bản chạy được. |
| `restore-vscode-split.yaml` | Bản sao Pod của `vscode-split.yaml` có sẵn annotation restore. Chỉ cần điền đường dẫn file tar rồi `kubectl create`. |
| `vscode-clean-test.yaml` | `vscode-clean.yaml` với image từ registry nội bộ. |
| `vscode-vitu.yaml` | Biến thể pod kernel của Enterprise Gateway. |
| `workspace-pvc.yaml` | PVC NFS RWX `vscode-workspace`, mount ở `/home/jovyan/work`. Để riêng file để xoá pod không bao giờ xoá nhầm dữ liệu. |
| `resource-claim-template-v100.yaml` | DRA template `vscode-gpu-v100`, một V100. |
| `checkpoint-pod-vscode-server.sh` | Gọi kubelet checkpoint API cho `vscode-remote-dev/vscode` (pod một container). |

Thứ tự apply cho một setup mới:

```bash
kubectl apply -f workspace-pvc.yaml
kubectl apply -f resource-claim-template-v100.yaml
kubectl apply -f vscode-split.yaml
```

## Vì sao pod một container không checkpoint được

Kubelet checkpoint API là **per container**, và CRIU dump toàn bộ cây process
tính từ PID 1 của container đó. Để code-server chung container với job thì
code-server cũng bị dump, và nó fail:

```
Error (criu/fsnotify.c:288): fsnotify:      Can't dump that handle
Error (criu/fsnotify.c:314): fsnotify: Failed to check handle for inotify wd 0xf (dev 0x15b ino 0x28eb12e mask 0xfc6)
Error (criu/cr-dump.c:1699): Dump files (pid: 3233621) failed with -1
```

Watch đó thuộc về tiến trình node của code-server. Xem danh sách watch đang
sống bằng:

```bash
kubectl exec -n anhvt vscode-remote-dev -c vscode -- sh -c \
  'grep -l "^inotify wd:" /proc/[0-9]*/fdinfo/* 2>/dev/null | while read f; do
     pid=$(echo "$f" | cut -d/ -f3)
     echo "PID $pid $(tr "\0" " " < /proc/$pid/cmdline | cut -c1-60)"
     grep "^inotify wd:" "$f"
   done'
```

Trên pod `vscode-clean.yaml` đang chạy, lệnh này in ra 14 watch trên đúng một
fd của tiến trình node, rải trên ba device:

- `sdev:15b` — overlay rootfs của container: `~/.local/share/code-server`
  (user data, logs, extensions). Overlayfs không hỗ trợ `open_by_handle_at` nên
  CRIU không dump nổi handle, còn cơ chế dự phòng `irmap` chỉ quét một danh
  sách thư mục hệ thống cố định (`/etc`, `/var/log`, ...), không bao giờ chạm
  tới đường dẫn này. Đây chính là watch làm hỏng dump.
- `sdev:112` — PVC NFS của workspace.
- `sdev:800002` — hostPath `/opt/remote-dev` (bản cài code-server).

`files.watcherExclude` trong `settings.json` (đang có trong `vscode-clean.yaml`)
chỉ tắt watcher của *workspace*. Watcher trên user-data và extensions là vô điều
kiện, nên không setting nào của VS Code gỡ được hết. `--irmap-scan-path` cũng vô
tác dụng: đường đi của kubelet checkpoint là runc/crun -> CRIU RPC, chỉ nhận
những option có tương ứng phía RPC.

Cũng không thể chỉ kill code-server trước khi dump: `vscode-clean.yaml` chạy
`exec code-server`, tức nó là PID 1 của container, mà `restartPolicy: Never`
nên kill nó là pod rơi vào `Failed`.

## Kiến trúc tách container

`vscode-split.yaml` đẩy job sang container riêng:

- `vscode` — chỉ code-server, không giữ GPU claim, không bao giờ bị checkpoint.
  Nhờ vậy nó không cần bất kỳ workaround CRIU nào (`files.watcherExclude`,
  `UV_USE_IO_URING`).
- `trainer` — PID 1 là `tini -s -- sleep infinity`, giữ claim V100, mount cùng
  PVC workspace. Bên trong không có gì đăng ký inotify hay io_uring.

Hai container cùng mount `vscode-workspace`, nên file sửa trên IDE đúng là file
job chạy. Log của job thì **không** ở trên PVC mà ở
`/home/jovyan/logs/train.log` trên writable layer của `trainer`, nên phải đọc
qua `kubectl exec` — lý do ở mục dưới.

Ràng buộc:

- **Không** bật `shareProcessNamespace: true`. Nó gộp hai container vào chung
  một PID namespace và checkpoint per-container hết chạy.
- Claim phải nằm ở `trainer` (`resources.claims`), không phải ở `vscode`.
- Không khởi động job từ terminal IDE được nữa — hai container khác PID
  namespace. Khởi động bằng `kubectl exec`. Chi tiết ở mục *Thao tác trực tiếp
  từ giao diện code-server*.

### Vì sao checkpoint dir và log nằm ngoài PVC

`FLUIDCR_CHECKPOINT_DIR=/home/jovyan/checkpoints` và log ở
`/home/jovyan/logs/train.log`, cả hai trên writable layer của container chứ
không phải PVC (`/home/jovyan` cùng device với `/`, chỉ `/home/jovyan/work` là
NFS).

State thật không đi qua thư mục đó: worker ghi vào một **memfd** do launcher mở
và giữ mở xuyên qua lock ([`../../fluidcr/launcher.py`](../../fluidcr/launcher.py)),
nên CRIU mang nó theo trong memory image. Thư mục checkpoint chỉ chứa vài trăm
byte metadata:

```
/home/jovyan/checkpoints/74/latest.pt.meta.json   102 B
/home/jovyan/checkpoints/74/lock                    2 B
/home/jovyan/checkpoints/migration-generation      10 B
/home/jovyan/checkpoints/migration-manifest.json   18 B
```

Đổi lại được ba thứ:

- Lock trở thành pod-local, nên `fluidcr-ctrl resume --all` không còn với sang
  launcher của pod khác dùng chung PVC.
- Writable layer được gói vào `rootfs-diff.tar` của checkpoint, nên metadata đi
  theo container khi restore — kiểm bằng
  `sudo tar xOf <tar> rootfs-diff.tar | tar tv | grep home/jovyan`:

      home/jovyan/checkpoints/74/latest.pt.meta.json  102
      home/jovyan/checkpoints/74/lock                   2

- Không ghi lặt vặt qua NFS.

Cái mất: một pod dựng lại (không qua CRIU restore) sẽ mất metadata. Metadata đó
vốn không đủ để resume — trọng số nằm trong memfd — nên thực tế không mất gì.

**File log phải nằm cùng chỗ, và đây là lý do bắt buộc chứ không phải sở
thích.** CRIU ghi lại kích thước của mọi file thường mà process đang mở fd, rồi
từ chối restore nếu file đã đổi. Log trên PVC không nằm trong ảnh checkpoint,
nên chỉ cần resume job và train tiếp là file dài ra và mọi checkpoint chụp
trước đó chết theo:

```
72: Error (criu/files-reg.c:2175): File home/jovyan/work/train-split.log has bad size 69813 (expect 7035)
72: Error (criu/files.c:1221): Unable to open fd=1 id=0x2f
```

Để log ở writable layer thì nó đi trong `rootfs-diff.tar` và luôn khớp. Đã kiểm
đúng kịch bản từng làm hỏng restore: dump lúc log 7735 byte, resume nguồn cho
log lên 13374 byte, rồi restore ảnh cũ — pod lên bình thường, và log trong
container restore quay về đúng 7735 byte.

Cái mất: container `vscode` không đọc được log (writable layer không chia sẻ
giữa hai container — `ls /home/jovyan/logs` bên đó trả về
`No such file or directory`), nên phải xem log bằng `kubectl exec`.

Ngoại lệ duy nhất: nếu `memfd_create` không dùng được, launcher rơi về ghi
thẳng ra đĩa (log sẽ báo `memfd unavailable`). Khi đó file ~500 MB nằm ở
writable layer và tar checkpoint phình gấp đôi. Trên cụm này memfd vẫn chạy
(`Checkpoint held in memory (484.4 MB)`).

## Điều kiện cần ở node

Đã cấu hình sẵn trên `gpu-1`; liệt kê ra để dựng node mới cho khớp. Đừng sửa
những mục này khi chưa kiểm còn thứ gì khác trên node phụ thuộc vào chúng.

- CRI-O bật `enable_criu_support = true`.
- `/etc/criu/runc.conf` có tối thiểu:

      tcp-close
      skip-in-flight
      log-file /tmp/criu.log
      external mnt[]
      ext-mount-map auto

  `external mnt[]` và `ext-mount-map auto` xử lý các mount CDI của NVIDIA.
- Một service account `checkpoint-sa` có quyền gọi kubelet checkpoint endpoint.

## Quy trình checkpoint

Chạy ngay trên `gpu-1` (endpoint kubelet là `localhost:10250`).

### 1. Khởi động job với stdio trỏ vào file

```bash
kubectl exec -n anhvt vscode-split -c trainer -- sh -c \
  'cd /home/jovyan/work && setsid nohup fluidcr-launcher --debug python -u train.py \
     > /home/jovyan/logs/train.log 2>&1 < /dev/null &'

kubectl exec -n anhvt vscode-split -c trainer -- sh -c \
  'P=$(pgrep -f "bin/fluidcr-launcher" | head -1); ps -o pid,ppid,tty,args -p $P; ls -l /proc/$P/fd/ | sed -n 2,4p'
```

Phần bắt buộc ở đây là `> file 2>&1 < /dev/null`, không phải `setsid`. Kiểm:

```
 74   1 ? /opt/conda/bin/python3.10 /opt/conda/bin/fluidcr-launcher --debug python -u train.py
0 -> /dev/null
1 -> /home/jovyan/logs/train.log
2 -> /home/jovyan/logs/train.log
```

Dùng pattern `bin/fluidcr-launcher` cho `pgrep`: pattern `fluidcr-launcher`
trần khớp cả dòng lệnh `sh -c` của chính session exec, nên `pkill` với pattern
đó là tự giết mình (exit 143) và để lại worker mồ côi.

Chạy **không** redirect thì cây process vẫn đúng — con mồ côi tự reparent về
PID 1 ngay khi shell của exec thoát — nhưng fd thì hỏng:

```
    PID    PPID     SID TT       COMMAND
    942       1     936 ?        sleep 300
1 -> pipe:[3073702351]
2 -> pipe:[3073702352]
```

Ba hệ quả của mấy cái pipe đó, hai cái đầu đã kiểm thực tế:

1. `kubectl exec` không trả về: nó chờ pipe đóng. Lệnh trên treo cho tới khi
   process trong container bị kill.
2. Khi session exec đóng, đầu đọc pipe biến mất và lần ghi log kế tiếp ăn
   EPIPE/SIGPIPE.
3. Với CRIU, pipe chỉ có một đầu nằm trong cây dump là external pipe, phải khai
   `--external pipe[inode]` — đường kubelet không truyền tham số đó. Dùng
   `kubectl exec -it` thì còn thành external terminal. (Điểm này suy từ cơ chế
   CRIU, chưa đo.)

`setsid` và `nohup` lo một đường khác: nếu ai đó chạy với `kubectl exec -it`,
process có controlling tty và ăn SIGHUP khi tty biến mất. Rẻ nên cứ giữ.

### 2. Đưa job về trạng thái sẵn sàng snapshot

`fluidcr-ctrl checkpoint` bắn tín hiệu cho worker; worker lưu state, nhả GPU và
exit 99; launcher giữ state trong memfd rồi đợi ở lock file. Lúc này dump là
thuần CPU — đó là lý do nó nhanh và sạch.

```bash
kubectl exec -n anhvt vscode-split -c trainer -- fluidcr-ctrl checkpoint --rank all
# PID 76: checkpoint-signalled
```

Đợi launcher tới lock, và xác nhận GPU đã trống:

```bash
kubectl exec -n anhvt vscode-split -c trainer -- sh -c \
  'tail -3 /home/jovyan/logs/train.log; nvidia-smi --query-compute-apps=pid,used_memory --format=csv'
```

```
[Launcher] Worker ready for snapshot.
[Launcher] Checkpoint held in memory (484.4 MB).
[Launcher] Lock at /home/jovyan/checkpoints/74/lock. Waiting for controller...
pid, used_gpu_memory [MiB]
```

Tới đây trong container chỉ còn PID 1 (`tini`), `sleep` và launcher — không
zombie nào.

### 3. Dump container trainer

Kiểm không còn zombie nào trong container trước khi dump — zombie lọt vào ảnh
sẽ làm restore treo, xem *Những cái bẫy*:

```bash
kubectl exec -n anhvt vscode-split -c trainer -- sh -c 'ps -eo stat | grep -c "^Z"'
# 0
```

Session `kubectl exec` đang mở thì **không** cản dump: tiến trình exec chạy
trong PID namespace của container nhưng báo PPID 0, nên nằm ngoài cây CRIU dump
từ PID 1 và bị bỏ qua hoàn toàn. Đã quan sát: một dump thành công trong khi
container còn hai shell exec, và cây process sau restore không hề có chúng.

```bash
TOKEN=$(kubectl create token checkpoint-sa --duration=1h)
curl -sk -XPOST -H "Authorization: Bearer $TOKEN" \
  "https://localhost:10250/checkpoint/anhvt/vscode-split/trainer?timeout=600" -d '{}'
```

```json
{"items":["/var/lib/kubelet/checkpoints/checkpoint-vscode-split_anhvt-trainer-2026-09-10T11:30:46+09:00.tar"]}
```

Với job này mất khoảng 25 giây và ra file tar 500 MB — xấp xỉ kích thước buffer
trong RAM. CRI-O truyền `--leave-running` nên container vẫn chạy tiếp.

Kiểm kết quả trong log của chính CRIU; kubelet API gộp mọi thất bại vào cùng một
chuỗi vô nghĩa `criu failed: type DUMP errno 0`:

```bash
sudo grep -E "Dumping finished|Error \(" /tmp/criu.log | grep -v cuda_plugin
# (18.619938) Dumping finished successfully
```

Các dòng `cuda_plugin: Could not find restore thread` là nhiễu vô hại.
`/tmp/criu.log` bị ghi đè ở mỗi lần dump, còn `userdata/dump.log` của từng
container trong tar thì rỗng.

### 4. Cho job chạy tiếp

```bash
kubectl exec -n anhvt vscode-split -c trainer -- fluidcr-ctrl resume --all
```

Launcher trao lại memfd cho worker mới, chạy tiếp từ đúng step lúc bị bắn tín
hiệu:

```
[Launcher] Snapshot complete. Resuming...
[Launcher] ---- iteration 2 ----
```

## Dừng job

Job chạy detached nên không có Ctrl+C, và giết một mình launcher là không đủ:
`fluidcr/launcher.py` không đăng ký handler nào cho SIGTERM, nên nó chết mà
không truyền tín hiệu xuống worker — worker thành mồ côi dưới PID 1 và vẫn giữ
GPU (đã gặp thật: launcher chết, `python -u train.py` sống tiếp).

Nhờ `setsid` lúc khởi động, cả job nằm gọn trong một process group mà launcher
là leader, nên PGID bằng đúng PID của launcher:

```
    PID    PPID    PGID     SID TT       COMMAND
     97       1      97      97 ?        fluidcr-launcher --debug python -u train.py
    194      97      97      97 ?        python -u train.py
```

Dấu trừ trước số trong `kill` nghĩa là gửi tín hiệu cho cả group, nên một lệnh
hạ trọn cụm launcher + worker:

```bash
kubectl exec -n anhvt vscode-split -c trainer -- sh -c \
  'P=$(pgrep -f "bin/fluidcr-launcher" | head -1); kill -TERM -$P'
```

So sánh cho rõ: `kill 97` (không dấu trừ) chỉ giết launcher và bỏ lại worker
194 ôm GPU; `kill -97` quét sạch cả hai. Worker nằm cùng group là do
`subprocess.Popen` trong [`../../fluidcr/launcher.py`](../../fluidcr/launcher.py)
không truyền `start_new_session` hay `preexec_fn`, nên con thừa kế nguyên PGID
của cha — suy ra mọi process launcher đẻ ra đều dính cùng group, kể cả setup
DDP nhiều rank: vẫn một lệnh kill group là hết, không phải đi tìm từng PID.

Đó cũng là lợi ích thứ hai của `setsid`, ngoài chuyện tránh SIGHUP: nó làm
ranh giới process group trùng khít với job. Không có `setsid` thì job vẫn giết
được theo group — đã kiểm, group khi đó là group của shell exec và vẫn nhận
`kill -<pgid>` bình thường — nhưng PGID là PID của một shell đã chết, phải đọc
ra từ `ps -o pgid=` chứ không suy được từ `pgrep`, và group đó ôm luôn mọi thứ
khác từng chạy trong cùng session exec.

Không chết thì đổi `-TERM` thành `-KILL`. Kiểm lại đã sạch và GPU đã nhả:

```bash
kubectl exec -n anhvt vscode-split -c trainer -- sh -c \
  'ps -eo pid,args | grep -E "launcher|train.py" | grep -v grep; \
   nvidia-smi --query-compute-apps=pid,used_memory --format=csv'
```

Đừng dùng `pkill -f fluidcr-launcher`: pattern trần khớp cả dòng lệnh `sh -c`
của chính session exec, nên nó tự giết mình (exit 143) và vẫn để lại worker.

Dừng job là **mất state**: trọng số chỉ nằm trong memfd của launcher, không có
bản nào trên đĩa. Muốn dừng mà giữ được thì phải chạy xong bước 2 và 3 trước —
khi đó state nằm trong file tar checkpoint.

## Thao tác trực tiếp từ giao diện code-server

Tách container thì `trainer` có PID namespace riêng, nên terminal của IDE không
`ps`, `kill` hay khởi động job trong đó được. Nhưng hai container **dùng chung
network namespace**, nên phần điều khiển FluidCR vẫn làm được ngay trong IDE.
Bảng dưới là kết quả kiểm thực tế trên pod `vscode-split`:

| Thao tác | Từ terminal IDE | Cách |
| --- | --- | --- |
| Sửa code | Được | Chung PVC ở `/home/jovyan/work` |
| Xem trạng thái worker/lock | Được | `GET http://127.0.0.1:8298/status` |
| Ra lệnh checkpoint (bước 2) | Được | `POST http://127.0.0.1:8298/checkpoint` |
| Cho chạy tiếp (bước 4) | Được | `POST http://127.0.0.1:8298/resume` |
| Gọi kubelet dump (bước 3) | Được, nếu có token | `https://<node-ip>:10250/...`, cần token `checkpoint-sa` |
| Đọc log training | Không | Log ở writable layer của `trainer`, phải `kubectl exec` |
| Khởi động job mới, `ps`, `kill`, `nvidia-smi` | Không | Khác PID namespace, không có GPU |

Launcher tự mở REST API ở `0.0.0.0:8298` ([`../../fluidcr/ctrl.py`](../../fluidcr/ctrl.py)),
và vì chung network namespace nên từ container `vscode` gọi thẳng
`127.0.0.1:8298` là tới launcher bên `trainer`. Image này không có `curl`; dùng
`wget` hoặc python:

```bash
python3 -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8298/status').read().decode())"
```

```json
{"gpu_workers_alive": 1, "workers": [{"launcher_pid": 74, "worker_pid": 76, "uses_gpu": true}], ...}
```

Ra lệnh checkpoint và resume cũng qua đó:

```bash
wget -qO- --post-data='{"ranks":"all"}' --header='Content-Type: application/json' \
  http://127.0.0.1:8298/checkpoint
wget -qO- --post-data='{"ppids":[74]}' --header='Content-Type: application/json' \
  http://127.0.0.1:8298/resume
```

Endpoint kubelet cũng tới được từ trong pod — đã kiểm: `wget` tới
`https://192.168.40.246:10250/healthz` trả 401 (tức thông được, chỉ thiếu
credential), và với token của `checkpoint-sa` thì
`/checkpoint/anhvt/vscode-split/<container>` trả 404 cho container không tồn
tại, nghĩa là đã qua được authn/authz. Cái còn thiếu chỉ là làm sao có token
bên trong container.

Muốn thao tác **trọn vẹn** (bao gồm khởi động job mới) từ IDE thì cần thêm, và
mỗi thứ đều là một quyết định về bảo mật:

1. Binary `kubectl` — image không có sẵn. Copy từ node vào PVC
   (`/home/jovyan/work/bin/kubectl`) là xong, không cần mạng, không đổi image.
2. Một kubeconfig trỏ tới `https://kubernetes.default.svc`, dùng
   `tokenFile: /var/run/secrets/kubernetes.io/serviceaccount/token` để tự theo
   token xoay vòng, kèm `certificate-authority` là `ca.crt` cạnh nó.
3. RBAC: service account riêng cho pod, Role trong namespace `anhvt` với
   `pods` (get, list) và `pods/exec` (create). Lưu ý cho quyền exec vào
   `trainer` tức là trao toàn quyền trên container đó cho bất kỳ ai mở được IDE
   (pod đang để `--auth none`).
4. Nếu muốn bấm nút dump ngay trong IDE thì cần token `checkpoint-sa` bên trong
   container: hoặc cho SA của pod quyền `serviceaccounts/token` trên
   `checkpoint-sa`, hoặc đặt thẳng `serviceAccountName: checkpoint-sa` cho pod.
   Cách sau đẩy quyền checkpoint ở tầng node vào tay container IDE.

Một lựa chọn khác, không cần RBAC: cho PID 1 của `trainer` chạy một vòng lặp nhỏ
đọc lệnh từ file trên PVC thay vì `sleep infinity`. Đơn giản hơn nhưng chỉ làm
được đúng những lệnh đã định nghĩa trước.

## Những cái bẫy

- **`resume --all` chỉ an toàn khi checkpoint dir là pod-local.** Nó quét
  `<FLUIDCR_CHECKPOINT_DIR>/*/lock`; hồi thư mục này còn nằm trên PVC dùng
  chung, lệnh đó gỡ luôn lock của launcher ở pod khác. Với layout hiện tại thì
  không còn vấn đề, nhưng `vscode-clean.yaml` vẫn trỏ vào PVC — với pod đó phải
  dùng `--ppid <pid launcher>`.
- **Đừng gọi checkpoint lần hai khi lần đầu chưa xong.** CRI-O pause container
  trước khi dump, nên request thứ hai không pause được và báo lỗi gây hiểu nhầm
  `container not running`.
- **Liệt kê thư mục checkpoint cần root, và glob không giúp được.**
  `/var/lib/kubelet/checkpoints` chỉ root đọc được, nên shell không expand nổi
  `sudo ls .../checkpoint-*.tar` — glob được expand trước khi sudo chạy. Dùng
  `sudo ls -lt /var/lib/kubelet/checkpoints/`.
- **Bản cài wheel không bền.** site-packages nằm ở writable layer của container
  nên phải cài lại `/home/jovyan/work/dist/fluidcr-*.whl` lúc khởi động
  (`--no-index --no-deps --force-reinstall`). Một wheel cũ nằm lại trên PVC sẽ
  lặng lẽ mang bug cũ quay về.
- **Đừng chuyển file nào mà job đang mở fd sang PVC.** Layout hiện tại đã tránh
  được, nhưng nếu ai đó dời log về `/home/jovyan/work/` thì bẫy này quay lại:
  CRIU ghi lại size của mọi file thường mà process đang mở và từ chối restore
  khi lệch.

      72: Error (criu/files-reg.c:2175): File home/jovyan/work/train-split.log has bad size 69813 (expect 7035)
      72: Error (criu/files.c:1221): Unable to open fd=1 id=0x2f

  File trên PVC không đi trong ảnh checkpoint, nên chỉ cần resume job rồi train
  tiếp là nó dài ra và mọi checkpoint chụp trước đó thành vô dụng. Khác bẫy
  zombie ở chỗ cái này kêu to: log CRIU có `Error (` và `Restoring FAILED`. Chữa
  tạm một lần bằng cách cắt file về đúng số byte CRIU báo (đã kiểm, restore lên
  ngay sau đó):
  `cp train.log train.log.bak && truncate -s 7035 train.log`.

- **Zombie trong container làm treo restore.** Đây là lý do PID 1 của `trainer`
  là `tini -s -- sleep infinity` chứ không phải `sleep infinity` trần. Job
  detached reparent về PID 1; PID 1 không reap thì mỗi launcher/worker kết thúc
  để lại một zombie, zombie đi vào ảnh checkpoint, và restore deadlock ở bước
  đồng bộ cuối của CRIU:

      #2  __restore_wait_inprogress_tasks () at criu/cr-restore.c:182
      #4  restore_switch_stage (next_stage=4) at criu/cr-restore.c:224

  `next_stage=4` là `CR_STATE_RESTORE_SIGCHLD`, đúng giai đoạn tạo lại và thu
  hồi zombie. Triệu chứng: pod đứng `Pending`, container không bao giờ
  `Started`, cứ 2 phút kubelet timeout rồi thử lại, mỗi lần bỏ lại một tiến
  trình `criu: restore --rpc` treo. Log CRIU dừng ngay sau dòng `Restored` của
  task cuối, không có dòng `Error (` nào — nhìn log tưởng như thành công.

  Đã kiểm bằng A/B trên cùng một job: ảnh chụp lúc container có 4 zombie thì
  restore treo, ảnh chụp khi không còn zombie nào thì restore lên trong vài
  giây. Hai lần đó đổi cùng lúc hai thứ (hết zombie, và PID 1 thành `tini`),
  nhưng bằng chứng chỉ về phía zombie: chỗ treo đúng ở stage zombie, và cây
  process restore dựng được 2 trong 4 zombie rồi đứng.

## Quy trình restore

Container `trainer` quay lại từ checkpoint, còn `vscode` khởi động sạch từ
image — chỉ cần thêm một annotation vào chính manifest gốc.

### 1. Điền đường dẫn checkpoint

`restore-vscode-split.yaml` đã sẵn sàng, chỉ cần sửa đúng một dòng — annotation
mang **tên container**:

```yaml
checkpoint-restore.crio.io/trainer: /var/lib/kubelet/checkpoints/checkpoint-vscode-split_anhvt-trainer-<timestamp>.tar
```

Tìm file tar (thư mục chỉ root đọc được, glob không expand qua sudo):

```bash
sudo ls -lt /var/lib/kubelet/checkpoints/
```

File đó chỉ chứa document `Pod`; Service trong `vscode-split.yaml` không đổi và
selector `app: vscode-split` vẫn khớp, nên đừng gộp Service vào (sẽ báo
`AlreadyExists`). Spec trong hai file là bản sao của nhau — sửa
`vscode-split.yaml` thì phải sửa cả `restore-vscode-split.yaml`.

### 2. Thay pod

Pod cùng tên nên phải xoá trước; DRA claim cũng được cấp lại từ template, có
thể rơi vào GPU vật lý khác — không sao, vì trong ảnh không có state CUDA nào
(worker đã exit ở bước 2 của quy trình checkpoint).

```bash
kubectl delete pod -n anhvt vscode-split --wait=true --timeout=120s
kubectl create -f examples/vscode-server/restore-vscode-split.yaml
kubectl wait --for=condition=Ready pod/vscode-split -n anhvt --timeout=300s
```

Không có điều kiện gì về việc nguồn đã chạy tiếp hay chưa: mọi file mà job giữ
fd đều nằm trên writable layer nên đi theo ảnh. Đã kiểm bằng cách resume nguồn
cho log dài ra rồi mới restore ảnh cũ.

Restore mất vài giây. Kiểm bên trong: launcher quay lại **đúng PID cũ**, lock
còn nguyên, memfd còn nguyên:

```bash
kubectl exec -n anhvt vscode-split -c trainer -- sh -c \
  'ps -eo pid,ppid,stat,args; ls -l /home/jovyan/checkpoints/*/; tail -3 /home/jovyan/logs/train.log'
```

```
      1       0 Ss   tini -s -- sleep infinity
     58       1 S    sleep infinity
     74       1 Ssl  fluidcr-launcher --debug python -u train.py
-rw-r--r--   lock
log size: 7735
[Launcher] Lock at /home/jovyan/checkpoints/74/lock. Waiting for controller...
```

### 3. Cho chạy tiếp

```bash
kubectl exec -n anhvt vscode-split -c trainer -- fluidcr-ctrl resume --all
```

Launcher trao memfd cho worker mới; worker nạp lại state và train tiếp trên GPU
mới:

```
[Launcher] ---- iteration 2 ----
[Setup] Time before model init: 11.4442s | device=cuda:0
Epoch 0 | Step 2280 | Loss 10.8259
```

```bash
kubectl exec -n anhvt vscode-split -c trainer -- nvidia-smi --query-compute-apps=pid,used_memory --format=csv
# 445000, 2150 MiB
```

### Những thứ *không* phải lo trên node này

Hai vấn đề từng gặp ở các pod khác đều không tái hiện, vì node đã có sẵn phần
xử lý phía CRI-O — kiểm trong
`/var/lib/containers/storage/overlay-containers/<id>/userdata/checkpoint/criu-restore.conf`:

- **Device cgroup GPU.** CRI-O ghi `device-mapping.json` rồi chạy action script
  `action-script /usr/local/libexec/crio/criu-device-restorer.sh`, script này
  `mknod` lại các node thiết bị trong mount namespace của container sau restore.
  Kết quả: worker sau restore dùng GPU bình thường, không EPERM.
- **Mount CDI của NVIDIA.** `criu-restore.conf` mang sẵn `ext-mount-map` cho
  `/dev/nvidia*`, `/dev/nvidiactl`, `/dev/dri/*`.

Còn `restartCount` thì không thành vấn đề ở đây vì pod dựng lại từ đầu với tên
cũ và `restartPolicy: Never`.
