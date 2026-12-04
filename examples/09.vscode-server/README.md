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
| `vscode-split-restore.yaml` | Bản sao Pod của `vscode-split.yaml` có sẵn annotation restore. Chỉ cần điền đường dẫn file tar rồi `kubectl create`. |
| `vscode-vitu.yaml` | Biến thể pod kernel của Enterprise Gateway. |
| `workspace-pvc.yaml` | PVC NFS RWX `vscode-workspace`, mount ở `/home/jovyan/work`. Để riêng file để xoá pod không bao giờ xoá nhầm dữ liệu. |
| `resource-claim-template-v100.yaml` | DRA template `vscode-gpu-v100`, một V100. |
| `checkpoint-pod-vscode-server.sh` | Gọi kubelet checkpoint API cho `vscode-remote-dev/vscode` (pod một container). |
| `rbac-exec.yaml` | ServiceAccount `vscode-exec` + Role cho `pods/exec`, kèm ClusterRole cho `nodes/checkpoint`. Bắt buộc cho các nút điều khiển trên panel. |
| `ui/` | Năm nút Start/View logs/Checkpoint/Resume/Stop gắn vào panel của code-server, kèm extension chạy lệnh. Xem *Nút điều khiển trên panel*. |
| `api/` | Hai endpoint HTTP `POST /api/v1/checkpoint` và `POST /api/v1/restore`, cùng luồng với nút trên panel nhưng gọi được từ ngoài IDE. Xem [`api/README.md`](api/README.md). |

Thứ tự apply cho một setup mới:

```bash
kubectl apply -f workspace-pvc.yaml
kubectl apply -f resource-claim-template-v100.yaml
kubectl apply -f rbac-exec.yaml
kubectl apply -f vscode-split.yaml
```

`vscode-split.yaml` chạy `serviceAccountName: vscode-exec`, nên `rbac-exec.yaml`
phải apply trước, nếu không pod không lên.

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

Chạy ngay trên `gpu-1` (endpoint kubelet là `localhost:10250`). Bốn bước dưới
đây cũng chính là thứ các nút Start/Checkpoint/Resume làm thay, xem *Nút điều
khiển trên panel*; mục này giữ bản gõ tay vì nó là chỗ giải thích vì sao từng
bước phải như vậy.

### 1. Khởi động job với stdio trỏ vào file

```bash
kubectl exec -n anhvt vscode-split -c trainer -- sh -c \
  'cd /home/jovyan/work && setsid nohup fluidcr-launcher --debug python -u train.py \
     > /home/jovyan/logs/train.log 2>&1 < /dev/null &'

kubectl exec -n anhvt vscode-split -c trainer -- sh -c \
  'P=$(pgrep -f "[b]in/fluidcr-launcher" | head -1); ps -o pid,ppid,tty,args -p $P; ls -l /proc/$P/fd/ | sed -n 2,4p'
```

Phần bắt buộc ở đây là `> file 2>&1 < /dev/null`, không phải `setsid`. Kiểm:

```
 74   1 ? /opt/conda/bin/python3.10 /opt/conda/bin/fluidcr-launcher --debug python -u train.py
0 -> /dev/null
1 -> /home/jovyan/logs/train.log
2 -> /home/jovyan/logs/train.log
```

Pattern cho `pgrep` phải viết là `[b]in/fluidcr-launcher`, không phải
`bin/fluidcr-launcher`. Lý do: `kubectl exec -- sh -c '...'` tạo ra một tiến
trình `sh` mang **nguyên chuỗi pattern** trên dòng lệnh của nó, nên `pgrep -f`
khớp trúng chính nó. Đo trên pod sạch, không có launcher nào chạy:

```
$ pgrep -af "bin/fluidcr-launcher"
59 sh -c ... pgrep -af "bin/fluidcr-launcher" ...
```

Ngoặc vuông là một ERE khớp đúng chữ `b`, nên `[b]in/...` vẫn khớp tiến trình
launcher thật, còn dòng lệnh của `sh` chứa `[b]in/...` thì không tự khớp. Kiểm
lại với cùng pod: `pgrep -f "[b]in/fluidcr-launcher"` không in gì, exit 1.

Thêm `bin/` vào pattern trần chỉ chữa được nửa vấn đề: nó loại `pkill` khỏi
việc khớp tiến trình `pkill` khác, nhưng không loại được `sh` của session exec.
Lệnh `| head -1` che lỗi này khá lâu vì launcher thường khởi động trước nên có
PID nhỏ hơn con `sh` vừa sinh — đúng cho tới lần PID quay vòng hoặc pod vừa
dựng lại.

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
   `--external pipe[inode]` — đường kubelet không truyền tham số đó. (Nửa pipe
   suy từ cơ chế CRIU, chưa đo.) Nửa tty thì đã đo: chạy job từ một phiên exec
   có tty mà để tiến trình nào đó giữ lại fd trỏ vào pts thì dump chết với
   `dangling tty ... on peer fd 1`, xem *Quy trình checkpoint / bước 3*.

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

Nhưng điều đó chỉ đúng cho **chính** tiến trình exec. Nếu một tiến trình *nằm
trong* cây dump giữ fd trỏ vào pts của phiên exec thì dump chết, vì session
leader của pts đó không được dump cùng:

```
Error (criu/tty.c:1830): tty: Found dangling tty with sid 77 pgid 77 (pts) on peer fd 1.
Error (criu/cr-dump.c:2128): Dumping FAILED.
```

Đã gặp thật, và nguyên nhân là một shell trung gian lúc khởi động job — chi
tiết ở *Nút điều khiển trên panel*. Quy tắc rút ra: mở bao nhiêu phiên exec
cũng được, miễn là không tiến trình nào của job thừa kế fd của chúng.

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
  'for P in $(pgrep -f "[b]in/fluidcr-launcher"); do kill -TERM -"$P"; done'
```

Vòng lặp thay cho `| head -1` vì `pgrep` có thể trả về nhiều launcher (bấm Start
hai lần, hoặc chạy tay thêm một job). `head -1` khi đó giết đúng một cái và để
job còn lại ôm GPU trong khi mọi thứ trông như đã dừng. Không có launcher nào
thì vòng lặp không chạy lần nào, khỏi cần chặn `$P` rỗng.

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
Đổi sang `pkill -f "[b]in/fluidcr-launcher"` thì hết tự khớp, nhưng `pkill` gửi
tín hiệu cho từng tiến trình chứ không cho process group, nên vẫn bỏ sót worker.
Phải là `kill -TERM -<pgid>`.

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
| Gọi kubelet dump (bước 3) | Được | `https://<node-ip>:10250/...` với token SA của chính pod, xem bên dưới |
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
tại, nghĩa là đã qua được authn/authz.

**Chuyện token đã giải xong, và không cần `checkpoint-sa`.** Kubelet xác thực
bằng TokenReview rồi phân quyền bằng SubjectAccessReview, tức vẫn là RBAC bình
thường — nên token SA mà pod đang mount sẵn ở
`/var/run/secrets/kubernetes.io/serviceaccount/token` dùng được luôn, chỉ cần
`vscode-exec` có quyền `create` trên `nodes/checkpoint`. ClusterRole và
ClusterRoleBinding cho việc đó nằm trong `rbac-exec.yaml`. Chưa apply thì
kubelet trả:

```
403 Forbidden (user=system:serviceaccount:anhvt:vscode-exec, verb=create, resource=nodes, subresource(s)=[checkpoint])
```

Hai cách từng cân nhắc và **không** dùng: cấp cho SA của pod quyền
`serviceaccounts/token` trên `checkpoint-sa` ở namespace `default`, hoặc đặt
thẳng `serviceAccountName: checkpoint-sa` cho pod. Cách đầu thêm một SA ở
namespace mà pod này không có việc gì khác; cách sau đẩy trọn quyền checkpoint
tầng node vào tay container IDE. Cách đang dùng giữ quyền đúng ở một SA, và
thu hồi được bằng cách xoá một ClusterRoleBinding.

Địa chỉ kubelet lấy từ `status.hostIP` của chính pod chứ không hardcode:
`localhost:10250` chỉ là kubelet khi người gọi đứng trên node, còn
`checkpoint-pod-vscode-server.sh` thì đúng là chạy trên node.

Khởi động job mới từ IDE thì phải `kubectl exec`, và ba thứ nó cần nay đã có
trong `vscode-split.yaml`:

1. Binary `kubectl` — init container `provision-kubectl` tải về
   `/opt/remote-dev/bin/kubectl` trên hostPath, một lần cho mỗi node.
2. Kubeconfig — **không cần**. Đã kiểm: `kubectl` hiện đại tự nhận in-cluster
   config từ `KUBERNETES_SERVICE_HOST` cộng token ở
   `/var/run/secrets/kubernetes.io/serviceaccount/`, không cần file kubeconfig
   nào cả.
3. RBAC — `rbac-exec.yaml`, xem cảnh báo bảo mật ở mục dưới.

Một lựa chọn khác, không cần RBAC: cho PID 1 của `trainer` chạy một vòng lặp nhỏ
đọc lệnh từ file trên PVC thay vì `sleep infinity`. Đơn giản hơn nhưng chỉ làm
được đúng những lệnh đã định nghĩa trước, và vẫn không giải quyết được chuyện
đọc log vì log nằm trên writable layer của `trainer`.

## Nút điều khiển trên panel

`ui/` thêm năm nút vào thanh tab của panel code-server, ngay bên phải tab PORTS:

| Nút | Làm gì | Đường đi |
| --- | --- | --- |
| CNLab bash | Đưa terminal `CNLab bash` ra trước và focus vào prompt. `python <file>.py` gõ ở đây chạy detached qua launcher; lệnh khác chạy như shell thường trong `trainer` | phiên shell |
| View logs | Stream `tail -n 200 -F /home/jovyan/logs/train.log` từ `trainer` | `kubectl exec` riêng |
| Checkpoint training | Hỏi xác nhận, pause job, đợi job dừng hẳn, rồi gọi kubelet dump container `trainer` | `kubectl exec` + POST kubelet |
| Resume training | Gỡ lock để job chạy tiếp | phiên shell |
| Stop training | Hỏi xác nhận, rồi `kill -TERM -<pgid>` cho **mọi** launcher đang chạy | phiên shell |

Cột cuối là đường đi của lệnh, và nó không đồng nhất vì chi phí không giống
nhau. Một `kubectl exec` tốn 120–140ms; cùng lệnh đó gửi vào phiên shell đang
mở tốn 3–8ms. Start và Stop mỗi nút vốn là hai `exec` (`pgrep` rồi làm việc),
tức ~260ms cho hai lệnh chỉ fork và gửi tín hiệu — đáng chuyển. Checkpoint thì
ngược lại: mỗi lời gọi `fluidcr-ctrl` tốn ~2,2 giây chỉ để khởi động Python,
sau đó CRIU chạy hàng chục giây, nên 130ms là nhiễu; đổi lại nó **cần**
`execFile` vì phải parse JSON (pty trộn stderr vào stdout) và vì cần timeout
riêng cho từng lệnh, thứ phiên shell không có. View logs thì không chọn được:
`tail -F` không bao giờ kết thúc nên sẽ chiếm phiên vĩnh viễn, và nó ghi ra một
terminal khác.

Lệnh được gõ tại prompt trong terminal `CNLab bash`, không phải trong hộp nhập:

```
jovyan@vscode-split:~/work$ python train.py
```

Hai cách còn lại đều tệ hơn. `showInputBox` của VS Code luôn mở giữa trên cùng
như Command Palette, không có API đổi vị trí, và xa chỗ người dùng đang nhìn.
Một ô `<input>` tự dựng trong thanh title panel thì đặt được đúng chỗ nhưng cao
22px và hẹp, đọc một dòng lệnh dài trong đó rất khó. Prompt trong terminal rộng
bằng cả panel và đúng cỡ chữ terminal.

Giá phải trả là một line editor nhỏ trong `Pseudoterminal`: `handleInput` nhận
ký tự thô nên phải tự xử lý echo, Backspace (`\b \b`), Ctrl+C, con trỏ chạy
trong dòng, Home/End/Delete, nhảy theo từ, và lịch sử lệnh. Lịch sử là danh sách dòng đã gõ ở prompt, lưu
trong `globalState` của extension nên sống qua mỗi lần reload cửa sổ, giới hạn
200 dòng vì đây là store đọc/ghi nguyên khối chứ không phải file. Lặp lại đúng
dòng vừa gõ thì không ghi thêm, như `ignoredups` của bash.

Đi trong lịch sử giữ lại dòng đang gõ dở: mũi tên lên cất nó sang một bên, mũi
tên xuống quá mục mới nhất trả lại đúng dòng đó, giống readline. Prompt không
điền sẵn lệnh cũ — mở ra là dòng trắng, và lệnh cũ nằm ở mũi tên lên.

Phím nào làm gì thì tra bảng `bind -p` của readline: một prompt nhận là hành
xử như shell thì đo bằng đúng bảng đó, và lấy luôn chuỗi escape từ đó là cách
để Home vẫn là Home trên terminal gửi `\e[1~`. Bảng `KEYS` trong extension là
tập con của nó — trái/phải, lên/xuống, Home, End, Delete, Ctrl+←/→ — mỗi phím
kèm mọi dạng terminal có thể gửi: CSI thường, SS3 khi application cursor mode
còn bật, và dạng có tham số modifier. Xếp dài trước ngắn để một chuỗi ngắn
không cướp mất chuỗi dài bắt đầu bằng nó. Chuỗi không có trong bảng bị bỏ cả
cụm chứ không in ra màn hình.

Nhảy theo từ cắt ở dấu cách, tức `shell-backward-word` chứ không phải
`backward-word` (readline mặc định cắt ở ranh giới chữ-số): ở prompt shell thứ
đáng dừng là đường dẫn và cờ, dừng giữa `--batch-size` hay `/home/jovyan`
không giúp được ai. Ctrl+D chỉ giữ nửa `delete-char`; nửa kia là kết thúc shell
khi dòng trống, mà ở đây không có shell nào để kết thúc.

Con trỏ có vị trí riêng trong buffer, và mỗi lần gõ là vẽ lại toàn bộ khối
prompt chứ không vá tại chỗ. Lý do là dòng dài hơn bề rộng terminal sẽ xuống
hàng: một ký tự chèn ở giữa đẩy phần còn lại qua ranh giới hàng, tính xem ô nào
đổi là viết lại lần thứ hai chính cái terminal, mà ở đây không có gì để tiết
kiệm — đây là emitter cục bộ chứ không phải đường truyền đi đâu xa.

Vẽ lại đúng thì cần ba thứ. Xoá phải xoá cả khối: `\x1b[nA` lên lại hàng đầu
rồi `\x1b[0J` xoá tới cuối màn hình, vì `\x1b[2K` chỉ xoá được một hàng và dòng
đã cuộn sẽ để lại rác. Phải nhớ con trỏ đang ở hàng thứ mấy trong khối
(`promptRow`) để biết lên bao nhiêu hàng. Và vị trí con trỏ sau khi vẽ không
phải `end / width`: viết vào ô cuối của một hàng thì terminal giữ con trỏ ở mép
phải chứ chưa xuống hàng, chỉ xuống khi có ký tự tiếp theo.

Tab chỉ hoàn thiện khi con trỏ đang ở cuối dòng: nó làm việc trên từ cuối cùng,
nên ở giữa dòng nó sẽ không làm cái mà người gõ tưởng.

Gọi từ Command Palette cũng mở đúng prompt đó. Truyền sẵn lệnh (từ palette hoặc
body của bridge) thì chạy thẳng, bỏ qua prompt.

Với lệnh training, prompt chỉ nhận phần lệnh người dùng; phần bọc quanh là cố
định và không hiện ra:

```sh
cd /home/jovyan/work && mkdir -p /home/jovyan/logs && \
rm -f /home/jovyan/logs/train.log && \
{ setsid nohup fluidcr-launcher --debug python -u train.py \
    >> /home/jovyan/logs/train.log 2>&1 < /dev/null & }
```

**Cặp ngoặc nhọn là bắt buộc, và đây là cái giá phải trả để hiểu ra.** Không có
nó thì `&` bám vào **toàn bộ** chuỗi `&&`, nên `cd`, `mkdir`, `rm` cũng bị đẩy
xuống nền trong một shell trung gian, và shell đó ở lại làm cha của launcher
với nguyên fd nó được sinh ra cùng — vì redirection chỉ áp cho lệnh cuối. Khi
Start còn chạy qua `kubectl exec sh -c`, fd đó là pipe và CRIU không phàn nàn.
Lúc Start chuyển sang phiên shell (có pty), fd đó thành pts, và shell trung
gian thì đã reparent về `tini` nên **nằm trong cây bị dump**, còn session leader
của pts là tiến trình exec `PPID 0` nằm ngoài. Checkpoint chết ngay:

```
Error (criu/tty.c:1830): tty: Found dangling tty with sid 77 pgid 77 (pts) on peer fd 1.
```

Đo trong container lúc đang hỏng:

```
PID 77  PPID 0  fd1=/dev/pts/1  bash --norc --noprofile    <- phiên shell
PID 90  PPID 1  fd1=/dev/pts/1  bash --norc --noprofile    <- shell trung gian
PID 93  PPID 90                 fluidcr-launcher ...
```

Đưa riêng lệnh launcher xuống nền thì redirection áp đúng vào tiến trình duy
nhất còn sống, và không còn shell trung gian: đã kiểm lại bằng cách chạy cả hai
dạng qua một phiên pty thật với `sleep` đóng vai launcher — dạng cũ đẻ thêm một
`bash PPID 1` giữ pts, dạng mới không đẻ gì và `sleep` có `PPID 1`. Được thêm
một thứ không cố ý: `cd`/`mkdir`/`rm` giờ chạy đồng bộ nên workdir sai báo lỗi
ngay, thay vì biến mất vào exit status của một job nền.

`-u` được chèn tự động khi lệnh bắt đầu bằng `python`/`python3` và chưa có sẵn:
stdout bị redirect vào file nên không có `-u` là Python đệm theo block và log
trống hàng phút.

Log của lần chạy trước bị xoá, không nối tiếp. Log chỉ có nghĩa khi đọc cùng
một lần chạy, và giữ lại thì `tail -n 200` toàn hiện đuôi của job cũ. Không mất
gì đáng kể: checkpoint mang bản sao log của chính nó trong `rootfs-diff.tar`.
Xoá ở đây an toàn vì Start đã từ chối chạy khi còn launcher sống, nên không
tiến trình nào đang giữ fd trên file đó. Đây cũng là lý do luồng log dùng
`tail -F` chứ không phải `-f`: `-F` bám lại file mới sau khi bị xoá.

Start từ chối chạy khi đã có launcher sống, vì hai launcher sẽ tranh cùng một
V100 và ghi xen kẽ vào cùng một file log.

Stop hỏi xác nhận bằng một hộp thoại modal, và chỉ hỏi khi thật sự có job để
dừng — không có job thì báo thẳng ở terminal. Hộp thoại nói rõ cái mất: trọng số
chỉ nằm trong memfd của launcher, không có bản nào trên đĩa, nên muốn giữ thì
phải checkpoint trước. Tắt bằng setting `fluidcr.confirmStop`. Bấm rồi đổi ý
thì terminal không in gì cả — prompt quay lại là đủ nói.

### Checkpoint và Resume

Checkpoint làm đúng ba bước của *Quy trình checkpoint*, chỉ bỏ phần gõ tay:

1. Từ chối nếu không có launcher nào chạy, rồi hỏi xác nhận — hộp thoại nói rõ
   job sẽ bị dừng và **ở nguyên trạng thái dừng** cho tới khi bấm Resume.
2. `fluidcr-ctrl checkpoint --rank all` trong `trainer`.
3. Đợi job dừng hẳn, rồi `POST https://<hostIP>:10250/checkpoint/<ns>/<pod>/<container>?timeout=600`.

Bước 2 và bước 3 phải tách nhau, vì **`--rank all` không đợi**. Nhánh
`checkpoint_ranks` trong [`../../fluidcr/ctrl.py`](../../fluidcr/ctrl.py) chỉ
bump generation, ghi manifest, gửi SIGUSR1 rồi trả về; status nó in ra là
`checkpoint-signalled`, nghĩa là *đã gửi tín hiệu*, không phải *đã dừng*. Chỉ
nhánh `--pid` mới chờ lock và mới in `checkpoint-ready`. Dump ngay lúc đó là
chụp một process còn đang giữa step và còn ôm VRAM.

Nên extension tự đợi, bằng cách poll `fluidcr-ctrl status` tới khi
`gpu_workers_alive == 0` **và** `locks` không rỗng — đúng điều kiện mà docstring
của `status_snapshot` gọi là thời điểm duy nhất an toàn để dump. Không đối
chiếu theo PID: tín hiệu vừa tới một worker đang sống và đang giữ GPU, nên chỉ
worker đó rời đi mới kéo được con số về 0. Nhịp poll là 2 giây vì mỗi lần gọi
`fluidcr-ctrl status` tốn ~2,1 giây, gần như toàn bộ là khởi động Python. Hai
trường `own_lock` và `own_lock_age_seconds` không dùng được ở đây: pod đơn
không đặt `FLUIDCR_CHECKPOINT_PATH` nên `checkpoint_dir` rỗng và cả hai luôn
null; phải đọc `locks`.

Dump xong job **vẫn nằm im**, kể cả khi dump lỗi. Thả nó ra là nó chạy tiếp và
lệch khỏi trạng thái mà file tar vừa chụp, còn nếu muốn thử dump lại thì đúng
trạng thái đó là thứ cần giữ.

Resume hỏi ngược lại: có lock nào không, trước khi chạy bất cứ thứ gì.
`fluidcr-ctrl resume --all` tốn ~2,2 giây Python và luôn exit 0 — kể cả khi
chẳng gỡ được gì, vì `resume_all_pending` bao giờ cũng xoá thêm migration
manifest và báo cáo nó như một mục. Tin vào exit code là báo "training resumed"
cho một lần bấm không làm gì cả, đã gặp đúng như vậy. Kiểm lock là một lệnh
shell, 7ms, nên khi không có gì để resume thì nút trả lời tức thì và container
không bị đụng tới. Terminal chỉ in một trong hai câu:

```
training resumed, lock released
nothing to resume: no job is paused
```

Lệnh kiểm là vòng `for` với `[ -e ]` chứ không phải `ls`: phiên shell chạy trên
pty nên `ls` tự xếp cột và đệm khoảng trắng. Thư mục lấy từ
`${FLUIDCR_CHECKPOINT_DIR:-/checkpoint}` đọc trong container, đúng biến mà
`ctrl.py` đọc, nên hai bên không thể bất đồng về chỗ để lock. Cả `lock` lẫn
`pause-lock` đều được tìm, vì `resume --all` gỡ cả hai.

### Hai nhánh ở prompt

Một dòng là lệnh training khi token đầu khớp `^python[0-9.]*$` **và** có tham số
kết thúc `.py`. Cần cả hai vế: chỉ xét tên interpreter thì `python --version` và
`python -c ...` cũng bị đẩy vào launcher.

Mọi dòng còn lại chạy như shell thường trong `trainer`, in kết quả ngay tại
terminal `CNLab bash`, không đụng tới launcher và không xoá log.

```
~/work$ python train.py     → bọc launcher, chạy nền, xem bằng View logs
~/work$ ll / pwd / nvidia-smi → chạy ngay tại chỗ, có màu, có tty
```

`torchrun`, `deepspeed`, `accelerate`, `bash *.sh` cũng train nhưng không khớp
luật, nên chúng đi nhánh shell kèm một dòng nhắc — chạy ở đó thì không có
checkpoint và job chết khi lệnh kết thúc.

**Nhánh shell là một session, không phải mỗi lệnh một `kubectl exec`.** Mỗi
`exec` tốn ~145ms (55ms khởi động kubectl, còn lại là API server → kubelet →
CRI-O), trả giá đó cho từng lệnh thì gõ gì cũng thấy khựng. Extension mở đúng
một `bash` lúc gõ lệnh shell đầu tiên rồi giữ nguyên; lệnh sau chỉ là vài byte
ghi vào pty, còn 5–7ms. Kèm theo đó `cd` và biến môi trường nhớ được giữa các
lệnh, đúng như shell thật.

Phiên đó phục vụ luôn Tab completion và ba nút Start/Stop/Resume, theo bảng ở
đầu mục. Việc chia không dựa vào "nút hay không phải nút" mà dựa vào lệnh bên
trong: lệnh chỉ fork và gửi tín hiệu thì 130ms tiết kiệm được là toàn bộ chi
phí, còn lệnh gọi `fluidcr-ctrl` mất ~2,2 giây khởi động Python thì 130ms chỉ
là 6%, không đáng đánh đổi hai thứ mà phiên không có: stdout tách khỏi stderr
(pty trộn chung, JSON parse là chết) và timeout riêng cho từng lệnh (phiên treo
một lệnh là treo tất cả).

Chuyện tranh chấp giữa nút và người gõ thì không phải vấn đề — cùng một người
làm cả hai việc — nhưng mỗi lệnh gửi vào phiên vẫn phải phân biệt được "chạy
xong, không in gì" với "phiên không nhận lệnh". Trả về chuỗi rỗng cho cả hai là
cách một nút đi tới chỗ báo cáo việc nó chưa từng làm.

Bốn chi tiết làm cho nó chạy được:

- **pty qua `script -qec`.** `kubectl exec -t` từ chối cấp tty khi stdin của nó
  không phải tty, mà ở đây stdin là pipe từ Node. `script` chèn một pty vào
  giữa. Có tty mới có màu và mới chạy được `top`/`vim`. Kích thước lấy từ
  `setDimensions` rồi gửi kèm `stty rows/cols` trước mỗi lệnh.
- **`--norc`.** Shell tương tác sẽ đọc `~/.bashrc`, mà dòng cuối file là
  `eval "$(conda shell.bash hook)"` — 15 giây trong image này, trả giá mỗi lệnh
  và nhìn y hệt treo. Alias được lấy riêng bằng `sed` từ `~/.bashrc` và
  `~/.bash_aliases` rồi `shopt -s expand_aliases`, nên `ll` vẫn chạy với chi phí
  gần bằng không.
- **`set +o emacs; set +o vi`.** Readline hiểu byte đánh dấu (SOH) là phím
  Ctrl+A của chính nó và băm nát dòng lệnh, lại còn bọc mỗi lệnh trong escape
  bracketed-paste.
- **Dấu hiệu kết thúc lệnh.** `PS1` được đặt thành
  `$'\001'$?$'\002'\u$'\002'\w$'\001'`, nên hết mỗi
  lệnh là luồng output mang theo mã thoát của nó, kèm user và thư mục mà lệnh sau
  sẽ chạy trong đó; extension cắt dấu đó ra rồi vẽ lại prompt với đường dẫn mới.
  Mã thoát khác 0 không in ra, như shell không in: lệnh hỏng đã tự nói bằng lời
  của nó rồi, thêm một dòng dưới mỗi lần hỏng chỉ là nhiễu đè lên đúng cái thông
  báo cần đọc. Dấu hiệu vẫn mang mã đó vì các lệnh chạy ngầm cần đọc. SOH mở/đóng, STX ngăn giữa các trường. Các byte
  điều khiển viết bằng ANSI-C quoting để không byte nào đi vào input; riêng `\u`
  và `\w` phải nằm ngoài `$'...'` vì ANSI-C quoting sẽ nuốt dấu `\` của `\u`
  thành escape unicode.

- **Echo bật đúng lúc lệnh chạy.** Trong lúc dòng lệnh được ghi vào phiên thì
  echo phải tắt, vì line editor phía editor đã vẽ dòng đó rồi, để container dội
  lại là nhân đôi. Nhưng lúc lệnh chạy thì phải bật, nếu không `python`, `read`
  hay `less` khi gõ `/` đều thành gõ mù. `PS0` (nở ra sau khi đọc xong lệnh,
  trước khi chạy) bật echo, `PROMPT_COMMAND` (sau khi lệnh xong) tắt lại — đúng
  hai mép cần. Không thể đặt hai việc này ngay trên dòng lệnh: tiền tố thì chạy
  trước lệnh nhưng không phục hồi được gì sau đó, còn hậu tố thì vẫn nằm trong
  buffer của tty lúc lệnh bắt đầu đọc, nên `python` sẽ ăn luôn nó làm dòng
  đầu tiên. `PROMPT_COMMAND` phải bưng `$?` qua tay, vì `PS1` đọc nó ngay sau đó
  và đó mới là mã thoát terminal in ra.

Lệnh của người dùng đi như một argv riêng, chạy bằng `eval "$1"`, nên không phải
lo tầng quoting nào. Riêng lệnh chạy ngầm (Tab, các nút) vẫn gửi kèm `stty -echo`
để hủy `PS0` cho riêng lần đó: thứ người dùng gõ trong lúc chúng bay không
thuộc về output bị bắt lại.

Giá phải trả: một `bash` gắn pty sống trong `trainer` cho tới khi đóng terminal
`FluidCR`. Đã kiểm: checkpoint và restore vẫn chạy bình thường khi nó đang mở.

### Hai terminal

Cả hai đều là `Pseudoterminal` do extension tự ghi vào, không phải terminal
shell. Terminal shell sẽ echo lại dòng `kubectl exec ...` và in prompt trước khi
log chảy ra, mà luồng log thì nên chỉ có log.

| Terminal | Nội dung |
| --- | --- |
| `CNLab bash` | Prompt nhập lệnh, lệnh đầy đủ đã bọc, output của lệnh shell, PID bị bắn tín hiệu, lý do từ chối chạy |
| `CNLab logs` | chỉ nội dung log |

Prompt hành xử như shell ở bốn chỗ hay bị hụt: Tab hoàn thiện đường dẫn, Enter
trên dòng trống cho dòng mới chứ không huỷ, `clear` xoá màn hình kèm scrollback,
mũi tên lên/xuống đi trong lịch sử. Ctrl+C mới là huỷ.

Tab hoàn thiện theo quy ước quen thuộc: khớp đúng một thì điền nốt (thư mục thêm
`/`, file thêm dấu cách), khớp nhiều thì điền phần chung, không dài thêm được
nữa thì liệt kê. Danh sách hỏi thẳng phiên shell trong `trainer` (`compgen -f`
chạy trong subshell nên không đổi cwd của phiên) chứ không đọc filesystem của
container `vscode`: chỉ PVC workspace mới mount ở cả hai container, nên vừa `cd`
ra khỏi `/home/jovyan/work` là editor nhìn sang một thư mục khác, hoặc không có
— đó là lúc Tab im lặng. Hỏi phiên shell cũng khiến Tab bám theo cwd hiện tại mà
không phải theo dõi `cd` ở phía extension. Lần Tab đầu tiên tốn ~150ms vì phải
mở phiên, các lần sau 6–7ms. Token được quote trước khi đưa vào `compgen`, nên
`$(...)` hay backtick gõ dở được hoàn thiện như văn bản chứ không bị chạy.

Start và Stop dùng chung một terminal vì chúng là hai nửa của cùng một việc, đọc
nối tiếp mới có nghĩa. Bấm Stop là panel nhảy về `FluidCR` chứ không đứng lại ở
luồng log — trước đây Stop chạy hoàn toàn ngầm và trông như bấm mà không có gì
xảy ra.

**Prompt luôn sống.** Mọi hành động đều dựng lại prompt khi xong, nên terminal
`FluidCR` không bao giờ là cửa sổ chết: bấm Stop xong vẫn Enter xuống dòng được,
`clear` và Tab vẫn dùng được, và gõ thẳng lệnh rồi Enter là chạy, không cần bấm
Start. Trước đây prompt chỉ tồn tại trong lúc bấm Start rồi biến mất ngay khi
gửi lệnh.

Kéo theo: output phải chen lên **trên** dòng prompt. Mỗi lần ghi đều xoá dòng
prompt (`\r\x1b[2K`), in nội dung, rồi vẽ lại prompt kèm những gì đang gõ dở,
nên thông báo của job không phá mất dòng lệnh đang soạn.

Start và Stop lấy focus vì ngay sau đó người dùng thường gõ tiếp. **View logs
cũng lấy focus, và đây là chỗ dễ nhầm**: panel luôn vẽ terminal nào đang giữ
bàn phím, nên mở log bằng `show(preserveFocus)` trong lúc con trỏ còn ở prompt
thì panel quay lại prompt ngay lập tức — log mở ra mà không ai nhìn thấy.
`preserveFocus` chỉ còn đúng cho `report()`, thứ ghi trạng thái trong lúc người
dùng đang gõ dở và không nên giật con trỏ đi.

Chuỗi prompt dựng theo prompt bash trong `trainer`:
`jovyan@vscode-split:~/work$`. User và thư mục lấy từ chính phiên shell
qua dấu hiệu `PS1` ở trên, nên `cd` làm prompt đi theo mà không tốn thêm một
lệnh nào. Hostname thì không: nó lấy từ `/etc/hostname` phía editor chứ không
phải `\h` của phiên, vì container restore vẫn giữ UTS hostname của pod lúc
checkpoint. Màu lấy qua bảng màu ANSI chứ không đóng cứng mã màu, nên nó đi theo
theme terminal của người dùng.

Tiền tố kiểu `(base)` cố ý không có. Phiên chạy `--norc` nên hook của conda
không chạy và không env nào được activate trong đó; muốn in `(base)` thì phải
suy từ `PATH`, và prompt sẽ đi nói một thứ mà shell không hề có.

**`tail` phía trong `trainer` không tự chết.** Đóng terminal log chỉ giết
`kubectl` phía editor; exec session không có controlling terminal nên không ai
gửi SIGHUP cho `tail`, mà nó chỉ phát hiện pipe đã đóng khi cần ghi — log im thì
không bao giờ. Cấp tty cho exec cũng không cứu được, đã đo, và một lần soi
container còn thấy nguyên bằng chứng: một `/bin/bash` mồ côi 37 phút, `PPID 0`,
vẫn đang giữ controlling terminal của phiên exec đã đóng từ lâu. Nên mỗi lần bấm
View logs từng để lại thêm một tiến trình.

Đó cũng là lý do luồng log **không** được cho một phiên shell riêng. Nghe thì
tiện — Ctrl+C rồi `grep` ngay trong container — nhưng prompt của terminal
`FluidCR` đã là
một shell trong đúng container đó rồi, còn cái giá là thêm một tiến trình sống
lâu cũng mồ côi y hệt, tức phải dọn hai thứ thay vì một.

Cách chữa là dọn tường minh bằng `pkill -f 't[a]il -n 200 -F <logFile>'` trong
`trainer`, gọi ở hai chỗ: **trước** khi mở stream mới (sau thì hai `tail` trên
cùng một file sẽ nhân đôi mọi dòng), và khi terminal log bị đóng. Dấu ngoặc là
mẹo giống `LAUNCHER_PATTERN`, để pattern không khớp chính tiến trình `sh -c`
đang mang nó.

Riêng việc bấm nhanh liên tiếp cần thêm một cờ khoá. `viewLogs` có một `await`
giữa lúc dọn và lúc ghi lại `logsTerm`, nên hai click chồng nhau đều thấy
`logsTerm === null`, cùng `pkill` lúc chưa có gì để giết, rồi mỗi bên spawn một
`tail`. Cờ `openingLogs` bỏ qua mọi click rơi vào lúc đang mở — chúng yêu cầu
đúng việc đang làm. Mọi đường vào đều qua `executeCommand` trong cùng một
extension host nên một cờ là đủ, kể cả khi mở nhiều tab.

**Bấm lại khi stream còn sống thì không dựng lại gì cả**, chỉ đưa tab ra trước.
Dựng lại là tốn một vòng tới cluster, và suốt vòng đó panel không có terminal
log nào để vẽ nên nó rơi về prompt — thành ra mỗi lần bấm lại là một cái chớp
sang tab khác. Stream đã kết thúc (`[log stream ended]`, ví dụ pod bị thay sau
restore) thì mới dựng lại, nên phải theo dõi tiến trình `tail` chứ không chỉ
xem tab còn mở hay không. `tail -F` bám theo đường dẫn nên Start xoá log rồi
tạo file mới, stream cũ vẫn đúng.

Trên nhánh có dựng lại, thứ tự cũng phải đổi: dọn `tail` cũ **trước**, rồi mới
đóng tab cũ ngay sát lúc tạo tab mới. Đóng trước rồi mới dọn thì panel không có
gì để vẽ trong suốt 130ms của `pkill`. Và `logsTerm` phải được xoá trước khi gọi
`dispose()`, vì handler `onDidCloseTerminal` cũng chạy một lượt `pkill` — nhận
nhầm lần đóng này thì cú `pkill` của nó rơi đúng vào `tail` vừa spawn.

### Cách nó chạy

```
trang web (nút)  --fetch-->  /proxy/39217/start  --code-server-->  127.0.0.1:39217
                                                                         |
                                                      extension (extension host, node)
                                                                         |
                                                          kubectl exec -c trainer
```

Ba mảnh, vì không mảnh nào tự làm hết được:

- **`ui/fluidcr-panel.js`** — chạy trong trang web. VS Code không có
  contribution point nào đặt nút vào hàng tab của panel, nên nút được dựng
  thẳng bằng DOM: chèn một `div` vào trước `.title-actions` trong
  `#workbench.parts.panel > .composite.title`. Mọi tên class ở đây là nội bộ
  của VS Code, không có cam kết tương thích giữa các phiên bản. Một
  `MutationObserver` chèn lại khi workbench dựng lại thanh title (ẩn/hiện panel,
  đổi vị trí panel).
- **`ui/extension/`** — extension thường, chạy trong extension host. Nó giữ
  toàn bộ phần tương tác (ô nhập, thông báo, terminal log) và gọi `kubectl`.
  Ba lệnh cũng đăng ký vào Command Palette (`FluidCR: Start training`, ...), nên
  dùng được cả khi không vá workbench.
- **Cầu nối HTTP** — trang web và extension host là hai tiến trình khác nhau,
  trang không gọi được `vscode.commands`. Extension mở một listener ở
  `127.0.0.1:39217`, còn route `/proxy/<port>/` sẵn có của code-server đưa cú
  click từ trang sang. Cùng origin nên CSP `connect-src 'self'` cho qua.

### Cài

```bash
sudo cp -a /opt/remote-dev-instances/vscode-remote-dev \
           /opt/remote-dev-instances/vscode-remote-dev-modified
sudo chown -R 1000:100 /opt/remote-dev-instances/vscode-remote-dev-modified
./ui/install.sh /opt/remote-dev-instances/vscode-remote-dev-modified
```

`vscode-split.yaml` trỏ hostPath vào thư mục `-modified` này, chứ không dùng
chung `/opt/remote-dev-instances/vscode-remote-dev` với `vscode-clean.yaml`
nữa: bản vá workbench sẽ lan sang mọi pod dùng chung thư mục đó. `chown` là để
sửa được file ngay từ trong code-server, vì pod chạy uid 1000 còn hostPath gốc
thuộc root.

`install.sh` idempotent, chạy lại bao nhiêu lần cũng được. Nó làm hai việc:

- chép extension vào `<prefix>/extensions/fluidcr/` (pod chạy code-server với
  `--extensions-dir /opt/remote-dev/extensions`, để extension sống sót qua mỗi
  lần dựng lại pod — thư mục mặc định nằm trên writable layer của container)
- chép `fluidcr-panel.js` vào cạnh `workbench.js` và chèn một thẻ `<script>`
  vào `workbench.html`, giữ lại bản gốc ở `workbench.html.orig`

### Sửa và thử lại

Sửa `ui/fluidcr-panel.js`, chạy lại `install.sh`, F5 tab trình duyệt. Không cần
dựng lại pod. Hai chi tiết làm được điều đó, đều đã kiểm trên code-server
4.136.2:

- `workbench.html` được đọc lại từ đĩa ở **mỗi** request (`readFile` rồi thay
  placeholder, không cache), nên sửa file là lần tải sau thấy ngay.
- File tĩnh dưới `/static` thì phục vụ với `Cache-Control: max-age=31536000`,
  nên thẻ script được chèn dưới dạng loader gắn `?v=Date.now()`. Không có nó
  thì trình duyệt giữ bản cũ một năm.

Sửa `ui/extension/` thì phải tải lại cửa sổ (`Developer: Reload Window`) vì
extension host phải khởi động lại. F5 thường không đủ: phiên cũ có thể vẫn giữ
cổng 39217, và extension mới sẽ báo `EADDRINUSE` ở output channel. Log của extension nằm ở output channel
`FluidCR`, in ra nguyên dòng `kubectl` mỗi lần chạy.

### Giới hạn và rủi ro

- **Extension host chỉ sống khi có phiên trình duyệt mở.** Đóng hết tab là
  listener 39217 biến mất. Không ảnh hưởng gì tới job đang chạy (job detached
  trong `trainer`), chỉ là không gọi `curl` vào cổng proxy để thử khi chưa mở
  IDE được.
- **Nhánh shell cần `/usr/bin/script` trong container `vscode`.** Không có nó
  thì không cấp được pty, shell không tương tác, không in prompt, và không có
  gì để đọc mã thoát ra. Extension báo thẳng ở terminal thay vì chạy nửa vời.
- **Lệnh shell chạy foreground.** Gõ `sleep 300` là ngồi đợi, Ctrl+C để thoát —
  tín hiệu đi qua pty tới tiến trình phía xa, đúng như terminal thường. Ghi file
  ra ngoài PVC (ví dụ `pip install`) thì rơi vào `rootfs-diff.tar` của
  checkpoint và được replay khi restore.
- **Nâng cấp code-server xoá bản vá.** `install.sh` ghi vào
  `lib/code-server-<version>/`; bản mới tạo thư mục mới và bản vá thành mồ côi,
  giao diện lặng lẽ trở về như cũ. Chạy lại `install.sh` là xong.
- **`vscode-split-restore.yaml` phải giữ khớp với `vscode-split.yaml`.** Hai file
  hiện chỉ khác nhau đúng một dòng annotation checkpoint: cùng
  `serviceAccountName`, cùng hostPath `-modified`, cùng init container
  `provision-kubectl`, cùng `--extensions-dir`. Lệch đi thì pod restore lên
  nhưng mất nút, hoặc nút bấm được mà `kubectl exec` trả `Forbidden`.
- **Quyền exec là quyền thật.** `rbac-exec.yaml` cho phép exec vào mọi pod
  trong namespace `anhvt`, và pod đang chạy `--auth none`. Ai mở được URL
  code-server thì chạy được lệnh tuỳ ý trong `trainer`. Token SA mount ở cả hai
  container; giữ nguyên như vậy là cố ý, vì bỏ mount khỏi `trainer` sẽ đổi tập
  bind mount và làm lệch so với `vscode-split-restore.yaml` khi restore.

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

`vscode-split-restore.yaml` đã sẵn sàng, chỉ cần sửa đúng một dòng — annotation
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
`vscode-split.yaml` thì phải sửa cả `vscode-split-restore.yaml`.

### 2. Thay pod

Pod cùng tên nên phải xoá trước; DRA claim cũng được cấp lại từ template, có
thể rơi vào GPU vật lý khác — không sao, vì trong ảnh không có state CUDA nào
(worker đã exit ở bước 2 của quy trình checkpoint).

```bash
kubectl delete pod -n anhvt vscode-split --wait=true --timeout=120s
kubectl create -f examples/vscode-server/vscode-split-restore.yaml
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
