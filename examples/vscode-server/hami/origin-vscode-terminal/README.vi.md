# Chạy job huấn luyện từ terminal VS Code để nó sống qua checkpoint

Bạn gõ `python -u train.py` trong terminal của VS Code (code-server) như bình thường, và job đó sẽ nằm trong checkpoint của container. Sau khi restore, terminal tự mở lại, hiện log của job, và bạn resume tiếp được.

Pod gồm hai container:

- **`vscode`**: chỉ chạy editor. Không giữ GPU, không được checkpoint.
- **`trainer`**: giữ GPU và là container được checkpoint. Mọi terminal của editor mặc định mở vào đây.

## Vì sao không chạy `python` thẳng được

Terminal của editor vào trainer bằng `kubectl exec`. Một process được tạo bởi `kubectl exec` không nằm dưới PID 1 của container, mà checkpoint của CRI-O/CRIU chỉ dump cây process bắt đầu từ PID 1. Nếu chạy `python` thẳng trong terminal, job sẽ không có trong checkpoint.

Vì vậy terminal định nghĩa sẵn một hàm `python`. Khi bạn chạy `python <file>.py`, hàm này:

- tách job ra và chạy nó qua `fluidcr-launcher` dưới PID 1;
- vẫn stream log về terminal;
- chuyển Ctrl+C vào job;
- trả `$?` đúng bằng exit code của job.

Bạn không phải gõ khác gì so với bình thường.

## Thành phần

```
origin-vscode-terminal/
  fluidcr-terminal/
    install.sh              cài lên node
    bin/trainer-shell       mở bash trong container trainer
    shell/fluidcr.bashrc    các hàm python, python3, fluidcr-attach
    extension/              extension cho code-server
  prereqs/                  ServiceAccount + RBAC, PVC, Service
  vscode-split-hami.yaml          pod mới
  vscode-split-restore-hami.yaml  pod restore từ checkpoint
  checkpoint-pod-vscode-server.sh gọi kubelet để checkpoint container trainer
  train.py                  job mẫu
```

Extension `fluidcr.fluidcr-terminal` làm 3 việc:

- Đặt profile terminal **CNLab bash** làm mặc định.
- Mỗi terminal **CNLab bash** khi mở ra sẽ tự nhận job nếu có job đang chạy mà chưa terminal nào theo dõi (sau restore, hoặc sau reload). Khi mở editor, nếu cửa sổ không có terminal nào nhận job, extension tự mở một terminal **CNLab bash** để theo dõi job.
- Thêm lệnh **FluidCR: Attach to job** vào Command Palette.

Workspace của người dùng (PVC) không chứa file nào của tính năng này. Ngoại lệ duy nhất là `dist/`, nơi chứa wheel FluidCR để trainer cài.

## Cơ chế hoạt động

```
container vscode (không checkpoint)        container trainer (được checkpoint)

code-server                                PID 1: tini -s
  └─ ptyHost                                 └─ bash        ghi ~/logs/train.pid, train.rc
       └─ trainer-shell                           └─ fluidcr-launcher   giữ memfd chứa checkpoint
            └─ kubectl exec -it  ───────────►          └─ worker: python train.py
                                           bash --rcfile ~/.fluidcr/bashrc   PPID 0, ngoài cây PID 1
                                             └─ tail -f ~/logs/train.log
```

Job chạy dưới PID 1 nên nằm trong checkpoint. Terminal chỉ là nơi xem log và gửi Ctrl+C. Nó nằm ngoài checkpoint, nên mất đi khi tạo lại pod rồi được mở lại sau đó.

### 1. Mở terminal

- Extension khai báo profile **CNLab bash**, profile này chạy `bin/trainer-shell`.
- `trainer-shell` chạy `kubectl exec -it <pod> -c trainer` và gửi nội dung `fluidcr.bashrc` làm tham số. Phía trainer ghi nội dung đó ra `~/.fluidcr/bashrc` rồi chạy `bash --rcfile` với file này.
- Mỗi terminal có một mã session. Trainer lưu `~/.fluidcr/sessions/<mã>`, chứa PID của bash, để sau này dừng đúng session đó (xem mục 5).

### 2. Chạy job

`python x.py` gọi hàm `_fluidcr_run`:

1. Hàm kiểm tra xem đã có `fluidcr-launcher` nào đang chạy chưa. Mỗi container chỉ chạy một job.
2. Hàm khởi động job bằng `setsid -f bash -c '... fluidcr-launcher <lệnh> ...'`.
   - Bash con tách khỏi session exec nên bị mồ côi, và PID 1 nhận nó.
   - Nó ghi PID vào `~/logs/train.pid`, exit code vào `~/logs/train.rc`.
   - stdin của job là `/dev/null`, còn stdout và stderr ghi vào `~/logs/train.log`. Job không dùng pty của terminal, vì CRIU không dump được pty thuộc một session exec.
3. Terminal theo dõi log bằng `tail -f --pid=<pid>`.
   - Ctrl+C được trap và chuyển SIGINT tới cả process group của job.
   - Khi job kết thúc, `tail` tự thoát. Hàm lấy `train.rc` làm `$?` rồi xóa log.

Hai chi tiết của container trainer cũng phục vụ checkpoint:

- **Log nằm trên writable layer, không nằm trên PVC.** CRIU ghi lại kích thước của mọi file đang mở và từ chối restore nếu kích thước đó đã thay đổi. Log trên writable layer được đóng gói cùng checkpoint trong `rootfs-diff.tar`, nên kích thước luôn khớp.
- **PID 1 là `tini -s`.** Job mồ côi được giao cho PID 1, nên PID 1 phải reap được chúng. Nếu không, zombie sẽ lọt vào checkpoint và restore bị treo.

### 3. Checkpoint

1. `fluidcr-ctrl checkpoint` báo cho worker. Worker lưu trạng thái huấn luyện vào một memfd mà launcher đang giữ, rồi thoát, nên GPU được giải phóng. Launcher tạo file `lock` trong `$FLUIDCR_CHECKPOINT_DIR/<pid>/` rồi chờ. Trạng thái này gọi là **park**.
2. Kubelet checkpoint container trainer. CRIU dump cây PID 1 vào file tar, gồm `tini`, bash, launcher và memfd (memfd nằm trong ảnh bộ nhớ của launcher). Log nằm trong `rootfs-diff.tar`. Container `vscode` và các session exec không nằm trong checkpoint. Lúc dump, worker đã thoát nên checkpoint không chứa trạng thái GPU.
3. `fluidcr-ctrl resume --all` xóa `lock`. Launcher khởi động worker mới, worker này đọc trạng thái từ memfd và chạy tiếp từ step đã lưu.

### 4. Restore và mở lại terminal

1. CRI-O tạo container trainer từ file tar. `tini`, bash, launcher (đang chờ `lock`), memfd và log trở lại nguyên trạng. Container `vscode` khởi động như mới, không có terminal nào.
2. Một job "đang chờ người nhận" khi thỏa cả hai điều kiện:
   - PID trong `train.pid` còn sống;
   - chưa terminal nào giữ khóa `~/.fluidcr/follow.lock`. Terminal theo dõi job giữ khóa này suốt lúc theo dõi, nên một job không bao giờ có hai terminal theo dõi (đóng một trong hai sẽ dừng job).

   Terminal **CNLab bash** nào mở ra cũng kiểm tra điều này trước khi hiện prompt và nhận job nếu nó đang chờ. Nếu panel Terminal đang mở, VS Code tự mở terminal mặc định và terminal đó nhận job. Nếu không, extension (dò `trainer-shell attach --check` trong 30 giây đầu) mở một terminal để nhận job. Extension chỉ mở terminal khi cửa sổ chưa có terminal nào, hoặc khi các terminal đã có không nhận job sau 4 giây.
3. `fluidcr-attach` in log tới kích thước hiện tại của file. Nếu đang có `lock`, nó in thêm dòng báo job đang park. Sau đó nó theo dõi log từ byte kế tiếp, nên không mất dòng nào và cũng không lặp dòng nào. Từ đây terminal này hoạt động như thể job được chạy trong nó.

Các file session được khôi phục từ checkpoint sẽ bị dọn ở lần mở terminal kế tiếp, vì PID trong đó không còn khớp với session nào.

### 5. Terminal mất thì job dừng, reload thì job được chuyển sang cửa sổ mới

Session `kubectl exec` phía container không nhận SIGHUP khi client chết, nên `trainer-shell` tự dừng session: khi terminal kết thúc, nó dừng `kubectl exec`, rồi gọi thêm một `kubectl exec` không có tty để gửi SIGHUP tới bash của session. Trước khi gửi, nó kiểm tra `/proc/<pid>/environ` có `FLUIDCR_SESSION=<mã>` hay không, để không gửi nhầm vào một process khác đã dùng lại PID đó.

Terminal theo dõi job mất theo hai cách:

- **Đóng tab terminal**: VS Code gửi SIGHUP cho `trainer-shell`, nó dừng session như trên và job dừng ngay.
- **Cửa sổ mất** (reload, đóng trình duyệt, hoặc mất kết nối quá `--reconnection-grace-time` 60 giây): code-server giữ process của terminal nhưng không trả nó lại cho trang mới. Extension truyền PID của extension host qua biến `FLUIDCR_WINDOW_PID`, và `trainer-shell` theo dõi PID này. Khi extension host kết thúc, phía server không phân biệt được reload với đóng trình duyệt, nên `trainer-shell` **thả job ra** thay vì dừng job: ngừng `tail`, để job ở trạng thái không ai theo dõi.
  - **Reload**: job đang chờ người nhận, nên terminal **CNLab bash** đầu tiên của cửa sổ mới nhận nó, giống hệt sau restore (mục 4): in lại toàn bộ log rồi theo dõi tiếp, Ctrl+C và `$?` như cũ. Terminal cũ thấy đã có người giữ khóa thì tự thoát, không đụng vào job hay log.
  - **Không ai nhận job sau 30 giây** (trình duyệt đã đóng): job bị dừng như khi đóng tab.

Extension bật `terminal.integrated.enablePersistentSessions` để code-server không giết terminal cũ ngay lúc reload (bị giết như vậy thì bị coi như đóng tab, và job dừng ngay), và đặt `terminal.integrated.persistentSessionReviveProcess` thành `never` để code-server không mở lại các terminal cũ thành shell trống.

Bash nhận SIGHUP sẽ chuyển tín hiệu cho job đang chạy foreground. Trap HUP trong hàm theo dõi log khi đó:

1. gửi Ctrl+C cho job;
2. chờ job dừng, và gửi Ctrl+C lần hai nếu sau 30 giây job vẫn chạy;
3. xóa log.

## Cài đặt

### 1. Cài lên node (mỗi node một lần)

Chạy trên node mà pod sẽ được xếp lên. Đường dẫn phải khớp với `volumes.remote-dev.hostPath.path` trong cả hai YAML:

```sh
sudo ./fluidcr-terminal/install.sh /opt/remote-dev-instances/vscode-remote-dev-terminal-origin
```

Thư mục đích không cần có sẵn, vì script tự tạo nó cùng các thư mục con. Script sẽ:

- tải code-server và kubectl nếu chưa có;
- cài extension;
- chown toàn bộ thư mục về `1000:100`, trùng với `runAsUser:runAsGroup` của pod.

Chạy lại nhiều lần không sao: binary đã tải sẽ được giữ nguyên, còn extension sẽ bị thay bằng bản mới.

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `CODE_SERVER_VERSION` | `4.136.2` | Phiên bản code-server |
| `KUBECTL_VERSION` | `v1.35.0` | Nên trùng với phiên bản API server |
| `FLUIDCR_OWNER` | `1000:100` | Owner của thư mục, chỉ áp dụng khi chạy bằng root |

Nếu máy đã có sẵn code-server hoặc kubectl thì bỏ bước tải bằng `--no-code-server` hoặc `--no-kubectl`. Xem toàn bộ tùy chọn bằng `./fluidcr-terminal/install.sh --help`.

Node không có internet, hoặc muốn dùng lại code-server đã tải: copy một instance có sẵn sang đường dẫn đích (đường dẫn này phải chưa tồn tại, nếu không `cp` sẽ copy vào bên trong nó), rồi chạy `install.sh` như trên. Binary nào đã có, script giữ nguyên và không tải lại:

```sh
sudo cp -a /opt/remote-dev-instances/vscode-remote-dev /opt/remote-dev-instances/vscode-remote-dev-terminal-origin
sudo ./fluidcr-terminal/install.sh /opt/remote-dev-instances/vscode-remote-dev-terminal-origin
```

Instance được copy phải có code-server ở `lib/code-server-<CODE_SERVER_VERSION>/`, nếu không script vẫn tải bản mới. Nếu instance đó chưa có `bin/kubectl` mà node lại không có internet, thêm `--no-kubectl`; khi đó `trainer-shell` dùng `kubectl` trong `PATH` của container `vscode`.

> Pod dùng hostPath `type: Directory`. Trên node chưa chạy `install.sh`, pod sẽ không start, và `kubectl describe pod` báo thiếu đường dẫn.

### 2. Tạo tài nguyên cần thiết (một lần)

```sh
kubectl apply -f prereqs/
```

Lệnh này tạo:

- ServiceAccount `vscode-exec`, có quyền `pods/exec` để editor exec vào trainer;
- PVC `vscode-workspace-origin`;
- Service NodePort `30893`.

`prereqs/` **không** tạo ServiceAccount `checkpoint-sa` mà `checkpoint-pod-vscode-server.sh` dùng để gọi kubelet. Script lấy token của nó trong namespace hiện tại của `kubectl`, mặc định là `default`, nên namespace đó phải có sẵn `checkpoint-sa` với quyền checkpoint trên kubelet.

### 3. Đưa wheel FluidCR và job vào PVC

Mỗi lần khởi động, trainer cài bản `dist/fluidcr-*.whl` mới nhất trên PVC. Copy wheel và `train.py` vào thư mục gốc của PVC, rồi chown `1000:100`:

```
<PVC>/dist/fluidcr-<version>-py3-none-any.whl
<PVC>/train.py
```

### 4. Tạo pod

Sửa `nodeSelector` trong hai YAML cho đúng node đã cài ở bước 1, rồi chạy:

```sh
kubectl apply -f vscode-split-hami.yaml
```

Mở editor tại `http://<node>:30893`.

## Sử dụng

### Chạy job

Mở terminal (Ctrl+\`). Terminal mặc định là **CNLab bash**, tức là bash trong container trainer.

```sh
python -u /home/jovyan/work/train.py
```

- **Log** chạy trực tiếp trên terminal. Bản gốc nằm ở `~/logs/train.log` trong trainer và bị xóa khi job kết thúc.
- **Ctrl+C** dừng job, giống chạy `python` bình thường. Nhấn lần hai nếu job không chịu dừng.
- **`$?`** là exit code của job. Ctrl+C cho 130.
- **Terminal mất đi thì job cũng dừng**, giống một terminal thường. Job nhận Ctrl+C, rồi log được dọn như khi bạn tự nhấn Ctrl+C:
  - đóng tab terminal: job dừng ngay;
  - đóng trình duyệt: job dừng sau khoảng 30 giây. Mất mạng lâu hơn 60 giây: job dừng sau khoảng 90 giây. Mất mạng ngắn hơn thì cửa sổ tự kết nối lại và job chạy tiếp.

  **Reload trang không dừng job**: sau vài giây terminal **CNLab bash** của trang mới in lại toàn bộ log rồi theo dõi tiếp. Muốn job chạy tiếp thì giữ trang mở; reload thoải mái.

Các trường hợp hàm `python` **không** bọc:

- `python -c ...` và `python -m ...`;
- `python` không kèm file `.py`, tức chế độ REPL;
- `command python ...`. Dùng cách này khi bạn muốn chạy thẳng mà không qua launcher.

Mỗi container chỉ chạy được một job tại một thời điểm. Khởi động job thứ hai sẽ báo `FluidCR: a job is already running`.

Muốn mở bash trong container `vscode`, chọn profile **bash** ở nút `+` của panel terminal.

### Checkpoint

Giữ trang editor mở từ lúc chạy job cho tới khi bước 2 xong. Đóng trang trước đó sẽ dừng job (xem phần Chạy job; reload thì không), và sẽ không còn gì để checkpoint.

1. Trong một terminal **CNLab bash** khác (nút `+`), đóng băng job:
   ```sh
   fluidcr-ctrl checkpoint --rank all
   ```
   Terminal của job sẽ in `Lock at ... Waiting for controller...`.
2. Trên node đang chạy pod, checkpoint container trainer:
   ```sh
   ./checkpoint-pod-vscode-server.sh
   ```
   Script in ra đường dẫn tar dạng `/var/lib/kubelet/checkpoints/checkpoint-vscode-origin_anhvt-cr-trainer-<thời gian>.tar`. Script gọi kubelet qua `localhost:10250`, nên phải chạy trên đúng node đó, và cần ServiceAccount `checkpoint-sa` (xem bước 2 phần Cài đặt).

Đến đây job vẫn đang dừng. Nếu muốn chạy tiếp trên pod hiện tại mà không restore, chạy `fluidcr-ctrl resume --all`.

### Restore

1. Dán đường dẫn tar vào annotation `checkpoint-restore.crio.io/trainer` trong `vscode-split-restore-hami.yaml`. Giữ nguyên dấu ngoặc kép.
2. Tạo lại pod:
   ```sh
   kubectl delete pod -n anhvt-cr vscode-origin
   kubectl apply -f vscode-split-restore-hami.yaml
   ```
3. Mở editor. Một terminal **CNLab bash** tự mở để theo dõi job, hiện toàn bộ log từ đầu, rồi in thêm dòng:
   ```
   FluidCR: the job is parked at a checkpoint; run 'fluidcr-ctrl resume --all' to continue it.
   ```
4. Mở một terminal **CNLab bash** khác và chạy `fluidcr-ctrl resume --all`. Log tiếp tục chạy trong terminal của job, từ đúng step lúc checkpoint chứ không chạy lại từ đầu. Ctrl+C và `$?` hoạt động như lúc chạy job bình thường.

Terminal của job chỉ tự mở một lần: mở thêm một tab trình duyệt khi đã có terminal đang theo dõi job thì không có terminal trùng mở ra. Như mọi terminal khác, đóng trang đang theo dõi job sẽ dừng job, kể cả khi job đang park chờ resume; reload thì không. Muốn attach lại bằng tay thì có hai cách:

- chạy lệnh **FluidCR: Attach to job** trong Command Palette;
- gõ `fluidcr-attach` trong một terminal **CNLab bash**.

> **Giới hạn của HAMi.** Pod restore vẫn giữ vùng nhớ chia sẻ vGPU theo UID của pod cũ. Một job GPU **mới** khởi động trong pod restore (kể cả `nvidia-smi`) sẽ bị segfault. Job được restore từ checkpoint thì không bị ảnh hưởng. Muốn chạy job mới, hoặc làm theo các bước post-restore trong `../README.md`, hoặc tạo pod mới bằng `vscode-split-hami.yaml`.

## Dùng trên hệ thống khác

`trainer-shell` vào container được checkpoint bằng `kubectl exec`, hoặc chạy bash ngay tại chỗ khi editor và job ở chung một container. Bạn đặt các biến dưới đây trong môi trường của process code-server, vì extension kế thừa môi trường từ đó:

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `FLUIDCR_EXEC` | không đặt (dùng `kubectl exec`) | **Đặt rỗng** để chạy bash ngay tại chỗ, khi editor và job ở chung một container. |
| `POD_NAME` | hostname | Pod để exec vào |
| `FLUIDCR_CONTAINER` | `trainer` | Container để exec vào |
| `FLUIDCR_KUBECTL` | `<prefix>/bin/kubectl`, sau đó tìm trong `PATH` | Đường dẫn tới binary kubectl |

> Hiện chỉ hỗ trợ hai chế độ: không đặt `FLUIDCR_EXEC` (dùng `kubectl exec`), hoặc đặt nó rỗng. Một lệnh exec khác, như `docker exec`, **chưa được hỗ trợ**. Lý do: `trainer-shell` dùng cùng một tiền tố cho cả terminal tương tác (cần tty, ví dụ `-t`) lẫn các lệnh chạy nền (`--check` và lệnh dọn session, không có tty). Không có giá trị nào hợp cho cả hai.

Mỗi lần mở terminal, `trainer-shell` gửi `fluidcr.bashrc` kèm theo và ghi nó vào `~/.fluidcr/bashrc` trong container đích. Container đích không cần mount gì thêm.

Container đích cần có:

- `fluidcr` (có `fluidcr-launcher` và `fluidcr-ctrl`);
- `bash`, `setsid`, `tail` (GNU, có `--pid`), `pgrep`;
- **PID 1 phải reap được process mồ côi**, ví dụ `tini -s`. Nếu không, zombie sẽ lọt vào checkpoint và restore bị treo.

Code-server cần chạy với:

- `--extensions-dir <prefix>/extensions`;
- `--reconnection-grace-time 60` (hoặc một giá trị ngắn khác). Mặc định là 3 giờ: code-server giữ terminal của một cửa sổ đã đóng suốt thời gian đó, nên job chỉ dừng sau 3 giờ thay vì khoảng 1 phút.

## Cập nhật và gỡ

- **Cập nhật:** sửa file trong `fluidcr-terminal/` rồi chạy lại `install.sh`.
  - Thay đổi ở `bin/trainer-shell` hoặc `shell/fluidcr.bashrc` có hiệu lực từ terminal mở kế tiếp.
  - Thay đổi ở `extension/` cần tạo lại pod, vì code-server chỉ đọc extension khi khởi động.
- **Gỡ:** xóa `<prefix>/extensions/fluidcr.fluidcr-terminal-*` và `<prefix>/extensions/extensions.json`. Terminal mặc định sẽ quay về bash của container `vscode`.

## Xử lý sự cố

| Triệu chứng | Nguyên nhân / cách xử lý |
|---|---|
| Pod `ContainerCreating`, event báo `hostPath type check failed` | Node chưa chạy `install.sh`, hoặc đường dẫn hostPath trong YAML không khớp. |
| Terminal mới mở vào container `vscode`, không vào trainer | Extension chưa được nạp. Kiểm tra log: `grep -i fluidcr /opt/remote-dev/user-data/logs/*/exthost*/remoteexthost.log`. Chạy lại `install.sh` (nó sẽ xóa `extensions.json` để code-server quét lại), rồi tạo lại pod. |
| Không thấy terminal của job sau restore | Chạy **FluidCR: Attach to job**. Nếu báo `no job to attach to`, nghĩa là job không còn chạy, hoặc đang có terminal khác (ở một tab trình duyệt khác) theo dõi nó. |
| Job tự dừng giữa chừng, cuối log có `KeyboardInterrupt` dù không nhấn Ctrl+C | Terminal theo dõi job đã mất: tab terminal bị đóng, trình duyệt bị đóng hoặc rớt mạng quá 60 giây. |
| `FluidCR: a job is already running` | Job đang chạy ở một terminal khác, có thể ở một tab trình duyệt khác. Chuyển sang terminal đó để xem, hoặc nhấn Ctrl+C ở đó để dừng. |
| Lệnh `fluidcr-ctrl`/`fluidcr-launcher` không tìm thấy | Trainer chưa cài được wheel. Xem `kubectl logs -c trainer` (dòng `[startup] installing ...`) và kiểm tra `dist/` trên PVC. |
