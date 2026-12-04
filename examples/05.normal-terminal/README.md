# cnlab-sshd trên Kubernetes — pod thử nghiệm

Manifest để chạy thử [cnlab-sshd](../cnlab-sshd/) trong namespace `anhvt-cr`.

| File | Image | GPU |
|---|---|---|
| [pod.yaml](pod.yaml) | `python:3.11-slim` | không |
| [pod-gpu-v2.yaml](pod-gpu-v2.yaml) | `kernel-huggingface-gpu:3.2.3-cu128` | HAMi, 8GB / 30% SM |
| [restore-pod-gpu-v2.yaml](restore-pod-gpu-v2.yaml) | same, restored from a checkpoint tar | HAMi, any slice |

`pod-gpu-v2.yaml` dùng đúng image và cách chia GPU của
[vscode-split-hami.yaml](../vscode-server/hami/origin-vscode-terminal/vscode-split-hami.yaml),
chạy dưới jovyan (1000:100) thay vì UID tuỳ ý. Nó dùng chung Secret với
`pod.yaml`, nên apply `pod.yaml` trước (hoặc tự tạo Secret).

The first version of the GPU manifests (`pod-gpu.yaml`, `restore-pod-gpu.yaml`,
and the FluidCR-free twin `pod-gpu-plain.yaml`) is kept in [v1/](v1/). The only
difference is the process tree, see [Process tree: v1 and v2](#process-tree-v1-and-v2).

## Dựng từ đầu

Mọi lệnh chạy từ thư mục này:

```bash
cd /home/ubuntu/anhvt/code/FluidCR/examples/normal-terminal
```

### 1. Tạo key (một lần duy nhất)

```bash
ssh-keygen -t ed25519 -N '' -C 'cnlab-k8s-test' -f ./cnlab-k8s-key
```

### 2. Pod CPU

`pod.yaml` có sẵn Secret với placeholder, `sed` điền public key vào:

```bash
sed "s|__AUTHORIZED_KEYS_B64__|$(base64 -w0 < ./cnlab-k8s-key.pub)|" pod.yaml \
  | kubectl apply -f -
kubectl wait --for=condition=Ready pod/cnlab-sshd-test -n anhvt-cr --timeout=180s
```

Hoặc gọn hơn, `deploy.sh` làm trọn bước 1–2:

```bash
./deploy.sh
```

### 3. Pod GPU

Dùng chung Secret với `pod.yaml`. Nếu chỉ muốn chạy pod GPU mà bỏ qua bước 2,
tạo Secret riêng:

```bash
kubectl create secret generic cnlab-sshd-test-keys -n anhvt-cr \
  --from-literal=authorized_keys_b64="$(base64 -w0 < ./cnlab-k8s-key.pub)" \
  --dry-run=client -o yaml | kubectl apply -f -
```

```bash
kubectl apply -f pod-gpu-v2.yaml
kubectl wait --for=condition=Ready pod/cnlab-sshd-gpu -n anhvt-cr --timeout=300s
```

**Đừng chạy `--dry-run=server` với `pod-gpu-v2.yaml`** — xem mục HAMi ở cuối.

## SSH vào

Mở port-forward ở một terminal (giữ nguyên, không tắt):

```bash
kubectl port-forward -n anhvt-cr pod/cnlab-sshd-test 12222:2222   # pod CPU
kubectl port-forward -n anhvt-cr pod/cnlab-sshd-gpu  12223:2222   # pod GPU
```

Terminal khác — dùng **đường dẫn tuyệt đối** tới key, nếu không sẽ dính
`Identity file not accessible` rồi `Permission denied (publickey)`:

```bash
ssh -i /home/ubuntu/anhvt/code/FluidCR/examples/normal-terminal/cnlab-k8s-key \
    -o StrictHostKeyChecking=no -o IdentitiesOnly=yes \
    -p 12223 cnlabuser@127.0.0.1
```

Without port-forward, [svc-gpu.yaml](svc-gpu.yaml) exposes the GPU pod as
NodePort 30222 on every node: `ssh ... -p 30222 cnlabuser@<node IP>`.

To get the same FluidCR shell through `kubectl exec` instead of SSH, open
`/remote-dev/session-shell` rather than `bash`:

```bash
kubectl exec -n anhvt-cr -it cnlab-sshd-gpu -- /remote-dev/session-shell
```

or use [fluidcr-shell/exec-shell](fluidcr-shell/exec-shell), which also hangs
the session up when the client ends; see
[Shell over `kubectl exec`](#shell-over-kubectl-exec).

`cnlabuser` là tên cố định trong `--user`, không liên quan user hệ thống.

SFTP / SCP (nhớ `-P` hoa, không phải `-p`):

```bash
sftp -i /home/ubuntu/anhvt/code/FluidCR/examples/normal-terminal/cnlab-k8s-key -P 12223 cnlabuser@127.0.0.1
scp  -i /home/ubuntu/anhvt/code/FluidCR/examples/normal-terminal/cnlab-k8s-key -P 12223 file cnlabuser@127.0.0.1:/tmp/
```

## Kiểm tra nhanh sau khi vào

```bash
id                                    # uid 1000 jovyan (GPU) / 100001 (CPU)
nvidia-smi --query-gpu=name,memory.total --format=csv   # chỉ pod GPU
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Vận hành từ ngoài, không cần SSH

```bash
P=cnlab-sshd-gpu   # hoặc cnlab-sshd-test
kubectl exec -n anhvt-cr $P -c kernel -- /remote-dev/cnlab-sshd status
kubectl exec -n anhvt-cr $P -c kernel -- /remote-dev/cnlab-sshd drain --notice 5s --wait 30s
kubectl exec -n anhvt-cr $P -c kernel -- /remote-dev/cnlab-sshd resume
kubectl logs -n anhvt-cr $P -c kernel --tail=20
```

Đổi key đang hiệu lực, không cần restart pod:

```bash
kubectl exec -n anhvt-cr $P -c kernel -- /remote-dev/cnlab-sshd set-keys \
  --file /remote-dev/authorized_keys --b64 "$(base64 -w0 < ./cnlab-k8s-key.pub)"
```

## Checkpoint / restore

```bash
./checkpoint-pod-terminal.sh                      # in ra đường dẫn tar
kubectl delete pod cnlab-sshd-gpu -n anhvt-cr     # bắt buộc, xem comment trong file
# dán tar vào annotation checkpoint-restore.crio.io/kernel rồi:
kubectl create -f restore-pod-gpu-v2.yaml
```

Từng bước và các cạm bẫy của bước restore nằm ở phần comment đầu
[restore-pod-gpu-v2.yaml](restore-pod-gpu-v2.yaml). The full FluidCR round trip,
including a restore on another node, is in
[Checkpoint / restore trọn vòng](#checkpoint--restore-trọn-vòng).

### Checkpoint pod đã restore sẽ fail nếu còn ai đang SSH

Triệu chứng: checkpoint lần đầu chạy ngon, restore ngon, nhưng checkpoint **lần
thứ hai** trả về `criu failed: type DUMP errno 0`, và trong `dump.log`:

```
(01.704384) sockets: Searching for socket 0x1b60aca0 family 10
(01.704386) Error (criu/sk-inet.c:200): inet: Connected TCP socket, consider using --tcp-established option.
(01.704408) Error (criu/cr-dump.c:1699): Dump files (pid: 923453) failed with -1
```

Đo bằng ma trận 2×2 ngày 2026-10-21 — phải có **cả hai** điều kiện mới hỏng:

| pod | đang có SSH | checkpoint |
|---|---|---|
| mới apply | không | OK |
| mới apply | có | OK |
| đã restore | không | OK |
| đã restore | có | **FAIL** |

Biến quyết định là **socket TCP đang mở**, không phải pty: các phép đo trên
dùng `ssh <pod-ip> "sleep ..."` nên không cấp pty. Session tương tác giữ pty
sau đó đã đo riêng và **không** làm dump fail — xem
[Cạm bẫy đã gặp](#cạm-bẫy-đã-gặp) ở cuối README.

**Nguyên nhân.** runc coi annotation `org.criu.config` và `/etc/criu/runc.conf`
là loại trừ nhau: có annotation thì runc.conf không bao giờ được đọc. Container
mới apply không có annotation đó nên nó ăn `runc.conf` của node (trong đó có
`tcp-close`) và dump được cả socket đang kết nối. Container do CRI-O restore thì
bị gắn annotation trỏ tới `<userdata>/criu.conf` — file CRI-O tự ghi lúc restore,
nội dung vỏn vẹn `ghost-limit 104857600`. Mất `tcp-close`, mà CRIU thì từ chối
dump mọi socket `TCP_ESTABLISHED`. Annotation này **không** có trong `spec.dump`
của tar đời 1; CRI-O thêm vào lúc restore rồi nó nằm lại trên container.

Socket LISTEN vẫn dump bình thường kể cả khi thiếu `tcp-close` — CRIU chỉ chặn
ESTABLISHED. Vì vậy pod đã restore mà không ai kết nối thì checkpoint vẫn chạy.

Hệ quả rộng hơn: dump đời 2 mất **toàn bộ** `runc.conf` chứ không riêng
`tcp-close` — kể cả `skip-in-flight`, `external mnt[]`, `ext-mount-map auto` và
`action-script`.

**Cách tránh, không đụng config node:** đóng hết session SSH và port-forward
trước khi checkpoint một pod đã restore.

**Cách sửa — đã áp dụng trên node 2026-10-21:** tạo `/etc/criu/default.conf`.
CRIU luôn parse file này ở bước `PARSING_GLOBAL_CONF` trước mọi config khác, còn
`criu.conf` của CRI-O chỉ set `ghost-limit` nên không đè lên:

```
tcp-close
skip-in-flight
```

Không cần restart CRI-O hay kubelet: mỗi lần dump/restore là một tiến trình
`criu swrk` mới, đọc lại config từ đầu. Gỡ bằng cách xoá file.

Đo lại ngay sau khi tạo, trên đúng pod và đúng annotation vừa fail:

| Bước | Kết quả |
|---|---|
| checkpoint pod đã restore, đang có SSH | OK, 8s — trước đó FAIL |
| restore chính tar vừa dump | OK, `listening: true`, `connections: 0` |
| SSH lại vào pod vừa restore | OK, `nvidia-smi` vẫn đúng lát HAMi 8192 MiB |
| checkpoint đời 3, đang có SSH | OK |
| pod mới → checkpoint → restore | OK, không hồi quy |

**Chỉ hai dòng, đừng copy nguyên `runc.conf` sang.** `action-script` được CRIU
**cộng dồn** chứ không thay thế, nên script trong `runc.conf` sẽ chạy thêm vào
action-script của CRI-O ở mọi lần restore của mọi pod trên node. `log-file` có thể
kéo log dump ra khỏi `userdata/dump.log`, đúng cái file runc trích vào thông báo
lỗi của kubelet. Còn `ext-mount-map auto` ở đường restore sẽ chồng lên các entry
tường minh CRI-O sinh cho HAMi, che mất lỗi thiếu mapping thay vì để nó fail rõ.

**Phải đặt trên mọi node định checkpoint/restore.** Dump có `tcp-close` đóng dấu
cờ `tcp_close` vào inventory của image (`criu/image.c:385`); lúc restore mà thiếu
option đó thì CRIU fail cứng với `Need to set the --tcp-close options.`
(`criu/image.c:93`). Node nhận tar phải có `tcp-close`, từ `runc.conf` hay
`default.conf` đều được.

**Cách đã thử và không chạy:** khai `org.criu.config: /etc/criu/runc.conf` trong
annotation của pod restore. Annotation từ pod spec xuống tới OCI spec thật (kiểm
bằng một annotation probe đi kèm), nhưng `writeDeviceRestoreMetadata()` gọi
`ctrSpec.AddAnnotation` sau đó và đè lên bằng đường dẫn của chính nó. Đã đo: vẫn
fail đúng chỗ cũ.

### Vì sao origin-vscode-terminal không dính lỗi này

[origin-vscode-terminal](../vscode-server/hami/origin-vscode-terminal/) checkpoint
container `trainer`, mà trainer là `exec tini -s -- sleep infinity`: không listen,
không kết nối ra ngoài, job chạy detached dưới PID 1. Mọi kết nối TCP nằm ở
container `vscode` (code-server) và container đó không bao giờ bị checkpoint.
Terminal vào trainer thì đi bằng `kubectl exec`, socket nằm ở conmon phía host
chứ không nằm trong container, nên CRIU không thấy inet socket nào. Ở đó có hay
không có `tcp-close` cũng như nhau.

This pod is the opposite: the SSH server is part of the dumped process tree
(PID 1 itself in v1, a child of PID 1 in v2), holding the LISTEN socket and one
ESTABLISHED socket per client. It cannot be moved to another container.

### Zombie trong image

`cnlab-sshd` không reap con mồ côi. Session SSH chết để lại tiến trình reparent
về PID 1, nằm lại dạng `<defunct>` và mang theo session leader đã chết:

```
PID  PPID  PGID  SID  COMMAND
 92     1    92   51  [python] <defunct>
```

Những zombie này **không** làm hỏng dump — CRIU seize chúng (`Seized task ...,
state 2`) rồi đi tiếp, và chúng đã đi trọn một vòng checkpoint/restore. Nhưng
trainer của origin-vscode-terminal chạy `tini -s` chính vì zombie trong image
từng làm restore deadlock ở `CR_STATE_RESTORE_SIGCHLD`, nên vẫn đáng để mắt với
pod sống lâu.

## Xoá

```bash
kubectl delete pod cnlab-sshd-gpu cnlab-sshd-test -n anhvt-cr --ignore-not-found
kubectl delete secret cnlab-sshd-test-keys -n anhvt-cr --ignore-not-found
```

Pod GPU giữ một lát GPU của `gpu-1` tới khi bị xoá — nhớ xoá khi dùng xong.
Port-forward thì tắt bằng Ctrl-C ở terminal đang giữ nó.

## Pod này chứng minh điều gì

| Thành phần | Mục đích |
|---|---|
| init container `provision-sshd` | Copy binary từ image cnlab-sshd (alpine) sang emptyDir dùng chung — đúng vai trò của init container thật trên platform |
| container `kernel` là `python:3.11-slim` | Image hoàn toàn khác (Debian/glibc) — chứng minh binary static chạy được trên image bất kỳ |
| `runAsUser: 100001` | UID tuỳ ý, không có trong `/etc/passwd` của image |
| `--user=cnlabuser` | Login name không tồn tại trong hệ thống, chỉ là alias |
| `--forward=loopback` | SSH vào pod không tunnel ra mạng cluster được (đã kiểm chứng với API server `192.168.40.246:6443`) |

## Bản GPU đã kiểm chứng được gì

Env trong session SSH **giống hệt từng byte** so với `kubectl exec`, kể cả các
biến HAMi:

```
CUDA_DEVICE_MEMORY_LIMIT_0=8192m
CUDA_DEVICE_SM_LIMIT_0=30
CUDA_DEVICE_MEMORY_SHARED_CACHE=/usr/local/vgpu/containers/.../....cache
NVIDIA_VISIBLE_DEVICES=void
PATH=/opt/conda/bin:...
```

Đây đúng là điều README của cnlab-sshd hứa: session dùng shell thường chứ
không phải login shell, nên không có `/etc/profile` nào ghi đè môi trường
container. Hệ quả cụ thể:

- `nvidia-smi` báo `Tesla V100-PCIE-32GB, 8192 MiB` — thấy lát cắt HAMi, không
  phải cả card 32GB.
- `torch 2.10.0+cu128`, `cuda True`, device `Tesla V100-PCIE-32GB`.
- Giới hạn bộ nhớ **được ép thật** qua SSH: alloc 10GB bị chặn với
  `CUDA out of memory ... GPU 0 has a total capacity of 8.00 GiB`.

`CONDA_PREFIX` rỗng, nhưng đó là do image không set nó (chỉ set `CONDA_DIR`),
không phải cnlab-sshd làm mất — `kubectl exec` cũng rỗng y hệt.

## Lưu ý về cluster

Keep the `nodeSelector`; never let the scheduler pick the node. As of
2026-10-28 two nodes publish a HAMi ResourceSlice and both checkpoint and
restore this pod:

| Node | GPU | CPU | Role |
|---|---|---|---|
| `gpu-1` | Tesla V100-PCIE-32GB | AVX-512 | `pod-gpu-v2.yaml` starts here; restore target |
| `gpu-3` | RTX 5090 | no AVX-512 | restore target (the AVX2 caps in the manifest make this work) |

`storage-gpu-0` has no HAMi ResourceSlice. On 2026-10-20 it also reported
`Ready=True` with a kubelet that had stopped heartbeating; a pod sent there
stays `Pending` forever and needs `--force --grace-period=0` to delete.

**HAMi webhook ghi thật khi dry-run.** `kubectl apply --dry-run=server -f
pod-gpu-v2.yaml` làm webhook `mutate.hami.io` tạo luôn một `ResourceClaim` và bỏ
lại. Lần apply thật sau đó bị từ chối:

```
admission webhook "mutate.hami.io" denied the request: failed to create
ResourceClaim anhvt-cr/anhvt-cr-cnlab-sshd-gpu-kernel: ... already exists
```

Gỡ bằng `kubectl delete resourceclaim <ten> -n anhvt-cr` rồi apply lại. Dry-run
lẽ ra không được ghi gì — đáng báo cho người quản HAMi.

## Chưa giống pod kernel thật

The platform's real kernel pod has `tini` as PID 1, and `bootstrap-kernel.sh`
runs `ttyd` (port 7681), `cnlab-sshd` from `/opt/remote-dev/ssh/bin/` and
`launch_ipykernel.py` next to each other under it. Since v2 this pod has the
same shape (tini, with cnlab-sshd as one of its children), but runs only
cnlab-sshd. What matters for `drain`/CRIU is unchanged: processes started in
the background from an SSH session (`sleep 300 &`, `tmux`, `screen`) die with
the session and nobody can attach to them again. The pty itself does not fail
a checkpoint, see [Cạm bẫy đã gặp](#cạm-bẫy-đã-gặp). The fix is in
[FluidCR trong pod này](#fluidcr-trong-pod-này): jobs run detached under PID 1
with their stdio in a log file.

## FluidCR trong pod này

Pod GPU chạy FluidCR theo đúng cách container `trainer` của
[origin-vscode-terminal](../vscode-server/hami/origin-vscode-terminal/) chạy:
cài wheel offline lúc khởi động, thư mục checkpoint và log nằm trên writable
layer, job chạy detached dưới PID 1. Khác biệt duy nhất là terminal ở đây là
session SSH chứ không phải terminal của code-server.

| File | Vai trò |
|---|---|
| [workspace-pvc.yaml](workspace-pvc.yaml) | PVC `cnlab-workspace`, mount `/home/jovyan/work`, chứa `dist/*.whl` và `train.py` |
| [fluidcr-shell/fluidcr.bashrc](fluidcr-shell/fluidcr.bashrc) | rcfile của mọi session SSH interactive: `python x.py` chạy qua `fluidcr-launcher` dưới PID 1 |
| [fluidcr-shell/session-shell](fluidcr-shell/session-shell) | Shell truyền cho cnlab-sshd qua `--shell`; tự attach vào job chưa ai theo |
| [fluidcr-shell/install.sh](fluidcr-shell/install.sh) | Đẩy hai file trên thành ConfigMap `cnlab-fluidcr-shell` |
| [fluidcr-shell/exec-shell](fluidcr-shell/exec-shell) | Runs on the kubectl machine: the same session shell over `kubectl exec`, hung up when the client ends |

ConfigMap chỉ mount vào **init container**, init copy sang `/remote-dev`.
Container `kernel` — container bị dump — vì vậy không có thêm bind mount nào.

### Chuẩn bị (một lần)

```bash
kubectl apply -f workspace-pvc.yaml
D=$(ls -d /nfs/checkpoints/anhvt-cr-cnlab-workspace-*)
S=$(ls -d /nfs/checkpoints/anhvt-cr-vscode-workspace-origin-*)
cp -r "$S/dist" "$S/train.py" "$D/"
sudo chown -R 1000:100 "$D"

./fluidcr-shell/install.sh
```

### Dựng pod và kiểm tra

```bash
kubectl apply -f pod-gpu-v2.yaml
kubectl wait --for=condition=Ready pod/cnlab-sshd-gpu -n anhvt-cr --timeout=300s

kubectl logs -n anhvt-cr cnlab-sshd-gpu -c kernel --tail=20
# -> [startup] installing /home/jovyan/work/dist/fluidcr-0.3.7-py3-none-any.whl
#    Successfully installed fluidcr-0.3.7
#    cnlab-sshd: ... listening on [::]:2222 (user "cnlabuser", forwarding loopback)

kubectl exec -n anhvt-cr cnlab-sshd-gpu -c kernel -- ls -l /remote-dev
# -> cnlab-sshd, authorized_keys, fluidcr.bashrc, session-shell
```

The installation steps are the same for v1 and v2: the ConfigMap, the init
container and the files in `/remote-dev` did not change. Re-run
`./fluidcr-shell/install.sh` only after editing `fluidcr.bashrc` or
`session-shell`; `exec-shell` is not part of the ConfigMap.

Mở port-forward rồi SSH vào như mục [SSH vào](#ssh-vào), sau đó:

```bash
type -t python fluidcr-attach fluidcr-stop   # cả ba phải là "function"
echo $SHELL                                  # /remote-dev/session-shell
which python                                 # /opt/conda/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# -> Tesla V100-PCIE-32GB, 8192 MiB   (lát HAMi, không phải cả card)
```

Hai dòng cuối là phép kiểm tra quan trọng: rcfile nạp `~/.bashrc` chứ **không**
nạp `~/.profile`, nên session vẫn là shell thường và môi trường conda/HAMi của
container không bị file khởi động của login shell ghi đè.

### Chạy job

Trong session SSH:

```bash
cd ~/work
python train.py
```

Log stream ra terminal như job chạy tại chỗ, Ctrl+C vẫn dừng được, `$?` vẫn là
exit status của job. Nhưng process thì không nằm trong session:

```bash
kubectl exec -n anhvt-cr cnlab-sshd-gpu -c kernel -- ps -eo pid,ppid,sid,args --sort=pid
```

```
  1     0    1  /usr/bin/tini -s -- sleep infinity
 51     1    1  /remote-dev/cnlab-sshd serve ...
 52     1   52  sleep infinity
223    51  223  bash --rcfile /remote-dev/fluidcr.bashrc -i      <- session SSH
263     1  263  bash -c ... fluidcr-launcher ...                 <- PPID 1, SID riêng
265   263  263  fluidcr-launcher --debug python -u train.py
267   265  263  python -u train.py
270   223  223  bash --rcfile ...                                <- follower
272   270  223  tail -c +1 -f --pid=263 /home/jovyan/logs/train.log
```

### Process tree: v1 and v2

Both versions start the same way: `sh -c` installs the wheel, then `exec`s
`tini -s`, which stays PID 1 and reaps every orphan. They differ in the one
child tini watches; when that child exits, tini exits and the container ends.

| | v1 | v2 |
|---|---|---|
| exec line | `tini -s -- cnlab-sshd serve ...` | `cnlab-sshd serve ... &` then `tini -s -- sleep infinity` |
| tini watches | cnlab-sshd | `sleep infinity`, which never exits |
| cnlab-sshd exits | container ends, the job is killed | SSH is lost, the job keeps running |
| same layout as | - | the `trainer` container of vscode-split-hami.yaml, the platform kernel pod, `z-terminal-vitu.yaml` |

Measured on v2: `kill` of cnlab-sshd left the pod Running and the job
training, and tini reaped the server. Everything else (SSH sessions, the job
subtree, checkpoint/restore) behaves as in v1. Two side effects: on pod
deletion cnlab-sshd gets SIGKILL when tini exits instead of SIGTERM, and a
dead cnlab-sshd is not restarted, so the pod stays Ready without SSH.

### Shell over `kubectl exec`

`kubectl exec -it <pod> -- bash` does not load `fluidcr.bashrc`: the bash
reads only the image's `~/.bashrc`, so `python train.py` there runs on the
exec session's pty, not under FluidCR. Re-running `install.sh` does not change
that. Open the session shell instead, the same one cnlab-sshd runs for SSH:

```bash
kubectl exec -n anhvt-cr -it cnlab-sshd-gpu -- /remote-dev/session-shell
```

This loads `fluidcr.bashrc`, but leaves one gap: CRI-O keeps an exec session
running after its client is gone (closed terminal, dropped connection), and
never hangs it up. That session keeps following the job and holding the follow
lock, so no later SSH or exec session can attach. Leave it with `exit` (or
Ctrl-D) rather than closing the terminal. To free a session left behind, list
the processes with PPID 0 and send SIGHUP to the one running
`bash --rcfile /remote-dev/fluidcr.bashrc -i` (never to PID 1, that is tini):

```bash
kubectl exec -n anhvt-cr cnlab-sshd-gpu -c kernel -- ps -eo pid,ppid,etime,args | awk 'NR==1 || $2==0'
#   PID PPID ELAPSED COMMAND
#     1    0   07:14 /usr/bin/tini -s -- sleep infinity
#    97    0   06:16 /bin/bash
#   198    0   01:43 bash --rcfile /remote-dev/fluidcr.bashrc -i
kubectl exec -n anhvt-cr cnlab-sshd-gpu -c kernel -- kill -HUP 198
```

The session lets go of the job, which keeps running.

[fluidcr-shell/exec-shell](fluidcr-shell/exec-shell) closes the gap on its
own. Run it where kubectl runs, not in the pod:

```bash
./fluidcr-shell/exec-shell                       # pod cnlab-sshd-gpu in anhvt-cr
NS=anhvt-cr CONTAINER=kernel ./fluidcr-shell/exec-shell <pod>
```

It opens `/remote-dev/session-shell` through `kubectl exec -it`, tagged with a
session token. Once the client ends, for whatever reason, it sends SIGHUP to
that session's top process only, which is what cnlab-sshd does when an SSH
connection drops: the session lets go of the job and the job keeps running.
Inside the session everything is as over SSH: `python x.py` runs through
`fluidcr-launcher`, a job nobody follows is attached first, `fluidcr-stop`
stops it.

An exec session is not a descendant of the container's PID 1, so CRIU neither
dumps nor restores it. Measured: a checkpoint taken while a session was open
restored without it, and the follow lock it held was free in the restored
pod. Limitation: if `exec-shell` itself is killed with SIGKILL it cannot hang
the session up, and the session stays until the next restore.

After a restore an exec session is also the right place to touch the GPU from:
it carries the restored pod's HAMi limits, while SSH sessions inherit those of
the first pod in the chain (see
[Resume through `kubectl exec`](#resume-through-kubectl-exec-never-from-an-ssh-session)).

### Ngắt kết nối và bám lại

Đóng session SSH, hoặc rớt mạng, đều không làm job chết. Nó chỉ mất người theo
dõi (the same holds for a session opened with `exec-shell`):

```bash
kubectl exec -n anhvt-cr cnlab-sshd-gpu -c kernel -- \
  sh -c 'ps -eo pid,ppid,args | grep -E "train.py|tail -c" | grep -v grep'
# -> chỉ còn launcher và train.py, không còn tail
kubectl exec -n anhvt-cr cnlab-sshd-gpu -c kernel -- \
  flock -n /home/jovyan/.fluidcr/follow.lock true && echo "lock da nha"
```

SSH vào lại thì `session-shell` gọi `fluidcr-attach` trước prompt đầu tiên:
replay toàn bộ log rồi stream tiếp.

Muốn dừng job thật thì gõ `fluidcr-stop`. Đóng terminal không còn làm việc đó
nữa — đây là chỗ khác với bản code-server.

### Checkpoint / restore trọn vòng

**Bước park là bắt buộc.** Bỏ qua thì dump vẫn báo thành công nhưng restore
fail, xem [Cạm bẫy đã gặp](#cạm-bẫy-đã-gặp) bên dưới.

```bash
# 1. Park worker: worker nhả GPU, launcher đứng chờ ở lock, state nằm trong
#    memfd và đi theo memory image.
kubectl -n anhvt-cr exec cnlab-sshd-gpu -c kernel -- fluidcr-ctrl checkpoint --rank all
kubectl -n anhvt-cr exec cnlab-sshd-gpu -c kernel -- tail -3 /home/jovyan/logs/train.log
# -> [Launcher] Checkpoint held in memory (484.4 MB).
#    [Launcher] Lock at /home/jovyan/checkpoints/103/lock. Waiting for controller...

# 2. Xác nhận không còn fd nào trỏ vào shared region của HAMi.
kubectl -n anhvt-cr exec cnlab-sshd-gpu -c kernel -- sh -c \
  'for p in $(ls /proc | grep -E "^[0-9]+$"); do
     ls -l /proc/$p/fd 2>/dev/null | grep -q vgpu && echo "pid $p giu fd vgpu"; done; echo scan done'

# 3. Dump, through the kubelet of the node the pod is on.
./checkpoint-pod-terminal.sh          # in ra đường dẫn tar trên node đó

# 4. Dán tar vào annotation trong restore-pod-gpu-v2.yaml. Set
#    kubernetes.io/hostname to the target node, and gpumem / gpucores to the
#    slice the restored job should get (they may differ from the checkpoint's).
kubectl delete pod cnlab-sshd-gpu -n anhvt-cr
kubectl create -f restore-pod-gpu-v2.yaml
kubectl wait --for=condition=Ready pod/cnlab-sshd-gpu -n anhvt-cr --timeout=300s
```

**Restoring on another node.** The tar is a local file of the node that took
the dump. Copy it to the same path on the target node, owned by root, before
step 4, and check that both copies match:

```bash
T=/var/lib/kubelet/checkpoints/checkpoint-cnlab-sshd-gpu_anhvt-cr-kernel-<timestamp>.tar
# gpu-1 -> gpu-3 (run on gpu-1)
sudo cat "$T" | ssh ubuntu@192.168.40.209 "cat > /tmp/ckpt.tar"
ssh -t ubuntu@192.168.40.209 "sudo mv /tmp/ckpt.tar $T && sudo chmod 600 $T"
# gpu-3 -> gpu-1 (run on gpu-1)
ssh ubuntu@192.168.40.209 "sudo cat $T" | sudo tee "$T" > /dev/null
sudo sha256sum "$T"; ssh ubuntu@192.168.40.209 "sudo sha256sum $T"
```

Every node involved needs the patched CRI-O and `tcp-close` in
`/etc/criu/default.conf` (see the section above). A tar restored on another
node and checkpointed again is a second-generation one (`restored: true` in its
`config.dump`); it restores the same way.

Xác nhận đây là restore thật, không phải pod khởi động mới:

```bash
kubectl get pod cnlab-sshd-gpu -n anhvt-cr -o jsonpath='{.metadata.creationTimestamp}{"\n"}'
kubectl exec -n anhvt-cr cnlab-sshd-gpu -c kernel -- /remote-dev/cnlab-sshd status
# started_at phải SỚM HƠN creationTimestamp; host_key_fingerprint giữ nguyên
```

`cnlab-sshd status` may report `sshd is not running (status is 20s old)` for
the first two seconds after a restore: the restored `state.json` still carries
the time of the dump, and the daemon rewrites it every 2 s. Retry, it is not a
failure.

Then resume, through `kubectl exec`, before anything in the pod touches the
GPU:

```bash
kubectl -n anhvt-cr exec cnlab-sshd-gpu -c kernel -- fluidcr-ctrl resume --all
kubectl -n anhvt-cr exec cnlab-sshd-gpu -c kernel -- tail -3 /home/jovyan/logs/train.log
kubectl -n anhvt-cr exec cnlab-sshd-gpu -c kernel -- \
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader   # the new gpumem
```

On gpu-1 and gpu-3 (patched CRI-O, see the `crio-hami-exec-env-fix` notes) with
wheel 0.3.7, `fluidcr-ctrl resume` first creates HAMi's shared region with the
limits of the restored pod's claim, so the respawned worker gets the new slice.
The manual symlink and seed steps of
[../vscode-server/hami/README.md](../vscode-server/hami/README.md) are only
needed on a node with an older CRI-O build.

Launcher respawn worker từ state trong memfd và job chạy tiếp từ đúng step đã
park. Session SSH mở sau đó tự bám vào job — đây là thứ tương đương với việc
extension của code-server mở lại terminal của job sau restore.

#### Resume through `kubectl exec`, never from an SSH session

Before releasing the lock, `fluidcr-ctrl resume` creates HAMi's shared region
by running `nvidia-smi` with its own environment. The memory and SM limits of
that process are written into the region, and every CUDA process in the pod
reads them from there for the rest of the pod's life.

| Started from | `CUDA_DEVICE_MEMORY_LIMIT_0` |
|---|---|
| `kubectl exec` (and `exec-shell`) | the claim of the restored pod (`gpumem` in `restore-pod-gpu-v2.yaml`) |
| SSH session | the claim of the first pod in the chain |

cnlab-sshd is part of the process tree CRIU brings back, so every session it
spawns inherits the environment the container had when it was first created,
whatever the restore manifest asks for. Resuming from SSH locks that old limit
in.

Measured on gpu-3, 2026-10-23: checkpoint taken at 8192 MiB, restored with
`gpumem: 12192`, `fluidcr-ctrl resume --all` typed in an SSH session. The
region was written with 8192 MiB, and `nvidia-smi` showed 8192 MiB from SSH and
from `kubectl exec` alike. The same happens with anything that touches the GPU
over SSH before the resume (`nvidia-smi`, `torch.cuda`).

- Resume from outside, as in the block above:
  `kubectl -n anhvt-cr exec cnlab-sshd-gpu -c kernel -- fluidcr-ctrl resume --all`.
- Use the GPU over SSH only after that. Once the region exists, sessions read
  the limit from it and see the new value, even though their environment
  still shows the old one.
- A pod that already got the old limit cannot be corrected in place: delete it,
  restore again from the same tar and resume through `kubectl exec`.

To see the difference, compare
`kubectl -n anhvt-cr exec cnlab-sshd-gpu -c kernel -- sh -c 'env | grep CUDA_DEVICE_MEMORY_LIMIT_0'`
with `env | grep CUDA_DEVICE_MEMORY_LIMIT_0` typed over SSH.

### Kết quả đo trên gpu-1, 2026-10-21

| Phép đo | Kết quả |
|---|---|
| Cài wheel lúc khởi động | `Successfully installed fluidcr-0.3.7` |
| rcfile nạp trong session interactive | `python`, `python3`, `fluidcr-attach`, `fluidcr-stop` đều là function |
| Môi trường container còn nguyên | `/opt/conda/bin/python`, `Tesla V100-PCIE-32GB, 8192 MiB` |
| Job tách khỏi session | PID 263, PPID 1, SID 263, không phải SID 223 của session |
| Giết client SSH | job chạy tiếp, follow lock được nhả |
| SSH vào lại | replay log từ Step 0 rồi stream live |
| Restore | `started_at` 07:03:45Z < `creationTimestamp` 07:07:00Z, host key trùng |
| Resume | worker respawn từ 484.4 MB, train tiếp |
| SSH vào pod vừa restore | tự attach, replay 88 dòng rồi stream live |

### Measured with v2 on gpu-1 and gpu-3, 2026-10-28

Job started through `exec-shell`, then five checkpoint/restore cycles, each
with park, dump, tar copy when the node changes, restore with a new slice, and
`fluidcr-ctrl resume --all` over `kubectl exec`:

| Gen | Path | gpumem / cores | Region after resume | nvidia-smi | Alloc probe | Resumed at |
|---|---|---|---|---|---|---|
| 0 | fresh on gpu-1 V100 | 8192 / 30 | - | - | - | parked at 960 |
| 1 | gpu-1 -> gpu-3 RTX 5090 | 12288 / 50 | 12288 / 50 | 12288 MiB | 7.50 GiB | step 970 |
| 2 | gpu-3 -> gpu-3 | 20480 / 40 | 20480 / 40 | 20480 MiB | 15.50 GiB | step 1780 |
| 3 | gpu-3 -> gpu-1 | 6144 / 30 | 6144 / 30 | 6144 MiB | 2.00 GiB | step 2382 |
| 4 | gpu-1 -> gpu-1 | 16384 / 60 | 16384 / 60 | 16384 MiB | 12.00 GiB | step 2540 |
| 5 | gpu-1 -> gpu-3 | 8192 / 30 | 8192 / 30 | 8192 MiB | 3.50 GiB | step 2765 |

The probe is what a new process could still allocate next to the worker
(about 3.7 GiB), so probe plus worker matches each new limit. Every restore
brought the v2 tree back with the same PIDs and the cnlab-sshd `started_at` of
gen 0, one HAMi region each time (absent before resume), equal tar checksums on
both nodes and no SIGILL. After gen 5, both `exec-shell` and SSH through the
NodePort on gpu-3 attached to the job. Earlier the same day, three restores on
gpu-1 alone (8192 -> 12288 -> 6144 -> 16384, the job started over SSH) gave the
same results, with an alloc probe hitting OOM exactly at the 16 GiB limit.

### Cạm bẫy đã gặp

**Dump lúc worker CUDA đang chạy thì không restore được.** Dump báo thành công,
nhưng pod restore kẹt ở `RunContainerError` và `/tmp/criu.log` ghi:

```
267: Error (criu/files-reg.c:2353): Can't open file
  usr/local/vgpu/containers/<pod UID lúc checkpoint>_kernel/<uuid>.cache on restore
267: Error (criu/files.c:1221): Unable to open fd=4 id=0x93
(00.255174) Error (criu/cr-restore.c:2326): Restoring FAILED.
```

Worker giữ fd trên shared region của HAMi, mà đường dẫn đó mang pod UID lúc
checkpoint — pod restore có UID khác nên file không tồn tại. Cùng manifest,
cùng node, restore chạy ngay sau khi park worker. Đó là lý do bước 1 ở trên
không bỏ được.

**pty không chặn dump ở pod này.** Đây là lời giải cho hai chỗ ghi "chưa đo" ở
các mục trên. Đã đo: kubelet checkpoint thành công trong 34s trên pod **đã
restore** (dump đời 2), trong lúc có session SSH đang bám, pty `/dev/pts/0` do
`tail` giữ, và socket TCP ở trạng thái ESTABLISHED. Hai đầu pty đều nằm trong
container này, khác bản code-server nơi master thuộc conmon trên host. Vì vậy
lý do tách stdio của job ra khỏi pty không phải để dump chạy được, mà để job
sống sót qua việc mất kết nối và để session sau còn log đọc lại.

**`PTY allocation request failed on channel 0` from scripted SSH.** Seen with
`TERM=dumb` on 2026-10-21, and again on 2026-10-28 for the first two `ssh -tt`
attempts to a freshly started pod. It is not a plain TERM check: on 2026-10-28
the same cnlab-sshd binary accepted `TERM=dumb` on the host and in the pod,
with and without `--shell`, and `validTerm()` in the cnlab-sshd source accepts
it too. Cause still unknown. Setting `TERM=xterm-256color` in scripts has
always worked.
