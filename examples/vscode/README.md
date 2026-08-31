# Checkpoint pod VS Code workspace của Coder

Tài liệu tham chiếu cho `checkpoint-pod-vscode.sh`, `restore-pod-vscode.sh` và
`set-env-pod-vscode.sh`.

Container workspace của Coder chứa nhiều thứ hơn là job training: cả Coder agent
lẫn VS Code server đều chạy bên trong, và mỗi cái dùng một tính năng kernel mà
CRIU không dump được. Phải xử lý cả hai thì kubelet checkpoint API mới thành công.

## Đọc lỗi ở đâu

Kubelet checkpoint API gộp mọi thất bại vào cùng một chuỗi:

    criu failed: type DUMP errno 0

Thông báo này không mang thông tin gì. Lỗi thật nằm trong `/tmp/criu.log`
(đặt bởi `log-file` trong `/etc/criu/runc.conf`); file `userdata/dump.log`
của từng container thì rỗng.

    sudo grep "Error (" /tmp/criu.log | grep -v cuda_plugin | tail

Các dòng `cuda_plugin: Could not find restore thread` là nhiễu vô hại, xuất hiện
trên mọi tiến trình. Dump thành công kết thúc bằng `Dumping finished successfully`.

## Chướng ngại 1: MPTCP trong Coder agent

Coder agent là binary Go. Go từ 1.21 mở listener bằng MPTCP mặc định, và CRIU 4.2
không dump được socket có `IPPROTO_MPTCP` (proto 262):

    Error (criu/sk-inet.c:137): inet: Unsupported proto 262 for socket ...

Cách khắc phục: đặt `GODEBUG=multipathtcp=0` trong **env của pod container**.

```yaml
env:
  - name: GODEBUG
    value: "multipathtcp=0"
```

Bắt buộc phải là env của pod, không phải `coder_agent.env`: Go đọc GODEBUG lúc
process khởi tạo, mà agent đã chạy rồi khi Coder gửi agent env xuống. Đặt
`sysctl net.mptcp.enabled=0` trên host cũng vô tác dụng, vì sysctl đó thuộc
network namespace và mọi netns mới đều mặc định về 1 trên kernel 5.15 — nhưng ghi
thẳng vào netns của pod thì được, xem cách B bên dưới.

Chỗ đặt lâu dài: env của container trong `kubernetes_pod` ở template Coder
(`k8s-gpu-workspace/main.tf`, cạnh block `CODER_AGENT_TOKEN`).

Kiểm tra bằng cách xác nhận không còn dòng `mptcp` nào:

```bash
sudo nsenter -t "$(pgrep -f 'coder agent --no-reap')" -n ss -tlnM
```

### Đặt tạm, khi chưa sửa được template

Env của một pod đang chạy là bất biến: `kubectl set env` không áp dụng cho Pod, và
sửa GODEBUG trong container cũng vô nghĩa vì agent đã khởi tạo xong. Hai đường vòng
dưới đây đều phải dựng lại tiến trình agent, nên đều làm mất những gì đang chạy
trong container — chạy chúng *trước* khi khởi động job training.

**Cách A — dựng lại pod từ chính spec của nó, có chèn env.** Bốn bước; chạy tay
từng bước để thấy rõ bước nào làm gì.

Bước 1 — gỡ `ownerReferences` của các configmap shared-GPU. Chúng thuộc sở hữu của
Pod, không gỡ thì xoá pod là chúng đi theo và pod mới chết với
`CreateContainerConfigError` (xem *Những cái bẫy*). Chạy lần thứ hai sẽ báo lỗi vì
đã gỡ rồi, bỏ qua được:

```bash
NS=anhvt-dcn-ssu-ac-kr
POD=coder-anhvt-anhvt-vscode

for cm in $(kubectl get cm -n $NS -o name | grep shared-gpu); do
  kubectl patch -n $NS $cm --type=json \
    -p '[{"op":"remove","path":"/metadata/ownerReferences"}]'
done
```

Bước 2 — lấy spec của pod đang sống. Đây là spec sau khi webhook RunAI đã sửa, nên
nó mang sẵn tên configmap và node đúng; dựng lại từ template thì không có:

```bash
kubectl get pod -n $NS $POD -o yaml > /tmp/pod.live.yaml
```

Bước 3 — gỡ các trường runtime rồi chèn env. `uid`, `resourceVersion`,
`creationTimestamp`, `generation` là dấu vết của bản ghi cũ trong etcd. API server
không từ chối chúng, nó ghi đè lặng lẽ khi create (kiểm bằng `--dry-run=server` trên
k8s 1.35: uid mới, `resourceVersion` rỗng, `status` bị bỏ qua). Gỡ đi để file đọc
được như một manifest, và để một `kubectl apply` về sau không vướng 409 Conflict vì
`resourceVersion` cũ. `managedFields` thì kubectl đã tự ẩn, `selfLink` thì API server
bỏ từ 1.20 — không cần liệt kê:

```bash
python3 - <<'PY'
import yaml

pod = yaml.safe_load(open("/tmp/pod.live.yaml"))
for key in ("uid", "resourceVersion", "creationTimestamp", "generation"):
    pod["metadata"].pop(key, None)
pod.pop("status", None)

# Chỉ có nếu pod hiện tại được dựng bằng restore-pod-vscode.sh. Giữ lại thì
# kubectl create sẽ restore checkpoint cũ thay vì khởi động sạch.
pod["metadata"].get("annotations", {}).pop("checkpoint-restore.crio.io/dev", None)

env = pod["spec"]["containers"][0].setdefault("env", [])
env[:] = [e for e in env if e.get("name") != "GODEBUG"]
env.append({"name": "GODEBUG", "value": "multipathtcp=0"})

yaml.safe_dump(pod, open("/tmp/pod-godebug.yaml", "w"))
PY
```

Bước 4 — thay pod. Pod mới giữ nguyên tên, node, PVC và các configmap:

```bash
kubectl delete pod -n $NS $POD
kubectl create -f /tmp/pod-godebug.yaml
kubectl wait --for=condition=Ready pod/$POD -n $NS --timeout=300s
kubectl exec -n $NS $POD -c dev -- printenv GODEBUG
```

`set-env-pod-vscode.sh` gói đúng bốn bước này, và dừng lại sau bước 3 — hai lệnh
của bước 4 nó chỉ in ra.

**Cách B — tắt MPTCP trong netns của pod, rồi restart container.** Không cần GODEBUG
chút nào. Netns thuộc về pod sandbox chứ không thuộc container: CRI-O ghim nó thành
file trong `/var/run/netns/`, nên sysctl đặt vào đó vẫn còn sau khi container restart.
Agent khởi động lại sẽ tạo socket `IPPROTO_MPTCP` không thành công (`ENOPROTOOPT`) và
tự lùi về TCP thường — Go xử lý sẵn fallback này, không báo lỗi.

```bash
# 1. tắt MPTCP trong netns của pod
sudo nsenter -t "$(pgrep -f 'coder agent --no-reap' | head -1)" -n \
  sysctl -w net.mptcp.enabled=0

# 2. ép container restart để agent mở lại listener trong netns đã tắt MPTCP
CID=$(kubectl get pod -n $NS $POD -o jsonpath='{.status.containerStatuses[0].containerID}' | sed 's|cri-o://||')
sudo crictl stop "$CID"
kubectl wait --for=condition=Ready pod/$POD -n $NS --timeout=300s

# 3. kiểm tra: không còn dòng mptcp nào
sudo nsenter -t "$(pgrep -f 'coder agent --no-reap' | head -1)" -n ss -tlnM
```

Cách này nhanh hơn và giữ được pod, IP, configmap lẫn PVC, nhưng lớp ghi của
container bị dựng lại từ image: `/root/.vscode-server` mất (VS Code tự tải lại khi
kết nối), còn `/home/coder/workspace` nằm trên PVC nên còn nguyên. Điều kiện là
`restartPolicy: Always` — đúng với pod này; nếu là `Never` thì pod chuyển sang
`Failed` chứ không restart. Đảo ngược bằng `sysctl -w net.mptcp.enabled=1`.

Cả hai cách đều biến mất sau `coder restart`, vì lúc đó pod được dựng lại từ template.

## Chướng ngại 2: io_uring trong VS Code server

Các tiến trình node của VS Code server ánh xạ `anon_inode:[io_uring]`, thứ CRIU
không thu thập được:

    Error (criu/proc_parse.c:502): Unknown shit 600 (anon_inode:[io_uring])

`UV_USE_IO_URING=0` **không** có tác dụng trên Node v24 / libuv 1.52: bỏ trống,
`0` và `1` đều cho ra cùng 6 mapping và 3 fd. Biến env đó chỉ ăn ở libuv
1.45-1.48; từ 1.49 libuv dùng io_uring để gộp `epoll_ctl` một cách vô điều kiện.
Nếu pod còn mang `UV_USE_IO_URING` thì nó vô tác dụng, có thể bỏ đi.

Ba cách loại bỏ io_uring, xếp theo phạm vi ảnh hưởng tăng dần:

1. **Tắt VS Code server trước khi checkpoint.** Không cần thay đổi cấu hình nào.
   Điều kiện là job training phải được tách khỏi terminal VS Code trước.
2. **`kernel.io_uring_disabled=2`** trên node. Có phạm vi toàn host, không thuộc
   namespace nào, nên ảnh hưởng mọi pod trên node đó. Chỉ chặn ring tạo mới, các
   ring đang mở vẫn chạy. Đảo ngược bằng `=0`. Giá trị mặc định là `0`.
3. **Seccomp profile dạng Localhost** trả ERRNO cho `io_uring_setup`, gắn vào pod.
   Đúng phạm vi nhất, nhưng cần đặt profile vào
   `/var/lib/kubelet/seccomp/profiles/` và tạo lại pod.

Quy trình bên dưới dùng cách 1.

## Điều kiện cần ở node

- CRI-O bật `enable_criu_support = true` (`/etc/crio/crio.conf.d/99-nvidia.conf`).
- `/etc/criu/runc.conf` có tối thiểu:

      tcp-close
      skip-in-flight
      log-file /tmp/criu.log
      external mnt[]
      ext-mount-map auto

  `tcp-close` và `skip-in-flight` là hai thứ giữ cho các kết nối TCP đang mở không
  làm hỏng dump. `external mnt[]` cùng `ext-mount-map auto` xử lý các mount CDI
  của NVIDIA.
- Một service account `checkpoint-sa` có quyền gọi kubelet checkpoint endpoint.

## Quy trình checkpoint

Đóng cửa sổ VS Code Remote trước. Nếu còn client kết nối, Coder agent sẽ dựng lại
server ngay và io_uring quay về.

```bash
NS=anhvt-dcn-ssu-ac-kr
POD=coder-anhvt-anhvt-vscode

# 1. Tách job training khỏi terminal VS Code, nếu không thì tắt VS Code server sẽ
#    giết luôn trainer.
kubectl exec -n $NS $POD -c dev -- pkill -f fluidcr-launcher || true
kubectl exec -n $NS $POD -c dev -- sh -c \
  'cd /home/coder/workspace && setsid nohup fluidcr-launcher --debug python -u train.py > /tmp/train.log 2>&1 < /dev/null &'
kubectl exec -n $NS $POD -c dev -- sh -c 'ps -o pid,ppid,comm -p $(pgrep -f fluidcr-launcher)'
# PPID phải bằng 1.

# 2. Tắt VS Code server.
kubectl exec -n $NS $POD -c dev -- sh -c 'pkill -f vscode-server' || true

# 3. Xác nhận trong container không còn io_uring.
CID=$(kubectl get pod -n $NS $POD -o jsonpath='{.status.containerStatuses[0].containerID}' | sed 's|cri-o://||')
CG=$(sudo find /sys/fs/cgroup/kubepods.slice -maxdepth 3 -name "crio-$CID.scope" -type d | head -1)
for p in $(sudo cat "$CG/cgroup.procs"); do
  n=$(sudo grep -c io_uring /proc/$p/maps 2>/dev/null) || continue
  [ "$n" != 0 ] && echo "PID $p $(sudo cat /proc/$p/comm) io_uring=$n"
done

# 4. Checkpoint. Chạy đúng một lần rồi đợi; một lần dump mất khoảng 30 giây.
./checkpoint-pod-vscode.sh
```

Container vẫn chạy tiếp: CRI-O truyền `--leave-running`. File tar nằm ở
`/var/lib/kubelet/checkpoints/`.

Không chạy checkpoint lần thứ hai khi lần đầu chưa xong. CRI-O pause container
trước khi dump, nên request thứ hai không pause được và báo lỗi gây hiểu nhầm
`container not running` / `container process not found`.

## Quy trình restore

`restore-pod-vscode.sh` dựng manifest restore từ pod đang sống, nên phải chạy
trước khi xoá pod.

```bash
./restore-pod-vscode.sh                       # hoặc truyền thẳng đường dẫn file tar
kubectl delete pod -n $NS $POD
kubectl create -f /tmp/restore-pod-vscode.yaml
kubectl wait --for=condition=Ready pod/$POD -n $NS --timeout=300s
kubectl exec -n $NS $POD -c dev -- tail -20 /tmp/train.log
```

## Những cái bẫy

**Xoá pod sẽ kéo theo các configmap GPU của nó.** Cặp configmap shared-GPU của
RunAI (`<pod>-<suffix>-shared-gpu-0` và `-0-evar`) mang `ownerReferences` trỏ vào
Pod. Xoá pod là chúng đi theo, và pod tạo lại sẽ chết với
`CreateContainerConfigError: configmap ... not found`. Webhook của RunAI không tạo
lại chúng, vì spec đã lưu mang sẵn annotation `runai/shared-gpu-configmap`. Gỡ
owner trước:

```bash
for c in $(kubectl get cm -n $NS -o name | grep shared-gpu); do
  kubectl patch -n $NS "$c" --type=json -p '[{"op":"remove","path":"/metadata/ownerReferences"}]'
done
```

Suffix đổi sau mỗi lần `coder restart`, nên phải kiểm tra lại mỗi lần. Configmap
mồ côi không bao giờ được dọn tự động, xong việc thì xoá tay.

**`coder restart <workspace>` là đường lùi đáng tin cậy.** Nó dựng lại pod từ
template với configmap mới, và xoá mọi env đã thêm bằng tay.
