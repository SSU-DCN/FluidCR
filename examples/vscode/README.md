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

# Cắt đường ra tới coderd trong netns của pod TRƯỚC khi xoá. Không làm bước này thì
# agent gốc kịp báo lifecycle `off` và nút VS Code Desktop hỏng vĩnh viễn — xem
# *Những cái bẫy*. Netns của pod restore là netns mới, không cần dọn rule.
CODERD=$(kubectl exec -n $NS $POD -c dev -- sh -c 'tr "\0" "\n" < /proc/1/environ' \
  | sed -n 's|^CODER_AGENT_URL=http://\([^:/]*\).*|\1|p')
CID=$(kubectl get pod -n $NS $POD -o jsonpath='{.status.containerStatuses[0].containerID}' | sed 's|cri-o://||')
HPID=$(sudo crictl inspect "$CID" | python3 -c 'import json,sys; print(json.load(sys.stdin)["info"]["pid"])')
sudo nsenter -t "$HPID" -n iptables -I OUTPUT -d "$CODERD" -j DROP

kubectl delete pod -n $NS $POD
kubectl create -f /tmp/restore-pod-vscode.yaml
kubectl wait --for=condition=Ready pod/$POD -n $NS --timeout=300s
kubectl exec -n $NS $POD -c dev -- tail -20 /tmp/train.log
```

## Kết nối lại VS Code sau restore

Pod dựng từ checkpoint không có `~/.vscode-server` nếu ảnh được tạo từ pod chưa từng mở
VS Code. Remote-SSH phải cài lại từ đầu, mất khoảng hai phút.

**Nướng sẵn server vào ảnh checkpoint.** Mở VS Code vào workspace một lần, **đóng cửa sổ
lại**, rồi mới checkpoint. Ảnh sẽ mang theo server và mọi lần restore sau lên gần như tức
thì. Đóng trước khi dump vì nếu vscode-server còn sống thì CRIU phải dump cả cây node của
nó — chưa kiểm chứng việc đó dump được, mà lợi ích nằm ở file trên đĩa chứ không phải
process đang chạy.

Đường dẫn cần giữ phụ thuộc version Remote-SSH. Với Remote-SSH 0.128.0 +
`remote.SSH.useExecServer = true` thì nó dùng layout CLI:

    /root/.vscode-server/cli/servers/Stable-<commit>/     <- cái này
    /root/.vscode-server/bin/<commit>/                    <- layout cũ, KHÔNG dùng

Kiểm trước khi dump:

```bash
kubectl exec -n $NS $P -c dev -- ls -d /root/.vscode-server/cli/servers/Stable-*
kubectl exec -n $NS $P -c dev -- ps -eo pid,args | grep -i code-server   # phải rỗng
```

Thư mục này gắn với **đúng một commit**. VS Code trên máy client tự cập nhật là commit đổi
và server trong ảnh thành vô dụng. Tắt auto-update, hoặc tạo lại checkpoint sau mỗi lần
VS Code lên version.

`kernel.io_uring_disabled=2` **không** phá node của VS Code server — đã kiểm, node v24.18.1
và `code-server --version` đều exit 0. Giữ server trong ảnh là an toàn.

**Container không tải được server, và đó là bình thường.** Log Remote-SSH sẽ có:

    Downloading with curl
    curl: (28) Failed to connect to update.code.visualstudio.com port 443 ... timed out
    Trigger local server download

Rồi nó quay về đường máy client tải rồi `scp` sang, khoảng 2 phút. Chạy được, chỉ chậm.
Thêm một lý do nên nướng server vào ảnh.

### Bẫy: bấm nút VS Code Desktop khi VS Code đang đóng

Triệu chứng: `Setting up SSH Host ...: Initializing VS Code Server` treo vĩnh viễn, bấm
lại nút không có tác dụng gì.

Nhận biết chắc chắn — Output panel, channel **Remote - SSH**, dòng cuối là

    > OpenSSH_for_Windows_9.5p2, LibreSSL 3.8.2

và **không** có `Running script with connection command` phía sau. Channel **Extension
host** sẽ đếm vô hạn:

    [resolveAuthority(ssh-remote,1)][1403379ms] waiting...

Cơ chế: sau khi tìm được `ssh.exe`, Remote-SSH cần mở một terminal của VS Code để chạy
`type <script>.sh | ssh -T -D <port> <host> sh`. Nếu URL `vscode://` khởi động cả ứng dụng
từ đầu, resolver chạy ~1.4 giây sau đó và xin terminal khi hạ tầng terminal chưa dựng xong,
rồi đợi mãi. Khi VS Code đã mở sẵn thì bước đó xong trong 41 ms.

Nó không tự khỏi được: `resolveAuthority` là **một promise cho mỗi remote authority**, đang
pending thì mọi lần bấm sau gắn vào đúng promise đó — log ghi `attempt 1` suốt, không bao
giờ lên `attempt 2`.

Quy tắc:

- **Mở VS Code lên trước, rồi mới bấm nút trên web.**
- Đã treo thì `Ctrl+Shift+P` -> `Developer: Reload Window`. Còn treo nữa thì
  `Remote-SSH: Kill VS Code Server on Host` rồi kết nối lại.
- Đường không vướng bẫy này: `coder config-ssh`, rồi `Remote-SSH: Connect to Host...` từ
  trong một cửa sổ VS Code đang mở.

**Đừng đi tìm ở những chỗ này.** Đã loại từng cái bằng thực nghiệm:

| nghi phạm | phán quyết |
|---|---|
| bản thân checkpoint/restore | agent `connected/ready`, `coder ssh` vào được, exit 0 |
| banner của shell trong image | chỉ hiện ở shell interactive; chế độ pipe-script của Remote-SSH sạch |
| `kernel.io_uring_disabled=2` | node v24.18.1 + `code-server --version` exit 0 |
| `remote.SSH.useLocalServer = false` | lần thành công vẫn để `false` |
| `remote.SSH.enableDynamicForwarding` | chuỗi SOCKS chạy tốt: `58265 -> socks 55224 -> remote 39099` |
| thiếu server trong container | lần thành công tự tải mới, `didLocalDownload==1` |
| config phía client | hai lần thử dump ra setting giống nhau từng dòng |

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

**Xoá pod sẽ làm coderd chốt lifecycle của agent thành `off`, và
`--grace-period=0 --force` KHÔNG cứu được.** Hậu quả thấy được ở nút
**VS Code Desktop**:

    Failed to open workspace
    Invalid lifecycle state 'off' for <user>/<workspace>/main

Extension Coder cho VS Code kiểm tra `lifecycle_state` ở phía client và chỉ nhận
`ready`/`starting`.

Cơ chế: CRI-O dump với `--leave-running`, nên container gốc vẫn sống sau khi
checkpoint. `kubectl delete pod` gửi SIGTERM, agent gốc chạy nhánh shutdown và báo
`shutting_down` rồi `off` lên coderd. Chuyện đó xảy ra *sau* thời điểm dump, nên
agent nằm trong ảnh checkpoint không hề biết. Lúc restore nó nối lại bình thường
(`status = connected`), nhưng memory của nó nói "lifecycle = ready, đã báo xong",
mà routine `report lifecycle` chỉ push khi có thay đổi — nên nó không gửi gì nữa.
Coderd đứng ở `off` vĩnh viễn.

Đây là một lớp vấn đề chung, không riêng lifecycle: **checkpoint đóng băng cái nhìn
của agent về thế giới, nên mọi thứ container gốc làm sau thời điểm dump đều gây lệch
state với control plane.**

Nhìn thấy độ lệch bằng `coder show <workspace>`:

    main (linux, amd64)   ⦿ connected   ✘ agent is shutting down
                          ^ status: OK  ^ lifecycle_state: off

Hoặc đọc thẳng hai trường đó từ API, chính xác hơn vì UI gộp chúng vào một banner
duy nhất:

```bash
D=~/snap/coder/current/.config/coderv2      # đường dẫn khi cài coder bằng snap
WS=anhvt-vscode
curl -s -H "Coder-Session-Token: $(cat $D/session)" \
     "$(cat $D/url)/api/v2/users/me/workspace/$WS" | python3 -c '
import json, sys
w = json.load(sys.stdin)
for r in w["latest_build"]["resources"]:
    for a in r.get("agents") or []:
        print(a["name"], a["id"], a["status"], a["lifecycle_state"], a["health"])'
```

    main ffd22e64-...  connected  off  {"healthy": False, "reason": "agent is shutting down"}

Đối chiếu phía agent, trong container:

```bash
grep "reporting lifecycle state" /tmp/coder-agent.log | tail -3
```

Dòng cuối là `READY` từ trước lúc checkpoint; sau mốc restore không còn dòng nào.

`--grace-period=0 --force` **không** giúp gì — kubelet vẫn gửi SIGTERM trước. Đo trên
gpu-1 bằng một pod thử đặt `trap '...' TERM`:

    delete issued  08:57:01.449
    GOT_SIGTERM    08:57:01.xxx

Grace period là thời gian *tối đa* chờ trước khi SIGKILL, không phải công tắc bỏ qua
SIGTERM; kubelet còn kẹp nó lên một mức sàn. Nhánh shutdown của agent chạy trong vài
millisecond nên luôn kịp báo.

Cách chặn được: **cắt đường ra tới coderd trong netns của pod, ngay trước khi xoá** —
xem khối lệnh ở *Quy trình restore*. Báo cáo `off` không tới được đích, coderd giữ
nguyên `ready`, khớp với memory mà agent restore mang theo.

Đã kiểm đầu-cuối bằng hai vòng checkpoint/restore giống nhau trên cùng pod, chỉ khác
đúng một bước:

| | trước khi xoá | sau restore |
|---|---|---|
| vòng 1 | xoá pod thường | `status=connected lifecycle=off healthy=False` → `✘ agent is shutting down` |
| vòng 2 | chặn egress rồi xoá | `status=connected lifecycle=ready healthy=True` → `✔ healthy` |

Vòng 2, coderd giữ nguyên `ready_at` từ trước lúc checkpoint và chỉ cập nhật
`disconnected_at`/`last_connected_at` quanh mốc restore — đúng hành vi mong muốn.
Training resume bình thường ở cả hai vòng; netns của pod restore sạch, không mang
theo rule DROP.

Nếu đã lỡ để agent báo `off` thì không sửa được tại chỗ: muốn nó báo lại lifecycle
thì phải restart nó, mà nó là PID 1 của container — kill là mất container và mất luôn
job đang chạy. Đường vòng chắc chắn nhất, và cũng là cách nên dùng hằng ngày vì không
phải làm gì mỗi lần restore, là bỏ qua extension Coder:

```bash
coder ssh <workspace>.main --wait=no
# hoặc: coder config-ssh, rồi mở bằng Remote-SSH thay vì nút Coder
```

Đừng dùng `coder restart` để dọn `off`. Mỗi build tạo một **bản ghi agent mới** trong
coderd — đã thấy UUID đổi từ `ffd22e64-…` sang `0bcde8c2-…` sau một lần build. Ảnh
checkpoint mang token của bản ghi cũ trong memory, nên coi một file tar là **chỉ dùng
được trong phạm vi build đã sinh ra nó**. (Log Terraform ghi `coder_agent.main: Drift
detected (update)` chứ không phải replace, nên chưa rõ giá trị token có thật sự đổi
hay không — tôi không kiểm được điều đó; nhưng bản ghi agent thì đổi chắc chắn.)

**Banner "Workspace agents are not connected" là chuyện khác.** `tcp-close` giết mọi
kết nối TCP lúc restore, nên coderd mất heartbeat vài giây trước khi agent tự dial
lại; log agent ghi `connected to coordination RPC` khi xong. Banner còn hiện là UI
cũ đọng lại, refresh trang là hết. `coder show` báo `connected` thì phía agent đã ổn.

**Đừng tạo pod bằng tay khi Coder đang có build chạy.** Terraform và bạn tranh nhau
cùng một tên pod, và Terraform thua:

    kubernetes_pod.workspace[0]: Creating...
    Error: pods "coder-anhvt-anhvt-vscode" already exists
    Cleaning Up

Build lỗi ở bước tạo pod, workspace treo ở trạng thái `Started` mà không có pod nào, và
phải `coder restart` mới dựng lại được. Kiểm trước khi `kubectl create`/`apply`:

```bash
coder list | grep anhvt-vscode      # LAST BUILT vài giây => có build vừa chạy, đợi
```

**`pod-godebug.yaml` và `restore-pod-vscode.yaml` là file sinh ra, không commit.** Cả hai
nằm trong `.gitignore` vì chứa `CODER_AGENT_TOKEN` dạng plaintext. Chúng cũng hết hạn sau
mỗi `coder restart`: tên configmap shared-GPU đổi suffix và bản ghi agent đổi. Dựng lại
bằng `set-env-pod-vscode.sh` / `restore-pod-vscode.sh` thay vì sửa tay.

**`coder restart <workspace>` là đường lùi đáng tin cậy.** Nó dựng lại pod từ
template với configmap mới, và xoá mọi env đã thêm bằng tay.
