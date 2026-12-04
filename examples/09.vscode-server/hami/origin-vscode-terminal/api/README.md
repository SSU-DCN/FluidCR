# API checkpoint / restore cho pod `vscode-origin`

Hai endpoint HTTP gói lại đúng luồng thủ công của biến thể này
([`../README.vi.md`](../README.vi.md) mục Checkpoint và Restore): `fluidcr-ctrl
checkpoint --rank all` trong terminal, rồi
[`../checkpoint-pod-vscode-server.sh`](../checkpoint-pod-vscode-server.sh) trên
node, rồi dán đường dẫn tar vào
[`../vscode-split-restore-hami.yaml`](../vscode-split-restore-hami.yaml) và apply.
API làm cả ba bước đó từ ngoài cụm, không cần ssh vào node và không cần sửa YAML
bằng tay. Namespace mặc định trong `deploy/` là `anhvt-cr`.

| File | Vai trò |
| --- | --- |
| `app/main.py` | Bề mặt HTTP. Hai route và `/healthz`. |
| `app/checkpoint.py` | Luồng checkpoint: đọc pod, gửi tín hiệu, chờ nhả GPU, dump. |
| `app/restore.py` | Luồng restore: dựng manifest, apply, chờ container start. |
| `app/manifest.py` | Đọc manifest ra khỏi pod và vá nó cho restore. Thuần hàm, không chạm cluster. |
| `app/workers.py` | Các lệnh `fluidcr-ctrl` chạy trong container, dùng chung cho cả hai luồng. |
| `app/kube.py` | Chỗ duy nhất chạm vào cluster: `kubectl` và endpoint `/checkpoint` của kubelet. |
| `deploy/` | ServiceAccount + RBAC, Deployment, Service NodePort. |

```
POST /api/v1/vscode/checkpoint/{namespace}/{pod}/{container}
POST /api/v1/vscode/restore/{namespace}/{pod}/{container}
GET  /healthz
```

Namespace, pod và container nằm trong URL, nên cùng một API phục vụ mọi pod;
bản này chỉ khác bản `../../../api/` ở ví dụ trong tài liệu và tên pod trong
test. Các object trong `deploy/` vì thế **trùng tên** với `../../../api/deploy/`,
và chỉ một trong hai thư mục được apply — thư mục này thay cho thư mục kia.

Cả hai endpoint đều chạy tới khi xong rồi mới trả lời — một phút tới mười lăm
phút — và **mọi giá trị trả về đều là string**, kể cả cờ (`"true"` / `"false"`),
không bao giờ là `null`. Trường chưa có giá trị là chuỗi rỗng.

## Một vòng đầy đủ

Câu trả lời của checkpoint **chính là** request của restore: nó mang theo node,
đường dẫn tar, và manifest của pod — đủ mọi thứ để dựng lại, mà API không phải
lưu gì cả.

```bash
curl -s -X POST http://192.168.40.246:30088/api/v1/vscode/checkpoint/anhvt-cr/vscode-origin/trainer > ck.json

kubectl delete pod vscode-origin -n anhvt-cr

curl -s -X POST http://192.168.40.246:30088/api/v1/vscode/restore/anhvt-cr/vscode-origin/trainer \
  --data-binary @ck.json -H 'Content-Type: application/json'
```

Giữ lấy `ck.json`: API không ghi nhớ lượt checkpoint nào, và pod bị xoá rồi thì
không còn chỗ nào đọc lại manifest được nữa.

## Trước khi gọi checkpoint: giữ trang editor mở

Ở biến thể này job gắn với terminal. Khi tab terminal đóng, hoặc khi không
cửa sổ nào nhận lại job trong 30 giây sau khi trang bị đóng, hàm
`_fluidcr_hangup` trong
[`../fluidcr-terminal/shell/fluidcr.bashrc`](../fluidcr-terminal/shell/fluidcr.bashrc)
gửi Ctrl+C cho job — kể cả khi job đang park chờ dump. Reload trang thì không:
job được chuyển sang terminal của cửa sổ mới.

Vì vậy trang editor phải mở từ lúc chạy job cho tới khi API trả lời. Đóng trang
giữa chừng thì job chết, không còn gì để dump, và API chờ hết `pause_timeout`
rồi trả `failed`.

## Checkpoint

```bash
curl -s -X POST http://192.168.40.246:30088/api/v1/vscode/checkpoint/anhvt-cr/vscode-origin/trainer
```

```json
{
  "status": "succeeded",
  "message": "checkpoint written on node gpu-1",
  "node": "gpu-1",
  "checkpoint_path": "/var/lib/kubelet/checkpoints/checkpoint-vscode-origin_anhvt-cr-trainer-....tar",
  "resume_after_checkpoint": "false",
  "pod_yaml": "apiVersion: v1\nkind: Pod\n..."
}
```

| Trường | Nghĩa |
| --- | --- |
| `status` | `succeeded` hoặc `failed`. |
| `message` | Một dòng: đã ghi được gì, hoặc dừng vì lý do gì. |
| `node` | Node chứa file tar. |
| `checkpoint_path` | File tar trên node đó. Rỗng nếu lượt đó không thành công. |
| `resume_after_checkpoint` | Đúng cờ đã truyền vào. |
| `pod_yaml` | Manifest của pod, để đưa lại cho restore. |

| Query | Mặc định | Vai trò |
| --- | --- | --- |
| `resume_after_checkpoint` | `false` | `true` thì chạy tiếp `fluidcr-ctrl resume --all`, kể cả khi dump hỏng. |
| `pause_timeout` | `330` | Số giây chờ worker nhả GPU. |
| `checkpoint_timeout` | `600` | Số giây đưa thẳng cho kubelet ở `?timeout=`. |

Mặc định `false`: job nằm yên trên lock, đúng trạng thái mà file tar mô tả, nên
dump lại được nếu bước dump hỏng. Cờ này chỉ vọng lại cái đã truyền vào; resume
có chạy được hay không thì đọc ở `message`.

### Bốn bước bên trong

1. **Đọc pod một lần.** Một lần `kubectl get pod` cho cả ba thứ: `status.hostIP`
   để biết kubelet nào, `spec.nodeName` để biết tar rơi vào node nào, và
   annotation `kubectl.kubernetes.io/last-applied-configuration` — manifest sau
   này restore dựng lại từ đó. Đọc trước khi đụng vào job: pod không đọc được
   thì không có job nào bị treo oan.
2. `kubectl exec ... -- fluidcr-ctrl checkpoint --rank all` — bơm generation,
   ghi manifest, gửi SIGUSR1. Đúng lệnh bạn gõ trong terminal **CNLab bash** ở
   luồng thủ công.
3. **Chờ job thật sự dừng.** Lệnh trên trả về ngay khi tín hiệu đã gửi, không
   phải khi rank đã dừng. Nên API poll `fluidcr-ctrl status` cho tới khi
   `gpu_workers_alive == 0` và có lock trên đĩa. Lock nằm ở
   `$FLUIDCR_CHECKPOINT_DIR/<launcher-pid>/lock`, tức
   `/home/jovyan/checkpoints/<pid>/lock` trong container trainer; `kubectl exec`
   kế thừa env của container nên `fluidcr-ctrl` tìm đúng chỗ.
4. `POST https://<hostIP>:10250/checkpoint/{ns}/{pod}/{container}` bằng token
   của chính service account này — thay cho
   `../checkpoint-pod-vscode-server.sh`, vốn gọi `localhost:10250` nên phải chạy
   trên node và cần `checkpoint-sa` ở namespace `default`.

### Vì sao lấy manifest từ `last-applied` chứ không phải từ pod

Webhook `hami-dra` viết lại pod lúc admission: `nvidia.com/gpumem` và
`nvidia.com/gpucores` của trainer biến mất, thay bằng một tham chiếu tới
ResourceClaim được sinh ra cho *pod cũ*. Apply lại nguyên si cái đó là trói pod
mới vào claim của pod đã chết. Annotation `last-applied-configuration` giữ đúng
manifest như lúc bạn `kubectl apply`, trước khi webhook đụng vào — nên restore
bắt đầu lại từ đó và để webhook chạy lại lượt của nó.

Pod tạo bằng `kubectl create` (không phải `apply`) thì không có annotation này:
`pod_yaml` sẽ rỗng, log ghi một dòng, checkpoint vẫn chạy bình thường — nhưng
lượt đó không restore qua API được.

Pod đang chạy được tạo từ `../vscode-split-restore-hami.yaml` thì `pod_yaml` trả
về vẫn mang annotation `checkpoint-restore.crio.io/trainer` của lượt trước.
Không sao: `manifest.build` xoá sạch mọi key mang prefix đó rồi đặt lại đúng một
key cho lượt này.

## Restore

Body là nguyên câu trả lời của checkpoint; những trường restore không cần thì bỏ
qua, nên `--data-binary @ck.json` chạy thẳng không phải tách gì.

```json
{
  "status": "succeeded",
  "message": "trainer restored on node gpu-1",
  "node": "gpu-1",
  "pod": "vscode-origin",
  "container": "trainer",
  "checkpoint_path": "/var/lib/kubelet/checkpoints/checkpoint-....tar",
  "resume_after_restore": "false"
}
```

| Query | Mặc định | Vai trò |
| --- | --- | --- |
| `node` | lấy từ body | Đè lên body: restore sang node khác. |
| `checkpoint_path` | lấy từ body | Đè lên body: restore một tar cũ hơn. |
| `resume_after_restore` | `false` | `true` thì chạy `fluidcr-ctrl resume --all` sau khi container lên. |
| `restore_timeout` | `600` | Số giây chờ container start. |

### Bốn bước bên trong

1. **Tên pod phải trống.** Còn pod cùng tên thì dừng ngay, chưa đổi gì cả, trả
   `409` với `message` kèm luôn câu `kubectl delete` cần chạy. API **không có
   quyền xoá pod**: một lời gọi HTTP xoá được pod đang chạy là thứ khác hẳn với
   một lời gọi chỉ tạo thêm được.
2. **Vá manifest**, đúng bốn chỗ: `metadata.name` / `namespace` theo URL; xoá
   sạch mọi key `checkpoint-restore.crio.io/*` rồi đặt đúng một key cho container
   đích trỏ vào file tar; `spec.nodeSelector["kubernetes.io/hostname"]` thành
   node giữ tar. Image, resources, env, volumes giữ nguyên — tiến trình được
   khôi phục vẫn vừa khít cái container mà nó bị dump ra, và container `vscode`
   vẫn mount đúng hostPath của nó.
3. `kubectl apply -f -`, manifest đi qua stdin. Manifest thật sự đã apply in đầy
   đủ ra log pod.
4. **Chờ container đích chạy.** Tạo được pod không có nghĩa là restore được:
   CRI-O đọc file tar trong lúc tạo container, nên mọi thứ hỏng đều hỏng sau khi
   pod đã tồn tại. Gặp `CreateContainerError`, `RunContainerError`,
   `CrashLoopBackOff`, `ImagePullBackOff` hay pod `Failed` thì dừng ngay và trả
   nguyên văn lý do của kubelet, không chờ hết `restore_timeout`.

Restore hỏng là **không có rollback**: pod đã tạo vẫn nằm đó ở trạng thái lỗi
(`message` nói rõ), muốn thử lại phải tự xoá.

### Sau khi restore

Job vẫn đang park. Mở editor tại `http://<node>:30893`; extension tự mở một
terminal **CNLab bash** theo dõi job và in dòng `the job is parked at a
checkpoint`. Chạy `fluidcr-ctrl resume --all` trong một terminal khác, hoặc gọi
restore với `?resume_after_restore=true`.

### `node=` chỉ đổi được sang node đã cài `install.sh`

Mặc định restore ghim vào đúng node giữ tar, nên không có vấn đề gì. Nhưng
`?node=gpu-3` thì pod còn cần hostPath `type: Directory`
`/opt/remote-dev-instances/vscode-remote-dev-terminal-origin` tồn tại trên node
đó. API không kiểm tra được điều này; node chưa chạy
[`../fluidcr-terminal/install.sh`](../fluidcr-terminal/install.sh) sẽ cho pod kẹt
`ContainerCreating` với event `hostPath type check failed`. Tar cũng là file
local của node đã dump, nên đổi node chỉ có nghĩa khi tar đã được copy sang.

```bash
curl -s -X POST "http://192.168.40.246:30088/api/v1/vscode/restore/anhvt-cr/vscode-origin/trainer?node=gpu-3&resume_after_restore=true" \
  --data-binary @ck.json -H 'Content-Type: application/json'
```

## Status code

| Mã | Checkpoint | Restore |
| --- | --- | --- |
| `200` | `status: succeeded` | `status: succeeded` |
| `500` | `status: failed`, thân response vẫn đủ trường | như bên trái |
| `409` | container đó đang có lượt khác chạy dở | pod cùng tên còn tồn tại, hoặc container đang bận |
| `422` | timeout ngoài khoảng `[1..3600]` | thiếu `pod_yaml`, `node`, `checkpoint_path`, hoặc body không đọc được |

Khoá "một lượt mỗi container" dùng chung cho cả hai luồng, nên không thể restore
một container đang được checkpoint.

**`/restore` trả đúng bảy trường đó trong mọi trường hợp** — 200, 500, 409 và
422 đều cùng một hình dạng, chỉ `status` và `message` đổi. Trường nào đã biết
lúc bị từ chối thì vẫn có giá trị (`pod` và `container` lấy từ URL nên không
bao giờ rỗng), trường nào chưa đọc tới thì là chuỗi rỗng. Nghĩa là một parser
duy nhất đọc được mọi câu trả lời, và `jq -r .message` luôn ra chữ.

`/checkpoint` thì không đổi: 409 và 422 của nó vẫn là `{"detail": ...}` mặc
định của FastAPI, vì `checkpoint_path` của nó là thứ chính lượt chạy đó tạo ra,
không phải thứ caller đưa vào — không có gì để điền khi lượt chạy chưa bắt đầu.

## Chi tiết từng bước nằm ở log của pod API

Response chỉ có mấy trường, nên mọi thứ khác — lệnh đã chạy, exit code, stdout
của chúng, cả manifest đã apply — đi ra stdout của pod, mỗi dòng gắn tên
container:

```bash
kubectl logs deploy/fluidcr-api -n anhvt-cr -f
```

```
[anhvt-cr/vscode-origin/trainer] kubelet at 192.168.40.246:10250, node gpu-1
[anhvt-cr/vscode-origin/trainer] manifest captured (163 lines)
[anhvt-cr/vscode-origin/trainer] $ kubectl exec -n anhvt-cr vscode-origin -c trainer -- fluidcr-ctrl checkpoint --rank all
[anhvt-cr/vscode-origin/trainer] PID 812: checkpoint-signalled
[anhvt-cr/vscode-origin/trainer] waiting for the workers to release the GPU
[anhvt-cr/vscode-origin/trainer] still waiting: 1 worker(s) on the GPU, 0 lock(s)
[anhvt-cr/vscode-origin/trainer] job paused, GPU released (1 lock(s) on disk)
[anhvt-cr/vscode-origin/trainer] $ POST https://192.168.40.246:10250/checkpoint/anhvt-cr/vscode-origin/trainer?timeout=600
[anhvt-cr/vscode-origin/trainer] kubelet answered 200
[anhvt-cr/vscode-origin/trainer] archive: /var/lib/kubelet/checkpoints/checkpoint-....tar
[anhvt-cr/vscode-origin/trainer] succeeded: checkpoint written on node gpu-1
```

## Deploy

```bash
kubectl apply -f deploy/rbac.yaml
kubectl apply -f deploy/deployment.yaml
kubectl apply -f deploy/service.yaml
```

Các object trùng tên với `../../../api/deploy/`, nên nếu bản cũ còn trên cụm thì
xoá trước: `kubectl delete -f ../../../api/deploy/`.

Image build từ `Dockerfile` (python 3.12 + kubectl v1.35.0, cùng version với
cluster):

```bash
docker build -t docker.io/anhvtssu/fluidcr-api:0.1.0 .
docker push docker.io/anhvtssu/fluidcr-api:0.1.0
```

Service account `fluidcr-api` tách khỏi `vscode-exec` của pod editor: account
dump được container thì không nên là account gắn vào mọi phiên editor. Role cấp
`get`, `list`, `create` trên pods và `create` trên `pods/exec`, cố ý không có
`delete`.

Nhưng trên cụm này Role đó không giữ lại được gì: chart `enterprise-gateway`
gắn ClusterRole `kernel-controller` vào group `system:serviceaccounts`, nên
**mọi** service account trong cụm đã có sẵn `create` và `delete` trên pods,
services, configmaps, PVC. Thứ thật sự ngăn API xoá pod là nó không có dòng code
nào gọi delete, chứ không phải RBAC.

Quyền `nodes/checkpoint` phải là ClusterRole vì `nodes` là tài nguyên
cluster-scoped, dù endpoint nằm ở kubelet: kubelet uỷ quyền bằng
SubjectAccessReview gửi lên API server.

## Giới hạn đã biết

- **Trang editor phải mở suốt lượt checkpoint**, xem mục ở trên. Đây là ràng
  buộc riêng của biến thể này, không phải của API.
- **API không tự chữa ba thứ này**, gặp thì trả `failed` kèm nguyên văn lý do:
  container restore giữ nguyên `restartCount` của checkpoint nên kubelet có thể
  kẹt `name is reserved`; thư mục vGPU của HAMi mang pod-UID cũ, cần các bước
  symlink/seed trong [`../../README.md`](../../README.md) trước khi chạy job GPU
  mới trong pod restore; restore chéo `gpu-1` ↔ `gpu-3` vướng AVX-512.
- **Một replica.** Khoá "một lượt mỗi container" nằm trong bộ nhớ tiến trình,
  nên replica thứ hai sẽ không biết container nào đang bận.
- **Một request nằm im rất lâu.** Không có byte nào được gửi cho tới khi lượt
  đó xong, nên proxy nào cắt kết nối idle 60s là đứt (gọi thẳng NodePort thì
  không sao). Client bỏ đi giữa chừng thì lượt đó vẫn chạy cho tới hết, chỉ là
  không ai nhận câu trả lời — đọc kết quả trong log pod.
- **Không có xác thực** trừ khi đặt `FLUIDCR_API_AUTH_TOKEN`. Ai gọi được
  endpoint này thì checkpoint và restore được pod trong namespace đó.

## Chạy test

Toàn bộ test đều mock `kube.py`, không cần cluster:

```bash
pip install -r requirements-dev.txt
python3 -m pytest tests/ -q
```

Chạy thử cục bộ với một kubeconfig sẵn có:

```bash
FLUIDCR_API_KUBECTL=$(command -v kubectl) \
  uvicorn app.main:app --host 127.0.0.1 --port 8080
```
