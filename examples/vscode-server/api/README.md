# API checkpoint / restore cho pod `vscode-split`

Hai endpoint HTTP bọc lại đúng luồng mà các nút trên panel code-server đang làm
([`../ui/extension/extension.js`](../ui/extension/extension.js)), để gọi được từ
bên ngoài IDE. Namespace mặc định trong `deploy/` là `anhvt-cr`.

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

Cả hai đều chạy tới khi xong rồi mới trả lời — một phút tới mười lăm phút — và
**mọi giá trị trả về đều là string**, kể cả cờ (`"true"` / `"false"`), không bao
giờ là `null`: để parse ra kiểu gì thì bên nhận cũng đọc được như nhau. Trường
chưa có giá trị là chuỗi rỗng.

## Một vòng đầy đủ

Câu trả lời của checkpoint **chính là** request của restore: nó mang theo node,
đường dẫn tar, và manifest của pod — đủ mọi thứ để dựng lại, mà API không phải
lưu gì cả.

```bash
curl -s -X POST http://192.168.40.246:30088/api/v1/vscode/checkpoint/anhvt-cr/vscode-split/trainer > ck.json

kubectl delete pod vscode-split -n anhvt-cr

curl -s -X POST http://192.168.40.246:30088/api/v1/vscode/restore/anhvt-cr/vscode-split/trainer \
  --data-binary @ck.json -H 'Content-Type: application/json'
```

Giữ lấy `ck.json`: API không ghi nhớ lượt checkpoint nào, và pod bị xoá rồi thì
không còn chỗ nào đọc lại manifest được nữa.

## Checkpoint

```bash
curl -s -X POST http://192.168.40.246:30088/api/v1/vscode/checkpoint/anhvt-cr/vscode-split/trainer
```

```json
{
  "status": "succeeded",
  "message": "checkpoint written on node gpu-1",
  "node": "gpu-1",
  "checkpoint_path": "/var/lib/kubelet/checkpoints/checkpoint-vscode-split_anhvt-cr-trainer-....tar",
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
   ghi manifest, gửi SIGUSR1.
3. **Chờ job thật sự dừng.** Lệnh trên trả về ngay khi tín hiệu đã gửi, không
   phải khi rank đã dừng. Nên API poll `fluidcr-ctrl status` cho tới khi
   `gpu_workers_alive == 0` và có lock trên đĩa — đúng cái mà fluidcr gọi là
   thời điểm an toàn duy nhất để dump. Dump sớm hơn là chụp phải tiến trình còn
   đang giữ VRAM.
4. `POST https://<hostIP>:10250/checkpoint/{ns}/{pod}/{container}` bằng token
   của chính service account này.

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

## Restore

Body là nguyên câu trả lời của checkpoint; những trường restore không cần thì bỏ
qua, nên `--data-binary @ck.json` chạy thẳng không phải tách gì.

```json
{
  "status": "succeeded",
  "message": "trainer restored on node gpu-1",
  "node": "gpu-1",
  "pod": "vscode-split",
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

```bash
curl -s -X POST "http://192.168.40.246:30088/api/v1/vscode/restore/anhvt-cr/vscode-split/trainer?node=gpu-3&resume_after_restore=true" \
  --data-binary @ck.json -H 'Content-Type: application/json'
```

### Bốn bước bên trong

1. **Tên pod phải trống.** Còn pod cùng tên thì dừng ngay, chưa đổi gì cả, trả
   `409` với `message` kèm luôn câu `kubectl delete` cần chạy. API **không có quyền xoá pod**:
   một lời gọi HTTP xoá được pod đang chạy là thứ khác hẳn với một lời gọi chỉ
   tạo thêm được.
2. **Vá manifest**, đúng bốn chỗ: `metadata.name` / `namespace` theo URL; xoá
   sạch mọi key `checkpoint-restore.crio.io/*` rồi đặt đúng một key cho container
   đích trỏ vào file tar; `spec.nodeSelector["kubernetes.io/hostname"]` thành
   node giữ tar. Image, resources, env, volumes, init container giữ nguyên —
   tiến trình được khôi phục vẫn vừa khít cái container mà nó bị dump ra.
3. `kubectl apply -f -`, manifest đi qua stdin. Manifest thật sự đã apply in đầy
   đủ ra log pod.
4. **Chờ container đích chạy.** Tạo được pod không có nghĩa là restore được:
   CRI-O đọc file tar trong lúc tạo container, nên mọi thứ hỏng đều hỏng sau khi
   pod đã tồn tại. Gặp `CreateContainerError`, `RunContainerError`,
   `CrashLoopBackOff`, `ImagePullBackOff` hay pod `Failed` thì dừng ngay và trả
   nguyên văn lý do của kubelet, không chờ hết `restore_timeout`.

Restore hỏng là **không có rollback**: pod đã tạo vẫn nằm đó ở trạng thái lỗi
(`message` nói rõ), muốn thử lại phải tự xoá.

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
duy nhất đọc được mọi câu trả lời, và `jq -r .message` luôn ra chữ:

```bash
$ curl -s -X POST ".../restore/anhvt-cr/vscode-split/trainer" --data-binary '{{ck}}' \
    -H 'Content-Type: application/json' | jq -r .message
JSON decode error: Expecting property name enclosed in double quotes
```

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
[anhvt-cr/vscode-split/trainer] kubelet at 192.168.40.246:10250, node gpu-1
[anhvt-cr/vscode-split/trainer] manifest captured (163 lines)
[anhvt-cr/vscode-split/trainer] $ kubectl exec -n anhvt-cr vscode-split -c trainer -- fluidcr-ctrl checkpoint --rank all
[anhvt-cr/vscode-split/trainer] PID 812: checkpoint-signalled
[anhvt-cr/vscode-split/trainer] waiting for the workers to release the GPU
[anhvt-cr/vscode-split/trainer] still waiting: 1 worker(s) on the GPU, 0 lock(s)
[anhvt-cr/vscode-split/trainer] job paused, GPU released (1 lock(s) on disk)
[anhvt-cr/vscode-split/trainer] $ POST https://192.168.40.246:10250/checkpoint/anhvt-cr/vscode-split/trainer?timeout=600
[anhvt-cr/vscode-split/trainer] kubelet answered 200
[anhvt-cr/vscode-split/trainer] archive: /var/lib/kubelet/checkpoints/checkpoint-....tar
[anhvt-cr/vscode-split/trainer] succeeded: checkpoint written on node gpu-1
```

```
[anhvt-cr/vscode-split/trainer] the name anhvt-cr/vscode-split is free
[anhvt-cr/vscode-split/trainer] checkpoint-restore.crio.io/trainer -> /var/lib/kubelet/checkpoints/checkpoint-....tar, pinned to gpu-1
[anhvt-cr/vscode-split/trainer] --- manifest ---
[anhvt-cr/vscode-split/trainer] apiVersion: v1
...
[anhvt-cr/vscode-split/trainer] --- end manifest ---
[anhvt-cr/vscode-split/trainer] $ kubectl apply -f -
[anhvt-cr/vscode-split/trainer] pod/vscode-split created
[anhvt-cr/vscode-split/trainer] waiting for trainer to start
[anhvt-cr/vscode-split/trainer] trainer is running
[anhvt-cr/vscode-split/trainer] succeeded: trainer restored on node gpu-1
```

## Deploy

```bash
kubectl apply -f deploy/rbac.yaml
kubectl apply -f deploy/deployment.yaml
kubectl apply -f deploy/service.yaml
```

Deployment ghim vào `gpu-1`/`gpu-3` bằng `nodeAffinity`: CRI-O trên
`storage-gpu-0` không cấu hình registry plain-HTTP `192.168.40.246:30080` nên
pod rơi vào đó sẽ kẹt `ImagePullBackOff`.

Image build từ `Dockerfile` (python 3.12 + kubectl v1.35.0, cùng version với
init container `provision-kubectl` của pod):

```bash
docker build -t 192.168.40.246:30080/anhvt/fluidcr-api:0.1.0 .
docker push 192.168.40.246:30080/anhvt/fluidcr-api:0.1.0
```

Service account `fluidcr-api` tách khỏi `vscode-exec` có sẵn: account dump được
container thì không nên là account gắn vào mọi phiên editor. Role cấp `get`,
`list`, `create` trên pods và `create` trên `pods/exec`, cố ý không có `delete`.

Nhưng trên cụm này Role đó không giữ lại được gì: chart `enterprise-gateway`
gắn ClusterRole `kernel-controller` vào group `system:serviceaccounts`, nên
**mọi** service account trong cụm đã có sẵn `create` và `delete` trên pods,
services, configmaps, PVC. Thứ thật sự ngăn API xoá pod là nó không có dòng code
nào gọi delete, chứ không phải RBAC.

Quyền `nodes/checkpoint` phải là ClusterRole vì `nodes` là tài nguyên
cluster-scoped, dù endpoint nằm ở kubelet: kubelet uỷ quyền bằng
SubjectAccessReview gửi lên API server.

## Giới hạn đã biết

- **API không tự chữa ba thứ này**, gặp thì trả `failed` kèm nguyên văn lý do:
  container restore giữ nguyên `restartCount` của checkpoint nên kubelet có thể
  kẹt `name is reserved`; thư mục vGPU của HAMi mang pod-UID cũ (xem đoạn
  `hami-container-dir` đang comment trong [`../hami/`](../hami/)); restore chéo
  `gpu-1` ↔ `gpu-3` vướng AVX-512.
- **Một replica.** Khoá "một lượt mỗi container" nằm trong bộ nhớ tiến trình,
  nên replica thứ hai sẽ không biết container nào đang bận.
- **Một request nằm im rất lâu.** Không có byte nào được gửi cho tới khi lượt
  đó xong, nên proxy nào cắt kết nối idle 60s là đứt (gọi thẳng NodePort thì
  không sao). Client bỏ đi giữa chừng thì lượt đó vẫn chạy cho tới hết, chỉ là
  không ai nhận câu trả lời — đọc kết quả trong log pod.
- **Không có xác thực.** Ai gọi được endpoint này thì checkpoint và restore
  được pod trong namespace đó. Đừng expose ra ngoài cluster khi chạy thật.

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
