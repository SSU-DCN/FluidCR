# API checkpoint cho pod `vscode-split`

Một endpoint HTTP bọc lại đúng luồng mà nút **Checkpoint training** trên panel
code-server đang làm ([`../ui/extension/extension.js`](../ui/extension/extension.js)),
để gọi được từ bên ngoài IDE. Namespace mặc định trong `deploy/` là `anhvt-cr`.

| File | Vai trò |
| --- | --- |
| `app/main.py` | Bề mặt HTTP. Một route checkpoint và `/healthz`. |
| `app/checkpoint.py` | Luồng checkpoint: gửi tín hiệu, chờ nhả GPU, dump, resume (tuỳ chọn). |
| `app/kube.py` | Chỗ duy nhất chạm vào cluster: `kubectl` và endpoint `/checkpoint` của kubelet. |
| `deploy/` | ServiceAccount + RBAC, Deployment, Service NodePort. |

```
POST /api/v1/vscode/checkpoint/{namespace}/{pod}/{container}
GET  /healthz
```

## Output

Request chạy tới khi xong — một phút tới mười lăm phút — rồi trả về đúng năm
trường:

```bash
curl -s -X POST http://192.168.40.246:30088/api/v1/vscode/checkpoint/anhvt-cr/vscode-split/trainer
```

```json
{
  "status": "succeeded",
  "message": "checkpoint written on node gpu-1",
  "node": "gpu-1",
  "checkpoint_path": "/var/lib/kubelet/checkpoints/checkpoint-vscode-split_anhvt-cr-trainer-....tar",
  "resume_after_checkpoint": "false"
}
```

Hỏng thì vẫn đủ năm trường, cái nào chưa kịp có giá trị thì là chuỗi rỗng:

```json
{
  "status": "failed",
  "message": "kubelet answered 403: checkpointing of trainer failed -- the job is still paused",
  "node": "gpu-1",
  "checkpoint_path": "",
  "resume_after_checkpoint": "false"
}
```

**Mọi giá trị đều là string**, kể cả cờ (`"true"` / `"false"`), và không bao
giờ là `null` — để parse ra kiểu gì thì bên nhận cũng đọc được như nhau.

| Trường | Nghĩa |
| --- | --- |
| `status` | `succeeded` hoặc `failed`. |
| `message` | Một dòng: đã ghi được gì, hoặc dừng vì lý do gì. |
| `node` | Node chứa file tar. Rỗng nếu chưa kịp tra ra node. |
| `checkpoint_path` | File tar trên node đó. Rỗng nếu lượt đó không thành công. |
| `resume_after_checkpoint` | Đúng cờ đã truyền vào. |

Status code:

| Mã | Nghĩa |
| --- | --- |
| `200` | `status: succeeded`. |
| `500` | `status: failed` — thân response vẫn là năm trường trên. |
| `409` | Container đó đang có một lượt khác chạy dở. |
| `422` | `pause_timeout` hoặc `checkpoint_timeout` ngoài khoảng `[1..3600]`. |

Lấy đúng đường dẫn tar:

```bash
curl -sf -X POST http://192.168.40.246:30088/api/v1/vscode/checkpoint/anhvt-cr/vscode-split/trainer \
  | jq -r .checkpoint_path
```

Giữ lấy `checkpoint_path` và `node`: API không lưu lại, và đó chính là hai
tham số của lần restore sau.

## Chi tiết từng bước nằm ở log của pod API

Response chỉ có năm trường, nên mọi thứ khác — lệnh đã chạy, exit code, stdout
của chúng — đi ra stdout của pod, mỗi dòng gắn tên container:

```bash
kubectl logs deploy/fluidcr-api -n anhvt-cr -f
```

```
[anhvt-cr/vscode-split/trainer] $ kubectl exec -n anhvt-cr vscode-split -c trainer -- fluidcr-ctrl checkpoint --rank all
[anhvt-cr/vscode-split/trainer] PID 812: checkpoint-signalled
[anhvt-cr/vscode-split/trainer] waiting for the workers to release the GPU
[anhvt-cr/vscode-split/trainer] still waiting: 1 worker(s) on the GPU, 0 lock(s)
[anhvt-cr/vscode-split/trainer] job paused, GPU released (1 lock(s) on disk)
[anhvt-cr/vscode-split/trainer] kubelet at 192.168.40.246:10250, node gpu-1
[anhvt-cr/vscode-split/trainer] $ POST https://192.168.40.246:10250/checkpoint/anhvt-cr/vscode-split/trainer?timeout=600
[anhvt-cr/vscode-split/trainer] kubelet answered 200
[anhvt-cr/vscode-split/trainer] archive: /var/lib/kubelet/checkpoints/checkpoint-....tar
[anhvt-cr/vscode-split/trainer] succeeded: checkpoint written on node gpu-1
```

## Tham số

Đường dẫn là ba thứ định danh container cần dump. Ba query còn lại đều có mặc
định, chỉ truyền khi muốn đổi.

| Query | Mặc định | Vai trò |
| --- | --- | --- |
| `resume_after_checkpoint` | `false` | `true` thì chạy tiếp `fluidcr-ctrl resume --all`, kể cả khi dump hỏng. |
| `pause_timeout` | `330` | Số giây chờ worker nhả GPU. |
| `checkpoint_timeout` | `600` | Số giây đưa thẳng cho kubelet ở `?timeout=`. |

```bash
curl -s -X POST "http://192.168.40.246:30088/api/v1/vscode/checkpoint/anhvt-cr/vscode-split/trainer?resume_after_checkpoint=true&pause_timeout=600&checkpoint_timeout=900"
```

Mặc định `false`: job nằm yên trên lock, đúng trạng thái mà file tar mô tả, nên
dump lại được nếu bước dump hỏng. Đặt `true` thì resume vẫn chạy kể cả khi dump
thất bại — đó là điều người gọi đã yêu cầu. Cờ này chỉ vọng lại cái đã truyền
vào; resume có chạy được hay không thì đọc ở `message`.

Quá `pause_timeout` hay `checkpoint_timeout` là hỏng, và **không có rollback**:
job vẫn đang pause dở, muốn chạy tiếp phải tự `fluidcr-ctrl resume --all`.

## Bốn bước bên trong

1. `kubectl exec ... -- fluidcr-ctrl checkpoint --rank all` — bơm generation,
   ghi manifest, gửi SIGUSR1.
2. **Chờ job thật sự dừng.** Lệnh trên trả về ngay khi tín hiệu đã gửi, không
   phải khi rank đã dừng. Nên API poll `fluidcr-ctrl status` cho tới khi
   `gpu_workers_alive == 0` và có lock trên đĩa — đúng cái mà fluidcr gọi là
   thời điểm an toàn duy nhất để dump. Dump sớm hơn là chụp phải tiến trình còn
   đang giữ VRAM. Trong lúc chờ, cứ 30 giây ghi một dòng `still waiting` vào log.
3. `kubectl get pod` một lần, lấy `status.hostIP` và `spec.nodeName`.
4. `POST https://<hostIP>:10250/checkpoint/{ns}/{pod}/{container}` bằng token
   của chính service account này.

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
docker build -t 192.168.40.246:30080/anhvt/fluidcr-api:0.3.0 .
docker push 192.168.40.246:30080/anhvt/fluidcr-api:0.3.0
```

Service account `fluidcr-api` tách khỏi `vscode-exec` có sẵn: account dump được
container thì không nên là account gắn vào mọi phiên editor. Quyền
`nodes/checkpoint` phải là ClusterRole vì `nodes` là tài nguyên cluster-scoped,
dù endpoint nằm ở kubelet — kubelet uỷ quyền bằng SubjectAccessReview gửi lên
API server.

### Giới hạn đã biết

- **Một replica.** Khoá "một lượt mỗi container" nằm trong bộ nhớ tiến trình,
  nên replica thứ hai sẽ không biết container nào đang bận.
- **Một request nằm im rất lâu.** Không có byte nào được gửi cho tới khi lượt
  checkpoint xong, nên proxy nào cắt kết nối idle 60s là đứt (gọi thẳng
  NodePort thì không sao). Client bỏ đi giữa chừng thì lượt đó vẫn chạy cho tới
  hết, chỉ là không ai nhận câu trả lời — đọc kết quả trong log pod.
- **Không có xác thực.** Ai gọi được endpoint này thì checkpoint được container
  trong namespace đó. Đừng expose ra ngoài cluster khi chạy thật.

### Restore

Chưa có trong API này. Bản restore cũ (job + manifest template) đã gỡ đi để
thiết kế lại; trong lúc chờ, dùng manifest tay trong [`../hami/`](../hami/).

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
