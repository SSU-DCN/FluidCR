# API checkpoint/restore cho pod `vscode-split`

Hai endpoint HTTP bọc lại đúng luồng mà nút Checkpoint trên panel code-server
đang làm ([`../ui/extension/extension.js`](../ui/extension/extension.js)), để
gọi được từ bên ngoài IDE.

| File | Vai trò |
| --- | --- |
| `app/main.py` | Bề mặt HTTP. Chỉ tạo job và đọc job. |
| `app/checkpoint.py` | Luồng checkpoint: pause → chờ park → dump → resume (tuỳ chọn). |
| `app/restore.py` | Luồng restore: dựng manifest → apply → chờ ready → resume (tuỳ chọn). |
| `app/kube.py` | Chỗ duy nhất chạm vào cluster: `kubectl` và endpoint `/checkpoint` của kubelet. |
| `app/jobs.py` | Job store trong bộ nhớ, kèm khoá "một job mỗi container". |
| `templates/restore-pod.yaml` | Bản sao `../hami/vscode-split-restore-hami-v2.yaml`, là manifest gốc để restore. |
| `deploy/` | ServiceAccount + RBAC, Deployment, Service NodePort. |

## Vì sao là job chứ không trả thẳng kết quả

Một lần checkpoint có thể mất tới 15 phút: riêng bước pause đã được phép chờ
330s và bước dump 600s. Nên `POST` trả về `202` kèm `job_id` ngay, còn tiến
trình thì đọc bằng `GET /api/v1/jobs/{job_id}`.

```
POST /api/v1/checkpoint          202 -> {job_id, href}
POST /api/v1/restore             202 -> {job_id, href}
GET  /api/v1/jobs                danh sách job, mới nhất trước
GET  /api/v1/jobs/{id}           một job, kèm mọi bước đã chạy
GET  /api/v1/jobs/{id}/manifest  YAML mà lần restore đó đã apply
GET  /healthz
```

Mỗi bước trong `steps[]` ghi lại nguyên văn câu lệnh, exit code, stdout và
stderr — dán thẳng vào terminal chạy lại được.

## `POST /api/v1/checkpoint`

```jsonc
{
  "namespace": "anhvt",
  "pod": "vscode-split",
  "container": "trainer",
  "resume_after_checkpoint": false,  // true thì chạy tiếp fluidcr-ctrl resume --all
  "pause_timeout": 330,              // tuỳ chọn
  "checkpoint_timeout": 600          // tuỳ chọn
}
```

Bốn bước:

1. `kubectl exec ... -- fluidcr-ctrl checkpoint --rank all` — bơm generation,
   ghi manifest, gửi SIGUSR1.
2. **Chờ job thật sự dừng.** Lệnh trên trả về ngay khi tín hiệu đã gửi, không
   phải khi rank đã dừng. Nên API poll `fluidcr-ctrl status` cho tới khi
   `gpu_workers_alive == 0` và có lock trên đĩa — đúng cái mà fluidcr gọi là
   thời điểm an toàn duy nhất để dump. Dump sớm hơn là chụp phải tiến trình
   còn đang giữ VRAM.
3. `POST https://<hostIP>:10250/checkpoint/{ns}/{pod}/{container}` với token
   của chính service account này.
4. Nếu `resume_after_checkpoint` là `true` → `fluidcr-ctrl resume --all`.

Mặc định `false`: job nằm yên trên lock, đúng trạng thái mà file tar mô tả, nên
dump lại được nếu bước 3 hỏng. Nếu đặt `true` thì resume vẫn chạy kể cả khi
dump thất bại — đó là điều người gọi đã yêu cầu.

`result`:

```jsonc
{
  "checkpoint_path": "/var/lib/kubelet/checkpoints/checkpoint-vscode-split_anhvt-trainer-....tar",
  "archives": ["..."],
  "node": "gpu-1",
  "host_ip": "10.0.0.1"
}
```

Giữ lấy `checkpoint_path` và `node`: API không lưu lại, và đó chính là hai
tham số của lần restore sau.

```bash
JOB=$(curl -sX POST http://<node>:30088/api/v1/checkpoint \
  -H 'Content-Type: application/json' \
  -d '{"namespace":"anhvt","pod":"vscode-split","container":"trainer","resume_after_checkpoint":false}' \
  | python3 -c 'import sys,json;print(json.load(sys.stdin)["job_id"])')

curl -s http://<node>:30088/api/v1/jobs/$JOB | python3 -m json.tool
```

## `POST /api/v1/restore`

```jsonc
{
  "namespace": "anhvt",
  "pod": "vscode-split-restored",
  "container": "trainer",
  "checkpoint_path": "/var/lib/kubelet/checkpoints/checkpoint-....tar",
  "node": "gpu-1",
  "resume_after_restore": true,
  "restore_timeout": 300,                                  // tuỳ chọn
  "resource_claim_template": "vscode-gpu-hami-v100-16gb",  // tuỳ chọn
  "image": "192.168.40.246:30080/anhvt/kernel-huggingface-gpu:3.2.3-cu128"  // tuỳ chọn
}
```

`templates/restore-pod.yaml` được đọc bằng PyYAML rồi vá đúng các field dưới
đây, chứ không ghép chuỗi — nên bước render không thể sinh ra YAML sai cú pháp,
và template vẫn là một file `kubectl apply -f` được bằng tay:

| Field trong manifest | Lấy từ |
| --- | --- |
| `metadata.name`, `metadata.namespace` | `pod`, `namespace` |
| `metadata.annotations["checkpoint-restore.crio.io/<container>"]` | `checkpoint_path` (mọi key cũ cùng tiền tố bị xoá) |
| `spec.nodeSelector["kubernetes.io/hostname"]` | `node` |
| `spec.resourceClaims[0].resourceClaimTemplateName` | `resource_claim_template` |
| image của container `<container>` | `image` |

Phần còn lại — init container, PVC `vscode-workspace`, hostPath
`/opt/remote-dev-instances/...`, các biến AVX2, container `vscode` — là cố
định. Muốn đổi thì sửa `templates/restore-pod.yaml` rồi build lại image.

Ba điều cần nhớ:

- **`node` bắt buộc và phải đúng node đã dump.** `/var/lib/kubelet/checkpoints`
  là thư mục cục bộ của node đó, nên pod được ghim chứ không được schedule.
- **Trùng tên pod thì API trả về nguyên văn lỗi của `kubectl`.** Tên pod là do
  người gọi đặt, nên xung đột là việc của người gọi; API không có quyền
  `delete` pod.
- **`resume_after_restore: true` sẽ chờ** pod `Running` và container `ready`
  trước khi exec, tối đa `restore_timeout` giây. Pod sập trong lúc chờ thì job
  `failed` kèm lý do mà kubelet ghi lại cho container đó.

## Deploy

```bash
kubectl apply -f deploy/rbac.yaml
kubectl apply -f deploy/deployment.yaml
kubectl apply -f deploy/service.yaml
```

Image build từ `Dockerfile` (python 3.12 + kubectl v1.35.0, cùng version với
init container `provision-kubectl` của pod):

```bash
docker build -t 192.168.40.246:30080/anhvt/fluidcr-api:0.1.0 .
docker push 192.168.40.246:30080/anhvt/fluidcr-api:0.1.0
```

Service account `fluidcr-api` tách khỏi `vscode-exec` có sẵn: restore cần
`pods: create`, mà không nên cấp quyền đó cho account gắn vào pod đang bị
checkpoint. Quyền `nodes/checkpoint` phải là ClusterRole vì `nodes` là tài
nguyên cluster-scoped, dù endpoint nằm ở kubelet — kubelet uỷ quyền bằng
SubjectAccessReview gửi lên API server.

### Giới hạn đã biết

- **Một replica.** Job nằm trong bộ nhớ tiến trình, nên replica thứ hai sẽ trả
  404 cho job mà replica kia đang chạy, và cả hai không biết container nào đang
  bận. Restart pod là mất lịch sử job; kết quả quan trọng duy nhất
  (`checkpoint_path`) người gọi đã giữ.
- **Một job mỗi container.** Request thứ hai vào cùng `ns/pod/container` khi
  job trước chưa xong trả `409`: dump lần hai trong lúc lần đầu đang chạy sẽ bị
  kubelet từ chối, sau khi đã làm phiền một job vốn đã pause.
- **Không có xác thực.** Ai gọi được endpoint này thì checkpoint và tạo pod
  được trong namespace đó. Đừng expose ra ngoài cluster khi chạy thật.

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
