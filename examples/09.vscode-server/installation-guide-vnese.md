# Hướng dẫn checkpoint và restore VSCode Server

## 1. Cài môi trường

### 1.1. CRIU và CRI-O

- Hướng dẫn tổng quan: [GPU Workload Migration](https://rural-summer-338.notion.site/GPU-Workload-Migration-256d7c82e8288028b372cf40f17ff437)

**CRIU**
- Repo: [lehuannhatrang/leehun-criu](https://github.com/lehuannhatrang/leehun-criu)
- Branch: `2026-08-17/fix-nvidia-mount-skip-flag`

**CRI-O**
- Repo: [lehuannhatrang/leehun-cri-o](https://github.com/lehuannhatrang/leehun-cri-o)
- Branch: `2026-08-18/fix-redundant-mount`

### 1.2. FluidCR wheel

Clone repo và build wheel:

```bash
git clone https://github.com/lehuannhatrang/FluidCR.git
cd FluidCR
git checkout anhvt-op
python -m build
```

Sinh ra `dist/` chứa wheel. Copy lên NFS shared storage cho pod đọc được, ví dụ folder của PVC `vscode-workspace` ([workspace-pvc.yaml](hami/vitu/prereqs/workspace-pvc.yaml)). Cách này là tạm thời, sau này thay bằng webhook.

## 2. Deploy example

Image trong ví dụ trỏ vào Harbor nội bộ, cũng đã có trên Docker Hub — cluster khác chỉ cần đổi tiền tố:

```
192.168.40.246:30080/anhvt/kernel-huggingface-gpu:3.2.3-cu128
docker.io/anhvtssu/kernel-huggingface-gpu:3.2.3-cu128
```

### 2.1. Khởi tạo vscode-server

Pod mount hostPath `/opt/remote-dev-instances/vscode-remote-dev-modified` vào `/opt/remote-dev`. Node có sẵn cây code-server thì copy ra bản riêng, chưa có thì bỏ qua (init container tự cài):

```bash
sudo cp -a /opt/remote-dev-instances/vscode-remote-dev \
           /opt/remote-dev-instances/vscode-remote-dev-modified
sudo chown -R 1000:100 /opt/remote-dev-instances/vscode-remote-dev-modified
```

```bash
kubectl apply -f examples/vscode-server/hami/vitu/prereqs
kubectl apply -f examples/vscode-server/hami/vitu/vscode-split-hami.yaml
```

`prereqs/`: ServiceAccount + RBAC exec, PVC `vscode-workspace`, Service NodePort `30892`. Sửa `nodeSelector` trong `vscode-split-hami.yaml` cho đúng node.

### 2.2. Cài đặt extension của vscode-server

Chạy trên node đang chạy pod, sau khi pod Running:

```bash
cd FluidCR/examples/vscode-server
./ui/install.sh /opt/remote-dev-instances/vscode-remote-dev-modified
```

Script cài extension ([ui/extension/](ui/extension/)) và hàng nút trên panel ([ui/fluidcr-panel.js](ui/fluidcr-panel.js)). Node cần `python3`; xong thì F5 trình duyệt. Code-server nâng cấp làm mất nút thì chạy lại.

### 2.3. Truy cập vscode-server và tạo training job

Truy cập `http://<node-ip>:30892/`, click nút `CNLab bash` rồi gõ:

```bash
python train.py
```

Copy [hami/vitu/train.py](hami/vitu/train.py) vào `/home/jovyan/work` (PVC `vscode-workspace`). Job chạy trong container `trainer`, log ở `/home/jovyan/logs/train.log` — bấm `VIEW LOGS` để xem.

## 3. Deploy API checkpoint và restore

[api/](api/) bọc luồng checkpoint/restore của các nút panel thành hai endpoint HTTP, gọi được từ ngoài IDE. Namespace mặc định trong `deploy/`: `anhvt-cr`.

```bash
cd FluidCR/examples/vscode-server/api
kubectl apply -f deploy/rbac.yaml
kubectl apply -f deploy/deployment.yaml
kubectl apply -f deploy/service.yaml
```

- Image: `docker.io/anhvtssu/fluidcr-api:0.1.0`. Chỉ khi sửa code trong `api/app/` mới phải build lại, push lên registry của mình rồi đổi `image:`.
- Không ghim node; khối `nodeAffinity` để sẵn dạng comment trong `deploy/deployment.yaml`.
- NodePort `30088` trong `deploy/service.yaml`, đổi nếu trùng.

Kiểm tra:

```bash
curl -s http://<node-ip>:30088/healthz
```

Một vòng đầy đủ (câu trả lời của checkpoint chính là body của restore):

```bash
curl -s -X POST "http://<node-ip>:30088/api/v1/vscode/checkpoint/anhvt-cr/vscode-split/trainer?resume_after_checkpoint=false" > ck.json

kubectl delete pod vscode-split -n anhvt-cr

curl -s -X POST "http://<node-ip>:30088/api/v1/vscode/restore/anhvt-cr/vscode-split/trainer?node=<node>&resume_after_restore=true" \
  --data-binary @ck.json -H 'Content-Type: application/json'
```

Kiểm tra `ck.json` **trước khi xoá pod**: chỉ restore được khi `jq -r .status ck.json` trả `succeeded`. Lượt hỏng thì `checkpoint_path` rỗng, restore trả `422` — đọc `jq -r .message ck.json` để biết hỏng ở đâu, và chưa xoá pod thì checkpoint lại được.

- `resume_after_checkpoint` (mặc định `false`): dump xong chạy tiếp job luôn. Để `false` thì job nằm yên đúng trạng thái trong file tar, dump lại được nếu lượt đó hỏng.
- `node` (mặc định lấy từ body): restore sang node khác.
- `resume_after_restore` (mặc định `false`): container lên xong chạy tiếp job.
