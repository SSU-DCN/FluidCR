# Notebook checkpoint/restore: runbook migration

Một chu trình đầy đủ: checkpoint ở mức ứng dụng, dump toàn bộ pod bằng
kubelet/CRIU, restore bằng CRI-O, và resume. Đã kiểm chứng ngày 2026-09-30 với
restore trên cùng một node.

Mỗi bước dưới đây đều nêu rõ cần kiểm tra gì trước khi đi tiếp. Một bước mà
kiểm tra không đạt sẽ làm các bước sau trở nên vô nghĩa -- hãy dừng lại ở đó
thay vì chạy tiếp.

## 0. Điều kiện cần

- Một node có GPU, chạy CRI-O, và bật feature `ContainerCheckpoint` của kubelet.
- `checkpoint-sa` trong namespace hiện tại, được gán role có quyền
  `nodes/checkpoint`.
- FluidCR admission webhook đang chạy, và namespace đích nằm trong
  `namespaceSelector` của nó (kiểm tra bằng
  `kubectl get mutatingwebhookconfiguration fluidcr-inject -o jsonpath='{.webhooks[0].namespaceSelector}'`).
- Một storage class `ReadWriteMany` có provisioner nằm trên node đang Ready.

Chọn node và ghi vào cả hai manifest:

```
NODE=<ten-node>
sed -i "s/kubernetes.io\/hostname: .*/kubernetes.io\/hostname: $NODE/" \
  examples/notebook/anh/anh-kernel-pod.yaml \
  examples/notebook/anh/anh-kernel-pod-restore.yaml
```

File tar checkpoint được ghi vào thư mục kubelet của node đang chạy pod, nên
pod nguồn và pod restore phải được ghim vào cùng một node. Dùng `nodeSelector`,
tuyệt đối không dùng `spec.nodeName`: pod có `nodeName` sẽ bỏ qua
kube-scheduler, và khi đó HAMi DRA ResourceClaim sẽ không bao giờ được cấp phát.

## 1. Tạo pod

```
kubectl apply -f examples/notebook/anh/anh-namespace.yaml
kubectl apply -f examples/notebook/anh/anh-checkpoint-pvc.yaml
kubectl apply -f examples/notebook/anh/anh-kernel-service.yaml
kubectl apply -f examples/notebook/anh/anh-kernel-pod.yaml
```

Service cho JupyterLab một URL cố định, `http://<node-ip>:30888/lab?token=fluidcr`.
Nó chọn cả pod nguồn lẫn pod restore qua label `app: fluidcr-notebook`, nên URL
không đổi sau bước 6 và không phải mở lại `port-forward`. Service không cần cho
phần CRIU -- bỏ qua được nếu bạn điều khiển notebook không qua trình duyệt.

PVC là bắt buộc, không phải tuỳ chọn. Nếu thiếu annotation `checkpoint-claim`,
webhook sẽ mount một `emptyDir` vào `/checkpoint`; `emptyDir` gắn với pod UID,
nên pod restore sẽ nhận được một thư mục rỗng và toàn bộ state của worker đã
lưu trước khi dump sẽ mất.

Kiểm tra -- PVC phải `Bound`, pod phải `Running`, và:

```
kubectl -n fluidcr-notebook get pod fluidcr-notebook-demo \
  -o jsonpath='{.metadata.annotations.fluidcr\.dcnlab\.com/injected}{"\n"}'
kubectl -n fluidcr-notebook get pod fluidcr-notebook-demo \
  -o jsonpath='{range .spec.volumes[*]}{.name}{" -> "}{.persistentVolumeClaim.claimName}{"\n"}{end}'
```

Kết quả mong đợi: `true`, và `fluidcr-checkpoint -> fluidcr-notebook-checkpoint`.
Nếu dòng thứ hai không hiện tên claim, volume đang là `emptyDir` và phần CRIU
của runbook này không thể hoạt động.

## 2. Bắt đầu training

```
kubectl -n fluidcr-notebook exec -i fluidcr-notebook-demo -c notebook -- \
  sh -c 'cat > /home/jovyan/work/anh.ipynb' < examples/notebook/anh/anh.ipynb

kubectl -n fluidcr-notebook exec -i fluidcr-notebook-demo -c notebook -- \
  sh -c 'cat > /tmp/drive.py && python /tmp/drive.py' \
  < examples/notebook/anh/anh-drive_kernel.py
```

Script driver mở notebook qua contents API, tạo một kernel session gắn với
notebook đó, chạy các cell, rồi thoát trong khi cell training vẫn tiếp tục chạy.

Kiểm tra:

```
python examples/notebook/run_checkpoint_test.py \
  -n fluidcr-notebook -p fluidcr-notebook-demo --status
```

`-n` và `-p` là bắt buộc: nếu không, script sẽ đi tìm pod theo label
`component=kernel`, mà chỉ template Enterprise Gateway mới gắn label này. Kết
quả mong đợi: có pid của worker, `generation 1`, pid đó xuất hiện trong danh
sách `gpu pids`, và số step tăng dần.

## 3. Đối chứng: chu trình ở mức ứng dụng, chưa dùng CRIU

Chạy bước này trước phần CRIU. Nếu nó thất bại thì phần CRIU chắc chắn cũng
không thể thành công, và ở đây nguyên nhân dễ nhìn ra hơn.

```
python examples/notebook/run_checkpoint_test.py \
  -n fluidcr-notebook -p fluidcr-notebook-demo
```

Script sẽ checkpoint worker, xác nhận pod đã về trạng thái chỉ còn CPU, gỡ
lock, rồi kiểm tra vòng lặp training resume tiếp chứ không chạy lại từ đầu. Kết
quả mong đợi: `ALL CHECKS PASSED`. Exit code chỉ bằng 0 khi mọi kiểm tra đều đạt.

## 4. Đưa pod vào trạng thái an toàn để snapshot

CRIU phải chạy khi không còn tiến trình nào giữ GPU. Đợi training chạy trở lại,
rồi:

```
kubectl -n fluidcr-notebook exec fluidcr-notebook-demo -c notebook -- \
  fluidcr-ctrl checkpoint --all
```

Kiểm tra sau vài giây:

```
kubectl -n fluidcr-notebook exec fluidcr-notebook-demo -c notebook -- sh -c '
  test -f /checkpoint/notebook/lock && echo "lock: present" || echo "lock: MISSING"
  ls -l /checkpoint/notebook/latest.pt
  for p in /proc/[0-9]*; do ls -l $p/fd 2>/dev/null | grep -q nvidia && echo "still on GPU: $p"; done
  tail -1 /checkpoint/demo-steps.txt'
```

Yêu cầu: lock đã xuất hiện, `latest.pt` đã được ghi, và không có dòng
`still on GPU` nào. Ghi lại step cuối cùng -- đó là mốc mà pod restore phải
chạy tiếp từ đó.

Từ lúc này pod sẽ giữ nguyên trạng thái cho tới khi lock bị gỡ, nên các bước
sau không bị áp lực về thời gian.

## 5. Dump pod

Chạy trực tiếp trên node; script gọi tới `localhost:10250`.

```
./examples/notebook/anh/checkpoint-pod-notebook.sh
```

Script trả về đường dẫn file tar. Ghi đường dẫn đó vào manifest restore:

```
TAR=<duong-dan-lay-tu-output>
sed -i "s|checkpoint-restore.crio.io/notebook: \".*\"|checkpoint-restore.crio.io/notebook: \"$TAR\"|" \
  examples/notebook/anh/anh-kernel-pod-restore.yaml
```

Nếu lỗi `type DUMP errno 0`, hãy đọc `/tmp/criu.log` trên node. Các nguyên nhân
đã biết: io_uring của node trong VS Code, MPTCP listener của Coder agent, một
uprobe đã kích hoạt, hoặc một CDI mount đè lên `/lib/firmware`.

## 6. Restore

```
kubectl -n fluidcr-notebook delete pod fluidcr-notebook-demo
kubectl apply -f examples/notebook/anh/anh-kernel-pod-restore.yaml
```

Việc xoá pod nguồn ở đây là bắt buộc, và đó là hệ quả của việc dùng chung PVC:
cả hai pod mount cùng một volume, nên `/checkpoint/notebook/lock` chỉ là một
file duy nhất. Resume trên pod restore sẽ gỡ đúng cái lock mà launcher của pod
nguồn cũng đang chờ, khiến cả hai worker cùng hồi sinh và ghi đè lên cùng một
`latest.pt` và cùng một step log.

Việc xoá pod không làm mất dữ liệu -- file tar nằm trên đĩa của node và
`latest.pt` nằm trên PVC -- nhưng cũng không còn đường quay lại pod nguồn nếu
restore hỏng. Cách khắc phục khi đó là chạy lại từ bước 1.

Kiểm tra xem cây tiến trình có thực sự được dựng lại từ image CRIU thay vì từ
một entrypoint mới:

```
kubectl -n fluidcr-notebook exec fluidcr-notebook-restored -c notebook -- \
  sh -c 'ps -eo pid,ppid,cmd --sort=pid | head -8; cat /tmp/fluidcr-notebook/default/worker.json'
```

Kernel id của `ipykernel_launcher` và pid của `fluidcr-launcher` phải trùng với
trước khi dump, và `replay.jsonl` phải vẫn còn trong thư mục session. Nếu kernel
id hoàn toàn mới thì container đã khởi động lại bình thường và checkpoint không
hề được dùng.

Nếu pod không lên, `kubectl describe` thường chỉ ra nguyên nhân:
`Missing bind mounts /opt/fluidcr` nghĩa là thiếu annotation `inject`;
`name is reserved` là do restartCount cũ còn sót; `image not known` là vấn đề
của artifacts store trong CRI-O.

## 7. Resume và xác minh

```
kubectl -n fluidcr-notebook exec fluidcr-notebook-restored -c notebook -- \
  fluidcr-ctrl resume --all
```

Worker sẽ hồi sinh với generation mới và replay lại các cell đã gắn tag. Sau đó:

```
kubectl -n fluidcr-notebook exec fluidcr-notebook-restored -c notebook -- sh -c '
  echo "steps: $(wc -l < /checkpoint/demo-steps.txt)"
  echo "last: $(tail -1 /checkpoint/demo-steps.txt)"
  echo "duplicates:"; sort /checkpoint/demo-steps.txt | uniq -d'
```

Bài kiểm tra đạt khi số step tiếp tục tăng vượt qua con số đã ghi ở bước 4 và
`duplicates` không in ra gì. Danh sách trùng lặp rỗng mới là kết quả thực sự
quan trọng: nó chứng minh vòng lặp resume đúng từ step đã lưu chứ không chạy
lại phần việc đã làm.

Xác nhận luôn là phiên notebook cũng sống sót:

```
kubectl -n fluidcr-notebook exec fluidcr-notebook-restored -c notebook -- python -c "
import requests
H={'Authorization':'token fluidcr'}
print(requests.get('http://localhost:8888/api/contents/work/anh.ipynb',
                   params={'type':'notebook','content':'1'},headers=H,timeout=20).status_code)
print(requests.get('http://localhost:8888/api/kernels',headers=H,timeout=20).json())"
```

Kết quả mong đợi: `200` và vẫn đúng kernel id cũ, trạng thái `busy`. Nếu không
phải 200 thì nhiều khả năng là lock sqlite của nbsignatures, thứ mà pod này né
được nhờ `--NotebookNotary.db_file=:memory:`.

## Báo động giả cần biết trước

Chạy `kubectl exec nvidia-smi` trong pod restore sẽ bị segfault kèm thông báo
`Fail to open shrreg ... errno=2`. Đây là lỗi lệch mount đã biết của HAMi, không
phải restore hỏng: CRIU khôi phục mount namespace vẫn chứa thư mục theo UID của
pod nguồn, trong khi một tiến trình mới exec vào lại nhận env trỏ tới UID của
pod mới. Training không bị ảnh hưởng vì launcher là con cháu của pid 1 sau khi
restore nên thừa hưởng đúng env. Hãy đánh giá kết quả restore qua step log,
đừng đánh giá qua `nvidia-smi`.

## Dọn dẹp

```
kubectl -n fluidcr-notebook delete pod fluidcr-notebook-restored
kubectl -n fluidcr-notebook delete svc fluidcr-notebook
kubectl -n fluidcr-notebook delete pvc fluidcr-notebook-checkpoint
```

File tar checkpoint vẫn nằm trong thư mục kubelet của node và phải xoá thủ công
ở đó.

## Chưa nằm trong phạm vi

Restore sang node khác. Toàn bộ nội dung trên chỉ được kiểm chứng với pod nguồn
và pod restore trên cùng một node. Restore sang node khác còn phụ thuộc thêm
vào việc phiên bản driver NVIDIA phải khớp, tập lệnh CPU phải khớp (payload
build với AVX-512 sẽ chết vì SIGILL trên node không có AVX-512), và node đích
phải cung cấp được đúng các masked-path mount tương ứng.
