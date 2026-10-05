# HAMi vGPU: checkpoint/restore

Biến thể HAMi của [`../README.md`](../README.md). Thay vì chiếm trọn một V100
qua `gpu.nvidia.com`, pod xin một lát cắt (`cores` + `memory`) qua device class
`hami-core-gpu.project-hami.io`, và HAMi-core thực thi hạn mức đó bằng
`libvgpu.so` nạp qua `/etc/ld.so.preload`.

Checkpoint thì không khác gì bản thường. **Restore thì khác**, và cần một bước
thủ công — phần còn lại của tài liệu này nói về bước đó.

## Các file

| File | Vai trò |
| --- | --- |
| `vscode-split-hami.yaml` | Pod gốc. Giống `../vscode-split.yaml` nhưng dùng claim HAMi. |
| `vscode-split-restore-hami-v2.yaml` | Bản restore. Điền đường dẫn tar vào annotation `checkpoint-restore.crio.io/trainer`. |
| `vscode-split-restore-hami.yaml` | Bản restore cũ, giữ để tham khảo. |
| `resource-claim-template-hami-v100.yaml` | `vscode-gpu-hami-v100` — 30 cores / 8Gi. |
| `resource-claim-template-hami-v100-16Gb.yaml` | `vscode-gpu-hami-v100-16gb` — 40 cores / 16Gi. |
| `resource-claim-template-hami-5090.yaml` | Bản cho RTX 5090. |

Chỉ node có ResourceSlice V100 mới xếp được pod này; `nodeSelector` trong
manifest ghim đúng node đó. Các lệnh `sudo` bên dưới chạy **trên node đang
chạy pod**.

## Hai triệu chứng của một pod vừa restore

**1. Mọi tiến trình mới segfault.**

```
[HAMI-core ERROR ...]: Fail to open shrreg /usr/local/vgpu/containers/<podUID mới>_trainer/<uuid>.cache: errno=2
Segmentation fault (core dumped)
```

**2. Claim mới không có tác dụng.** Restore với template 16Gi nhưng
`nvidia-smi` vẫn báo `8192MiB`, và cấp phát quá 8Gi vẫn OOM.

## Vì sao

CRIU khôi phục mount namespace từ ảnh checkpoint. Nó **không bỏ** bind mount của
HAMi — nó gắn thư mục host **mới** lên **đường dẫn cũ**:

```
$ sudo grep vgpu/containers /proc/<pid1 container>/mountinfo
/usr/local/vgpu/containers/<podUID MỚI>_trainer   →  mounted at
/usr/local/vgpu/containers/<podUID CHECKPOINT>_trainer
```

Hệ quả là container có hai bộ env mâu thuẫn:

| Tiến trình | Nguồn env | Đường dẫn | Hạn mức |
| --- | --- | --- | --- |
| Hậu duệ của PID 1 restored | ảnh checkpoint | podUID **checkpoint** — tồn tại | claim **lúc checkpoint** |
| `kubectl exec`, terminal | container config (CDI) | podUID **mới** — không tồn tại | claim **hiện tại** |

Nhánh thứ hai mở một đường dẫn không có thật → `errno=2` → segfault. Đó là
triệu chứng 1.

Triệu chứng 2 đến từ chỗ khác: hạn mức **không** nằm ở env. Nó nằm trong file
shrreg, do tiến trình **đầu tiên tạo ra vùng** ghi vào; mọi tiến trình sau chỉ
attach và đọc lại hạn mức ở *mỗi lần cấp phát*. Sau restore, worker được launcher
respawn nên thừa kế env checkpoint, và nó tạo vùng với hạn mức cũ.

Đặt `CUDA_DEVICE_MEMORY_SHARED_CACHE` trong manifest **không chữa được**: CDI
append bản sao của nó *sau* env manifest trong OCI spec, và bản sau thắng.
Không có cách khai báo — bắt buộc phải có bước mệnh lệnh sau restore.

## Runbook

Hai symlink làm cả hai đường dẫn quy về một vùng; sau đó một lệnh `nvidia-smi`
vừa tạo vùng với hạn mức của claim hiện tại, vừa là bước nghiệm thu.

```bash
NS=anhvt POD=vscode-split CTR=trainer
```

### 1. Restore

```bash
kubectl delete pod $POD -n $NS --wait=true
kubectl apply -f vscode-split-restore-hami-v2.yaml
kubectl get pod $POD -n $NS -w        # chờ 2/2 Running
```

### 2. Xác nhận cửa sổ — bước dễ hỏng nhất

Phải chưa có tiến trình CUDA nào chạm vào GPU.

```bash
sudo ls /usr/local/vgpu/containers/*/          # phải RỖNG
kubectl exec -n $NS $POD -c $CTR -- tail -1 /home/jovyan/logs/train.log
# → [Launcher] Lock at .../lock. Waiting for controller...
```

Đã có file `.cache` nghĩa là hạn mức cũ đã bị khoá vào vùng — xoá pod, làm lại
từ bước 1. **Đừng gõ `nvidia-smi` trước bước 5.**

### 3. Lấy biến

```bash
CID=$(kubectl get pod $POD -n $NS \
  -o jsonpath="{.status.containerStatuses[?(@.name==\"$CTR\")].containerID}" | sed 's|cri-o://||')
P1=$(sudo crictl inspect $CID | python3 -c "import sys,json;print(json.load(sys.stdin)['info']['pid'])")

OLD=$(kubectl exec -n $NS $POD -c $CTR -- sh -c \
  'tr "\0" "\n" < /proc/1/environ | grep ^CUDA_DEVICE_MEMORY_SHARED_CACHE= | cut -d= -f2-' | tr -d '\r')
NEW=$(kubectl exec -n $NS $POD -c $CTR -- sh -c 'echo $CUDA_DEVICE_MEMORY_SHARED_CACHE' | tr -d '\r')
echo "OLD = $OLD"; echo "NEW = $NEW"
```

`OLD` mang podUID của checkpoint, `NEW` mang podUID hiện tại. Nếu hai cái bằng
nhau thì pod không phải restored — dừng, không cần làm gì.

### 4. Symlink thư mục (cần root)

`/usr/local/vgpu/containers` là `root:root 0755` trong image nên `jovyan` không
ghi được, và `crictl exec` không có cờ đổi UID.

```bash
sudo nsenter -t $P1 -m -p -- sh -c \
  "ln -sfn '$(basename $(dirname $OLD))' '$(dirname $NEW)'"
sudo nsenter -t $P1 -m -p -- ls -la /usr/local/vgpu/containers/
```

### 5. Symlink file (không cần root)

Thư mục đã mount là `0777`.

```bash
kubectl exec -n $NS $POD -c $CTR -- sh -c '
OLD=$(tr "\0" "\n" < /proc/1/environ | grep ^CUDA_DEVICE_MEMORY_SHARED_CACHE= | cut -d= -f2-)
ln -sfn "$(basename $OLD)" "$(dirname $OLD)/$(basename $CUDA_DEVICE_MEMORY_SHARED_CACHE)"
echo "NEW → $(readlink -m $CUDA_DEVICE_MEMORY_SHARED_CACHE)"
echo "OLD → $(readlink -m $OLD)"'
```

Hai dòng cuối phải in ra cùng một đường dẫn.

### 6. Seed + nghiệm thu

```bash
kubectl exec -n $NS $POD -c $CTR -- nvidia-smi
```

Phải exit 0 và báo dung lượng của claim mới. Symlink file lúc này còn *dangling*;
`open(O_CREAT)` đi theo symlink và tạo đúng file đích, nên vùng ra đời ở đường
dẫn của lineage restored nhưng mang hạn mức của claim hiện tại. Một vùng, hai tên.

```bash
sudo ls -la /usr/local/vgpu/containers/*/      # 1 file thật + 1 symlink
```

### 7. Resume

```bash
kubectl exec -n $NS $POD -c $CTR -- fluidcr-ctrl resume --all
```

### 8. Kiểm tra lần cuối

```bash
sudo python3 -c "
import struct, glob, os
f=[x for x in glob.glob('/usr/local/vgpu/containers/*/*.cache') if not os.path.islink(x)][0]
d=open(f,'rb').read(2048)
print('mem', struct.unpack_from('<Q',d,1600)[0]/2**30, 'GiB   sm', struct.unpack_from('<i',d,1728)[0])"

kubectl exec -n $NS $POD -c $CTR -- bash -lic 'nvidia-smi'
```

## Chẩn đoán

| Triệu chứng | Nguyên nhân |
| --- | --- |
| Bước 2 đã có `.cache` | Có thứ chạm CUDA trước. Hạn mức đã khoá ở giá trị cũ. Làm lại từ bước 1. |
| Bước 6 vẫn segfault | Thiếu một trong hai symlink. |
| Bước 8 ra hạn mức cũ | Resume chạy trước seed. Thứ tự 4→5→6→7 là bắt buộc. |
| Bước 8 ra **hai** file `.cache` thật | Chỉ có symlink thư mục, thiếu symlink file → hai vùng kế toán độc lập, tổng vượt quota mà không ai báo. |
| `Limit inconsistency detected ... N expected, get M` trong `train.log` | **Bình thường.** Worker restored mang env cũ nhưng vùng ghi hạn mức mới; libvgpu chỉ log rồi đi tiếp, vùng chia sẻ vẫn thắng. |
| `resize: connect(/var/run/hami/memory-resizer.sock) failed errno=2` | **Bình thường.** Build libvgpu này có kênh resize động nhưng chưa daemon nào lắng nghe. |

## Checkpoint của một pod đã restore

Chạy lại được, cùng runbook, không cần gì thêm. Tar thế hệ hai nhận ra được
bằng cờ trong `config.dump`:

```bash
sudo tar -xOf <tar> config.dump | python3 -m json.tool | grep restored
# → "restored": true
```

Ba điều cần biết:

**`OLD` không trôi.** Env của PID 1 được CRIU khôi phục nguyên vẹn qua mọi thế
hệ, nên `CUDA_DEVICE_MEMORY_SHARED_CACHE` luôn trỏ về podUID và tên cache của
**thế hệ gốc**. Mountpoint cũng vậy. Bước 3 lấy ra cùng một giá trị dù restore
lần thứ mấy.

**Env PID 1 bị đóng băng ở claim gốc**, không phải claim của lần restore trước.
Nên "hạn mức cũ" luôn có nghĩa là claim lúc checkpoint đầu tiên. Hệ quả: nếu
claim mới trùng claim gốc thì hai nhánh env khớp nhau và dòng
`Limit inconsistency` không xuất hiện.

**Symlink thư mục tích lại mỗi thế hệ một cái.** Nó nằm trong rootfs nên đi
theo `rootfs-diff.tar` vào tar kế tiếp:

```
usr/local/vgpu/containers/<podUID thế hệ trước>_trainer -> <podUID gốc>_trainer
```

Vô hại — mọi symlink cùng trỏ một đích — nhưng dọn được thì gọn. Symlink *file*
nằm trong thư mục đã mount nên không vào tar.

## Phạm vi đã kiểm chứng

Kiểm chứng 2026-10-05, FluidCR, một GPU (`count: 1`), restore cùng node:

| Kịch bản | Kết quả |
| --- | --- |
| Thế hệ 1, nâng 8Gi/30 → 16Gi/40 | `nvidia-smi` trần exit 0; cấp phát 13 GiB (trước đó 5); OOM `/17179869184` |
| Thế hệ 2, hạ 16Gi/40 → 8Gi/30 | `nvidia-smi` trần exit 0; cấp phát 5 GiB; OOM `/8589934592` |

Cả hai lần training đều resume đúng từ step của checkpoint. Kịch bản đầu chạy
trên hai pod độc lập.

Chưa kiểm chứng: nhiều GPU, restore khác node.

Ràng buộc còn lại:

- **Cửa sổ thời gian không được cưỡng chế.** Cách này sống nhờ việc launcher
  FluidCR park chờ controller. Container nào restored rồi lao vào CUDA ngay thì
  không có cửa sổ, và cách này vô dụng.
- **Không có gì bắt ai phải chạy runbook.** Apply manifest restore mà quên thì
  im lặng nhận hạn mức cũ.
- **Hai tầng kế toán độc lập.** Scheduler ghi sổ ở `consumedCapacity` của
  ResourceSlice, libvgpu thực thi ở shrreg. Không cơ chế nào bắt chúng khớp. Vì
  seed lấy hạn mức từ env do CDI inject từ chính claim đã cấp phát, hai tầng
  khớp nhau — đừng sửa tay một bên.

Bỏ được ràng buộc root bằng cách thêm vào image:

```dockerfile
RUN mkdir -p /usr/local/vgpu/containers && chmod 0777 /usr/local/vgpu/containers
```

Khi đó cả 4 bước chạy bằng `kubectl exec` thường, và [`../api/app/restore.py`](../api/app/restore.py)
tự lo được giữa restore và resume.
