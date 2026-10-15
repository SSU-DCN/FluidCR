# Notebook mode: các magic `%fluidcr`

Cách điều khiển một phiên GPU có thể migrate từ Jupyter notebook. Phần
checkpoint/restore -- manifest, dump bằng kubelet, restore bằng CRI-O -- nằm ở
[anh-migration-runbook.vi.md](anh-migration-runbook.vi.md).

```
%load_ext fluidcr.notebook
%fluidcr status
```

## Hai namespace, một container

`%%fluidcr` không chạy cell trong kernel. Magic gửi nội dung cell qua Unix
socket sang **worker process** do `fluidcr-launcher` spawn, worker exec nó
trong namespace riêng của mình (`fluidcr/notebook/worker.py`).

```
jupyter kernel (chỉ CPU)           worker process (giữ GPU)
  a = 1                              os, time, torch, model, ...
  %%fluidcr  ──submit──────────────▶ exec(cell, self.namespace)
```

Hệ quả, tất cả đều là chủ ý:

- Biến đặt ở cell thường thì worker không thấy, và biến đặt trong cell
  `%%fluidcr` thì cell thường không thấy -- gọi `model` ngoài magic sẽ
  `NameError`.
- Cell routed trả về **text stream**, không phải giá trị. Không có `Out[n]`,
  không có rich display (plot inline, HTML của DataFrame).
- Hai process nằm cùng một container nên dùng chung filesystem. Đó là cách
  được hỗ trợ để chuyển dữ liệu giữa chúng.

Tách như vậy vì FluidCR hạ CUDA context bằng cách giết process đang giữ nó.
Chạy code GPU trong kernel đồng nghĩa với việc checkpoint sẽ giết kernel.

### Cây process thật





Worker là một process Linux riêng hẳn, không phải thread hay namespace ảo.
Bên trong pod:

ps -eo pid,ppid,etime,args --forest


```
PID  PPID  ELAPSED  COMMAND
  1     0    45:31  jupyter-lab --ip=0.0.0.0 --port=8888 ...
 98     1    45:31  python -m ipykernel_launcher -f .../kernel-05984bcc.json
121    98    45:31   \_ python /opt/fluidcr/bin/fluidcr-launcher ... -m fluidcr.notebook.worker
163   121    43:34       \_ python -u -m fluidcr.notebook.worker
```

- **98** là kernel notebook: nơi `a = 1` sống, nơi `%fluidcr status` chạy.
- **121** là launcher, do kernel spawn bằng `subprocess.Popen`
  (`fluidcr/notebook/client.py`).
- **163** là worker: nơi `model`, `torch`, CUDA context sống.

Giữa kernel và worker không có bộ nhớ chung. Chúng trao đổi qua **Unix socket**
trong thư mục session; kernel gửi chuỗi code sang, worker exec rồi ghi output
ra file, kernel đọc file đó và in lên cell. Chỉ có **text** đi qua, không có
object Python nào.

Ba điểm đáng chú ý trong cây này:

- **Launcher ở giữa là có lý do.** Nó không chạy code của bạn, chỉ sinh ra và
  trông worker. Khi SIGUSR1 tới, worker lưu checkpoint rồi `os._exit(99)` --
  CUDA context chết theo. Launcher giữ checkpoint trong RAM, chờ CRIU
  chụp/restore xong rồi spawn lại worker. Không có tầng launcher thì worker
  chết là hết, không còn ai gọi nó dậy.
- **`ELAPSED` cho thấy đúng điều đó**: launcher 45:31 nhưng worker chỉ 43:34 --
  worker hiện tại là process **mới**, được spawn lại sau checkpoint, không phải
  process đã tạo `model` ban đầu. `%fluidcr status` thể hiện qua trường
  `generation`: lần đầu là 1, mỗi lần respawn tăng lên.
- **Worker được tách khỏi process group của kernel** (`start_new_session=True`).
  Nút stop trong JupyterLab chỉ gửi SIGINT tới kernel, không tới worker -- đó
  là lý do phải dùng `%fluidcr interrupt`.

Cả ba process nằm **chung một container**, nên chung filesystem (`/checkpoint`,
`/tmp`) và chung GPU device. Đó là lý do cách chuyển weights qua file hoạt động.

### Cái gì sống sót qua migration

- State của kernel (`a = 1`) sống vì chính process kernel được CRIU snapshot
  cùng với container.
- State của worker **không** quay lại qua CRIU -- worker gọi `os._exit(99)`
  trước khi snapshot được chụp. Launcher spawn lại nó trên node đích và
  **replay các cell đã ghi** để dựng lại namespace, sau đó `latest.pt` được
  restore để đưa tensor và vị trí vòng lặp về đúng chỗ.

Replay là *chạy lại*, không phải khôi phục object. Cái gì không tái tạo được
bằng việc chạy lại cell và cũng không nằm trong torch checkpoint thì mất: giá
trị random, timestamp, biến trong cell `--no-replay`. Side effect (ghi file,
tải dataset) sẽ chạy lại.

## Một `%` hay hai `%%`?

Đây là quy ước của IPython. Cùng tên `fluidcr` được đăng ký **hai lần**, dưới
hai loại magic khác nhau (`fluidcr/notebook/magics.py`):

```python
@line_magic("fluidcr")
def fluidcr_line(self, line): ...          # một %

@cell_magic("fluidcr")
def fluidcr_cell(self, line, cell): ...    # hai %%
```

**`%fluidcr` (một dấu) -- line magic.** Chỉ dòng đó thuộc về magic, phần còn
lại của cell vẫn là Python chạy ở kernel:

```python
%fluidcr vars        # magic nhận chuỗi "vars"
x = 2 + 2            # Python thường, chạy ở kernel
```

**`%%fluidcr` (hai dấu) -- cell magic.** Nó nuốt cả cell. IPython truyền hai
thứ: dòng đầu (tham số) và toàn bộ phần thân dưới dạng chuỗi -- chuỗi đó chính
là cái được gửi sang worker:

```python
%%fluidcr --tag train     # line = "--tag train"
import torch              # ┐
model = ...               # ├─ cell = cả khối này, gửi sang worker
for epoch in range(30):   # ┘
```

| | `%fluidcr` | `%%fluidcr` |
| --- | --- | --- |
| Phạm vi | một dòng | cả cell |
| Vị trí | dòng nào cũng được | **bắt buộc là dòng đầu tiên** của cell |
| Dùng để | ra lệnh cho worker: `status`, `vars`, `get`, `follow`, `logs`, `interrupt`, `reset`, `auto`... | chạy code trên worker |
| Chạy ở đâu | trong kernel | trong worker |

Nhớ nhanh: **một `%` để ra lệnh cho worker, hai `%%` để đưa code cho worker
chạy.**

Khi đọc source đừng nhầm: chuỗi `"usage: %%fluidcr auto on|off (currently %s)"`
in ra màn hình thành `%fluidcr auto on|off`, vì đó là chuỗi `%`-format nên `%%`
được escape thành một dấu `%`.

## Cell magic: `%%fluidcr [options]`

| Tham số | Tác dụng |
| --- | --- |
| `--tag NAME` | Đặt tên cho cell. Khi replay, với mỗi tag chỉ bản **gần nhất** được chạy lại, nên chạy lại cell setup sẽ thay thế bản cũ thay vì chất thêm một bản. |
| `--no-replay` | Không chạy lại cell này sau migration. Dùng cho thao tác một lần -- in giá trị, dump weights, vẽ nhanh -- không thuộc phần dựng lại namespace. |
| `--detach` (`--async`) | Submit rồi trả về ngay, in ra `job_id`. Bám lại bằng `%fluidcr follow JOB_ID`. |
| `--timeout SEC` | Chỉ ngừng **theo dõi output** sau SEC giây. Job vẫn chạy tiếp; đây không phải giới hạn thời gian chạy và không kill được job. |
| `--help`, `-h` | In usage, không chạy gì. |

```python
%%fluidcr --tag setup
import torch
model = torch.nn.Linear(128, 1).cuda()
optimizer = torch.optim.Adam(model.parameters())
```

```python
%%fluidcr --tag train
for epoch in range(EPOCHS):
    for step, (x, y) in enumerate(loader):
        ...
```

## Line magic: `%fluidcr <command>`

| Lệnh | Tác dụng |
| --- | --- |
| `%fluidcr` / `help` | In usage. |
| `status` | Session dir, pid worker và launcher, generation, payload active, checkpoint path, cwd, số replay entry, job hiện tại, trạng thái CUDA. Không bao giờ chặn -- khi đang migrate nó báo "away for migration" thay vì ngồi chờ. |
| `start` | Spawn launcher + worker. Cell `%%fluidcr` tự làm việc này nên hiếm khi cần. |
| `stop` | Yêu cầu worker thoát sau khi xong job hiện tại. |
| `restart` | Khởi động lại worker; các cell đã ghi được replay. |
| `reset` | Xoá namespace worker và replay log. Không đụng tới file checkpoint -- muốn chạy lại hoàn toàn từ đầu thì xoá `latest.pt` riêng. |
| `interrupt` | Ném KeyboardInterrupt vào cell đang chạy trên worker. Đây là cách duy nhất dừng job; Ctrl-C ở notebook không tới được worker. |
| `vars` | Liệt kê tên và kiểu của biến trong namespace worker. |
| `get NAME` | In `repr(NAME)`, cắt ở 4000 ký tự. Chỉ nhận **tên biến trần** -- `get model[0].weight` sẽ báo không định nghĩa. |
| `replay` | In replay log: seq, generation, status, cờ replay, tag. Cho biết chính xác cái gì sẽ chạy lại sau migration. |
| `follow [JOB_ID]` | Bám lại output của job, mặc định là job mới nhất. Dùng sau migration hoặc sau khi reload trình duyệt, khi front-end mất dấu output thuộc cell nào. |
| `logs [N]` | N dòng cuối của worker log (mặc định 50). Nơi hiện lỗi khởi động launcher/worker. |
| `auto on\|off` | Route mọi cell thường sang worker, khỏi cần gõ marker. Cell bắt đầu bằng `%`, `!`, `?` vẫn chạy ở kernel. Mặc định tắt: cell routed mất rich display, và chính marker là thứ cho biết cell đang chạy ở namespace nào. |

## Lấy giá trị từ worker ra

`%fluidcr get` chỉ cho bạn `repr`. Muốn dữ liệu thật thì phải đi qua file.

**Sau khi cell train kết thúc** -- dump từ worker, load ở kernel:

```python
%%fluidcr --no-replay
import torch
torch.save({k: v.cpu() for k, v in model.state_dict().items()},
           "/checkpoint/weights.pt")
```

```python
import torch
sd = torch.load("/checkpoint/weights.pt", map_location="cpu")
sd["0.weight"][:2, :5]
```

Để file dưới `/checkpoint`: đó là PVC nên nó sống qua restore.

**Khi training vẫn đang chạy**, đọc checkpoint mà FluidCR đã ghi. Cấu trúc của
nó nằm ở `fluidcr/backends/pytorch.py`:

```python
import torch
ckpt = torch.load("/checkpoint/notebook/latest.pt",
                  map_location="cpu", weights_only=False)
ckpt["global_step"], ckpt.get("epoch")
sd = ckpt["models"][0]["state_dict"]
opt = ckpt["optimizers"][0]["state_dict"]
```

`weights_only=False` là bắt buộc -- payload chứa cả `rng_states` và metadata
chứ không chỉ tensor.

Hoặc cho chính vòng train ghi định kỳ:

```python
if step % 20 == 0:
    torch.save({k: v.cpu() for k, v in model.state_dict().items()},
               "/checkpoint/weights-live.pt")
```

## Những hành vi nên biết trước khi bị bất ngờ

- **Cell chạy tuần tự.** Một hàng đợi, một thread thực thi. Cell thứ hai nằm ở
  `queued` cho tới khi cell đầu xong -- nên cell dump submit trong lúc đang
  train sẽ không chạy cho tới khi train kết thúc. `status`, `vars`, `get` và
  `interrupt` do thread socket trả lời nên luôn phản hồi ngay.
- **Ctrl-C khi đang follow** lần đầu không đụng gì tới job, chỉ cảnh báo. Bấm
  lần hai **trong vòng 5 giây** để detach khỏi output; job vẫn chạy tiếp. Muốn
  dừng thật thì dùng `%fluidcr interrupt`.
- **Cell lỗi không được replay.** Chỉ entry ở trạng thái `done`, `running`
  hoặc `queued` mới chạy lại; entry `error` bị bỏ qua.
- **Cell đang `running` lúc checkpoint** sẽ được chạy lại và ghi tiếp vào cùng
  file output, phía trước có dòng
  `--- resumed on worker generation N ---`.
- **Biến môi trường**: `FLUIDCR_NOTEBOOK_MIGRATION_TIMEOUT` (mặc định 1800s --
  thời gian follow chờ worker quay lại), `FLUIDCR_NOTEBOOK_LAUNCHER_DEBUG=1`
  (launcher log verbose), `FLUIDCR_NOTEBOOK_DIR` / `FLUIDCR_NOTEBOOK_SESSION`
  (thư mục session, mặc định `/tmp/fluidcr-notebook/default`).

## Nguồn

- `fluidcr/notebook/magics.py` -- parse tham số và các line command
- `fluidcr/notebook/worker.py` -- namespace, hàng đợi thực thi, replay
- `fluidcr/notebook/client.py` -- phía kernel, follow và detach
- `fluidcr/notebook/replay.py` -- replay log và quy tắc tag supersession
