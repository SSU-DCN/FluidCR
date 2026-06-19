# Phản biện: Giá trị của FluidCR trong Distributed Training (PyTorch DDP / RayJob)

> **Loại tài liệu:** Phân tích kiến trúc / phản biện thiết kế (architecture critique).
> **Ngày:** 2026-06-08
> **Phạm vi:** Đánh giá xem FluidCR (và CRIU nói chung) có ý nghĩa gì khi áp dụng vào
> distributed training, khi mà PyTorch DDP / Ray Train đã đồng bộ gradient ở mỗi step
> còn FluidCR cũng chỉ checkpoint được ở biên giữa các step.
> **Tài liệu liên quan:** [distributed_training.md](distributed_training.md) (thiết kế multi-GPU),
> [FluidCR_Architecture.md](FluidCR_Architecture.md) (baseline single-worker).
> **Nguyên tắc:** Mọi dữ kiện ngoài repo đều có nguồn chính thống trích dẫn verbatim ở
> [Phụ lục A](#phụ-lục-a--trích-dẫn-verbatim-từ-nguồn-chính-thống). Các suy luận được đánh dấu rõ.

---

## 0. Câu hỏi được đánh giá

Giả thuyết hoài nghi cần phản biện:

> "PyTorch DDP / RayJob luôn synchronize gradient parameter giữa các step; trong khi đó,
> đơn vị nhỏ nhất mà FluidCR checkpoint được vẫn chỉ là giữa các step. Thế thì FluidCR có ý
> nghĩa gì nữa? Nếu sai, có scenario nào dùng được FluidCR hay CRIU trong distributed training không?"

---

## TL;DR — Phán quyết

Lập luận trên **đúng ở 2 tiền đề, nhưng kết luận là một _non-sequitur_**.

- ✅ "DDP/Ray Train đồng bộ gradient giữa mỗi step" — **đúng**.
- ✅ "Đơn vị nhỏ nhất FluidCR checkpoint được là biên giữa các step" — **đúng** (cả về code lẫn lý thuyết NCCL).
- ❌ "⟹ FluidCR vô nghĩa" — **sai**, vì dựa trên tiền đề ẩn không đúng: rằng *giá trị của FluidCR
  nằm ở độ mịn (granularity) của checkpoint*. Không phải. FluidCR **chưa bao giờ** mịn hơn
  `torch.save`. Giá trị của nó nằm ở 3 trục **khác hẳn** granularity:
  1. **Phạm vi gián đoạn** — partial migration giữ N−1 rank "nóng" trong VRAM (thứ DDP/Ray
     *không làm được* vì recovery là all-or-nothing).
  2. **Di trú dị chủng phần cứng** V100→A100 (thứ CRIU-GPU *không làm được* vì bị khóa
     "same chip type").
  3. **Zero-code-change + zero-step-loss**.

Nói thẳng: **trong pure DDP, nếu mục tiêu chỉ là "lưu rồi restart cả job", thì lập luận
hoài nghi đúng — FluidCR/CRIU là thừa**; một `torch.save` trên rank 0 + `torchrun --max-restarts`
đơn giản hơn nhiều. FluidCR chỉ "có nghĩa" khi bài toán là **migration có kế hoạch**
(drain / preempt / defrag / đổi đời GPU), không phải crash-recovery thuần.

---

## 1. FluidCR thực sự làm gì (đọc từ code, không phải từ branding)

Đây là điểm quan trọng nhất và nó **làm phản biện sắc hơn cả mức ban đầu nghĩ**.
Branding nói "Live Snapshotting GPU bằng CRIU". Code nói khác.

Luồng thực tế ([fluidcr/__init__.py:508](../fluidcr/__init__.py#L508) `_sigusr1_handler`
→ [launcher.py:165](../launcher.py#L165) `main`):

```
SIGUSR1 → (FLUIDCR_DISTRIBUTED? drain NCCL) → save .pt → release_gpu → os._exit(99)
                                                                         │
                          worker CHẾT ở đây ───────────────────────────┘
                                                                         │
launcher thấy exit 99 → đọc .pt vào RAM → tạo lock → ĐỢI → CRIU chụp container
```

**Quan sát then chốt:** tại thời điểm CRIU chụp, **process giữ GPU đã chết**
([fluidcr/__init__.py:561](../fluidcr/__init__.py#L561) `os._exit`). Cái còn sống để CRIU chụp chỉ
là **launcher** (CPU-only, đang `_wait_for_lock_removal` tại [launcher.py:120](../launcher.py#L120))
cộng file `.pt` đã buffer vào RAM ([launcher.py:126](../launcher.py#L126) `_slurp_checkpoint`).

Hệ quả — ngược với trực giác thông thường về CRIU:

| Thành phần state | Được mang đi bằng | KHÔNG phải bằng |
|---|---|---|
| Model / optimizer / RNG / step | **file `.pt`** ([backends/pytorch.py:205](../fluidcr/backends/pytorch.py#L205) `_save_checkpoint`) | CRIU |
| CUDA context / VRAM | **bị vứt** (process tự sát để clear context) | CRIU |
| Python state của worker | **bị vứt** (worker đã chết) → tái dựng từ `.pt` khi respawn | CRIU |
| Container identity / fs / .pt-trong-RAM | **CRIU/CRI-O** | — |

⟹ **CRIU ở FluidCR KHÔNG snapshot GPU, cũng không snapshot process state của worker.**
Toàn bộ ML-state đi qua `.pt` (device-agnostic, `map_location="cpu"` tại
[backends/pytorch.py:331](../fluidcr/backends/pytorch.py#L331)). Vai trò thực của CRIU chỉ là
**"dịch chuyển container + cục `.pt` sang node mới một cách trong suốt và nhanh"**, không
qua reschedule/image-pull của K8s.

Tức FluidCR = **application-level checkpoint (`.pt`) + container teleport (CRIU)**. Nó *cố tình*
không dùng năng lực snapshot-GPU của CRIU. Lý do thiết kế này là hợp lý — xem [§4.2](#42-di-trú-dị-chủng-v100a100--chỗ-criu-gpu-thuần-bó-tay-fluidcr-thì-không).

---

## 2. DDP & RayJob hoạt động ra sao (gọn, có nguồn)

Những dữ kiện cần cho phản biện (đã verify — xem [Phụ lục A](#phụ-lục-a--trích-dẫn-verbatim-từ-nguồn-chính-thống)):

**DDP đồng bộ ở đâu, state nằm ở đâu:**

- All-reduce gradient được **overlap trong backward** (autograd hook bắn khi bucket đầy);
  sau backward, `param.grad` là trung bình cộng và **giống nhau trên mọi rank**.
- Vanilla DDP: **mỗi rank giữ một bản full của model**; replica đồng bộ vì cùng init
  (broadcast từ rank 0) + cùng averaged gradients + cùng optimizer update. Optimizer state
  vì thế là **bản sao y hệt (replicated), KHÔNG sharded**. (Tương phản: FSDP / DeepSpeed
  ZeRO *shard* params + gradients + optimizer state.)
- Best practice checkpoint của DDP: **lưu trên đúng một process (rank 0), nạp trên mọi
  process**. ⟹ **rank-0 `torch.save` ở biên step ĐÃ là checkpoint đầy đủ & nhất quán cho
  pure DDP.**

**Recovery là all-or-nothing:**

- TorchElastic/torchrun: *"On failures or membership changes ALL surviving workers are
  killed immediately."* Mọi thay đổi thành viên ⟹ giết hết, lập `WorkerGroup` mới, mọi rank
  reload checkpoint.
- Ray Train: khi lỗi, **tất cả** worker bị tắt, một **bộ worker mới** được khởi động, resume
  từ checkpoint gần nhất. Ray actor restart = tái dựng bằng cách *chạy lại constructor*
  (in-memory state mất sạch).

**Làm rõ về "RayJob":** `RayJob` (KubeRay) chỉ là CRD provision một RayCluster rồi chạy
`entrypoint` — **bản thân RayJob không đồng bộ gradient gì cả**. Việc sync do
`torch.distributed`/NCCL trong Ray Train đảm nhận. Đáng chú ý: ví dụ Ray trong chính repo
này ([examples/ray/with-fluidcr/rayjob.yaml](../examples/ray/with-fluidcr/rayjob.yaml), "Strategy C")
**bỏ qua Ray hoàn toàn** cho phần training — worker `command`-override để chạy thẳng
`fluidcr-launcher python train_ddp.py`, DDP qua NCCL trực tiếp, Ray chỉ là "vỏ deploy". Nên
trong tích hợp Ray hiện tại của FluidCR, Ray *không* nằm trên đường gradient.

---

## 3. Tại sao kết luận "FluidCR vô nghĩa" là non-sequitur

Tam đoạn luận:

> P1: DDP đồng bộ giữa các step. P2: FluidCR checkpoint giữa các step. ⟹ FluidCR vô nghĩa.

Kết luận chỉ đúng **nếu** giá trị của FluidCR là *làm checkpoint mịn hơn / nhất quán hơn*
application checkpoint. Tiền đề ẩn đó sai vì hai lẽ:

1. **FluidCR vốn dĩ đã luôn checkpoint ở biên step**, kể cả single-GPU. Nó đếm `optimizer.step()`
   ([backends/pytorch.py:501](../fluidcr/backends/pytorch.py#L501) `_counted_step`) và resume
   bằng cách *skip batch* ([__init__.py:93](../fluidcr/__init__.py#L93)). Nếu SIGUSR1 đến giữa
   step, phần forward/backward dở dang bị **vứt và tính lại** — recovery point luôn là biên
   step. Granularity của FluidCR **== granularity của `torch.save`**. Đây không phải điểm yếu mới
   phát sinh; đó là *bản chất* của FluidCR ngay từ đầu.

2. **Trực giác "CRIU = snapshot bất kỳ lúc nào, kể cả live GPU" là chính xác, và đúng là vô
   dụng trong distributed** — vì NCCL là giao thức lockstep: communicator là một tuple N
   endpoint, không thể khôi phục một phần; muốn snapshot sạch buộc phải quiesce ở biên
   collective = biên step (xem [distributed_training.md §2](distributed_training.md)). Nhận
   xét rằng "siêu năng lực snapshot-anywhere" của CRIU bị NCCL vô hiệu hóa là **đúng**.
   **Nhưng FluidCR-as-built không hề dùng siêu năng lực đó** ([§1](#1-fluidcr-thực-sự-làm-gì-đọc-từ-code-không-phải-từ-branding):
   nó giết process, dùng `.pt`). Phản biện đang nhắm vào một tính chất mà FluidCR không tuyên bố
   sở hữu.

Tóm lại: lập luận bắn trúng một bia (granularity), nhưng đó không phải bia mà FluidCR đứng.

---

## 4. Vậy FluidCR/CRIU "có nghĩa" ở đâu trong distributed?

Giá trị nằm ở **trục phạm vi gián đoạn** và **trục phần cứng**, không phải trục granularity.

### 4.1. Partial migration / "survivor pause" — viên ngọc thật sự

Đây là thứ DDP/Ray **về mặt kiến trúc không làm được**, và là câu trả lời mạnh nhất.

- **Stack chuẩn là all-or-nothing** ([§2](#2-ddp--rayjob-hoạt-động-ra-sao-gọn-có-nguồn)): 1 node
  phải đi (drain / defrag / đổi 1 slot GPU / preempt 1 rank) ⟹ giết **cả N rank**, reload
  **cả N** bản state từ disk. Với job 8×A100, 8B params: ~8× shard đọc lại từ NFS + 8× CUDA warmup.
- **FluidCR partial migration** ([distributed_training.md §4.2](distributed_training.md)): chỉ
  rank K di trú; N−1 survivor **giữ nguyên model+optimizer trong VRAM**, chỉ
  `destroy_process_group()` → park → `init_process_group()` lại. Cơ sở kỹ thuật vững:
  `destroy_process_group()` chỉ phá NCCL communicator (~vài trăm MB), **không** đụng caching
  allocator giữ weights/optimizer (xem §3 của doc thiết kế). ⟹ rẻ hơn ~1 bậc độ lớn khi chỉ
  1/N cần di chuyển.
- **Điểm tinh tế #1:** phần đắt giá này (survivor pause + NCCL rebuild) **không hề dùng CRIU**.
  CRIU chỉ dùng cho đúng 1 rank K. Giá trị đến từ *giao thức điều phối barrier + teardown/rebuild
  NCCL*, không phải từ CRIU.
- **Điểm tinh tế #2 (caveat quan trọng):** kỹ thuật này chỉ đúng cho **migration CÓ KẾ HOẠCH**,
  không cho crash. Vì nó nhất quán nhờ *mọi rank cùng dừng ở step T* (barrier chung) → rank K
  reload đúng step T, survivor cũng ở step T. Nếu rank K **crash đột ngột**, VRAM của nó mất,
  chỉ khôi phục được từ periodic checkpoint ở step T′ < T, trong khi survivor đang nóng ở step T
  ⟹ **lệch state**. Muốn vá thì survivor phải rollback về T′ → mất luôn lợi thế "giữ nóng".
  ⟹ **Partial migration là công cụ cho preemption/drain có báo trước, không phải crash-recovery.**

### 4.2. Di trú dị chủng V100→A100 — chỗ CRIU-GPU "thuần" bó tay, FluidCR thì không

Đây là lý do thiết kế "giết process + `.pt`" của FluidCR ([§1](#1-fluidcr-thực-sự-làm-gì-đọc-từ-code-không-phải-từ-branding))
là **đúng đắn, không ngây thơ**.

Dữ kiện đã verify từ [CUDA Driver API — Checkpointing](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__CHECKPOINT.html):

> *"GPU UUID pairs can be specified in args to remap the process old GPUs onto new GPUs."*
> *"**The GPU to restore onto needs to have enough memory and be of the same chip type as the old GPU.**"*

Tức CRIU-GPU (`cuda-checkpoint`, driver 550/570+) chỉ remap được sang GPU **cùng chip type**.
V100→A100 là **khác chip type ⟹ CRIU-GPU không khôi phục được**. Cơ chế của nó là "copy device
memory ra host rồi nạp lại nguyên địa chỉ" — không dịch kiến trúc.

⟹ Muốn đổi đời GPU giữa job (đúng tên "Heterogeneous GPU Migration"), **buộc** phải làm như
FluidCR: trích weights ra dạng device-agnostic (`.pt`), clear CUDA context (giết process), dựng
lại trên kiến trúc mới. Đây là niche **thật**, CRIU-GPU thuần không thay được.

### 4.3. Zero-code-change + zero-step-loss

- **Zero-code-change** ([README](../README.md)): patch `enumerate/iter/range`, track step/RNG,
  auto-resume — user không viết một dòng checkpoint nào. Trong distributed điều này *giá trị hơn*
  single-GPU, vì code checkpoint phân tán (`map_location` theo rank, `barrier()` quanh save/load,
  `set_epoch` của `DistributedSampler` — xem [distributed_training.md §9](distributed_training.md))
  rất dễ viết sai.
- **Zero-step-loss khi planned:** periodic `torch.save` mất hết tiến độ kể từ checkpoint gần
  nhất; FluidCR chụp **đúng khoảnh khắc** nhận tín hiệu drain ⟹ mất ~0 step. Đáng giá cho job lớn
  chạy trên spot / shared cluster bị preempt thường xuyên.

### 4.4. Khi nào nên dùng CRIU-GPU (thuần) thay vì FluidCR

Để công bằng: có một ô mà CRIU-GPU **thắng** FluidCR — **migration đồng chủng (same chip type)
cần tránh warmup**. CRIU-GPU giữ nguyên CUDA context + VRAM ⟹ restore xong chạy ngay, né được
CUDA init + cuDNN autotune + allocator warmup + `torch.compile` recompile + đọc weights từ disk.
Với model rất lớn hoặc compile nặng, chi phí warmup này đáng kể; FluidCR (reload `.pt`) phải trả
lại toàn bộ. (State-of-the-art: CRIUgpu, Cedana — nhưng vẫn vướng NCCL endpoint nên đa-node vẫn
cần teardown/rebuild; xếp loại "tiên tiến / thử nghiệm".)

---

## 5. Ma trận quyết định

| Tình huống (distributed) | Công cụ đúng | FluidCR/CRIU có thêm giá trị? |
|---|---|---|
| Crash-recovery, đồng chủng, restart cả job từ checkpoint định kỳ | `torch.save` rank-0 + `torchrun --max-restarts` / Ray `FailureConfig` | ❌ **Lập luận hoài nghi đúng — FluidCR thừa** |
| Drain/preempt **có báo trước**, cả job di chuyển, đồng chủng | CRIU-GPU (né warmup) **hoặc** FluidCR full-migration | ⚠️ Cận biên (chỉ thêm zero-step-loss + teleport trong suốt) |
| **1/N rank phải di chuyển**, giữ N−1 nóng (defrag, swap 1 slot, drain 1 node) | **FluidCR partial migration** | ✅ **Giá trị độc nhất** — stack chuẩn all-or-nothing không làm được |
| **Đổi đời GPU V100→A100** giữa job | **FluidCR** (`.pt` reload) | ✅ CRIU-GPU bó tay (same-chip-only) |
| Bắt buộc không sửa `train.py` | **FluidCR** | ✅ |
| Model lớn dùng **FSDP / DeepSpeed ZeRO** (state sharded) | `torch.distributed.checkpoint` (DCP) | ❌ FluidCR **chưa hỗ trợ** (xem [§6](#6-ba-quan-sát-thẳng-thắn-về-thiết-kế-hiện-tại)) |

---

## 6. Ba quan sát thẳng thắn về thiết kế hiện tại

1. **CRIU đang làm ít hơn branding gợi ý.** Như [§1](#1-fluidcr-thực-sự-làm-gì-đọc-từ-code-không-phải-từ-branding):
   CRIU ở đây = "container teleport + cục `.pt` trong RAM", không phải "GPU/process snapshot".
   Với **full-migration**, gần như có thể đạt kết quả tương đương bằng *periodic `.pt` lên
   shared storage + pod mới reload + torchrun*. Hai thứ CRIU thêm vào cho full-migration chỉ là
   **zero-step-loss** và **relocation nhanh/trong suốt** — tiện ích vận hành, không phải năng
   lực nền tảng. ⟹ Lập luận hoài nghi **đúng phần lớn cho full-migration**. Giá trị thật co lại
   vào **partial migration** và **dị chủng**.

2. **Nghịch lý "yếu nhất ở chỗ dễ nhất, vắng mặt ở chỗ cần nhất".** Trong **pure DDP** (state
   replicated) thì checkpoint *vốn đã tầm thường* (`torch.save` rank-0) — đúng nơi lợi thế FluidCR
   mỏng nhất. Còn nơi checkpoint *thật sự khó* và migration *thật sự đáng tiền* là **FSDP /
   DeepSpeed ZeRO** (state sharded, 1 rank không tự chứa state) thì FluidCR **liệt kê là non-goal
   v1** ([distributed_training.md §11](distributed_training.md)) vì partial migration một rank
   sharded cần reshard logic. Đây có thể là **rủi ro định vị sản phẩm lớn nhất** của FluidCR —
   lớn hơn nhiều so với vấn đề granularity.

3. **Phần đã code vs phần còn trên giấy.** Hiện chỉ có Phase 1 — NCCL drain trong SIGUSR1
   ([__init__.py:444](../fluidcr/__init__.py#L444) `_drain_distributed_for_checkpoint`, gated
   `FLUIDCR_DISTRIBUTED=1`) — là **thực thi & testable**. "Viên ngọc" partial migration (survivor
   pause, `pause_point()`, coordinator fan-out) vẫn là Phase 6–8 **chưa code** (xem
   [examples/ray/with-fluidcr/README.md](../examples/ray/with-fluidcr/README.md), mục "next phases").
   Khi đánh giá "FluidCR có nghĩa không", cần tách *thiết kế* (có giá trị ở §4.1/§4.2) khỏi *hiện
   trạng* (mới chứng minh được phần ít khác biệt nhất so với `torch.save`).

---

## 7. Kết luận

Lập luận hoài nghi **đúng** rằng *granularity* của FluidCR không nhỉnh hơn `torch.save` trong
distributed — nhưng đó là tiền đề sai để đánh giá FluidCR. FluidCR "có nghĩa" khi và chỉ khi bài toán
là **migration có kế hoạch trên phần cứng dị chủng và/hoặc chỉ một phần world-size di chuyển** —
và chính ở đó cả DDP/Ray (all-or-nothing) lẫn CRIU-GPU thuần (same-chip-only) đều bó tay.

**Hai hướng đào sâu tiếp theo được đề xuất:**
- (a) Phác thảo giao thức partial-migration cho FSDP/ZeRO (gỡ non-goal lớn nhất ở §6.2).
- (b) Đánh giá khả thi thay `.pt`-reload bằng CRIU-GPU cho nhánh đồng chủng để né warmup (§4.4).

---

## Phụ lục A — Trích dẫn verbatim từ nguồn chính thống

Các dữ kiện ngoài repo trong tài liệu này dựa trên những trích dẫn sau (verbatim).

### A.1 PyTorch DDP

- Overlap all-reduce trong backward + averaging:
  > *"When gradients in one bucket are all ready, the `Reducer` kicks off an asynchronous
  > `allreduce` on that bucket to calculate mean of gradients across all processes."*
  > *"after the backward pass, the grad field on the same corresponding parameter across
  > different DDP processes should be the same."*
  — <https://docs.pytorch.org/docs/stable/notes/ddp.html>
- Mỗi rank một replica, đồng bộ nhờ cùng init + cùng averaged gradients:
  > *"broadcasts `state_dict()` from the process with rank 0 to all other processes ... so
  > that all model replicas start from the exact same state."*
  > *"they all start from the same state and they have the same averaged gradients in every
  > iteration."*
  — <https://docs.pytorch.org/docs/stable/notes/ddp.html>
- Optimizer thao tác trên model cục bộ (⟹ state replicated, suy luận từ đây):
  > *"From the optimizer's perspective, it is optimizing a local model."*
  — <https://docs.pytorch.org/docs/stable/notes/ddp.html>
- Best practice checkpoint:
  > *"When using DDP, one optimization is to save the model in only one process and then load
  > it on all processes, reducing write overhead."*
  — <https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html>
- FSDP/ZeRO shard state (tương phản với DDP):
  > FULL_SHARD: *"Parameters, gradients, and optimizer states are sharded."*
  — <https://docs.pytorch.org/docs/stable/fsdp.html>

### A.2 TorchElastic / torchrun (all-or-nothing)

> *"On failures or membership changes ALL surviving workers are killed immediately."*
— <https://docs.pytorch.org/docs/stable/elastic/run.html>

> *"automatically restart all the processes from the last saved 'snapshot' of the training job."*
— <https://docs.pytorch.org/tutorials/beginner/ddp_series_fault_tolerance.html>

### A.3 Ray / KubeRay

- RayJob:
  > *"With RayJob, KubeRay automatically creates a RayCluster and submits a job when the cluster
  > is ready."* — `shutdownAfterJobFinishes` default `false`.
  — <https://docs.ray.io/en/latest/cluster/kubernetes/getting-started/rayjob-quick-start.html>
- TorchTrainer dùng NCCL khi có GPU:
  > *"The backend to use for training... If set to None, nccl will be used if GPUs are
  > requested, else gloo will be used."*
  — <https://docs.ray.io/en/latest/train/api/doc/ray.train.torch.TorchConfig.html>
- Ray Train fault tolerance (teardown toàn bộ, restart từ checkpoint):
  > *"When a failure is detected, all the workers are shut down, new nodes are added if
  > necessary, and a new set of workers is started... resume training by loading the latest
  > checkpoint."* — mặc định `max_failures=0`.
  — <https://docs.ray.io/en/latest/train/user-guides/fault-tolerance.html>
- Actor restart = chạy lại constructor (mất in-memory state):
  > *"When an actor is restarted, its state will be recreated by rerunning its constructor."*
  > *"The default value of `max_restarts` is 0, meaning that the actor won't be restarted."*
  — <https://docs.ray.io/en/latest/ray-core/fault_tolerance/actors.html>
- GCS health-check defaults (source `ray_config_def.h`): initial delay 5000ms, period 3000ms,
  timeout 10000ms, failure threshold 5 (⟹ phát hiện node chết cỡ ~15–20s; con số end-to-end là
  **ước lượng số học, không phải phát biểu chính thức**).
  — <https://github.com/ray-project/ray/blob/master/src/ray/common/ray_config_def.h>

### A.4 NVIDIA cuda-checkpoint / CRIU (ràng buộc "same chip type")

> *"GPU UUID pairs can be specified in args to remap the process old GPUs onto new GPUs."*
> *"The GPU to restore onto needs to have enough memory and be of the same chip type as the
> old GPU."*
— <https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__CHECKPOINT.html>

> Khi suspend: *"device memory is copied to the host, into allocations managed by the CUDA
> driver"* và *"all of CUDA's GPU resources are released."* Driver hỗ trợ: *"display driver
> version 550 and higher"*; CRIU integration từ 570.
— <https://github.com/NVIDIA/cuda-checkpoint> · <https://developer.nvidia.com/blog/checkpointing-cuda-applications-with-criu/>

### A.5 Các điểm KHÔNG verify được verbatim (không khẳng định như sự thật tài liệu)

- "Bitwise-identical" weights sau `optimizer.step()` — docs nói "keep in sync"/"exact same
  state", không nói "bitwise". (Suy luận, đúng theo thiết kế khi optimizer deterministic.)
- Câu chữ "DDP replicates optimizer state on every rank" — đúng theo cấu trúc nhưng không có
  câu verbatim; suy ra từ "optimizing a local model".
- Câu "không thể resume mid-step" — không có trong docs; suy ra từ cơ chế async-bucket +
  semantics all-or-nothing.
- "ActorID không tái dùng / process mới không re-attach được vào actor đã chết" — nhất quán với
  thiết kế Ray nhưng không có câu verbatim trong docs.
