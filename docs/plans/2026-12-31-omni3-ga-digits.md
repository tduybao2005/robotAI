# Train omni3 bằng GA 10 chữ số – Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

## Ngay sau khi duyệt: chỉ chuyển plan vào repo rồi dừng

Chép file này vào `docs/plans/2026-12-31-omni3-ga-digits.md`, chưa commit, rồi **tạm dừng**. Chưa tạo nhánh, chưa code, chưa train. Chỉ bắt đầu Task 1 khi bạn bảo.

## Context

Bạn muốn một folder reinforcement learning mới, train xe omni3 bằng cách GA trong repo `machine_learning` (`BT1/btap1_GA_2.py`): mỗi trọng số là 10 chữ số. Đã thử nhanh (1 seed, 100 thế hệ, 128 robot × 16 đề, thi 300 đề khó):

| Cách | Tới đích | Va chạm |
|---|---|---|
| GA số thực của `omni3_rl` | 95,3% | 2,0% |
| GA 10 chữ số, đã điều chỉnh | 94,9% | 1,7% |
| GA 10 chữ số, đúng như bài tập | 0,0% | 12,7% |

Bản đúng như bài tập không học được, nên plan này làm **bản đã điều chỉnh**. Bạn đã chốt: folder là package ROS trong `ros2_ws/src`, và train thêm một lần GA số thực để so.

**Goal:** Chương trình `ros2 run reinforcement_learning train.py` train mạng đi A→B bằng GA 10 chữ số, chấm bằng đúng bài thi cũ, và so được với GA số thực.

**Architecture:** Package mới chỉ chứa phần GA và vòng lặp train. Mạng, mô phỏng, đề, bài thi, cửa sổ xem đều dùng lại của `omni3_rl`, không sửa. File `champion.npz` cùng định dạng nên chạy thẳng được trong Gazebo.

**Tech Stack:** Python 3.12, numpy, numba (qua `omni3_rl`), ROS 2 Jazzy, pytest.

**Spec:** mục Context và "Thuật toán" trong file này.

## Thuật toán

Giữ tên hàm của bài tập để bạn dễ đối chiếu: `pop_init`, `decode`, `selection`, `crossover`, `mutation`.

| Phần | Bài tập | Bản điều chỉnh | Vì sao |
|---|---|---|---|
| Mã hóa | 10 chữ số | **10 chữ số**, `decode` cùng công thức | giữ nguyên |
| Khoảng giá trị | −2 tới 2 | **−4 tới 4** | mạng tốt đang dùng có số tới 3,76 |
| Số gen | mọi trọng số | 119 gen chung, `symmetry.weights` đổi ra 699 trọng số | để xe không tự xoay vòng khi đi |
| Đàn đầu | chữ số ngẫu nhiên | mã hóa số ngẫu nhiên nhỏ, độ lệch chuẩn 0,5 | trọng số quá lớn thì khó học |
| Chọn cha mẹ | bánh xe roulette | giải đấu 4 con | roulette phân biệt con giỏi, con dở quá yếu |
| Lai | cắt 1 điểm trên chuỗi chữ số | mỗi trọng số lấy trọn 10 chữ số của cha hoặc mẹ | không xé đôi một trọng số |
| Đột biến | 5% mỗi chữ số | theo vị trí: chữ số 1 là 0,5% → 0, chữ số 2 là 8% → 0, giảm đều tới cuối; chữ số 3–10 là 10% | chữ số đầu đổi trọng số tới ±7,2, đổi nhiều là hỏng mạng |
| Giữ lại | 5 con | 12 con | như GA cũ |
| Quy mô | 100 con × 500 thế hệ | 256 con × 32 đề × 600 thế hệ | bằng GA cũ để so |

## Tiêu chí, chốt trước khi train

- **Đạt:** mạng qua bài thi, ngưỡng không đổi, ở cả ba seed 1234, 777, 888.
- **Trượt chỉ ở dòng "B không tới được" và GA số thực cũng trượt dòng đó:** lỗi ở mô phỏng, không phải do 10 chữ số. Hai lần train gần nhất đã trượt đúng dòng này (6,2–6,7%, tối đa 5%).
- **Trượt ở dòng khác mà GA số thực đạt:** cách 10 chữ số kém hơn ở bài này.
- Mỗi cách chỉ train 1 seed, nên chênh nhau 1–2 điểm thì chưa kết luận cách nào hơn.
- Trượt thì báo số liệu và dừng để hỏi bạn. Không nới ngưỡng, không tự chỉnh rồi train lại.

## Global Constraints

- Không sửa file nào trong `omni3_rl`, `omni3_sim`, `omni3_description`. Không thay mạng mặc định `omni3_rl/models/champion.npz`.
- Không có động học trong đường điều khiển; mạng vẫn 25 → 24 → 3.
- Không nới ngưỡng test hay ngưỡng thi để cho qua.
- Nhánh mới `feat/ga-digits`, tách từ `feat/ga-train`. Không push. Không `git add -A`, không commit `note/kichthuoc.md`.
- Commit kết thúc bằng hai dòng `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>` và `Claude-Session: https://claude.ai/code/session_01EATvnNesARv8QzsMmTgkY5`.
- Mỗi lệnh dùng ROS phải tự `source ros2_ws/install/setup.bash`. Không chạy test hay Gazebo khi đang train.

## Review Focus

- `--out` trỏ vào thư mục đã có `champion.npz`: từ chối, không ghi đè (Task 2).
- Ctrl+C giữa chừng: thoát êm, còn quán quân (Task 2).
- Điểm `nan`/`inf`: không được chọn làm cha mẹ hay giữ lại; cả đàn `nan` thì báo lỗi (Task 1).
- Giá trị ngoài ±4: cắt về ±4, không ra chữ số âm hoặc lớn hơn 9 (Task 1).
- `--pop` không lớn hơn 12: báo lỗi rõ ràng, không chạy (Task 2).

## File

```
ros2_ws/src/reinforcement_learning/
  CMakeLists.txt, package.xml          # theo mẫu omni3_rl, phụ thuộc omni3_rl
  reinforcement_learning/__init__.py
  reinforcement_learning/ga.py         # GA 10 chữ số
  scripts/train.py                     # chương trình train, chmod +x
  test/conftest.py, test_ga.py, test_train.py
README.md                              # thêm mục hướng dẫn và kết quả
docs/plans/2026-12-31-omni3-ga-digits.md   # bản sao plan này
```

---

### Task 1: GA 10 chữ số

**Files:** Create `package.xml`, `CMakeLists.txt`, `reinforcement_learning/__init__.py`, `reinforcement_learning/ga.py`, `test/conftest.py`, `test/test_ga.py`. Plan đã nằm sẵn trong `docs/plans/`, commit cùng task này.

**Interfaces:**
- Consumes: `omni3_rl.symmetry.N_GENES` (119), `symmetry.weights(genes)`.
- Produces, trong `reinforcement_learning.ga` (đàn là mảng `int8 [pop, 119, 10]`):
  - `N_DIGITS = 10`, `LIMIT = 4.0`, `ELITISM = 12`, `TOURNAMENT = 4`
  - `encode(values) -> digits`, `decode(pop) -> values` (thêm / bớt trục cuối)
  - `pop_init(pop_size, rng) -> pop`
  - `selection(fitness, children, rng) -> int [2, children]`: chỉ số của cha và mẹ
  - `crossover(fathers, mothers, rng) -> children`
  - `mutation_rates(progress) -> float [10]`, `mutation(pop, rates, rng) -> pop mới`
  - `next_generation(pop, fitness, progress, rng) -> pop`

- [ ] **Step 1: Tạo nhánh và khung package.** `git switch -c feat/ga-digits`. `CMakeLists.txt` theo mẫu `omni3_rl`: `ament_python_install_package`, hai `ament_add_pytest_test` (`test_train` có `TIMEOUT 360`). Dòng `install(PROGRAMS scripts/train.py ...)` để Task 2 thêm. `conftest.py` chèn thư mục package vào `sys.path` và có fixture `robot` như của `omni3_rl`.
- [ ] **Step 2: Viết test trong `test/test_ga.py`**

```python
def test_decode_is_the_homework_formula():
    pop = np.random.default_rng(0).integers(0, 10, (3, N_GENES, 10))
    number = int(''.join(map(str, pop[1, 2])))
    assert ga.decode(pop)[1, 2] == pytest.approx(-4 + number / (10**10 - 1) * 8, abs=1e-9)
    assert (ga.decode(np.zeros((1, 1, 10))), ga.decode(np.full((1, 1, 10), 9))) == (-4, 4)

def test_encode_undoes_decode_and_clips():
    values = np.random.default_rng(0).uniform(-4, 4, (50, N_GENES))
    assert ga.decode(ga.encode(values)) == pytest.approx(values, abs=1e-9)
    assert ga.encode(np.array([-9.0, 9.0])).tolist() == [[0] * 10, [9] * 10]

def test_first_generation_is_small():
    pop = ga.pop_init(256, np.random.default_rng(0))
    assert pop.shape == (256, N_GENES, 10) and pop.min() >= 0 and pop.max() <= 9
    assert ga.decode(pop).std() == pytest.approx(0.5, rel=0.03)

def test_parents_win_a_tournament_of_four():
    fitness = np.arange(64.0)
    chosen = ga.selection(fitness, 4000, np.random.default_rng(0))
    assert chosen.shape == (2, 4000)
    assert fitness[chosen].mean() == pytest.approx(50.7, abs=1)      # chọn bừa thì được 31,5

def test_crossover_keeps_every_weight_whole():
    a, b = np.full((52, N_GENES, 10), 3), np.full((52, N_GENES, 10), 7)
    child = ga.crossover(a, b, np.random.default_rng(0))
    assert (child == child[..., :1]).all()
    assert (child[..., 0] == 3).mean(axis=1) == pytest.approx(0.5, abs=0.2)

def test_mutation_spares_the_first_digits():
    zeros = np.zeros((400, N_GENES, 10), np.int8)
    for progress, first, second in [(0, 0.005, 0.08), (0.5, 0.0025, 0.04), (1, 0, 0)]:
        rates = ga.mutation_rates(progress)
        assert rates == pytest.approx([first, second] + [0.1] * 8)
        changed = (ga.mutation(zeros, rates, np.random.default_rng(1)) != 0).mean(axis=(0, 1))
        assert changed == pytest.approx(rates * 0.9, abs=0.006)      # 1/10 số lần rút trúng số cũ
    assert not zeros.any()                                           # không sửa đàn đưa vào
```

  Thêm ba test theo đúng khuôn trong `omni3_rl/test/test_ga.py`, đổi sang đàn chữ số:
  - `test_elites_survive_unchanged`: 12 con đầu của đàn mới bằng đúng 12 con điểm cao nhất, hình dạng đàn giữ nguyên.
  - `test_non_finite_fitness_never_selected`: chỉ con 5 và 9 có điểm hợp lệ. `selection` chỉ trả về 5 và 9, đàn mới mở đầu bằng con 5 rồi con 9; cả đàn `nan` thì `next_generation` ném `ValueError`.
  - `test_learns_quickly`: 64 con, 8 đề, 40 thế hệ, phòng trống; con tốt nhất tới đích ≥ 80% của 200 đề. Đã thử 4 seed: 94,5–100%.

- [ ] **Step 3: Chạy test, phải hỏng.** `python3 -m pytest ros2_ws/src/reinforcement_learning/test/test_ga.py -q` → lỗi vì chưa có `ga`.
- [ ] **Step 4: Viết `ga.py`.** Docstring nói rõ phần nào giữ như bài tập, phần nào đã đổi. `encode` tính bằng `int64`. `mutation_rates` trả `[0.005 * (1 - progress), 0.08 * (1 - progress)] + [0.1] * 8`. Đột biến thay chữ số bằng một chữ số ngẫu nhiên 0–9 như bài tập. Con giữ lại không bị đột biến.
- [ ] **Step 5: Chạy lại lệnh ở Step 3.** Đạt hết 9 test.
- [ ] **Step 6: Commit** `feat: add the 10-digit genetic algorithm from the homework, adjusted for omni3`.

### Task 2: Chương trình train

**Files:** Create `scripts/train.py`, `test/test_train.py`; modify `CMakeLists.txt` (thêm `install(PROGRAMS scripts/train.py ...)`).

**Interfaces:**
- Consumes: mọi hàm ở Task 1. Từ `lib/omni3_rl/train.py` (tìm bằng `get_package_prefix('omni3_rl')`, nạp bằng `importlib` dưới tên `omni3_rl_train`): `EXAM_EVERY`, `EXAM_SIZE`, `EXAM_SEED`, `save(path, weights, meta)`, `finalists(crowd, fitness)`, `last_round(candidates, robot, seed)`, `final_exam(champion, robot, seed)`. Cửa sổ xem là `watch.py` cùng thư mục đó.
- Produces: `ros2 run reinforcement_learning train.py [--pop 256] [--scenarios 32] [--generations 600] [--threads số nhân − 2] [--seed 0] [--out runs/<ngày-giờ>] [--watch]`, ghi `latest.npz`, `champion.npz`, `log.csv` cùng cột với chương trình cũ. `meta` của quán quân có thêm `digits = 10`.

- [ ] **Step 1: Viết test trong `test/test_train.py`**, chạy script bằng `subprocess` như `omni3_rl/test/test_train.py`, với `TINY = ['--pop', '32', '--scenarios', '4']`:
  - `test_short_run_writes_outputs`: 6 thế hệ, mã thoát 0; thư mục có đúng 3 file; `champion.npz` có `(699,)` số hữu hạn và `meta['digits'] == 10`, `{'generation', 'seed', 'exam', 'gazebo_success', 'passed'} <= meta.keys()`; đàn `(32, 699)` viết lại được bằng 119 gen (`lstsq` như test cũ), mọi gen trong ±4; `log.csv` có dòng tiêu đề `generation,best,mean,exam,exam_success,seconds` và 6 dòng; màn hình có `Phòng Gazebo`.
  - `test_refuses_to_overwrite_a_champion`: chạy lại cùng `--out` thì mã thoát khác 0, `champion.npz` không đổi một byte.
  - `test_ctrl_c_keeps_champion`: như test cũ, mã thoát 0, không có `Traceback`.
  - `test_population_must_exceed_the_elites`: `--pop 12` thì mã thoát khác 0 và lỗi nhắc `--pop`.
- [ ] **Step 2: Chạy, phải hỏng** vì chưa có script: `python3 -m pytest ros2_ws/src/reinforcement_learning/test/test_train.py -q`.
- [ ] **Step 3: Viết `scripts/train.py`.** Vòng lặp mỗi thế hệ: `training_set` → `symmetry.weights(ga.decode(pop))` → `sim.evaluate(..., seed=generation, max_turn=sim.MAX_TURN)` → lưu `latest.npz` → cứ 5 thế hệ và ở thế hệ cuối thì cho `finalists` thi → `ga.next_generation`. Xong thì `last_round`, `final_exam`, lưu quán quân. Seed, đề thi và cách chọn quán quân giống hệt `evolve` cũ để so được.
- [ ] **Step 4: Build và chạy toàn bộ test của package.** `cd ros2_ws && colcon build --packages-select reinforcement_learning`, source lại, rồi `colcon test --packages-select reinforcement_learning --ctest-args -j2 && colcon test-result --verbose` → 0 lỗi, 0 hỏng, đủ 13 test đã viết (colcon có thể đếm thêm mỗi file test một mục). Kiểm tra thêm `ros2 run reinforcement_learning train.py --help`.
- [ ] **Step 5: Commit** `feat: add a training program for the 10-digit genetic algorithm`.

### Task 3: Train, chấm, chạy Gazebo, ghi kết quả

**Files:** Modify `README.md`. Kết quả train ở `runs/chu_so` và `runs/so_thuc` (git bỏ qua).

- [ ] **Step 1: Train hai lần, lần lượt, chạy nền, mỗi lần 10 luồng.** Mỗi lần khoảng 35 phút (ba lần train trước: 32–33 phút, chưa kể vòng chung kết).

```bash
ros2 run reinforcement_learning train.py --seed 0 --out runs/chu_so > runs/chu_so.log 2>&1 &&
ros2 run omni3_rl train.py --seed 0 --out runs/so_thuc > runs/so_thuc.log 2>&1
```

  Trong lúc đó chỉ viết README. Bạn xem đàn chạy bằng `ros2 run omni3_rl watch.py runs/chu_so`.
- [ ] **Step 2: Chấm cả hai quán quân** bằng `final_exam(weights, robot, seed)` với seed 1234, 777, 888. Ghi thêm trị tuyệt đối lớn nhất của gen trong `chu_so`: sát 4 thì ghi vào giới hạn. Đối chiếu mục "Tiêu chí".
- [ ] **Step 3: Nếu mọi dòng tới đích của `chu_so` đều đạt, chạy 50 lượt trong Gazebo.** `launch_test` nhận sẵn `model:=`, không phải sửa test:

```bash
OMNI3_LEGS=50 launch_test ros2_ws/src/omni3_rl/test/test_go_to_goal.launch.py model:=$PWD/runs/chu_so/champion.npz
```

  Kiểm tra log có dòng `Mạng …/runs/chu_so/champion.npz`, để chắc chắn không chạy nhầm mạng mặc định.
- [ ] **Step 4: README.** Thêm `reinforcement_learning` vào danh sách package và lệnh test; thêm mục ngắn "Train bằng GA 10 chữ số": lệnh chạy, khác bài tập ở đâu, bảng kết quả thật của hai cách, kể cả dòng trượt, và câu "mỗi cách mới train 1 seed".
- [ ] **Step 5: Commit** `docs: describe the 10-digit training program and its results`.

## Verification

1. `colcon test --packages-select omni3_description omni3_sim omni3_rl reinforcement_learning --ctest-args -j2` → 228 test cũ cộng các test mới, 0 lỗi, 0 hỏng, 0 bỏ qua. Chạy khi không train.
2. `git diff --stat feat/ga-train` chỉ có folder mới, `README.md` và bản sao plan.
3. Bảng thi 3 seed của cả hai mạng và kết quả 50 lượt Gazebo có trong báo cáo cuối, kể cả khi trượt.

## Cách làm và thời gian

Tôi tự làm cả ba task trong phiên này như plan trước, cuối cùng nhờ một agent mới review toàn bộ diff. Phần lớn thời gian là chờ máy: hai lần train khoảng 70 phút, bộ test đầy đủ khoảng 9 phút, thêm bài Gazebo 50 lượt.

Mạng mới nằm ở `runs/chu_so/champion.npz`, không vào git và không thay mạng đang dùng. Muốn dùng nó làm mặc định thì bạn quyết định sau khi xem kết quả.
