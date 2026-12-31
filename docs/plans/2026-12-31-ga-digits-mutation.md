# Cải thiện đột biến của GA 10 chữ số

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Thử ba cách cải thiện GA 10 chữ số ở quy mô nhỏ, đưa bản tốt nhất vào `reinforcement_learning`, train đầy đủ và thi lại.

**Architecture:** Thử bằng script nháp trong `runs/thu_3_cach/` (git bỏ qua), không đụng code trong repo. Chỉ bản thắng mới vào `ga.py` hoặc `train.py`, viết test trước. Mô phỏng, mạng và bài thi vẫn của `omni3_rl`.

**Tech Stack:** Python, numpy, numba, pytest, ROS 2 Jazzy, Gazebo Harmonic.

**Spec:** `docs/plans/2026-12-31-omni3-ga-digits.md` (plan trước, đã xong) và ba cách người dùng đã đồng ý thử, chép lại dưới đây.

## Vì sao

Mạng 10 chữ số trượt bài thi ở seed 777: va chạm 6,5% khi B không tới được, tối đa 5%. GA số thực đạt cả ba seed. Khác biệt đo được là độ lớn đột biến mỗi trọng số (RMS): từ 25% tới 75% chặng đường, bản 10 chữ số là 0,17 → 0,11, còn GA số thực là 0,026 → 0,011.

1. **Cách 1:** hai chữ số đầu thôi đột biến ở 40% chặng đường, lúc đề đạt mức khó nhất. Vẫn thay bằng chữ số ngẫu nhiên như bài tập.
2. **Cách 2:** đột biến là cộng hoặc trừ 1 ở một chữ số, có nhớ. 4998750000 + 0010000000 = 5008750000.
3. **Cách 3:** 30% đề train có B không tới được, thay cho 15%.

## Global Constraints

- Không sửa file nào trong `omni3_rl`, `omni3_sim`, `omni3_description`. Không thay mạng mặc định `omni3_rl/models/champion.npz`.
- Không có động học trong đường điều khiển; mạng vẫn 25 → 24 → 3.
- Không nới ngưỡng test hay ngưỡng thi để cho qua.
- Làm tiếp trên nhánh `feat/ga-digits`. Không push. Không `git add -A`, không commit `note/kichthuoc.md`.
- Mỗi lệnh dùng ROS phải tự `source ros2_ws/install/setup.bash`. Không chạy test hay Gazebo khi đang train.
- Commit kết thúc bằng dòng `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`.

## Review Focus

- Cộng trừ ở hai đầu khoảng: 0000000000 trừ 1 và 9999999999 cộng 1 phải đứng yên ở biên, không quay vòng sang đầu kia.
- Mượn qua nhiều chữ số: 5000000000 − 0000000001 = 4999999999.
- Hai chữ số của cùng một gen đột biến cùng lúc: hai bước cộng dồn.
- Đàn con giữ kiểu `int8`, mọi chữ số từ 0 tới 9, và đàn cha mẹ không bị sửa.
- `--generations 1`: progress luôn là 0, không chia cho 0.

---

### Task 1: Thử nhanh ba cách

**Files:** Create `runs/thu_3_cach/thu.py` (git bỏ qua), sinh `ket_qua.json` và `thu.log` cùng thư mục.

| Bản | Chữ số 1 | Chữ số 2 | Chữ số 3–10 | Kiểu đột biến | Đề B không tới được |
|---|---|---|---|---|---|
| gốc | 0,5% → 0 ở 100% | 8% → 0 ở 100% | 10% | thay ngẫu nhiên | 15% |
| 1 | 0,5% → 0 ở 40% | 8% → 0 ở 40% | 10% | thay ngẫu nhiên | 15% |
| 2 | như gốc | như gốc | 10% | ±1 có nhớ | 15% |
| 3 | như gốc | như gốc | 10% | thay ngẫu nhiên | 30% |
| 1+2 | 1% → 0 ở 40% | 8% → 2% ở 40%, rồi giữ | 10% | ±1 có nhớ | 15% |
| 1+2+3 | như 1+2 | như 1+2 | 10% | ±1 có nhớ | 30% |

Bản 1+2 giữ chữ số 2 ở 2% vì ±1 ở chữ số 3 chỉ đổi trọng số 0,008, quá nhỏ để học tiếp. Lịch này cho RMS 0,083 lúc đầu và 0,012 về sau, gần như GA số thực.

Mỗi bản 2 seed, 128 con × 16 đề × 150 thế hệ. Cùng seed thì đàn đầu và bộ đề thi giống nhau; đề train dùng bộ sinh số riêng nên các bản có cùng tỉ lệ đề gặp cùng đề. Mỗi lần thử lấy 3 mạng đứng đầu, chấm mỗi mạng 4000 đề mỗi loại, tính trung bình `marks['worst']` (dòng sát ngưỡng nhất, trên 1 là trượt).

**Quy tắc chọn, chốt trước khi xem kết quả:**
- Điểm của một bản là trung bình nhân `worst` của 2 seed, càng thấp càng tốt.
- Bản nào kém bản tốt nhất dưới 15% thì coi như bằng nhau. Trong các bản bằng nhau, chọn bản đứng trước theo thứ tự gần bài tập: gốc, 1, 3, 2, 1+2, 1+2+3.
- Bản được chọn phải hơn bản gốc ở cả hai seed. Nếu không, chạy thêm seed 2 cho bản đó và bản gốc rồi tính lại trên 3 seed.
- Nếu bản được chọn là bản gốc: báo người dùng và dừng, không làm Task 2 và 3.

- [ ] **Step 1:** Chạy `python3 runs/thu_3_cach/thu.py --quick`. Expected: đủ 6 dòng, không lỗi.
- [ ] **Step 2:** Chạy `python3 -u runs/thu_3_cach/thu.py > runs/thu_3_cach/thu.log` ở nền. Expected: 12 dòng kết quả và bảng trung bình nhân.
- [ ] **Step 3:** Áp quy tắc chọn, ghi bản thắng và số liệu vào sổ tiến độ.

**Kết quả vòng 1** (trung bình nhân `worst`, seed 0 và 1): 1+2+3 1,32; 3 1,38; gốc 1,39; 2 2,33; 1 2,48; 1+2 2,55. Ba bản đầu bằng nhau theo quy tắc trên nên bản gốc được chọn, dừng và báo người dùng. Bản gốc dao động từ 0,95 tới 2,04 giữa hai seed, tức 2 seed là quá ít.

### Task 1b: Vòng 2, chỉ bản gốc và cách 3 (người dùng đồng ý)

- [ ] **Step 1:** `python3 -u runs/thu_3_cach/thu.py --round2 > runs/thu_3_cach/thu_2.log` ở nền: seed 2, 3, 4, 5, cùng quy mô và cách chấm như vòng 1.
- [ ] **Step 2:** Quy tắc, chốt trước khi chạy: chỉ tính 4 seed mới. Cách 3 thắng khi trung bình nhân `worst` của bản gốc >= 1,15 lần của cách 3. Thắng thì làm Task 2 (chỉ phần cách 3) và Task 3; không thì báo người dùng và dừng.

**Kết quả vòng 2** (seed 2–5): gốc 1,59; cách 3 1,29; tỉ số 1,23, nên cách 3 thắng. Bằng chứng còn yếu: cách 3 chỉ hơn ở 2 trên 4 seed. Va chạm khi B không tới được trung bình giảm từ 7,1% còn 4,6%.

### Task 2: Đưa bản thắng vào package

**Files:** Modify `ros2_ws/src/reinforcement_learning/reinforcement_learning/ga.py`, `test/test_ga.py`; nếu bản thắng có cách 3 thì thêm `scripts/train.py`, `test/test_train.py`.

**Interfaces:** giữ nguyên `mutation_rates(progress) -> [10]`, `mutation(pop, rates, rng) -> pop`, `next_generation(pop, fitness, progress, rng) -> pop`.

- [ ] **Step 1: Viết test.** Chỉ làm phần thuộc bản thắng.

Lịch đột biến (cách 1 hoặc 1+2), thay các số trong `test_mutation_spares_the_first_digits`:

```python
# cách 1
[(0, 0.005, 0.08), (0.2, 0.0025, 0.04), (0.4, 0, 0), (1, 0, 0)]
# 1+2
[(0, 0.01, 0.08), (0.2, 0.005, 0.05), (0.4, 0, 0.02), (1, 0, 0.02)]
```

Kiểu đột biến (có cách 2):

```python
@pytest.mark.parametrize('before, digit, after', [
    ('4998750000', 2, {'5008750000', '4988750000'}),     # có nhớ sang trái
    ('5000000000', 9, {'5000000001', '4999999999'}),     # mượn qua cả chín chữ số
    ('0000000000', 0, {'1000000000', '0000000000'}),     # không xuống dưới -LIMIT
    ('9999999999', 0, {'9999999999', '8999999999'}),     # không lên quá LIMIT
])
def test_mutation_moves_a_digit_by_one(before, digit, after):
    pop = np.tile(np.array(list(before), np.int8), (200, 1, 1))
    child = ga.mutation(pop, np.eye(10)[digit], np.random.default_rng(0))
    assert child.dtype == np.int8
    assert {''.join(map(str, gene)) for gene in child[:, 0]} == after
    assert (pop == pop[0]).all()                         # không sửa đàn đưa vào
```

và `test_mutations_in_one_weight_add_up`: từ 5000000000, đột biến chắc chắn ở chữ số 1 và 2 cho đúng bốn kết quả 6100000000, 5900000000, 4100000000, 3900000000. Phần đo tần suất của test cũ đếm theo gen bị đổi (`rates` chỉ khác 0 ở một chữ số), vì có nhớ thì một đột biến đổi được nhiều chữ số.

Tỉ lệ đề (có cách 3): `scripts/train.py` có `UNREACHABLE_GOALS = 0.30` và `tasks_for(rng, n, robot, progress) -> Scenarios`; test nạp chương trình rồi kiểm 100 đề có đúng 30 đề `reachable == False`. Bộ đề thi lúc train giữ 15% như cũ để còn so được với `omni3_rl`.

- [ ] **Step 2:** `python3 -m pytest ros2_ws/src/reinforcement_learning/test/test_ga.py -q`. Expected: các test mới trượt vì thiếu tính năng, các test cũ đạt.
- [ ] **Step 3:** Sửa code cho qua test, sửa docstring đầu `ga.py` cho đúng với bản mới.
- [ ] **Step 4:** Build và chạy cả package. Expected: đạt hết.
- [ ] **Step 5:** Commit code, test và plan này: `feat: make late mutations of the 10-digit genetic algorithm small`.

### Task 3: Train đầy đủ, thi lại, README

- [ ] **Step 1:** Train nền: seed 0, 256 × 32 × 600, 12 luồng, `--out runs/chu_so_2`, log `runs/chu_so_2.log`.
- [ ] **Step 2:** Thi bằng ba seed mới **2001, 2002, 2003** (ba seed cũ đã xem kết quả), ngưỡng giữ nguyên, cho cả ba mạng: `chu_so_2`, `chu_so`, `so_thuc`. Thêm bài 4000 đề mỗi loại cho cả ba mạng. **Tiêu chí:** `chu_so_2` đạt mọi dòng ở cả ba seed mới. Không đạt thì ghi đúng như vậy, không train lại bằng seed khác để lấy kết quả đẹp.
- [ ] **Step 3:** Gazebo 50 điểm ngẫu nhiên nối tiếp với `chu_so_2`, log `runs/chu_so_2_gazebo.log`. Expected: 50/50 tới nơi, 0 va chạm.
- [ ] **Step 4:** README mục "Train bằng GA 10 chữ số": dòng Đột biến trong bảng, kết quả mới, và kết quả thử ba cách. Nếu có cách 3 thì ghi rõ GA số thực train với 15% nên hai bên không cùng loại đề.
- [ ] **Step 5:** `colcon test` cả bốn package. Expected: 0 lỗi.
- [ ] **Step 6:** Một agent mới review từ `be9a6d1` tới HEAD, sửa Critical và Important, rồi báo người dùng.
