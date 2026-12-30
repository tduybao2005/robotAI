# Omni3 Gazebo Simulation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Robot 3 bánh omni đúng kích thước thật chạy trong Gazebo, lái được mọi hướng bằng bàn phím, có `/scan`, `/odom`, TF và RViz.

**Architecture:** Hai package. `omni3_description` chứa hình học, dùng lại được trên Pi 4 và không phụ thuộc Gazebo. `omni3_sim` thêm ma sát bánh, `ros2_control`, lidar, world, launch và test. Mọi kích thước nằm trong một file `robot_params.yaml`. Động học do `omni_wheel_drive_controller` có sẵn đảm nhiệm, không tự viết. Con lăn không mô phỏng bằng khớp riêng mà bằng ma sát dị hướng (bám theo hướng lăn, trượt tự do dọc trục), giống ví dụ mecanum chính thức của Gazebo.

**Tech Stack:** Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic (gz-sim 8.16), gz_ros2_control 1.2, ros2_controllers 4.43, xacro, launch_testing, pytest, numpy. Tất cả đã cài sẵn.

**Spec:** `note/kichthuoc.md`, `note/xe3banh.jpg` (mặt trên), `note/matduoixe.jpg` (mặt dưới), và bổ sung của bạn: mặt dưới có 3 mạch cầu H CCS-SHB12 cùng 3 ke L gắn 3 động cơ.

## Context

Bạn có robot thật (mica tròn, 3 bánh omni, RPLIDAR C1, Pi 4, 3 động cơ GA25-370 gắn bằng ke L, 3 mạch CCS-SHB12) và cần bản mô phỏng để thử phần mềm trước khi chạy xe. Repo hiện chỉ có ghi chú và ảnh. SLAM và Nav2 **không** thuộc plan này; các topic và frame đặt theo chuẩn để plan sau gắn vào được.

## Global Constraints

- Đơn vị m, kg, s, rad. Trục x là hướng lidar, y bên trái, z lên trên (REP-103).
- Bánh xếp ngược chiều kim đồng hồ: `left` 60°, `rear` 180°, `right` 300°. Lidar nằm giữa `left` và `right`, khớp với ảnh.
- Tên khớp `wheel_left_joint`, `wheel_rear_joint`, `wheel_right_joint`; tên link bỏ hậu tố `_joint` thay bằng `_link`.
- Frame: `odom` → `base_footprint` (mặt sàn) → `base_link` (cao bằng trục bánh, z = 0.029) → `wheel_*_link`, `motor_*_link`, `bracket_*_link` (`*` = `left`, `rear`, `right`), `driver_front_link`, `driver_rear_left_link`, `driver_rear_right_link`, `pi_link`, `lidar_link` (gốc tại mặt phẳng quét).
- Topic: `/cmd_vel` (`geometry_msgs/TwistStamped`), `/odom`, `/scan`, `/joint_states`, `/tf`, `/clock`, `/ground_truth/odom` (vị trí thật trong Gazebo, để kiểm chứng).
- Trục khớp bánh là `1 0 0` trong frame đã xoay yaw = θ, tức hướng ra ngoài. Dấu này khớp công thức controller: `ω = (sinθ·vx − cosθ·vy − R·wz)/r`.
- Ma sát bánh **phải** viết dạng lồng `<gazebo reference="…"><collision><surface><friction><ode>…`. Dạng ngắn `<gazebo reference="…"><fdir1 …>` làm mất `gz:expressed_in` mà không báo lỗi (đã thử với `gz sdf -p`), khi đó hướng ma sát quay theo bánh và robot chạy sai.
- `gz:expressed_in` trỏ tới `base_footprint`, vì khớp cố định bị gộp và SDF chỉ còn link tên đó.
- Test đặt `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`, `ROS_DOMAIN_ID` và `GZ_PARTITION` riêng, để máy khác cùng mạng không chen vào.
- Làm trên nhánh `feat/gazebo-sim`. Commit kết thúc bằng `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`. Không commit `.claude/`.

### Thông số

| Khóa trong `robot_params.yaml` | Giá trị | Nguồn |
|---|---|---|
| `plate.radius` | 0.120 | spec |
| `notch.width`, `notch.depth` | 0.060, 0.026 | spec; depth đo **dọc cạnh bên** của khe (bạn xác nhận) |
| `wheel.radius`, `wheel.width`, `wheel.gap` | 0.029, 0.028, 0.004 | spec |
| *(suy ra)* tâm mica → giữa bánh | **0.10819** | √(0.12² − 0.03²) − 0.026 + 0.004 + 0.014. Ảnh mặt dưới xác nhận: mép trong khe đo được 9.07 cm, tính ra 9.02 cm |
| `motor.diameter`, `motor.max_velocity`, `motor.max_effort` | 0.025, 29.32 rad/s (280 RPM), 0.196 N·m (2 kg·cm) | trang hshop |
| `lidar.size`, `lidar.height`, `lidar.mass` | 0.0556, 0.0413, 0.110 | Slamtec |
| `lidar.range_min`, `range_max`, `samples`, `rate` | 0.05, 12.0, 500 (0.72°), 10 Hz | Slamtec |
| `bracket.length`, `width`, `height`, `mass` | 0.033, 0.0265, 0.033, 0.012 | ke L cho động cơ 25GA (Abra Electronics); ke của bạn có thể khác hãng |
| `bracket.thickness`, `bracket.axis_to_base` | 0.003, 0.0205 | **ước lượng** từ mô tả ke cùng loại (lỗ trục cách đỉnh 13 mm, ke cao 33.5 mm) |
| *(suy ra)* đáy mica so với sàn | 0.0495 | `wheel.radius` + `bracket.axis_to_base` |
| `driver.size` | [0.070, 0.042, 0.020] | dài và rộng đo từ ảnh mặt dưới, khớp số 4 × 7 × 2 cm của RobotShop |
| `driver.mass` | 0.050 | tài liệu hãng (khoảng 50 g) |
| `driver.front`, `driver.rear_left`, `driver.rear_right`: `[r, góc, yaw]` | [0.075, −10°, −24°], [0.066, 120°, 145°], [0.063, −123°, −135°] | đo từ ảnh mặt dưới, đã lật gương |
| `driver.standoff` | 0.005 | **ước lượng** (cọc đồng) |
| `motor.front_r`, `motor.length` | 0.085, 0.060 (gồm encoder) | **ước lượng** từ ảnh mặt dưới |
| `plate.thickness`, `plate.mass` | 0.003, 0.15 | **ước lượng** |
| `lidar.x`, `lidar.scan_height`, `lidar.noise_std` | 0.092, 0.031 trên mặt mica, 0.01 | **ước lượng** từ ảnh |
| `pi.size`, `pi.r`, `pi.angle`, `pi.yaw`, `pi.mass` | [0.093, 0.063, 0.028], 0.082, 125°, 35°, 0.12 | **ước lượng** từ ảnh |
| `wheel.mass`, `motor.mass` | 0.050, 0.095 | **ước lượng** |
| `misc_mass` (module hạ áp USB, dây, ốc; đặt giữa đế) | 0.08 | **ước lượng** |

Tổng khối lượng 1.081 kg, **chưa có pin**: cả hai ảnh không thấy pin trên xe, chỉ có dây jack DC. Nếu gắn pin thì cộng khối lượng vào `misc_mass`.

Các dòng **ước lượng** nên đo lại trên xe. Hai số đáng đo nhất là chiều cao từ sàn đến đáy mica và tổng cân nặng.

Giới hạn suy ra: vx tối đa 0.98 m/s, vy tối đa 0.85 m/s, wz tối đa 7.86 rad/s. Mạch CCS-SHB12 chịu 12 A liên tục, động cơ chỉ kéo tối đa 1.8 A, nên giới hạn thật nằm ở động cơ. Vì vậy mạch chỉ có hình và khối lượng, không mô phỏng PWM.

## Review Focus

1. **Lệnh `/cmd_vel` đóng dấu giờ thật thay vì giờ mô phỏng:** controller tính tuổi lệnh ra số âm nên không bao giờ hết hạn, robot chạy mãi khi teleop tắt. Người dùng mong xe tự dừng. → Task 2 (lệnh không dấu giờ phải hết hạn), Task 4 (teleop dùng giờ mô phỏng).
2. **Lệnh nhanh hơn động cơ thật:** bánh không được vượt 280 RPM, robot không lật. → Task 2.
3. **Sửa số đo trong YAML mà quên mesh hoặc `controllers.yaml`:** test phải báo lỗi, không để hình và động học lệch nhau. → Task 1, Task 2.
4. **Lidar tự nhìn thấy hộp Pi hoặc bánh:** cấu hình mặc định không được có điểm quét < 0.25 m. Nếu hộp Pi thật cao hơn mặt quét thì `/scan` sẽ có góc mù, giống xe thật. → Task 3.
5. **Đâm tường:** robot vẫn đứng thẳng và lùi ra được. → Task 3.

## File Structure

```
ros2_ws/src/omni3_description/
  config/robot_params.yaml      nguồn duy nhất của mọi kích thước
  scripts/generate_meshes.py    sinh plate.stl và omni_wheel.stl từ YAML
  meshes/{plate,omni_wheel}.stl sinh ra và commit
  urdf/omni3.urdf.xacro         link, khớp, quán tính, collision
  test/test_meshes.py  test/test_urdf.py
ros2_ws/src/omni3_sim/
  urdf/omni3_sim.urdf.xacro     include omni3 + ma sát, ros2_control, lidar, plugin
  config/controllers.yaml  config/bridge.yaml  config/omni3.rviz
  worlds/room.sdf  launch/sim.launch.py  scripts/teleop
  test/sim_harness.py  test/test_config.py  test/test_drive.launch.py  test/test_lidar.launch.py
README.md
```

---

### Task 1: `omni3_description`, robot đúng kích thước

**Files:**
- Create: toàn bộ `ros2_ws/src/omni3_description/` như trên, cùng `package.xml` và `CMakeLists.txt` (ament_cmake, `ament_cmake_pytest`)

**Interfaces:**
- Produces: `omni3.urdf.xacro` định nghĩa property `p` (dict nạp từ YAML), `wheel_center_radius`, macro nội bộ cho bánh; `<robot name="omni3">`.
- Produces (`generate_meshes.py`): `load_params() -> dict`, `plate_triangles(p: dict) -> np.ndarray`, `omni_wheel_triangles(p: dict) -> np.ndarray` (đều shape `(N,3,3)`, đơn vị m), `write_stl(path, tris)`; chạy trực tiếp thì ghi hai file vào `meshes/`.

- [ ] **Step 1: Tạo nhánh, package và `robot_params.yaml`** theo bảng Thông số (góc trong YAML ghi bằng độ).

- [ ] **Step 2: Viết test mesh** trong `test_meshes.py`

```python
def test_plate_volume_has_three_notches():      # signed volume > 0 cũng chứng minh pháp tuyến hướng ra ngoài
    assert signed_volume(plate_triangles(P)) == pytest.approx(1.2030e-4, rel=5e-3)

def test_plate_notch_faces_rear():
    v = plate_triangles(P).reshape(-1, 3)
    assert v[:, 0].max() == pytest.approx(0.120, abs=1e-4)     # phía lidar còn nguyên mép tròn
    assert v[:, 0].min() == pytest.approx(-0.11619, abs=1e-4)  # phía bánh sau bị khoét

def test_wheel_size():                          # trục bánh là trục x
    v = omni_wheel_triangles(P).reshape(-1, 3)
    assert np.abs(v[:, 0]).max() == pytest.approx(0.014, abs=1e-4)
    assert np.hypot(v[:, 1], v[:, 2]).max() == pytest.approx(0.029, abs=1e-4)

def test_committed_meshes_match_params(tmp_path):
    # sinh lại vào tmp_path, so từng byte với meshes/*.stl
```

- [ ] **Step 3: Chạy, thấy FAIL** — `cd ros2_ws/src/omni3_description && /usr/bin/python3 -m pytest test/test_meshes.py -v`

- [ ] **Step 4: Viết `generate_meshes.py`** (chỉ numpy, STL nhị phân, header cố định để so byte được)
  - Tấm mica: gốc ở tâm, giữa bề dày; khe tại 60°/180°/300°. Đa giác này không tam giác hóa dạng quạt từ tâm được. Chia thành một lục giác lồi nối 6 góc trong của khe, cộng 3 thùy lồi (góc trong → góc ngoài → cung tròn → góc ngoài → góc trong). Mỗi mảnh lồi nên chia quạt được. Cung chia bước ≤ 1°.
  - Bánh: moay-ơ trụ bán kính 0.018, cộng 2 hàng con lăn tại x = ±0.007, mỗi hàng 5 con lăn, hàng sau lệch 36°. Con lăn là mặt tròn xoay quanh trục tiếp tuyến cách tâm bánh d = 0.022, bán kính `ρ(s) = √(0.029² − s²) − d`, `s ∈ [−0.013, 0.013]`.

- [ ] **Step 5: Sinh mesh, chạy lại test, thấy PASS**

- [ ] **Step 6: Viết `test_urdf.py`** (dùng `xacro.process_file`)

```python
@pytest.mark.parametrize("name,deg", [("left", 60), ("rear", 180), ("right", 300)])
def test_wheel_pose_axis_and_limits(name, deg):
    j = joint(f"wheel_{name}_joint")
    assert j.xyz == pytest.approx([0.10819*cos(rad(deg)), 0.10819*sin(rad(deg)), 0], abs=1e-5)
    assert wrap(j.rpy[2] - rad(deg)) == pytest.approx(0, abs=1e-5)
    assert j.axis == [1, 0, 0]
    assert (j.effort, j.velocity) == pytest.approx((0.196, 29.32), abs=1e-2)

def test_wheels_touch_ground():      # base_joint z == wheel.radius == 0.029
def test_lidar_is_on_x_axis():       # base_footprint→lidar_link: xyz == (0.092, 0, 0.0835), rpy == 0
def test_total_mass():               # tổng <mass> == 1.081 ± 0.001
def test_plate_sits_on_brackets():   # đáy mica z == 0.0495; mặt trên ke trùng đáy mica
def test_underside_parts():          # đủ 3 bracket_*_link và 3 driver_*_link; tâm mạch đúng r, góc trong YAML (±1e-4)
def test_underside_clearance():      # điểm thấp nhất: động cơ 0.0165, mạch 0.0245 (±1e-4)
def test_drivers_clear_motors():     # hình chiếu bằng của 9 cặp mạch × động cơ không giao nhau (khe hẹp nhất ≈ 0.9 mm)
```

- [ ] **Step 7: Chạy, thấy FAIL, rồi viết `omni3.urdf.xacro`**
  - Mesh gọi bằng `package://omni3_description/meshes/…`. Quán tính tính từ hình trụ hoặc hộp đặc.
  - Collision mica là trụ r 0.120. Collision lidar và Pi là hộp. Động cơ, ke, mạch chỉ có visual và quán tính, vì chúng nằm gọn dưới mica.
  - Ke L gồm hai hộp: đế nằm áp đáy mica, dài từ r = 0.085 vào tâm; thành đứng dày 0.003 ở mặt trước động cơ, từ r = 0.085 ra 0.088.
  - Mạch là hộp 0.070 × 0.042 × 0.020, treo dưới mica 0.005; thêm một hộp xanh nhỏ ở đầu phía ngoài làm cầu đấu dây để nhìn ra hướng.
  - Collision bánh là **trụ mỏng dài 0.002**, không phải 0.028. Lý do: nếu tiếp xúc trải suốt 28 mm, khi xoay tại chỗ điểm ngoài cùng (r = 0.122) sẽ bám còn điểm trong trượt, làm tốc độ xoay sai khoảng 11%. Bánh thật chạm sàn luân phiên hai hàng con lăn, trung bình đúng ở giữa.
  - Màu: mica, lidar, Pi, ke, mạch đen; con lăn xám đậm; động cơ xám bạc.

- [ ] **Step 8: Build và chạy toàn bộ test, thấy PASS**

Run: `cd ros2_ws && colcon build --packages-select omni3_description && colcon test --packages-select omni3_description && colcon test-result --verbose`
Expected: `0 errors, 0 failures`

- [ ] **Step 9: Commit** — `feat: add omni3 robot description`

---

### Task 2: `omni3_sim`, robot chạy được trong Gazebo

**Files:**
- Create: `omni3_sim/` gồm `package.xml`, `CMakeLists.txt`, `urdf/omni3_sim.urdf.xacro`, `config/controllers.yaml`, `config/bridge.yaml`, `worlds/room.sdf`, `launch/sim.launch.py`
- Test: `test/sim_harness.py`, `test/test_config.py`, `test/test_drive.launch.py`

**Interfaces:**
- Consumes: `omni3.urdf.xacro` với `p`, `wheel_center_radius` (Task 1).
- Produces: `ros2 launch omni3_sim sim.launch.py headless:=<false|true> rviz:=<false|true>`.
- Produces (`sim_harness.py`): `isolate(domain_id: int)` đặt biến môi trường, gọi trước `rclpy.init()`; `sim_launch() -> LaunchDescription` (headless, kèm `ReadyToTest`); `class SimProbe(Node)`:
  - `wait_ready(timeout=60.0)` chờ `/odom`, `/joint_states`, `/ground_truth/odom`
  - `drive(vx, vy, wz, seconds) -> Motion`, gửi 20 Hz theo giờ mô phỏng rồi gửi lệnh 0. `Motion` có `vx, vy, wz` (trung bình trong thân xe, đo từ `/ground_truth/odom`, bỏ 1 s đầu), `gt_delta`, `odom_delta` (x, y, yaw), `path_length`, `max_wheel_speed`
  - `pose() -> Pose6` (x, y, z, roll, pitch, yaw thật); `sleep_sim(seconds)`

- [ ] **Step 1: Viết `test_config.py`**

```python
def test_controller_geometry_matches_params():
    # controllers.yaml: robot_radius == 0.10819 (±1e-4), wheel_radius == 0.029, wheel_offset == pi/3 (±1e-6)
    # wheel_names == ["wheel_left_joint", "wheel_rear_joint", "wheel_right_joint"]

@pytest.mark.parametrize("name,deg", [("left", 60), ("rear", 180), ("right", 300)])
def test_wheel_friction_survives_sdf_conversion(name, deg):
    ode = wheel_ode_friction(name)              # xacro → file tạm → `gz sdf -p`
    assert ode.fdir1.attrib["{http://gazebosim.org/schema}expressed_in"] == "base_footprint"
    assert ode.fdir1.vector == pytest.approx([sin(rad(deg)), -cos(rad(deg)), 0], abs=1e-4)
    assert (ode.mu, ode.mu2) == (0.8, 0.0)
```

  Nếu output của `gz sdf -p` không khai báo namespace `gz` thì thêm khai báo vào chuỗi trước khi parse.

- [ ] **Step 2: Chạy, thấy FAIL, rồi viết xacro và config**
  - `omni3_sim.urdf.xacro`: khai báo `xmlns:gz="http://gazebosim.org/schema"`, include URDF của Task 1, thêm:
    - ma sát ba bánh theo Global Constraints;
    - `<ros2_control>` dùng `gz_ros2_control/GazeboSimSystem`, mỗi bánh có command `velocity`, state `position` và `velocity`;
    - plugin `gz_ros2_control-system` / `gz_ros2_control::GazeboSimROS2ControlPlugin`;
    - plugin `gz-sim-odometry-publisher-system` / `gz::sim::systems::OdometryPublisher`: `robot_base_frame` `base_footprint`, `odom_topic` `/ground_truth/odom`, 50 Hz, `dimensions` 3.
  - `controllers.yaml`: `update_rate` 100; `joint_state_broadcaster`; `omni_wheel_drive_controller` với `base_frame_id: base_footprint`, `odom_frame_id: odom`, `tf_frame_prefix_enable: false`, `enable_odom_tf: true`, `open_loop: false`, `position_feedback: true`, `cmd_vel_timeout: 0.7` (dài hơn độ trễ lặp phím 0.5 s để giữ phím không bị khựng).
  - `bridge.yaml`: `/clock`, `/ground_truth/odom`, chiều `GZ_TO_ROS`.
  - `room.sdf`: plugin Physics (bước 1 ms), UserCommands, SceneBroadcaster, Sensors (ogre2); đèn, sàn. Phòng **cố ý không đối xứng** để lộ lỗi hướng lidar: mặt trong tường tại x = 3.0, x = −2.0, y = 2.5, y = −1.5, cao 0.5. Vật cản: hộp 0.4×0.4×0.5 tại (1.8, 1.6), trụ r 0.2 tại (−1.2, 1.5), hộp 0.3×0.3×0.5 tại (1.6, −0.9).

- [ ] **Step 3: Viết `sim.launch.py`**, thứ tự: đặt `GZ_SIM_RESOURCE_PATH` (thư mục cha của share `omni3_description`) → Gazebo → robot_state_publisher → bridge → spawn tại gốc → khi spawn xong thì nạp `joint_state_broadcaster` → rồi `omni_wheel_drive_controller`.
  - `headless:=true` dùng `-r -s --headless-rendering`; `false` dùng `-r`. Đóng Gazebo thì tắt cả launch (`on_exit_shutdown`).
  - Đổi tên topic qua spawner: `--controller-ros-args '-r /omni_wheel_drive_controller/cmd_vel:=/cmd_vel -r /omni_wheel_drive_controller/odom:=/odom'`.
  - Tham khảo mẫu đã chạy được: `~/learnspaces/robotvaungdung/ct3_robot/goi_gui_thay/ros2_ws/src/ct3_robot_1/launch/gazebo.launch.py`.

- [ ] **Step 4: Viết `sim_harness.py` và `test_drive.launch.py`** (`isolate(77)`; đăng ký bằng `add_launch_test`, TIMEOUT 240)

```python
def test_1_stands_still(self):       # sau 2 s: |z| < 0.003, |roll|,|pitch| < 0.01, trôi xy < 0.005

def test_2_moves_in_commanded_direction(self):
    for cmd in [(0.2, 0, 0), (0, 0.2, 0), (-0.14, -0.14, 0), (0, 0, 1.0)]:
        m = self.probe.drive(*cmd, seconds=3.0)
        # vx, vy lệch lệnh ≤ 0.02 m/s; wz lệch ≤ 0.05 rad/s

def test_3_odom_matches_ground_truth_while_spinning_and_driving(self):
    m = self.probe.drive(0.2, 0, 0.5, seconds=4.0)
    # |odom_delta.xy − gt_delta.xy| ≤ 0.02 + 0.05*path_length; lệch yaw ≤ 0.1

def test_4_zero_stamp_command_times_out(self):
    # gửi MỘT TwistStamped stamp=0, vx=0.2, rồi im lặng; sau 1.5 s giờ mô phỏng: tốc độ thật < 0.01 m/s

def test_5_overspeed_is_limited_by_motor(self):
    m = self.probe.drive(0, 0, 20.0, seconds=2.0)
    # max_wheel_speed ≤ 29.32*1.02; |roll|,|pitch| < 0.02; |z| < 0.003
```

- [ ] **Step 5: Build, chạy test, thấy PASS**

Run: `cd ros2_ws && colcon build && source install/setup.bash && colcon test --packages-select omni3_sim --event-handlers console_direct+ && colcon test-result --verbose`

  Nếu riêng `test_5` lỗi vì vượt tốc: đặt `enforce_command_limits: true` cho `controller_manager` (mặc định của Jazzy là false). Không nới ngưỡng test.

- [ ] **Step 6: Commit** — `feat: simulate omni3 drive in Gazebo`

---

### Task 3: RPLIDAR C1

**Files:**
- Modify: `omni3_sim/urdf/omni3_sim.urdf.xacro`, `omni3_sim/config/bridge.yaml`, `omni3_sim/CMakeLists.txt`
- Test: `omni3_sim/test/test_lidar.launch.py`

**Interfaces:**
- Consumes: `isolate`, `sim_launch`, `SimProbe` (Task 2).
- Produces: `/scan` (`sensor_msgs/LaserScan`, `frame_id` `lidar_link`).

- [ ] **Step 1: Viết test** (`isolate(78)`, TIMEOUT 240)

```python
def test_1_scan_matches_c1_spec(self):
    # frame_id == "lidar_link"; len(ranges) == 500; angle_increment == radians(0.72) ± 1e-4
    # range_min == 0.05, range_max == 12.0; chu kỳ stamp trung bình 0.1 ± 0.02 s

def test_2_sees_walls_in_the_right_directions(self):   # robot tại gốc, yaw 0; trung vị 5 tia quanh mỗi góc
    # 0° → 2.908, 90° → 2.5, 180° → 2.092, −90° → 1.5; sai số ≤ 0.04

def test_3_does_not_see_itself(self):                  # min(ranges) ≥ 0.25

def test_4_survives_hitting_a_wall(self):
    self.probe.drive(0, -0.4, 0, seconds=5.0)          # đâm tường y = −1.5
    # |roll|,|pitch| < 0.1, |z| < 0.02; sau đó drive(0, 0.2, 0, 3.0) có vy ≥ 0.15
```

- [ ] **Step 2: Chạy, thấy FAIL** (không có `/scan`)

- [ ] **Step 3: Thêm sensor `gpu_lidar`** vào `<gazebo reference="lidar_link">`: `topic` `scan`, `gz_frame_id` `lidar_link`, 10 Hz, 500 tia, `min_angle` −π, `max_angle` π − 0.72° (tránh trùng tia ở ±180°), range 0.05–12, nhiễu Gauss 0.01. Thêm `/scan` (`gz.msgs.LaserScan`) vào bridge.

- [ ] **Step 4: Chạy toàn bộ test hai package, thấy PASS**

- [ ] **Step 5: Commit** — `feat: add RPLIDAR C1 to simulation`

---

### Task 4: Lái bằng bàn phím, RViz, hướng dẫn

**Files:**
- Create: `omni3_sim/scripts/teleop`, `omni3_sim/config/omni3.rviz`, `README.md`
- Modify: `omni3_sim/launch/sim.launch.py`, `omni3_sim/test/test_config.py`

- [ ] **Step 1: Viết test** `test_teleop_uses_sim_time_and_stamped`: nội dung `scripts/teleop` có `use_sim_time:=true` và `stamped:=true`. Chạy, thấy FAIL.

- [ ] **Step 2: Viết `scripts/teleop`** (bash, cài vào `lib/omni3_sim`): `exec ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -p use_sim_time:=true -p stamped:=true -p frame_id:=base_footprint -p speed:=0.2 -p turn:=1.0`. Chạy test, thấy PASS.

- [ ] **Step 3: Thêm RViz** khi `rviz:=true`: fixed frame `odom`; RobotModel, TF, LaserScan `/scan` (Best Effort), Odometry `/odom`.

- [ ] **Step 4: Viết `README.md`** (tiếng Việt): build, chạy, phím lái (giữ **Shift** + `J`/`L` để đi ngang), bảng topic, các số **ước lượng** cần đo lại, cách đổi kích thước (sửa YAML → `generate_meshes.py` → sửa `controllers.yaml` nếu test báo → build). Kèm hai lưu ý: node gửi `/cmd_vel` phải bật `use_sim_time`; đặt `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` nếu máy khác cùng mạng cũng chạy ROS.

- [ ] **Step 5: Kiểm tra bằng mắt** theo mục Verification, chụp mặt trên và mặt dưới robot, so với `note/xe3banh.jpg` và `note/matduoixe.jpg`.

- [ ] **Step 6: Commit** — `feat: add teleop, RViz config and README`

---

## Verification

1. `cd ros2_ws && colcon build && source install/setup.bash && colcon test && colcon test-result --verbose` → `0 errors, 0 failures`.
2. `ros2 launch omni3_sim sim.launch.py rviz:=true` → mặt trên giống ảnh: mica đen có 3 khe, bánh nhô lên khoảng 5.5 mm, lidar nằm giữa hai bánh trước, hộp Pi phía sau bên trái. Xoay camera xuống dưới: 3 động cơ hướng tâm gắn ke L, 3 mạch nằm xen giữa, một mạch ngay dưới lidar.
3. Terminal khác: `ros2 run omni3_sim teleop` → `i` đi về phía lidar, `Shift+J` đi ngang trái mà không xoay, `j` xoay ngược chiều kim đồng hồ, thả phím thì dừng trong khoảng 1 s.
4. Trong RViz, đường quét trùng bốn tường và ba vật cản, vẫn đứng yên khi robot xoay.
