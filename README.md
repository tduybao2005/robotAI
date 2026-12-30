# omni3 – mô phỏng robot 3 bánh omni

Bản sao trong Gazebo của robot thật: mica tròn 24 cm, 3 bánh omni 58 mm, RPLIDAR C1, Raspberry Pi 4,
3 động cơ GA25-370 và 3 mạch cầu H CCS-SHB12. Dùng để thử phần mềm trước khi chạy xe.

- `ros2_ws/src/omni3_description`: hình học và URDF, không cần Gazebo nên dùng lại được trên Pi 4.
- `ros2_ws/src/omni3_sim`: ma sát bánh, bộ điều khiển, lidar, phòng thử, launch và test.

Yêu cầu: Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic.

## Build

```bash
cd ros2_ws
rosdep install --from-paths src --ignore-src -y   # chỉ cần lần đầu
colcon build
source install/setup.bash
```

## Chạy

```bash
ros2 launch omni3_sim sim.launch.py                  # cửa sổ Gazebo
ros2 launch omni3_sim sim.launch.py rviz:=true       # thêm RViz
ros2 launch omni3_sim sim.launch.py headless:=true   # không cửa sổ
```

Robot khá nhỏ so với phòng. Trong Gazebo, bấm chuột phải vào `omni3` ở **Entity Tree** rồi chọn
**Move To** hoặc **Follow** để nhìn gần.

## Lái bằng bàn phím

Mở terminal khác, `source install/setup.bash`, rồi:

```bash
ros2 run omni3_sim teleop
```

| Phím | Robot |
|---|---|
| `i` / `,` | tiến (về phía lidar) / lùi |
| `j` / `l` | xoay trái / xoay phải |
| **Shift** + `J` / `L` | đi ngang trái / phải, không xoay |
| **Shift** + `U` `O` `M` `>` | đi chéo |
| `q` / `z` | tăng / giảm tốc độ 10% |

Giữ phím để đi. Thả phím hoặc tắt teleop thì robot dừng trong khoảng 1 giây.
Tốc độ tối đa theo động cơ 280 RPM: tiến 0.98 m/s, ngang 0.85 m/s, xoay 7.86 rad/s.

## Topic

| Topic | Kiểu | Ý nghĩa |
|---|---|---|
| `/cmd_vel` | `geometry_msgs/TwistStamped` | lệnh vận tốc, quá 0.7 s không có lệnh mới thì dừng |
| `/odom` | `nav_msgs/Odometry` | vị trí tính từ encoder bánh |
| `/scan` | `sensor_msgs/LaserScan` | RPLIDAR C1: 10 Hz, 500 tia, 0.05–12 m |
| `/joint_states` | `sensor_msgs/JointState` | góc và tốc độ bánh |
| `/tf`, `/tf_static` | | `odom` → `base_footprint` → `base_link` → `lidar_link`, `wheel_*_link`, … |
| `/clock` | `rosgraph_msgs/Clock` | giờ mô phỏng |
| `/ground_truth/odom` | `nav_msgs/Odometry` | vị trí thật trong Gazebo, để so với `/odom`; xe thật không có |

**Ba lưu ý**

- Node nào gửi `/cmd_vel` cũng phải bật `use_sim_time`. Lệnh đóng dấu giờ thật sẽ không bao giờ hết hạn,
  nên node đó tắt rồi mà robot vẫn chạy. (Để trống dấu giờ thì an toàn.)
- Nếu máy khác cùng mạng cũng chạy ROS, đặt `export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`
  ở mọi terminal để hai bên không điều khiển nhầm nhau.
- Launch đặt `GZ_IP=127.0.0.1` để Gazebo và cầu nối luôn tìm thấy nhau trên máy nhiều card mạng.
  Muốn dùng lệnh `gz topic`, `gz service` ở terminal khác thì `export GZ_IP=127.0.0.1` trước.

## Các số cần đo lại trên xe

Những số này đang **ước lượng** từ ảnh hoặc từ linh kiện cùng loại, đánh dấu `[ƯỚC LƯỢNG]` trong
`ros2_ws/src/omni3_description/config/robot_params.yaml`. Đáng đo nhất là hai dòng đầu.

| Số đo | Đang dùng | Khóa trong YAML |
|---|---|---|
| Sàn → đáy mica | 49.5 mm | `bracket.axis_to_base` = số đo − 29 mm |
| Tổng cân nặng, gồm cả pin | 1.341 kg | điền số cân vào `measured_total`, phần chênh tự vào `misc_mass` |
| Pin 3S 18650: kích thước, khối lượng, góc đặt | 65 × 56 × 19 mm, 150 g, 35° | `battery.size`, `battery.mass`, `battery.yaw` |
| Mặt trên mica → vạch quét lidar | 31 mm | `lidar.scan_height` |
| Kích thước hộp Pi, góc đặt quanh tâm mica | 93 × 63 × 28 mm, 125° | `pi.size`, `pi.angle`, `pi.yaw` |
| Khối lượng mica | 215 g (tính từ thể tích) | `plate.mass` |
| Bề dày ke L | 3 mm | `bracket.thickness` |
| Động cơ: chiều dài, vị trí mặt trước | 60 mm, 85 mm từ tâm | `motor.length`, `motor.front_r` |
| Khối lượng mỗi bánh (gồm khớp nối), mỗi động cơ | 65 g, 95 g | `wheel.mass`, `motor.mass` |
| Khớp nối động cơ – bánh: đường kính, đường kính trục | 13 mm, 4 mm | `coupling.diameter`, `coupling.shaft_diameter` |
| Mạch cầu H: cọc đồng, linh kiện cao nhất | 5 mm, 10 mm | `driver.standoff`, `driver.parts_height` |

Hộp Pi thật mà cao hơn vạch quét thì lidar sẽ có góc mù phía sau bên trái, trong mô phỏng cũng vậy.

## Đổi kích thước

1. Sửa `ros2_ws/src/omni3_description/config/robot_params.yaml`.
2. Sinh lại mesh: `python3 ros2_ws/src/omni3_description/scripts/generate_meshes.py`.
3. Build rồi chạy test. Nếu đổi kích thước bánh hay khe, `test_config` sẽ báo số cần sửa trong
   `ros2_ws/src/omni3_sim/config/controllers.yaml`.
4. Một số test ghi thẳng số đo hiện tại (ví dụ đáy mica 0.0495 m). Sửa các số đó theo số đo mới.

## Test

```bash
cd ros2_ws
colcon build && source install/setup.bash
colcon test --ctest-args -j2 && colcon test-result --verbose
```

Test tự chạy Gazebo không cửa sổ trong mạng ROS riêng, nên không đụng tới mô phỏng đang mở.
