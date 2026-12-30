# omni3 – robot 3 bánh omni tự đi từ A tới B

Bản sao trong Gazebo của robot thật: mica tròn 24 cm, 3 bánh omni 58 mm, RPLIDAR C1, Raspberry Pi 4,
3 động cơ GA25-370 và 3 mạch cầu H CCS-SHB12. Một mạng nơ ron nhỏ nhìn lidar rồi ra **thẳng tốc độ 3
bánh**, không dùng công thức động học. Mạng được train bằng thuật toán di truyền.

- `ros2_ws/src/omni3_description`: hình học và URDF, không cần Gazebo nên dùng lại được trên Pi 4.
- `ros2_ws/src/omni3_sim`: Gazebo, phòng thử, cổng nhận lệnh 3 bánh, lái bằng bàn phím.
- `ros2_ws/src/omni3_rl`: mạng, mô phỏng nhẹ để train, tọa độ từ lidar, node đi tới B.

Yêu cầu: Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic.

## Build

```bash
cd ros2_ws
mkdir -p src/external && vcs import src/external < external.repos   # chỉ cần lần đầu
rosdep install --from-paths src --ignore-src -y                     # chỉ cần lần đầu
colcon build
source install/setup.bash
```

## Tự đi tới B

```bash
ros2 launch omni3_rl go_to_goal.launch.py                           # Gazebo + RViz
ros2 launch omni3_rl go_to_goal.launch.py headless:=true            # chỉ RViz
```

Trong RViz bấm **2D Goal Pose** rồi bấm vào chỗ muốn xe tới. Xe không có mũi nên hướng của mũi tên
không có tác dụng. Bấm chỗ khác khi xe đang chạy thì xe đổi theo ngay. Dùng mạng khác thì thêm
`model:=<file .npz>`.

Muốn gõ tọa độ thì mở terminal khác, `source install/setup.bash`, rồi:

```bash
ros2 topic pub --times 3 -r 1 /goal_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: map}, pose: {position: {x: 2.5, y: 1.1}, orientation: {w: 1.0}}}"
```

Đừng đổi thành `--once`: RViz cũng nghe `/goal_pose`, nên lệnh có lúc gửi khi mới nối với RViz và xe không
nhận được B. Đơn vị là mét. Xe xuất phát ở (0, 0) nên tọa độ này trùng với tọa độ trong Gazebo: x từ -2 tới
3, y từ -1,5 tới 2,5. Chọn B cách tường và vật cản ít nhất 20 cm, gần hơn thì xe có thể bỏ cuộc.

Xem xe đang ở đâu, `[x, y, góc]`: `ros2 topic echo /omni3/pose_ban_do`.

- **Tới nơi** khi cách B dưới 10 cm và đã chậm lại.
- **Bỏ cuộc** khi 10 giây không tới gần thêm được, ví dụ B nằm trong vật cản.
- **Mất `/scan` hoặc mất tọa độ quá 0,5 giây** thì xe dừng và báo trên terminal, có lại thì đi tiếp.
- Khi xe đứng yên, node không gửi lệnh nào nên vẫn lái được bằng bàn phím.

## Lái bằng bàn phím

```bash
ros2 launch omni3_sim sim.launch.py                  # cửa sổ Gazebo
ros2 launch omni3_sim sim.launch.py headless:=true   # không cửa sổ
ros2 launch omni3_sim sim.launch.py rviz:=true       # thêm RViz
```

Mở terminal khác, `source install/setup.bash`, rồi `ros2 run omni3_sim teleop`:

| Phím | Robot |
|---|---|
| `i` / `,` | đi về phía lidar / ngược lại |
| **Shift** + `J` / `L` | đi ngang trái / phải |
| `j` / `l` | xoay trái / phải |
| `q` / `z` | nhanh hơn / chậm hơn 10% |

Giữ phím để đi, thả phím thì xe dừng trong khoảng 1 giây. Robot khá nhỏ so với phòng: trong Gazebo, bấm
chuột phải vào `omni3` ở **Entity Tree** rồi chọn **Move To** hoặc **Follow** để nhìn gần.

## Ba bánh và lệnh

Bánh đánh số theo chiều kim đồng hồ nhìn từ trên, lidar ở phía giữa bánh 1 và bánh 2.

| Bánh | Trong URDF | Vị trí nhìn từ trên, lidar ở phía trên |
|---|---|---|
| 1 | `wheel_left` | trên bên trái, 60° so với lidar |
| 2 | `wheel_right` | trên bên phải, 60° so với lidar |
| 3 | `wheel_rear` | phía dưới, đối diện lidar |

Lệnh là `[u1, u2, u3]`, mỗi số từ −1 tới 1; 1 là 280 RPM. Dương = bánh quay ngược chiều kim đồng hồ khi
nhìn từ ngoài vào tâm xe. Cả ba cùng dương thì xe xoay theo chiều kim đồng hồ. Ví dụ đi về phía lidar:

```bash
ros2 topic pub -r 10 /omni3/cmd_vel std_msgs/msg/Float64MultiArray "{data: [0.5, -0.5, 0.0]}"
```

Trong Gazebo, cổng `wheel_gateway.py` đứng vào chỗ của Raspberry Pi: bỏ lệnh sai (thiếu số, NaN, ngoài
±1), coi xung dưới 0,1 là 0, và dừng xe khi quá 0,5 giây không có lệnh mới.

## Mạng nơ ron

25 đầu vào → 24 nơ ron ẩn (tanh) → 3 đầu ra (tanh), 699 trọng số, tính 10 lần mỗi giây.

| Đầu vào | Số lượng | Ý nghĩa |
|---|---|---|
| Vật cản quanh xe | 18 | 18 hướng, mỗi hướng 20°. Hướng 0 ở giữa bánh 1, đếm theo chiều kim đồng hồ. 0 = trống từ 1 m, 1 = sát mép xe; càng gần càng tăng nhanh (20 cm là 0,51, 5 cm là 0,86) |
| Khoảng cách tới B | 1 | mét, xa hơn 1 m thì tính là 1 |
| B nằm về phía bánh nào | 3 | mỗi bánh một số: 1 = B đúng phía bánh đó, −1 = phía ngược lại |
| Lệnh 3 bánh vừa gửi | 3 | −1 tới 1 |

| Đầu ra | Ý nghĩa |
|---|---|
| u1, u2, u3 | tốc độ 3 bánh, gửi nguyên lên `/omni3/cmd_vel` |

Mạng không biết x, y, góc xe hay bản đồ. Tọa độ chỉ dùng để tính B cách bao xa và nằm về phía nào.

## Train lại

```bash
ros2 run omni3_rl train.py --describe            # xem đầu vào, đầu ra, không train
ros2 run omni3_rl train.py --watch               # train và xem cả đàn chạy, khoảng 35 phút
ros2 run omni3_rl watch.py runs/<tên>            # xem lại một lần train
ros2 launch omni3_rl go_to_goal.launch.py model:=$PWD/runs/<tên>/champion.npz
```

256 robot chạy cùng lúc trong một mô phỏng 2D nhẹ, có test so với Gazebo, qua 600 thế hệ. Phòng ngẫu nhiên
có 4–12 vật cản, đề khó dần. Khối lượng, ma sát, tốc độ từng bánh, độ trễ của lệnh và của tọa độ, sai số
tọa độ cũng thay đổi theo từng đề, để mạng chịu được khác biệt với xe thật. Riêng vòng quét lidar tới trễ thì
chưa tập, xem mục Giới hạn. Train xong, 12 mạng đứng đầu các lần thi trong lúc
train vào vòng chung kết 6000 đề, lấy mạng cách ngưỡng đạt xa nhất. Mạng đó được chấm lần cuối trên những
đề chưa gặp và in bảng. Muốn dùng mạng mới làm mặc định thì chép vào
`ros2_ws/src/omni3_rl/models/champion.npz` rồi build lại.

Xe có 3 bánh giống nhau nên xoay 120° hay soi gương thì vẫn là chiếc xe đó. Lúc train, các trọng số dùng
chung số theo đúng đối xứng này (`symmetry.py`): chỉ phải tìm 119 số thay vì 699, học né một phía là biết né
mọi phía, và xe không tự xoay vòng khi đi. Mạng xuất ra vẫn đủ 699 trọng số.

Kết quả của mạng đang dùng:

| Bài thi, trên đề chưa gặp | Tới đích | Va chạm |
|---|---|---|
| Phòng Gazebo | 99,5% (cần 98%) | 0,2% (tối đa 1%) |
| Phòng Gazebo, đường thẳng bị chắn | 99,3% (cần 95%) | 0,3% (tối đa 3%) |
| Phòng ngẫu nhiên | 98,6% (cần 95%) | 0,7% (tối đa 3%) |
| Phòng ngẫu nhiên, đường thẳng bị chắn | 98,3% (cần 95%) | 1,0% (tối đa 3%) |
| B không tới được, 200 đề | – | 5,0% (tối đa 5%); đo lại trên 6000 đề là 3,5% |

Tới đích đều theo mọi hướng: hướng kém nhất chỉ thấp hơn trung bình 0,5 điểm. 95% số chuyến xe tự xoay
tổng cộng không quá 58°. Trong Gazebo, xe đi 50 điểm ngẫu nhiên nối tiếp nhau: tới nơi 49/50, không va chạm,
dừng cách B tối đa 9 cm.

Lượt còn lại xe bị kẹt: động cơ không quay khi lệnh dưới 10%, mà mạng đôi lúc ra lệnh nhỏ hơn mức đó khi B ở
ngay sau vật cản. Xe đứng yên 10 giây rồi bỏ cuộc. Khi đó chọn một B khác ở chỗ trống cho xe đi ra rồi gửi lại.

## Topic

| Topic | Kiểu | Ý nghĩa |
|---|---|---|
| `/omni3/cmd_vel` | `std_msgs/Float64MultiArray` | lệnh 3 bánh `[u1, u2, u3]` |
| `/scan` | `sensor_msgs/LaserScan` | RPLIDAR C1: 10 Hz, 500 tia, 0.05–12 m |
| `/omni3/pose_ban_do` | `std_msgs/Float64MultiArray` | tọa độ xe `[x, y, θ]` trong bản đồ, chỉ tính từ lidar |
| `/goal_pose` | `geometry_msgs/PoseStamped` | điểm B, frame `map` |
| `/omni3/nav_state` | `std_msgs/String` | `idle`, `moving`, `arrived`, `gave_up`; phát mỗi khi đổi |
| `/map` | `nav_msgs/OccupancyGrid` | bản đồ slam_toolbox đang vẽ; gốc là chỗ xe đứng lúc bật |
| `/tf`, `/tf_static` | | `map` → `odom` → `base_footprint` → `base_link` → `lidar_link`, `wheel_*_link`, … |
| `/joint_states`, `/clock` | | góc và tốc độ bánh, giờ mô phỏng |
| `/ground_truth/odom` | `nav_msgs/Odometry` | vị trí thật trong Gazebo, chỉ để test chấm điểm; xe thật không có |

- Nếu máy khác cùng mạng cũng chạy ROS, đặt `export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`
  ở mọi terminal để hai bên không điều khiển nhầm nhau.
- Launch đặt `GZ_IP=127.0.0.1` để Gazebo và cầu nối luôn tìm thấy nhau trên máy nhiều card mạng.
  Muốn dùng lệnh `gz topic`, `gz service` ở terminal khác thì `export GZ_IP=127.0.0.1` trước.

## Giới hạn

- Tỉ lệ tới đích cao nhưng không phải 100%. Mạng không có bản đồ và trí nhớ nên không thoát được ngõ cụt
  chữ U hay mê cung. Chỉ tập với vật cản đứng yên.
- Nhấc xe sang chỗ khác khi đang chạy thì tọa độ sai, phải mở lại launch.
- Lidar trong Gazebo quét cả vòng cùng một lúc. Lidar thật quét dần nên tọa độ sẽ sai hơn khi xe chạy
  nhanh; phải đo lại trên xe thật.
- **Chưa dùng mạng này cho xe thật.** Mạng chỉ tập với vòng quét tới ngay, như trong Gazebo (khoảng 0,01 s).
  Lidar thật mất 0,1 s để quét một vòng, qua Wi-Fi còn trễ thêm. Đo trong mô phỏng nhẹ, 3000 đề mỗi ô:

  | Vòng quét trễ | Va chạm, phòng Gazebo | Va chạm, phòng ngẫu nhiên |
  |---|---|---|
  | 0 s | 0,4% | 0,5% |
  | 0,05 s | 0,7% | 1,6% |
  | 0,1 s | 1,7% | 3,1% |
  | 0,2 s | 7,9% | 10,8% |

  Trước khi chạy xe thật phải thêm độ trễ này vào mô phỏng nhẹ và train lại.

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
3. Build rồi chạy test. Mạng được train theo kích thước và khối lượng cũ: nếu
   `test_shipped_champion_passes_the_exam` hỏng thì phải train lại.
4. Một số test ghi thẳng số đo hiện tại (ví dụ đáy mica 0.0495 m). Sửa các số đó theo số đo mới.

## Test

```bash
cd ros2_ws
colcon build && source install/setup.bash
colcon test --packages-select omni3_description omni3_sim omni3_rl --ctest-args -j2
colcon test-result --verbose
```

Test tự chạy Gazebo không cửa sổ trong mạng ROS riêng, nên không đụng tới mô phỏng đang mở. Bài dài 50
lượt: `OMNI3_LEGS=50 launch_test ros2_ws/src/omni3_rl/test/test_go_to_goal.launch.py`.

`test_go_to_goal` đòi tới nơi đủ 8/8 lượt, mà mạng đôi khi bị kẹt như đã nói ở mục Train lại. Ước tính cứ 10
lần chạy thì khoảng 1 lần báo hỏng vì lý do này, hay gặp nhất ở lượt 5, B (−0.50, 0.19): kết quả `gave_up`,
không va chạm. Chạy lại bài đó một lần; hỏng nữa hoặc có va chạm thì phải tìm lỗi.
