# welding_robot_usd
isaacsim welding usd files

### 1. urdf导入isaacsim
![导入URDF](./pic/import_urdf.png)

### 2. 设置初始姿态
- 修改关节角角度：**Drive->Angular->Target Position**
![修改关节角角度](./pic/reset_joint_degree.png)

- 设置永久有效：
- Edit->Preferences
![设置preference](./pic/preference.png)
- Physics->关闭*reset simulation on stop*->启动仿真->保存usd->打开*reset simulation on stop*
![设置reset](./pic/reset_simulation_on_stop.png)

### 3. 创建相机
- 设置相机姿态
![设置camera pose](./pic/camera_pose.png)

- 设置相机参数
![设置camera intrinsic](./pic/camera_intrinsic.png)

### 4. 配置action graph
- 修改时间设置
![设置仿真时间1](./pic/clock_set1.png)
![设置仿真时间2](./pic/clock_set2.png)

### 5. 设置curve不可见
- 防止rgb图像中看见原本不应该存在的curve: **visual->Visibility->invisible**
![设置可见性](./pic/curve_set_invisible.png)


### 5. 创建workpiece
- 运行create_T_workpiece.py生成usd文件
```
/isaac-sim/python.sh ./test/create_T_workpiece.py --headless
```

### 6. 仿真测试
- 运行simu.py，启动仿真
```
/isaac-sim/python.sh ./test/simu.py --usd usd_full_path
```

### 6. 可视化工件和焊缝信息
- isaacsim容器中缺少open3d，所以需要在新的环境中创建一个python环境，安装open3d，运行指令:
```
python visualize_weld_assets.py obj_file_path csv_file_path
```