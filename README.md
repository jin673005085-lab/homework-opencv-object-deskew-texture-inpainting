# Homework · OpenCV Object Deskew and Texture Inpainting

机器视觉课程作业。使用 C++17 和 OpenCV 把照片里的书本、纸张或照片在原位附近转正，并修补原位置露出的背景。程序支持常见的 JPG、PNG、BMP 输入，输出同尺寸的彩色 PNG。

## 作业结果

三张样图均使用自动模式定位四角，并将目标转正后放回原画面。

| 白底照片 | 木桌上的手册 | 花纹桌垫上的手写页 |
| :---: | :---: | :---: |
| ![白底照片原位转正后的效果](docs/results/photo-upright.png) | ![木桌上的蓝色手册转正并修补投影后的效果](docs/results/book-upright.png) | ![花纹桌垫上的手写页转正后的效果](docs/results/notebook-upright.png) |
| 白底填补 | `--shadow 96` 修补旧投影 | `--shadow 36` 扩大修补范围 |

程序用 Canny 和轮廓筛选找出目标四角。遇到细纹干扰时，先做中值滤波再检测。随后将原图中的四边形透视变换成矩形，放回原位附近，并用周围的颜色或纹理填补露出的背景。[查看完整算法原理](#算法原理)

手写页周围的桌垫图案较复杂，补全区域仍有可见的纹理接缝。

## 快速使用

按下文编译后，在仓库根目录的 PowerShell 中运行以下命令。把 `input.jpg` 换成实际文件名。如果本机的 `rotate_object.exe` 已经放在项目目录里，把 `$exe` 改为 `'.\rotate_object.exe'`。

```powershell
$exe = '.\build\Release\rotate_object.exe'

# 自动查找目标并转正
& $exe '.\input.jpg' '.\upright.png'

# 自动检测失败或选错目标时，改用鼠标选点
& $exe --pick '.\input.jpg' '.\picked.png'

# 自动转正，同时修补原位置的投影
& $exe --shadow 40 '.\input.jpg' '.\upright-no-shadow.png'
```

按目标**转正之后**的阅读方向，依次点击封面或纸张的**左上、右上、右下、左下**四个外角。按 Enter 保存，右键或 Backspace 撤销最后一点，R 清空，Esc 取消。投影留给 `--shadow` 处理，选角时以物体外沿为准。

`--shadow` 是从原目标边缘向外扩展的宽度，单位为原图像素。示例的 `40` 按实际投影宽度调整。手动选点时，可将 `--shadow 40` 放在 `--pick` 前。看到 `Usage:` 时检查参数顺序，`--pick` 要放在输入文件名前，`INPUT` 和 `OUTPUT.png` 是帮助信息里的占位符。每次使用新的输出文件名，程序遇到已有文件会报错。

也可以直接给出四角坐标。原点在图像左上角，`x` 向右，`y` 向下。

```powershell
& $exe '.\input.jpg' '.\manual.png' 143 83 321 148 277 270 99 205
```

## 算法原理

1. **四角定位**。自动模式缩小检测图并做高斯平滑，用 Canny 提取边缘，用形态学闭运算连接短断口。查找轮廓后用 `approxPolyDP` 做多边形近似，筛选凸四边形，再按面积、居中程度和角度打分。对于近白底图，程序还会尝试用颜色阈值分离前景。封面图案可能让检测到的轮廓向内凹。前两种方法都未找到四角时，对 Canny 轮廓用 `convexHull` 求凸包，再做四边形近似。凸包候选要求原轮廓的面积至少达到凸包面积的 60%，以减少稀疏边缘误判。仍找不到候选时，将检测图的长边限制在 900 像素，先做 5×5 中值滤波压低细密笔迹和背景纹理，再用较低阈值运行 Canny 和凸包筛选。中值滤波只用于寻找四角，透视变换使用原图。手动模式把预览上的四个点换算成原图坐标。
2. **单应性变换**。对边长度的平均值给出目标矩形的宽高估计。四组点对应确定一个 3×3 矩阵 `H`，满足齐次坐标关系 `p′ ∝ H p`。`getPerspectiveTransform` 计算矩阵，`warpPerspective` 用双线性插值把四边形映射成矩形，再贴到原目标中心附近。相对整图旋转，这一步还能校正平面目标的梯形透视。
3. **限制背景修补区域**。将原四边形栅格化为掩膜，向外膨胀 2 像素以覆盖抗锯齿边缘，再扣掉新矩形覆盖的区域。启用 `--shadow` 时，以欧氏距离变换把掩膜扩展到指定宽度。只在露出的旧目标和阴影范围内填补背景，再写入转正后的目标。
4. **纹理块匹配**。纯白或均匀背景直接取外圈颜色。对木纹一类纹理，在缩小后的背景里比较灰度和高频纹理，用带掩膜的平方差匹配寻找合适的源块，并排除包含原目标或阴影的供体像素。将原分辨率纹理拷入缺口，利用接缝处的颜色差做高斯平滑校正。找不到覆盖整个缺口的大块时，尝试重叠的小块。仍缺少供体的像素用 OpenCV 的 Telea 修补。
5. **阴影外缘融合**。在扩展范围最外侧约 30% 的区域渐变混合原图与补全结果，减轻可见接缝。

背景补全采用纹理块匹配与局部颜色校正。单张图只能估算被遮挡的纹理。木纹明显变化、阴影跨得太宽或画面里缺少干净背景时，可能留下接缝或平滑区域。四角校正适合平面目标，书页弯曲时会保留曲面造成的变形。

## 编译与测试

已在 Windows x64 上使用 Visual Studio 2022、CMake 3.31 和 OpenCV 4.10.0 验证。需要支持 C++17 的编译器、CMake 3.16 或更高版本，以及 OpenCV 4 的 `core`、`imgproc`、`imgcodecs`、`photo`、`highgui` 模块。

安装好 OpenCV 后，在仓库根目录运行以下命令。`OpenCV_DIR` 指向包含 `OpenCVConfig.cmake` 的目录。

```powershell
$opencvConfig = 'C:/path/to/opencv-config'
cmake -S . -B build -G 'Visual Studio 17 2022' -A x64 "-DOpenCV_DIR=$opencvConfig"
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
.\build\Release\rotate_object.exe --help
```

OpenCV 使用动态库时，请把相应的 OpenCV DLL 所在目录加入 `PATH`。CTest 调用程序的 `--self-test`，用合成图检查选点坐标映射、转正结果、白底、木纹、阴影和黑边修补，以及凹陷轮廓、细纹干扰下的四角定位和空图拒绝。

### 用 CMake 从源码编译 OpenCV

准备 [OpenCV 4.10.0 源码](https://github.com/opencv/opencv/tree/4.10.0)，把 `$opencvSource` 改为包含 OpenCV 源码 `CMakeLists.txt` 的目录。下面构建程序所需的静态库，再编译应用。

```powershell
$opencvSource = 'C:/path/to/opencv-4.10.0'
$opencvInstall = Join-Path $PWD 'opencv-install'
cmake -S $opencvSource -B opencv-build -G 'Visual Studio 17 2022' -A x64 `
  "-DCMAKE_INSTALL_PREFIX=$opencvInstall" '-DBUILD_LIST=core,imgproc,imgcodecs,photo,highgui' `
  -DBUILD_SHARED_LIBS=OFF -DBUILD_WITH_STATIC_CRT=OFF -DBUILD_opencv_apps=OFF `
  -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF `
  -DBUILD_JPEG=ON -DBUILD_PNG=ON -DBUILD_ZLIB=ON `
  -DWITH_IPP=OFF -DWITH_OPENCL=OFF -DWITH_ITT=OFF -DWITH_EIGEN=OFF `
  -DWITH_PROTOBUF=OFF -DBUILD_PROTOBUF=OFF -DWITH_ADE=OFF -DWITH_FFMPEG=OFF -DWITH_VTK=OFF `
  -DWITH_TIFF=OFF -DWITH_OPENJPEG=OFF -DWITH_JASPER=OFF -DWITH_OPENEXR=OFF `
  -DWITH_WEBP=OFF -DWITH_AVIF=OFF '-DCPU_DISPATCH='
cmake --build opencv-build --target INSTALL --config Release --parallel
cmake -S . -B build-static -G 'Visual Studio 17 2022' -A x64 `
  -DOpenCV_STATIC=ON "-DOpenCV_DIR=$opencvInstall"
cmake --build build-static --config Release
ctest --test-dir build-static -C Release --output-on-failure
```

## 许可证

项目代码采用 [MIT 许可证](LICENSE)。OpenCV 及其依赖适用各自的许可证。
