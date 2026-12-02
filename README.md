# 偏振去散射成像

从分焦平面（DoFP）偏振相机的 4 幅正交偏振图出发，用 Stokes 参数解出后向散射光 `A(x)` 和
透射率 `t(x)`，再反解清晰目标 `J(x)`。算法是 Schechner 2003 的偏振去雾模型，工程上补了
背景光自动估计、`A(x)` 正则化和噪声抑制。

项目带一个物理仿真器，按 Malus 定律正向合成 4 通道偏振退化图。没有真实偏振数据集时，
可以先用它跑通"仿真 → 复原 → PSNR/SSIM"闭环。

![result](results/demo_sim/comparison.png)

演示场景用的是 [Moraine Lake](https://commons.wikimedia.org/wiki/File:Moraine_Lake_17092005.jpg)
（Wikimedia Commons，Public domain，作者 Gorgo），放在 `assets/moraine_lake.jpg`。

## 结果

1400×1050，`t∈[0.09,0.74]`，`A∞=[0.86,0.88,0.92]`，`p_A=0.34`，高斯噪声 `σ=0.008`，8bit 量化。
参数全部自动估计：`A∞=[0.835,0.871,0.930]`，`p_A=0.307`。

| 指标 | S0（退化） | J（复原） | 提升 |
|---|---|---|---|
| PSNR | 15.58 dB | **26.90 dB** | +11.32 |
| SSIM | 0.778 | **0.883** | +0.105 |
| EME | 5.19 dB | 15.05 dB | ×2.90 |
| 信息熵 | 6.99 bit | 7.62 bit | +0.64 |
| 局部 Michelson | 0.237 | 0.520 | ×2.20 |

熵和 EME 都涨了，说明细节和局部对比都回来了；退化图的信息熵偏低是因为整幅被雾压平了。

### 噪声鲁棒性

同一场景，额外叠加泊松噪声（8000 光子），只改高斯噪声强度：

| σ | PSNR S0 → J | SSIM S0 → J | EME |
|---|---|---|---|
| 0.000 | 15.07 → 27.00 dB | 0.776 → 0.881 | ×3.27 |
| 0.006 | 15.06 → 26.90 dB | 0.761 → 0.867 | ×3.09 |
| 0.012 | 15.05 → 25.71 dB | 0.721 → 0.829 | ×2.87 |
| 0.024 | 14.99 → 22.99 dB | 0.607 → 0.744 | ×2.54 |

![benchmark](results/benchmark.png)

噪声越大提升越少，因为 `J=(S0-A)/t` 在远景把噪声放大 `1/t` 倍。σ=0.024 那档如果关掉去噪，
SSIM 只有 0.55 左右；双边滤波的强度按实测噪声自动调，才回到 0.74。

### 耗时

1400×1050×3 全流程 **0.6–0.9 s**（Stokes 0.2 s、`A(x)` 0.3 s、去噪 0.1–0.2 s），
768×512 约 0.2 s。导向滤波用 1/2 下采样算系数再上采样，比全分辨率快一倍，PSNR 差 0.02 dB。

## 方法

检偏器在角度 θ 下测到的光强：

```
I(θ) = ½ · [ S0 + S1·cos2θ + S2·sin2θ ]
```

对 0/45/90/135 采样（`Σcos2θ = Σsin2θ = 0`）反解：

```
S0 = ½(I0 + I45 + I90 + I135)      # 总光强，等价于普通相机图像
S1 = I0 − I90
S2 = I45 − I135
DoLP = √(S1²+S2²) / (S0+ε)         # 线偏振度，0~1
AoP  = ½·atan2(S2, S1)             # 偏振角，−π/2~π/2
```

散射模型把入瞳光分成目标透射光和后向散射光：

```
I = D + A,      D = J·t,      A = A∞(1−t)
```

后向散射光部分偏振（偏振度 `p_A`），目标光近似无偏振，所以偏振分量全部来自散射光：

```
A(x) = √(S1²+S2²) / p_A
t(x) = 1 − A(x)/A∞
J(x) = (S0 − A) / max(t, t₀)
```

`t₀` 是透射率下限。浓雾区 `t→0`，分母趋零会把噪声放大到不可用，用轻微过减换稳定。

几个实现上的处理：

**A∞**：暗通道取 `min(R,G,B)` 后做形态学腐蚀，取最亮的前 1% 像素，再用分块方差剔掉纹理区
（树、砖墙、高光），剩下的当无穷远背景，按通道取均值以保留环境光颜色。

**p_A**：背景区 DoLP 的 85 分位，取值前先中值平滑压掉 Rice 噪声偏置。

**A(x)**：`|S12|/p_A` 在低偏振区会被噪声放大数倍，先中值滤波去尖峰，再用 `S0` 做引导图
做导向滤波保边平滑，最后按 `A∞(1−t₀)` 逐通道截断。

**透射率**：用亮度通道算一个 `t`，三个通道共用，避免逐通道 `t` 不同导致偏色。

**后处理**：双边滤波或非局部均值，强度跟着实测噪声走。

另外提供 `--p-mode search`：在背景估计值 ±25% 内做对比度搜索，用来处理没有天空/远景的素材。

## 用法

```bash
pip install numpy opencv-python scikit-image matplotlib
```

```bash
# 仿真闭环，用 assets 里的照片
python main.py --mode sim

# 换自己的清晰图
python main.py --mode sim --input clear.png \
    --t-near 0.70 --t-far 0.10 --a-inf 0.86,0.88,0.92 --p-a 0.34 --noise 0.008

# 实测四角度图
python main.py --mode real --input I0.png I45.png I90.png I135.png

# 目录 / 4 通道 npy / 正交偏振对
python main.py --mode real --input ./dofp_frames
python main.py --mode real --input stack4.npy
python main.py --mode real --pair --input Imax.png Imin.png
```

仿真跑完会把 4 帧存到 `frames/`，可以直接回灌 `--mode real` 检查整条链路：

```bash
python main.py --mode real --input results/demo_sim/frames --ref results/demo_sim/ground_truth.png
```

主要参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--t0` | 0.08 | 透射率下限，浓雾/强噪声调到 0.12，雾薄可以 0.05 |
| `--p-mode` | auto | auto / search / manual |
| `--p-a-est` | – | 手动给 `p_A`，实测最稳 |
| `--a-inf-est` | – | 手动给 `A∞`，逗号分隔每通道 |
| `--filter` | hybrid | raw / median / guided / gaussian / hybrid |
| `--guided-radius` | 24 | 雾团尺度大就调大 |
| `--denoise` | bilateral | none / bilateral / nlm |
| `--bg-roi x,y,w,h` | – | 手动圈背景区，自动估计失败时保底 |

每个时间戳目录里会有 `report.txt`、`comparison.png`、`restored_J.png`、`airlight_A.png`、
`transmission_t.png`、`dolp.png`、`aop_rgb.png`，仿真模式额外有 `frames/` 和 `ground_truth.png`。

## 实测注意

1. 输入必须是**未去马赛克**的 DoFP 数据。相机 ISP 做过 RGB 插值或强降噪之后，偏振信息已经没了。
2. 4 个通道要同期曝光、对齐。分时旋转检偏器采集时场景不能动。
3. `p_A` 是最敏感的参数。`t = 1 − A/A∞` 是两个大数相减，`p_A` 差 10%，远景亮度就差一截：
   上面这组演示自动估计 0.307（真值 0.34），PSNR 26.9 dB；把 `--p-a-est 0.34` 传进去就是 38.2 dB。
   拿不准就手动给。
4. 背景法假设画面里存在无穷远区域（天空、远景）。室内、微距这类素材会低估 `A∞` 和 `p_A`，
   换 `--p-mode search` 或手动指定。
5. 目标本身有偏振时（玻璃、水面、塑料），`|S12|` 里混进了目标偏振分量，`A` 会被高估，
   表现为局部过暗。这是模型本身的限制。
6. `t₀` 越小远景恢复越彻底、噪声也越大。浓雾实测一般 0.1~0.2。
7. 仿真里 `t_far=0.10` 时画面最上沿会出现一条偏亮的边，这是 `1/t` 放大的必然结果，
   把 `t_far` 提到 0.15 以上或加 `--denoise nlm` 会好一些。

## 文件

```
stokes_utils.py    Stokes 解算、DoLP/AoP、伪彩色、中文路径 IO
pol_descatter.py   背景/A∞/p_A 估计、导向滤波、A(x)、复原、去噪
pol_simulator.py   透射率场、Malus 定律四帧合成、噪声、演示场景
metrics.py         PSNR / SSIM / EME / 熵 / Michelson
main.py            CLI
assets/            演示用清晰图（public domain）
```

参考：

- Schechner, Narasimhan, Nayar. *Polarization-based vision through haze.* Applied Optics, 2003.
- He, Sun, Tang. *Single Image Haze Removal Using Dark Channel Prior.* CVPR 2009.
- He, Sun, Tang. *Guided Image Filtering.* ECCV 2010.
