# 焊缝缺陷检测软件

## 运行环境

- Windows 10/11 64 位。
- 发布包已经包含 Python 运行环境、推理依赖和训练模型 `weld_seg_unetpp.pth`。
- 目标电脑无需安装 Python、PyTorch、CUDA 或其他开发工具。

## 启动

解压完整发布包，双击 `WeldDefectDemo.exe`。不要只复制 exe；程序旁边的 `_internal` 文件夹也是运行所必需的。

首次启动和模型载入可能需要十几秒。Windows SmartScreen 若提示未知发布者，可选择“更多信息”后运行；当前程序未使用商业代码签名证书。

## 使用

1. 选择 CT / X 射线图片。
2. 尺度数量默认是 3；需要第四尺度时，在检测前把“尺度数量”手动调为 4。
3. 运行缺陷检测，完成后可实时调整检测阈值和最小缺陷面积。
4. 在“缺陷叠加”页点击缺陷框后按 `Delete` 可删除该缺陷。
5. 在下方缺陷清单中右键某一行，也可以删除该缺陷。
6. 删除会同步更新叠加图、掩膜、统计和导出报告；重新运行检测会恢复模型的原始检测结果。

## 重新打包

项目目录中执行：

```powershell
.\build_weld_demo.ps1
```

构建结果位于 `dist\WeldDefectDemo`，压缩发布包位于 `release\WeldDefectDemo-Windows-x64.zip`。
