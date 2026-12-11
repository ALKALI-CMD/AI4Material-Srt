# 研究报告源码

本报告记录原子级模型归因、训练对照及物理验证的阶段性结果。实验数据采用各页标注的历史截止时间；重新编译不会更新实验进度。

## 编译

编译器为 **XeLaTeX**。在项目根目录运行：

```powershell
powershell -ExecutionPolicy Bypass -File report/research_report/build.ps1
```

脚本执行两次 XeLaTeX，解析交叉引用，再生成一份 `report/research_report/main.pdf`。辅助文件写入 `report/output/build/research_report/`。PDF 与源码统一保存在报告目录。

本机验证环境为 Windows、TeX Live 2024。中文使用系统 SimSun、SimHei、KaiTi、FangSong 字体，生成文件嵌入 TrueType 字体。其他系统需要安装这些字体或修改 `main.tex` 顶部配置；替换字体后应检查分页。

## 编辑

| 文件 | 内容 |
| --- | --- |
| `main.tex` | 主入口、字体、横竖页切换与补充图页 |
| `sections/main.tex` | 18 页正文、公式、TikZ 示意图与图注 |
| `sections/structure.tex` | 4 页结构差异与数值误差 |
| `sections/paths.tex` | 4 页积分路径与条件性误差界 |
| `assets.json` | 引用的图表、数据及 SHA-256 |

最后 4 页是原始实验矢量图页，图内文字和矩阵由绘图程序生成，不是 TeX 正文。所有图表共用 `report/output/figures/` 中的文件，避免源码目录再保存一套相同 PDF。修改图表文件后应重新核对资产清单。

## 导出源码包

在项目根目录运行 `python experimental/reporting/package_research_report.py`。它只打包本目录源码和 `assets.json` 指定的资源，写入 `dist/research_report_source.zip`；每次覆盖同名构建产物，不生成带时间戳的多份副本。导出包保留 `report/research_report/`、`report/output/figures/` 的相对结构，再运行构建脚本。
