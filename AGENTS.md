# 训练开发 Agent 执行约定

先读 README.md 和 docs/training_handbook.md。按用户要求执行准备、复评或训练，不能因收到数据就自动开训。用户只需给出网盘文件位置、业务目标和实际质检意见。

## 准备

核对下列 SHA256。把两个 ZIP 的内容合并解压到仓库根目录，避免多套一层目录。校验已有文件，不覆盖不同版本。仅使用本地可信权重。不得提交任何图像、标注、生成的质检页、权重或人工决定。

```text
655c3e1d15c90a837fff3c6c2e452167479fc198759cdf61330eff1b40c121b6  data.zip
52ea6f9646784564f196e476897ed4f926c65d3139660c6155056f623f88892f  weights.zip
```
在 02_训练工程 下执行。已有 Python 3.10–3.12 可直接运行 `python train.py check` 校验并生成质检页。安装需要联网，只使用本项目环境。以下 GPU 步骤按需执行。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\源码\setup.ps1 -SkipWeights
$py = ".\源码\.venv\Scripts\python.exe"
& $py train.py check
& $py .\源码\tools.py doctor --require-cuda --check-pins
& $py .\源码\tools.py smoke --device 0
```

## 历史复评
仅 val，先核对 E4 整图。

```powershell
& $py train.py evaluate --model E4
```

## 新训练

先整理缺项、冲突和跨组风险交给开发人员。check 只检查文件与清单，不会推断人工结论。不得代填确认、自动跳过审核或使用历史授权。只用实际完成的开发质检 JSON 发布。新编号保持一致，拒绝覆盖。以下为本轮网盘数据示例。

```powershell
& $py train.py publish --audit .\质检结果.json --name v1
```

仅运行用户指定的组。第一行为主模型，第二行为可选对照。

```powershell
& $py train.py train --model E4 --name v1
& $py train.py train --model E3 --name v1
```

新批次先核对任务、业务导出、原图及历史划分，使用 tools.py 的 plan / convert 另建版本，不能套用本批质检结果和切片。

从 源码/work 下收集本次 provenance、实际配置、best 权重和对应验证指标。按手册分析变化，输出改进证据、代价、保留或回退建议和下一轮最值得验证的一个假设。无样例时明确缺失，不编造原因。测试集禁止调参。
