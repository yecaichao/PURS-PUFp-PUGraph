# 程序包架构

## 0.1.1 的基元识别与追溯

当前运行路径由 `purs.core.units.decompose` 实现。原始括号配对保留在 `structure_identity.py`，区间判断和端链判据在 `units.py` 逐项处理。历史文本辅助函数与 `pu_mpnn/legacy/` 仅供查阅旧工作流。

`sample_manifest.csv` 的 `canonical_smiles` 重新读入后即为原子索引基准。`layout_smiles` 用于复查原来的字符区间。`bracket_intervals` 是从零开始的闭区间。`units` 和 `atom_groups` 逐个对应。`key_to_parent` 与每条 PU SMILES 的解析原子顺序一致，null 表示补位碳。`cuts` 每条记录依次为两个 PU 下标及各自连接的母体原子下标。`cut_rules` 给出边界判据，`cut_bonds` 另外记录母体键方向、键级和立体参照原子。所有下标从零开始。

重新训练时需冻结训练词表，旧版词表和图权重不兼容。迁移说明和核验结果见[更新记录](../CHANGELOG.md)。

## 总体结构

`polymer SMILES -> PURS core -> PUFp / PUGraph -> downstream tasks`

整合包共用以下组件。

- 一个共享核心
- 两条下游分支
- 一个统一命令入口
- 一个 OPECM 样例入口

## 分层说明

### 1. `purs.cli`

命令行入口提供以下子命令。

- `purs recognize`
- `purs classify`
- `purs fingerprint`
- `purs ml rf|krr|svm`
- `purs graph build`
- `purs graph train`

### 2. `purs.core`

共享核心层完成以下操作。

- 输入列识别
- `SMILES` 清洗
- polymer-unit 识别
- 标准输出文件生成

### 3. `purs.fingerprint`

`PUFp` 主线，负责从共享核心结果生成指纹与相关表格。

### 4. `purs.ml`

机器学习层支持以下任务。

- 回归
- 分类
- `PUFp` 与主表标量特征融合

### 5. `purs.graph`

图工作流支持以下任务。

- graph 输入构建
- graph 配置生成
- `PU-gn-exp` 与 `PU-MPNN` 的统一包装入口

### 6. `purs.data`

数据任务层，负责生成标准样例表的任务标签。

## 入口

标准样例位于以下目录。

- `examples/opecm_standard_demo/`

样例从以下文件读取输入。

- `data/testing/opecm_paper54_tasks.csv`

各模块共用这张表。

- `PURS`
- `PUFp`
- 分类演示
- 图输入准备
