# 2027-01-02 每日学习包 ·《php-ml 分类器家族与模型选型自测》

**范围**：团队仓库 php-ml（qazdcc/php-ml，纯 PHP 机器学习库）中 `src/Phpml/Classification` 下真实存在的分类器，以及它们与 Pipeline、评估指标的衔接。所有类名、命名空间、构造参数、方法行为均按本仓库源码核对。

**题量 / 分值 / 建议用时**：8 题，满分 100 分，建议 20–25 分钟。

**形式**：全部纸面完成。当前环境没有安装 php 与 composer，本套题不要求安装环境、不要求运行代码，出现的 PHP 片段只用于阅读和判断。

**难度与取舍**：第 1–2 题是入门题，从零也能答；后面由易到难。**时间有限时，至少完成第 1–2 题即可。**

**说明**：本套题不预设你已掌握任何内容。下面的「前置回顾」只是名词速览，帮助你把今天的内容挂到已经出现过的东西上，不是今天的考点，也不会重复出题。

---

## 一、前置回顾（名词速览，今天不重复考）

| 已出现过的东西 | 一句话提醒 |
| --- | --- |
| php-ml 定位 | 纯 PHP 机器学习库，PSR-4 根命名空间 `Phpml\` 映射到 `src/Phpml`，`composer.json` 要求 `php: ^7.1`；`docs/` 是文档源码，`tests/` 里的测试可以直接当用法示例读 |
| 分类器统一接口 | 都实现 `Phpml\Classification\Classifier`，该接口本身不定义方法，只继承 `Phpml\Estimator`；实际入口是 `train(array $samples, array $targets)` 和 `predict(...)` |
| `predict()` 的两种用法 | 传单个样本 `[1, 2]` 返回单个标签；传样本数组 `[[1,2],[3,4]]` 返回标签数组（由 `Phpml\Helper\Predictable` 统一判断） |
| 数据与评估 | `CsvDataset`、`RandomSplit` / `StratifiedRandomSplit`（固定 seed）、`Accuracy`、`ConfusionMatrix`、`ClassificationReport` |
| 预处理与 Pipeline | `Normalizer`（`NORM_L1` / `NORM_L2` / `NORM_STD`）；`Pipeline` 训练时对每个 transformer 先 `fit` 再 `transform`，预测时只 `transform`；`ModelManager::saveToFile / restoreFromFile` |
| 两条原则 | 评估要留出集（不能拿训练集自评）；类别不平衡时不能只看 accuracy |

---

## 二、题目

### 第 1 题（12 分）单项选择

每题 3 分，只有一个正确选项。

**1.1** 仓库里决策树分类器的完整类名是：

- A. `Phpml\Classification\DecisionTree\DecisionTree`
- B. `Phpml\Classification\DecisionTree`
- C. `Phpml\Classification\Tree\DecisionTree`
- D. `Phpml\DecisionTree`

**1.2** 下列分类器中，`train()` 时如果 targets 里的类别个数不等于 2 就会直接抛异常的是：

- A. `KNearestNeighbors`
- B. `DecisionTree`
- C. `AdaBoost`
- D. `NaiveBayes`

**1.3** `RandomForest` 对基分类器的限制是：

- A. 任意实现 `Classifier` 的类都可以
- B. 只能是 `DecisionTree`
- C. 只能是 `DecisionStump`
- D. 只能是线性模型

**1.4** `new KNearestNeighbors()` 的默认参数是：

- A. k = 1，曼哈顿距离
- B. k = 3，欧氏距离
- C. k = 3，闵可夫斯基距离
- D. k = 5，欧氏距离

---

### 第 2 题（12 分）判断并说明理由

每题 3 分：判断对错 1 分，理由 2 分（只写「对/错」不写理由，最多得 1 分）。理由要落到「哪个类、什么行为」上。

**2.1** `NaiveBayes` 训练时，如果某一列出现非数值（例如 `'red'`），这一列会被当作离散（名义）列，按取值出现频率估计概率。

**2.2** `SVC` 与 `KNearestNeighbors` 都会在训练前自动把特征标准化。

**2.3** 对同一个 `KNearestNeighbors` 对象连续调用两次 `train()`，第二次会覆盖第一次的样本。

**2.4** `DecisionTree` 对连续特征会在每个唯一取值上尝试切分点，然后选基尼指数最小的那个。

---

### 第 3 题（14 分）计算：KNN 手算

训练集只有 2 个特征，量纲已经一致：

| 编号 | 特征 1 | 特征 2 | 标签 |
| --- | --- | --- | --- |
| A1 | 1 | 1 | a |
| A2 | 2 | 2 | a |
| A3 | 1 | 3 | a |
| B1 | 5 | 4 | b |
| B2 | 6 | 5 | b |

测试样本 x = (3.5, 3.5)，距离用欧氏距离（`KNearestNeighbors` 的默认距离度量）。

**3.1（5 分）** 写出 x 到 5 个训练样本的欧氏距离（保留 3 位小数），并按从小到大排序，注明每行的标签。

**3.2（3 分）** k = 3（默认值）时预测标签是什么？写出投票过程。

**3.3（2 分）** k = 1 时预测标签是什么？

**3.4（4 分）** 如果只把「特征 2」的单位从米改成厘米（数值整体放大 100 倍），KNN 的预测会受到什么影响？正确的处理办法是什么？

---

### 第 4 题（12 分）计算：决策树的基尼指数

数据集共 10 行，二分类，标签为 `Play`（5 行）与 `Dont`（5 行）。有两个候选特征，都是名义（字符串）列：

- **特征 X**：取值 `sunny` 的有 6 行（其中 `Play` 4 行、`Dont` 2 行）；其余 4 行（其中 `Play` 1 行、`Dont` 3 行）。
- **特征 Y**：取值 `high` 的有 5 行（其中 `Play` 3 行、`Dont` 2 行）；其余 5 行（其中 `Play` 2 行、`Dont` 3 行）。

已知仓库实现对名义列的做法：取该列**出现次数最多的取值**作为基准，把样本分成「等于该取值」和「不等于」两组，再按两组样本数加权计算基尼指数。两类的基尼指数为 `1 - p₁² - p₂²`。

**4.1（4 分）** 计算特征 X 的加权基尼指数（保留 4 位小数）。

**4.2（3 分）** 计算特征 Y 的加权基尼指数（保留 4 位小数）。

**4.3（2 分）** 按仓库实现，这次切分会先选哪个特征？依据是什么？

**4.4（3 分）** `new DecisionTree()` 的默认最大深度是多少？如果把最大深度设为 1，模型会发生什么变化？

---

### 第 5 题（14 分）读代码：同一份数据上的三种分类器 + Pipeline

下面四段代码都在同一份训练集上工作（`$samples` 为二维数组，`$targets` 为标签数组，`$testSamples` 为留出集）：

```php
use Phpml\Classification\SVC;
use Phpml\Classification\KNearestNeighbors;
use Phpml\Classification\Linear\LogisticRegression;
use Phpml\Pipeline;
use Phpml\Preprocessing\Normalizer;
use Phpml\SupportVectorMachine\Kernel;

// A
$svc = new SVC(Kernel::RBF, 1000, 3, 6);
$svc->train($samples, $targets);

// B
$knn = new KNearestNeighbors(3);
$knn->train($samples, $targets);

// C
$lr = new LogisticRegression();
$lr->train($samples, $targets);

// D
$pipeline = new Pipeline([new Normalizer()], new SVC(Kernel::RBF, 1000, 3, 6));
$pipeline->train($samples, $targets);
$predicted = $pipeline->predict($testSamples);
```

**5.1（3 分）** 四段代码里，哪几段在「本机没有可执行的 libsvm 二进制」的情况下一定跑不通？原因是什么？

**5.2（4 分）** B 段与 C 段对特征尺度的处理有什么不同？哪一段默认替你做了标准化？

**5.3（4 分）** D 段里 `Normalizer` 起什么作用？为什么 `predict()` 阶段也必须对新样本做同样的变换？

**5.4（3 分）** 如果把 C 段改成 `new LogisticRegression(500, false)`，行为会有什么变化？

---

### 第 6 题（12 分）计算：AdaBoost 的一轮迭代

二分类问题，共 5 个样本，初始权重每个都是 0.2（1/5）。第 1 轮选出的基分类器（默认是 `DecisionStump`）把其中 2 个样本分错了。

**6.1（2 分）** 这一轮的加权错误率 ε 是多少？

**6.2（4 分）** 按 α = ½·ln((1-ε)/ε) 计算基分类器的权重 α（保留 4 位小数）。

**6.3（4 分）** 按 w ← w·exp(∓α) 更新并归一化后，每个**错分样本**和每个**正确样本**的新权重分别是多少？（提示：e^α ≈ 1.2247，e^-α ≈ 0.8165）

**6.4（2 分）** 如果某一轮基分类器的 ε 正好等于 0.5，α 是多少？这个基分类器对最终投票还有影响吗？

---

### 第 7 题（14 分）情境选型

从下面这些仓库里真实存在的分类器中为每个场景挑一个，并写清理由和一条必须注意的点（可多选一个作为备选，但要说清取舍）：
`KNearestNeighbors`、`NaiveBayes`、`DecisionTree`、`SVC`、`LogisticRegression`、`RandomForest`、`AdaBoost`。

**7.1（5 分）** 场景一：5000 条工单文本，已经用 `TokenCountVectorizer` 变成 3000 维稀疏计数向量，任务是判断「是否紧急」。

**7.2（5 分）** 场景二：300 行设备巡检表，含 3 个类别列（区域、型号、班次）和 2 个数值列；质检同事需要看得懂「为什么这条被判为异常」。

**7.3（4 分）** 场景三：只有 60 条标注样本，二分类，两类的边界比较清楚，但两个特征量纲差异极大（温度 0–40，压力 0–100000）。

---

### 第 8 题（10 分）选型流程

在同一份 Iris 数据上比较 `KNearestNeighbors`、`DecisionTree`、`NaiveBayes` 三个分类器，请写出完整流程（5 步，每步 2 分），并指出一个最容易让这次比较**失效**的做法。

---
---

## 三、参考答案、逐题解析与评分要点

### 第 1 题（12 分）

**答案**：1.1 B；1.2 C；1.3 B；1.4 B。（每题 3 分，不倒扣）

**解析**

- 1.1 决策树分类器是 `src/Phpml/Classification/DecisionTree.php` 里的 `class DecisionTree implements Classifier`，命名空间 `Phpml\Classification`。`DecisionTree` 是**同名目录**（放 `DecisionTreeLeaf`），很容易被误读成 `...\DecisionTree\DecisionTree`，但目录里并没有这个类。
- 1.2 `src/Phpml/Classification/Ensemble/AdaBoost.php` 的 `train()` 开头就检查：`if (count($this->labels) != 2) { throw new Exception('AdaBoost is a binary classifier and can classify between two classes only'); }`。KNN、NaiveBayes、DecisionTree 都能直接处理多类；线性模型（`Perceptron` / `Adaline` / `LogisticRegression` / `DecisionStump`）通过 `OneVsRest` 扩展成多类。
- 1.3 `RandomForest::setClassifer()` 里写死了：`if ($classifier != DecisionTree::class) { throw new Exception('RandomForest can only use DecisionTree as base classifier'); }`。可以换基分类器的是它的父类 `Bagging`（默认 `DecisionTree::class`），不是 RandomForest。
- 1.4 `KNearestNeighbors::__construct(int $k = 3, ?Distance $distanceMetric = null)`，`$distanceMetric` 为 `null` 时 `new Euclidean()`。

**评分要点 / 常见误区**

- 给分点：每题只有 1 个正确选项，3 分。
- 常见误区：把 1.3 答成 A（记成 `Bagging` 的行为）；把 1.2 答成 `DecisionTree`（误以为树只能二分类）；把 1.4 的默认距离记成闵可夫斯基（`Minkowski` 是 `Phpml\Math\Distance` 里的可选度量，要显式传）。

---

### 第 2 题（12 分）

**2.1 对（1 分）。** `NaiveBayes::calculateStatistics()` 逐列判断：`if ($values !== array_filter($values, 'is_numeric'))` 时把 `dataType` 标成 `NOMINAL`，用 `array_count_values($values)` 统计次数再除以该类的样本数，得到 P(取值|类别)。（2 分）

**2.2 错（1 分）。** 自动标准化是**线性模型**（`Phpml\Classification\Linear\Perceptron`、`Adaline`、`LogisticRegression`）的特性：构造参数 `$normalizeInputs` 默认 `true`，内部 `new Normalizer(Normalizer::NORM_STD)`。`SVC` 只是把数据写成 libsvm 格式交给外部二进制，不做任何缩放；`KNearestNeighbors` 直接用 `Distance` 算原始数值的距离，也不缩放。（2 分）

**2.3 错（1 分）。** `KNearestNeighbors` 用了 `Phpml\Helper\Trainable`，其 `train()` 是 `array_merge($this->samples, $samples)` / `array_merge($this->targets, $targets)`，即**累积**：多次 `train()` 会保留旧样本。这一点和 `OneVsRest::train()`（`Perceptron`、`Adaline`、`LogisticRegression`、`DecisionStump` 使用）不同——那个 `train()` 会先 `reset()`，是覆盖式的。（2 分）

**2.4 错（1 分）。** `DecisionTree::preprocess()` 会先把连续列按**该列中位数**压成 `"<= 中位数"` / `"> 中位数"` 两个取值，所以每个连续特征只有**一个**候选切分点；名义列则只取「出现次数最多的取值」作为基准二分。也就是说，仓库实现并不会遍历所有唯一取值。（2 分）

**评分要点 / 常见误区**

- 给分点：判断 1 分 + 理由 2 分。理由里必须出现具体类名或具体行为（例如 `Trainable::train` 用 `array_merge`、`preprocess()` 用中位数），空泛的「因为算法是这样设计的」不给理由分。
- 常见误区：2.2 把「SVC 需要缩放」记成「SVC 会自动缩放」；2.3 把 `Trainable` 的累积行为和 `OneVsRest` 的覆盖行为混为一谈；2.4 用「CART 通常做法」回答，而题目问的是仓库实现。

---

### 第 3 题（14 分）

**3.1（5 分）** x = (3.5, 3.5)，欧氏距离 √((Δx₁)² + (Δx₂)²)：

| 排序 | 编号 | 计算式 | 距离 | 标签 |
| --- | --- | --- | --- | --- |
| 1 | B1 (5, 4) | √(1.5² + 0.5²) = √2.5 | 1.581 | b |
| 2 | A2 (2, 2) | √(1.5² + 1.5²) = √4.5 | 2.121 | a |
| 3 | A3 (1, 3) | √(2.5² + 0.5²) = √6.5 | 2.550 | a |
| 4 | B2 (6, 5) | √(2.5² + 1.5²) = √8.5 | 2.915 | b |
| 5 | A1 (1, 1) | √(2.5² + 2.5²) = √12.5 | 3.536 | a |

**3.2（3 分）** k = 3 取最近的 3 个：B1(b)、A2(a)、A3(a) → a 得 2 票、b 得 1 票 → **预测 a**。

**3.3（2 分）** k = 1 只取最近邻 B1 → **预测 b**。

**3.4（4 分）** 欧氏距离是各维差值平方和，量纲放大 100 倍后，特征 2 的差值平方会变成原来的 10000 倍，特征 1 的贡献被完全淹没，近邻实际上只由特征 2 决定，k 近邻的语义被破坏。正确做法：先做统一缩放，例如 `Normalizer(Normalizer::NORM_STD)`（标准化）或 `NORM_L2`，并且把这个变换放进 `Pipeline`，`fit` 只在训练集上做，预测时对测试样本做同样的 `transform`。

**评分要点 / 常见误区**

- 给分点：3.1 每个距离 0.6 分（列对距离即给分，顺序错扣 1 分，标签写错扣 1 分）；3.2 投票过程 2 分 + 结论 1 分；3.3 结论 2 分；3.4 说明「大尺度特征主导距离」2 分 + 「先缩放且只在训练集 fit」2 分。
- 常见误区：用曼哈顿距离算（默认是欧氏）；忘记开方直接比平方和（结论一般相同，但 3.1 要求写出距离值，写平方和要扣分）；k = 1 与 k = 3 结论不同时误以为「k 越小越准」——这里恰好说明小 k 对局部噪声更敏感。

---

### 第 4 题（12 分）

**4.1（4 分）** X 的基准取值是 `sunny`（6 > 4）。

- 「等于 sunny」组：n = 6，P(Play) = 4/6，P(Dont) = 2/6
  Gini = 1 − (4/6)² − (2/6)² = 1 − 16/36 − 4/36 = 16/36 ≈ 0.4444
- 「不等于 sunny」组：n = 4，P(Play) = 1/4，P(Dont) = 3/4
  Gini = 1 − 1/16 − 9/16 = 6/16 = 0.3750
- 加权：Gini(X) = (0.4444 × 6 + 0.3750 × 4) / 10 = (2.6667 + 1.5) / 10 = **0.4167**

**4.2（3 分）** Y 的两个取值各 5 行并列，取哪个作基准都不改变结果（两组样本数相同）。

- 两组都是 P(Play) = 3/5、P(Dont) = 2/5：Gini = 1 − 9/25 − 4/25 = 12/25 = 0.48
- 加权：Gini(Y) = (0.48 × 5 + 0.48 × 5) / 10 = **0.4800**

**4.3（2 分）** 选 **X**。仓库在 `getBestSplit()` 里保留基尼指数更小的切分（`if ($bestSplit === null || $bestGiniVal > $gini)`），0.4167 < 0.4800。

**4.4（3 分）** 默认最大深度是 **10**（`__construct(int $maxDepth = 10)`）。设为 1 时只能切一刀，两个子节点直接成为叶子，模型退化成单层树（相当于决策树桩的思路），偏差大、欠拟合；树越深越容易记住训练集的细节，过拟合风险越高。

**评分要点 / 常见误区**

- 给分点：4.1 两组基尼各 1 分 + 加权公式 1 分 + 结果 1 分（只给结果不给过程最多 2 分）；4.2 同上按 1 + 1 + 1；4.3 结论 1 分 + 依据 1 分；4.4 默认值 1 分 + 深度含义 2 分。
- 常见误区：把「加权平均」算成两组基尼的简单平均（0.4444 + 0.375 除以 2 = 0.4097，是典型错答）；忘记仓库只按「众数取值 vs 其余」二分，而去枚举 `sunny / rain / overcast` 的所有组合；把默认深度记成 5（测试里 `new DecisionTree(5)` 是**显式传参**，不是默认值）。

---

### 第 5 题（14 分）

**5.1（3 分）** **A 段和 D 段**跑不通。`SVC` 继承 `SupportVectorMachine`，`train()` 会把训练集写成文件，然后 `exec()` 调用 `bin/libsvm/svm-train`；`predict()` 再 `exec()` 调用 `svm-predict`。默认路径由 `realpath(__DIR__/../../..) . 'bin/libsvm/'` 推出，没有可执行二进制时训练阶段的输出为空、模型文件读不到，后续直接失败；可用 `setBinPath()` 指到别处（会用 `verifyBinPath()` 检查 `svm-train` / `svm-predict` / `svm-scale` 是否存在且可执行）。

**5.2（4 分）** C 段（`LogisticRegression`）默认 `$normalizeInputs = true`，内部创建 `Normalizer(Normalizer::NORM_STD)`，训练和预测时都自动按均值/标准差标准化；B 段（`KNearestNeighbors`）没有任何缩放逻辑，直接拿原始特征算距离。所以是 **C 段默认替你标准化了**。

**5.3（4 分）** `Normalizer` 是 transformer：`Pipeline::train()` 对每个 transformer 先 `fit($samples)` 再 `transform($samples)`，`Pipeline::predict()` 只调用 `transform()`。`fit` 阶段会从训练数据学到缩放参数（`NORM_STD` 学每列的均值与标准差，`NORM_L1`/`NORM_L2` 按行归一化），预测时必须用**同一套参数**处理新样本，否则模型看到的数值尺度和训练时不一致，预测会失真。`fit` 只用训练集，是为了避免把测试集的信息带进模型（数据泄漏）。

**5.4（3 分）** 第二个参数是 `$normalizeInputs`，传 `false` 后不再自动标准化，模型直接用原始特征做梯度下降/共轭梯度优化，量纲差异大时收敛慢、结果差；此时需要自己在 `Pipeline` 里加 `Normalizer`，自己负责缩放。

**评分要点 / 常见误区**

- 给分点：5.1 指出 A 与 D（2 分）+ 说明「exec 调用外部 libsvm 二进制」（1 分，只写「需要扩展」不给分——它不是 PHP 扩展，而是外部可执行文件）；5.2 对比 2 分 + 指出 C 段 2 分；5.3 说明 fit/transform 分工 2 分 + 说明训练与预测必须用同一套参数、且只在训练集 fit 2 分；5.4 指出 `normalizeInputs` 1 分 + 说明后果 2 分。
- 常见误区：把 libsvm 说成 PHP 扩展（仓库里是 `bin/libsvm/` 下的可执行文件）；以为 D 段加了 `Normalizer` 就能绕开 libsvm 依赖（不能，SVC 本身仍要外部二进制）；以为 `Pipeline::predict()` 会重新 `fit`。

---

### 第 6 题（12 分）

**6.1（2 分）** 初始权重都是 0.2，错分 2 个：ε = 0.2 × 2 = **0.4**（也等于 2/5）。

**6.2（4 分）** α = ½·ln((1 − 0.4)/0.4) = ½·ln(1.5) = ½ × 0.405465 ≈ **0.2027**。

**6.3（4 分）**
- 未归一化：正确样本 0.2 × e^(−0.2027) = 0.2 × 0.8165 = 0.16330；错分样本 0.2 × e^(+0.2027) = 0.2 × 1.2247 = 0.24494。
- 权重总和 Z = 3 × 0.16330 + 2 × 0.24494 = 0.48990 + 0.48989 ≈ 0.9798。
- 归一化后：每个**正确样本** 0.16330 / 0.9798 ≈ **0.1667（1/6）**；每个**错分样本** 0.24494 / 0.9798 = **0.25（1/4）**。
- 直观校验：错分样本的总权重从 0.4 升到 0.5，正确样本从 0.6 降到 0.5，总和仍为 1。
- 源码细节：仓库的 `updateWeights()` 除的是「更新前的权重总和」，所以内部权重之和不保证恰好等于 1；但 `evaluateClassifier()` 用 `wrong / total` 计算错误率，与权重整体缩放无关，因此比例关系与本题一致。

**6.4（2 分）** ε = 0.5 时 α = ½·ln(1) = **0**，该基分类器在加权投票里权重为 0，对最终结果**没有影响**（0.5 就是「不比随机猜更好」的门槛；α 随 ε 减小而增大，ε 越小这一轮的分类器话语权越大）。

**评分要点 / 常见误区**

- 给分点：6.1 结果 2 分；6.2 代入公式 2 分 + 数值 2 分（写成 0.4055 只给 1 分，那是 2α）；6.3 正确/错分两类各 2 分（只写「错分样本权重变大」不给分，题目要求数值）；6.4 α = 0 1 分 + 无影响 1 分。
- 常见误区：把 α 算成 ln((1−ε)/ε) 忘记乘 ½；以为错分样本权重会变成 1（未归一化）；把「错误率越低权重越大」错记成「错误率越高权重越大」。

---

### 第 7 题（14 分）

**7.1 场景一（5 分）：`NaiveBayes`。**
3000 维稀疏计数特征、样本量中等，朴素贝叶斯只要扫一遍统计每个类别的先验和每个特征的条件概率，训练和预测都很快，是文本分类的经典基线；高维稀疏下「特征独立」假设明显不成立，但它常常仍然能给出可用的排序。
必须注意的点：类别不平衡时先验 P(类别) 会主导判断（仓库是把先验和似然一起累加的），需要看 `ClassificationReport` 里少数类的召回，而不是只看 accuracy；出现训练时没见过的取值时，仓库会回退到 `EPSILON`（1e-10），不是标准的拉普拉斯平滑。

**7.2 场景二（5 分）：`DecisionTree`。**
能直接输出可读的 if-then 规则（`getHtml()`）和特征重要性（`getFeatureImportances()`），类别列和数值列混排也能处理（`getColumnTypes()` 自动判定列类型），正好满足「质检同事看得懂」的要求。
必须注意的点：用 `maxDepth` 控制复杂度（默认 10，300 行数据往往需要更小）；连续列只按中位数二分，边界粒度粗；树对训练数据的小扰动敏感，必要时用 `RandomForest`（基分类器只能是 `DecisionTree`）换稳定性和精度，代价是可解释性下降。

**7.3 场景三（4 分）：`SVC`（备选 `LogisticRegression`）。**
只有 60 条样本、边界清楚，SVM 在小样本、高维、边界清晰的问题上表现稳定；量纲差异极大时必须先 `Normalizer(NORM_STD)`，可以放进 `Pipeline`，并且注意本机需要 `bin/libsvm` 下的可执行 `svm-train` / `svm-predict`。
如果选 `LogisticRegression` 同样算对：它是线性模型、默认 `normalizeInputs = true` 会自动标准化，可解释性更好；但边界非线性时需要换核或换模型。

**评分要点 / 常见误区**

- 给分点：每个场景「选对模型 2–3 分 + 理由 1–2 分 + 必须注意的点 1–2 分」；选对但说不出理由最多得一半。
- 常见误区：7.1 选 `KNearestNeighbors`（3000 维稀疏向量的距离几乎没区分度，且惰性学习预测开销大）；7.2 选 `SVC` 却说不出可解释性来源；7.3 直接上 `SVC` 而不提缩放和 libsvm 依赖；用 `AdaBoost` 处理多类问题（它只支持二分类）。

---

### 第 8 题（10 分）

参考答案（每步 2 分，顺序合理即可）：

1. **先划分，再预处理**：用 `StratifiedRandomSplit`（固定 seed，保持类别比例）划分一次训练/测试集；`Normalizer` 等变换只在训练集 `fit`，或直接放进 `Pipeline`。
2. **三个模型共用同一份划分**，分别 `train($trainSamples, $trainTargets)`。
3. **只在测试集上 `predict()`**，得到三组预测标签（注意 `predict()` 传样本数组返回标签数组，顺序与输入一致）。
4. **多指标对比**：`Accuracy::score($testTargets, $predicted)` 看整体，`ClassificationReport` 看各类精确率/召回率/F1，`ConfusionMatrix` 看错分集中在哪两类之间。
5. **结合业务代价选型并保存**：选出综合最合适的模型，用 `ModelManager::saveToFile()` 保存，之后 `restoreFromFile()` 复用。

最容易让比较失效的做法（答出任意一个即可得该部分分）：

- 三个模型各自重新划分数据（种子不同、训练集不同），比较结果不可比；
- 用训练集预测来评估（乐观偏差，树模型尤其严重，可能接近 100%）；
- 先在全体数据上 `fit` 了 `Normalizer` 再划分（数据泄漏）；
- 在类别不平衡时只比 accuracy（多数类全猜中也能很高）。

**评分要点 / 常见误区**

- 给分点：5 步 × 2 分；「易失效做法」已包含在第 1、2、4 步的给分点里，单独再答一条不额外加分但可佐证。
- 常见误区：漏掉「只划分一次」；把 `Accuracy::score` 的参数写成 `(predicted, actual)`（本例结果数值相同，但语义错，且换成 `ClassificationReport` 之类就查不出来）；把保存模型写成 `serialize()`（仓库提供的是 `ModelManager`）。

---

## 四、评分要点汇总

| 题号 | 题型 | 核心知识点 | 分值 | 主要给分点 | 高频失分 |
| --- | --- | --- | --- | --- | --- |
| 1 | 单选 | 真实类名/命名空间、AdaBoost 二分类限制、RandomForest 基分类器、KNN 默认参数 | 12 | 每题 3 分，唯一正确项 | 把 `DecisionTree` 误记成 `...\DecisionTree\DecisionTree`；把 Bagging 的能力记到 RandomForest 上 |
| 2 | 判断 + 理由 | NaiveBayes 名义列、自动标准化只属于线性模型、`Trainable` 累积 vs `OneVsRest` 覆盖、树的中位数二分 | 12 | 判断 1 分 + 具体理由 2 分 | 理由空泛；用「CART 通用做法」代替仓库实现 |
| 3 | 计算 | 欧氏距离、k 的取值影响、量纲与缩放 | 14 | 距离表 5 分、k=3 投票 3 分、k=1 结论 2 分、缩放 4 分 | 用曼哈顿距离；漏开方；把「k 小更准」绝对化 |
| 4 | 计算 | 基尼指数、加权方式、众数二分、`maxDepth` | 12 | X 4 分、Y 3 分、选型 2 分、深度 3 分 | 两组基尼做简单平均；枚举所有取值当切分点；把测试里的 `new DecisionTree(5)` 当默认值 |
| 5 | 读代码 | libsvm 外部依赖、线性模型自动标准化、Pipeline 的 fit/transform 生命周期 | 14 | 4 小问 3/4/4/3 | 把 libsvm 说成 PHP 扩展；以为 Pipeline 预测时会重新 fit |
| 6 | 计算 | AdaBoost 的 ε、α、权重更新与归一化、α=0 的含义 | 12 | ε 2 分、α 4 分、权重 4 分、ε=0.5 2 分 | 忘乘 ½；只定性不定量；未归一化 |
| 7 | 情境简答 | 稀疏高维文本、可解释性、小样本 + 量纲差异 | 14 | 选型 + 理由 + 注意点分档给分 | 选对说不出理由；漏掉缩放/libsvm 依赖 |
| 8 | 流程简答 | 划分 → 训练 → 预测 → 多指标 → 选型与保存 | 10 | 5 步 × 2 分 | 多次重新划分；训练集自评；只看 accuracy |

**分数段参考**

- 85–100：已经能按「数据结构 + 约束条件」选型，并且清楚各分类器的真实 API 边界；可以进入下一层：用同一份数据做三模型横向对比实验设计。
- 70–84：概念基本清楚，失分多在手算精度或理由不够具体；建议把第 3、4、6 题重算一遍，只写公式不出数最容易丢分。
- 55–69：能认出类名和大致思想，但对「谁会自动标准化」「谁是二分类」「树怎么切」这类边界掌握不牢；建议对照 `src/Phpml/Classification` 逐个打开源码看 3 个类的 `train()` 与 `predictSample()`。
- 55 以下：不必焦虑，本套题不预设基础。先把第 1、2 题的每个选项回到源码里找到出处，再重做第 3 题的距离表。

**给后续练习的提示（基于本套题暴露的易错点，不是对你进度的判断）**：手算题（第 3、4、6 题）是区分「记住名词」和「真的会用」的分水岭；下一次练习会围绕「同一份数据上多模型对比 + 混淆矩阵读图」展开，与今天第 8 题的流程直接衔接。
