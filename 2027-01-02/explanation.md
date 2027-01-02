# 《php-ml 分类器家族与模型选型自测》配套讲解

> 2027-01-02 每日学习包 · 知识讲解 · 共 8 题 / 100 分
> 配套自学材料：php-ml（`qazdcc/php-ml`）仓库的 `src/Phpml/Classification`、`src/Phpml/SupportVectorMachine`、`src/Phpml/Preprocessing`、`tests/Phpml/Classification`
> 阅读方式：零基础也能读。先看「勘误」和「地图」，再按需跳到对应题号的小节。

---

## 0. 先做三分钟勘误（以源码为准）

写讲解前我把仓库里相关源码和 docs 都过了一遍。有 4 处说法需要先校准，避免你把「记忆中的说法」当成「代码事实」：

**勘误 1：SVC 的 libsvm 二进制，仓库里其实是带的。**
`bin/libsvm/` 下已有 `svm-train`、`svm-predict`、`svm-scale`（还各带 `.exe` 和 `-osx` 版本），`SupportVectorMachine` 构造函数把 `binPath` 指向 `bin/libsvm/`、`varPath` 指向 `var/`。所以**不是**「仓库里没有这些文件」。

真正的硬依赖是三条，缺一条就报错或跑不通：

1. 进程能执行外部命令（`SupportVectorMachine::train()` 里用的是 `exec(escapeshellcmd($command))`，`predict()` 里同样 `exec`）；某些虚拟主机/容器把 `exec` 放进 `disable_functions` 就直接废掉。
2. `var/` 目录**可写**（训练集、模型、输出都先落地成临时文件，用完 `unlink`）。
3. 那个二进制能在当前系统上真正运行（架构、缺动态库、无执行权限都会失败）。

所以第 5.1 题要点的表述是「在没有可执行 libsvm 二进制时跑不通」——**这个「时」字很重要**，不要说成「php-ml 不带 libsvm」。

**勘误 2：`new Normalizer()` 的默认归一化不是标准化。**
`Normalizer::__construct(int $norm = self::NORM_L2)`——默认是 **L2 范数**（把每个样本向量缩成长度 1），把不同**样本**拉到同一量级，但**不会**把不同**特征**拉到同一量级。要做「减均值除标准差」的标准化，必须显式写 `new Normalizer(Normalizer::NORM_STD)`。这一点直接关系到第 3、5、7 题，别搞混。

**勘误 3：docs 里的分类器文档只有 3 篇。**
`docs/machine-learning/classification/` 只有 `svc.md`、`k-nearest-neighbors.md`、`naive-bayes.md`。DecisionTree、AdaBoost、RandomForest、Bagging **没有独立文档页**，它们的事实只能看源码和测试（`tests/Phpml/Classification/...`）。另外 `docs/.../normalization.md` 的示例还在用旧方法名 `preprocess()`，而现在的 `Transformer` 接口是 `fit(array $samples)` + `transform(array &$samples)`——照文档抄会报错，请以接口为准。

**勘误 4：`DecisionTree::preprocess()` 是 protected，你调不到。**
它是建树过程中**每个节点**对「该节点的样本子集」重新求中位数并二分，属于内部实现。你在外面只能通过 `train()` / `getHtml()` / `getFeatureImportances()` 观察结果。

其余要点（类名、默认参数、异常条件、权重公式）我都逐一核对过，与题目答案要点一致，下面正文里会标出出处。

---

## 1. 和昨天接上：一条流水线，五个角色

昨天我们讲过 `Normalizer`、`Pipeline` 生命周期、`StratifiedRandomSplit`、`ClassificationReport`、`ModelManager`。把它们摆成一条线，今天的新内容就是往中间那个空位上填东西：

```
数据 → 划分(StratifiedRandomSplit) → 预处理(Normalizer/Imputer, 只用训练集 fit)
     → 【分类器】← 今天的主角
     → 预测 → 评估(Accuracy / ConfusionMatrix / ClassificationReport) → 保存(ModelManager)
```

一句话记住各角色的边界：

| 角色 | 关心什么 | 今天的联动点 |
|---|---|---|
| 预处理 | 把特征尺度/缺失值整理成模型能吃的形状 | 谁「自己会缩放」、谁「不会」，是今天最大的坑 |
| 分类器 | 怎么学、怎么判 | 今天全部内容 |
| 评估 | 分数从哪来、可不可信 | 第 8 题「比较失效」全在这里 |
| 持久化 | 把训练好的对象存下来 | `Normalizer` 的统计量、`DecisionTree` 的树都要一起存 |

`Pipeline` 的生命周期只有两句话，今天会反复用到：

- `train()`：对每个 transformer 先 `fit($samples)` 再 `transform($samples)`，最后 `$estimator->train(...)`；
- `predict()`：对每个 transformer **只** `transform($samples)`（不再 fit），再 `$estimator->predict(...)`。

也就是说，**训练时学到的缩放参数会被预测复用**。这正是「训练/预测尺度必须一致」的机制保障。

---

## 2. 家族地图：php-ml 里有哪些分类器

先建立全景，再看个体。下表全部按源码核对（命名空间、默认值、依赖）：

| 类（完整名） | 核心思想 | 关键默认值 | 会自己缩放吗 | 外部依赖 | 可解释性 |
|---|---|---|---|---|---|
| `Phpml\Classification\KNearestNeighbors` | 看最近的 k 个邻居投票 | `k = 3`，欧氏距离 | ❌ 不会 | 无 | 中（可看邻居） |
| `Phpml\Classification\NaiveBayes` | 贝叶斯 + 特征独立假设 | 数值列用高斯，名义列用频率 | ❌ 不会 | 无 | 中（看概率大小） |
| `Phpml\Classification\DecisionTree` | 按基尼指数选最优二分，递归建树 | `maxDepth = 10` | ❌ 不会（自己按中位数二分） | 无 | ⭐ 最高（能出 HTML 规则） |
| `Phpml\Classification\Linear\Perceptron` | 线性打分 + 符号判定 | `normalizeInputs = true` | ✅ NORM_STD | 无 | 高（权重） |
| `Phpml\Classification\Linear\Adaline` | 线性 + 平方误差梯度下降 | `normalizeInputs = true` | ✅ NORM_STD | 无 | 高 |
| `Phpml\Classification\Linear\LogisticRegression` | 线性 + sigmoid + 对数似然 | `normalizeInputs = true`，`maxIterations = 500` | ✅ NORM_STD | 无 | 高 |
| `Phpml\Classification\SVC` | 最大间隔 + 核函数 | `Kernel::LINEAR`，`cost = 1.0` | ❌ 不会 | **libsvm 二进制 + exec + 可写 var/** | 低（除非线性核看权重） |
| `Phpml\Classification\Ensemble\AdaBoost` | 加权串行集成弱分类器 | `maxIterations = 50`，基分类器 `DecisionStump` | ❌ | 无 | 中低 |
| `Phpml\Classification\Ensemble\RandomForest` | Bagging + 随机选特征，投票 | 50 棵树，特征子集比例 `'log'` | ❌ | 无 | 中（有特征重要性） |
| `Phpml\Classification\MLPClassifier` | 多层感知机 | 见源码 | ❌ | 无 | 低 |

两个立刻能用上的观察：

1. **只有线性三家自带标准化**。其余全部默认「原样吃数据」。第 2.2 题的判断就靠这一条。
2. **只有 SVC 依赖外部程序**。第 5.1 题就靠这一条。

---

## 3. 逐个讲清：怎么学、怎么判、什么时候用

### 3.1 KNearestNeighbors：不学习，只记账（对应第 3 题）

**怎么学**：几乎不学。`KNearestNeighbors` 用的是 `Trainable` trait 的 `train()`，内容就一行 `array_merge`——把新样本**追加**到已有样本后面。它没有「覆盖」逻辑：

```php
// src/Phpml/Helper/Trainable.php
public function train(array $samples, array $targets): void
{
    $this->samples = array_merge($this->samples, $samples);
    $this->targets = array_merge($this->targets, $targets);
}
```

所以连续调用两次 `train()`，第二次的数据是**接在**第一次后面的，模型会拿两批样本一起做邻居查找。docs 里也明说了：「You can train the classifier using multiple data sets, predictions will be based on all the training data.」这正是第 2.3 题判「错」的依据。

**怎么判**：算待测点到所有训练样本的距离，取最近的 k 个，**多数投票**（源码里就是 `array_combine` 建计数表 + `arsort` 取第一个 key）。注意两点细节：

- **按距离加权？没有**。源码只数票数，近的和远的在投票时等权。
- **平票怎么办？** `arsort` 平票时保持原有顺序，而计数表的 key 顺序来自 `$this->targets` 里标签首次出现的顺序——也就是说平票结果取决于训练数据的标签排列，不是「更近的赢」。所以实务上**用奇数 k**。

默认参数（第 1.4 题）：

```php
public function __construct(int $k = 3, ?Distance $distanceMetric = null)
```

`k = 3`、`$distanceMetric = null` 时内部 `new Euclidean()`，即默认欧氏距离。想换距离就传实现 `Distance` 接口的对象，例如 `new Minkowski(4)`。

**第 3 题的手算全过程**（把它当成 KNN 的「身体记忆」练一遍）：

待测点 x = (3.5, 3.5)，欧氏距离 = √(Δ₁² + Δ₂²)：

| 样本 | 坐标 | 标签 | 距离计算 | 距离 |
|---|---|---|---|---|
| B1 | (5, 4) | b | √(1.5² + 0.5²) = √2.5 | **1.581** |
| A2 | (2, 2) | a | √(1.5² + 1.5²) = √4.5 | **2.121** |
| A3 | (1, 3) | a | √(2.5² + 0.5²) = √6.5 | **2.550** |
| B2 | (6, 5) | b | √(2.5² + 1.5²) = √8.5 | **2.915** |
| A1 | (1, 1) | a | √(2.5² + 2.5²) = √12.5 | **3.536** |

- k = 3 → 最近的三个是 B1(b)、A2(a)、A3(a) → **a**（2 票 a、1 票 b）
- k = 1 → 最近的是 B1 → **b**

同一个点，k 换一下结论就翻。这不是 bug，是 KNN 的固有特性：**k 是「平滑程度」旋钮**。k 太小 → 对噪声极敏感（高方差）；k 太大 → 把远处不相关的样本也拉进来（高偏差）。

**量纲问题（第 3 题下半）**：如果把特征 2 放大 100 倍，距离里 Δ₂² 会乘上 10000，特征 1 的贡献基本被淹没，欧氏距离退化成「只看特征 2」。KNN 没有任何自动缩放，所以**必须你自己先缩放**，例如 `new Normalizer(Normalizer::NORM_STD)`。并且：

- 统计量（均值、标准差）**只能在训练集上 fit**；
- 最好直接放进 `Pipeline`，让训练/预测的缩放自动一致：

```php
use Phpml\Classification\KNearestNeighbors;
use Phpml\Pipeline;
use Phpml\Preprocessing\Normalizer;

$pipeline = new Pipeline([new Normalizer(Normalizer::NORM_STD)], new KNearestNeighbors(5));
$pipeline->train($trainSamples, $trainLabels);
$predicted = $pipeline->predict($testSamples);
```

**什么时候用**：样本量小到中等、特征维度不高、决策边界形状不规则、你要一个「没有训练过程」的快速基线。**什么时候别用**：高维稀疏（3000 维文本，距离失去区分度）、样本量极大（每次预测都要扫全库）、需要解释「为什么是这个结论」。

---

### 3.2 NaiveBayes：用「概率乘积」投票（对应第 1、2.1、7.1 题）

**怎么学**：对每个类别，分别统计每个特征在该类别下的分布，存起来。

- **该列出现过非数值** → 判定为 `NOMINAL`（名义列），存「取值 → 频率」表。条件概率就是频率：P(取值 | 类别) = 该类别中这个取值出现的次数 / 该类别样本数。
- **该列全是数值** → 判定为连续列，存均值和标准差，用高斯密度算 P(取值 | 类别)。

**怎么判**：对每个类别算一个分数，取最大者。源码注释写的是 `P(label|features) = P(label) × P(feature0|label) × ...`，但实现上为了防下溢是**累加对数**的：

```php
$p = $this->p[$label];            // 先验 P(label)
for ($i = 0; $i < $this->featureCount; ++$i) {
    $p += $this->sampleProbability($sample, $i, $label);   // 连续列返回 log 密度
}
```

这里有个**实现细节要知道**：连续列返回的是对数密度（可能是负数），名义列返回的是原始概率（0~1）。两类列混着用时，这个「分数」**不能当概率解读**，只能用来比大小。答题时别说「它输出了概率 0.87」。

**三个必须记住的点**：

1. **未见过的名义取值会被重罚**。源码里 `EPSILON = 1e-10`：

   ```php
   if (!isset($this->discreteProb[$label][$feature][$value]) || ... == 0) {
       return self::EPSILON;
   }
   ```

   这不是拉普拉斯平滑（不是加一），而是「近乎零」。含义：测试集里出现训练集没见过的词/类别，该类的分数会被拉得极低。文本任务里这很常见，所以要保证词表覆盖，或接受这个偏差。

2. **类别不平衡时，先验会主导**。`$this->p[$label] = 该类别样本数 / 总样本数`。99:1 的数据里，多数类先验 0.99 会强烈偏向多数类。这时**只看 accuracy 会被骗**，要看召回率（`ClassificationReport::getRecall()`）——这就是第 7.1 题「注意类别不平衡看召回」的意思。

3. **训练也是累加**：`train()` 里同样是 `array_merge`，重复调用不会重置。

**什么时候用**：文本/高维稀疏（3000 维 TF-IDF 词向量）、样本量不算大、要极快、要一个「经典基线」。它是文本分类几十年来的默认第一枪。**什么时候别用**：特征强相关（比如「身高」和「体重」同时进模型，独立假设被破坏，概率会过度自信）、特征只有几十个且关系复杂（树模型更合适）。

---

### 3.3 DecisionTree：一次切一刀，看谁切得「纯」（对应第 1.1、2.4、4、7.2 题）

**类名先钉死（第 1.1 题）**：完整类名是 `Phpml\Classification\DecisionTree`（`src/Phpml/Classification/DecisionTree.php`）。同名的 `Classification/DecisionTree/` **目录**里只有 `DecisionTreeLeaf.php` 一个文件，那是「树节点」的类，不是分类器。所以 `new Phpml\Classification\DecisionTree\DecisionTree()` 是不存在的，写出来就是幻觉。

**怎么学**：递归地做同一件事——

1. 在当前这批样本里，对每个候选特征，试一次二分；
2. 用**基尼指数**给这次二分打分，分数越小越「纯」；
3. 挑分最低的特征做切分，样本分成两拨；
4. 对每一拨递归重复，直到「全同类 / 到达 `maxDepth` / 只剩一种标签」。

源码里的判停条件（`getSplitLeaf`）：

```php
if ($allSame || $depth >= $this->maxDepth || count($remainingTargets) === 1) {
    $split->isTerminal = 1;      // 变成叶子，叶子存多数类
}
```

**关键实现细节：连续特征只试一个切分点（第 2.4 题）**。`preprocess()` 把连续列的每个值按中位数压成两种字符串：

```php
$median = Mean::median($values);
$value = ($value <= $median) ? "<= $median" : "> $median";
```

也就是说，对连续列**没有**「扫所有阈值找最优」这一步，只有「≤中位数 / >中位数」两个取值，等价于**一个候选切分点**。而名义列则取**出现次数最多的取值**（众数）作为 `baseValue`，切成「等于众数 / 不等于众数」。

这两个设计合起来意味着：php-ml 的 `DecisionTree` 是**简化版**（相当于「中位数二分 + 基尼选择特征」）。它比 sklearn 的 CART 弱，但在小数据上够用，而且**快、好解释**。

顺带一个容易踩的类型判定坑（`isCategoricalColumn`）：如果某列里有**任何**浮点数 → 连续；如果全是数字、但**不同取值个数 ≤ 总行数的 20%** → 会被当成**名义列**（用「等于某值」切，而不是中位数二分）。所以整数编码的评分列（1~5 星）在 100 行数据里会被当成名义列处理。

**怎么判**：从根往下走，每层看一个特征、比一次，走到叶子返回叶子的多数类。

**基尼指数怎么手算（第 4 题）**：一个结点里标签的杂乱程度

$$\text{Gini} = 1 - \sum_k p_k^2$$

两类且各占一半 → 1 − 0.25 − 0.25 = **0.5**（最脏）；全同类 → **0**（最纯）。

切一刀之后把两边的基尼**按样本数加权平均**，这就是源码 `getGiniIndex()` 干的事（它返回的是 `Σ(组内基尼 × 组样本数) / 总样本数`）：

$$\text{Gini}_{\text{加权}} = \frac{n_1}{n}\text{Gini}_1 + \frac{n_2}{n}\text{Gini}_2$$

题面数据下的算法：

| 特征 | 怎么二分 | 左组 | 右组 | 加权基尼 |
|---|---|---|---|---|
| X | 众数 = sunny（6 行）→ 「是 sunny / 不是」 | 6 行，Gini ≈ 0.4444 | 4 行，Gini ≈ 0.3750 | (6×0.4444 + 4×0.3750)/10 ≈ **0.4167** |
| Y | 二分后 5 行 / 5 行 | 5 行，Gini = 0.48 | 5 行，Gini = 0.48 | (5×0.48 + 5×0.48)/10 = **0.4800** |

0.4167 < 0.4800 → **选 X**。（源码里 `$bestGiniVal` 从 1 开始、用 `>` 比较，所以是「取更小的基尼」，并列时保留先遇到的那个——不是随机。）

**`maxDepth` 的取舍（第 4 题下半）**：默认 `maxDepth = 10`。深度是从 0 数的，所以 `maxDepth = 1` 时只有根做一次切分、两个孩子当场变叶子——这就是**单层树（决策树桩）**，表达力极弱，属于**欠拟合**（训练集都分不开）。反过来 `maxDepth` 太大又容易**过拟合**（把训练集的噪声背下来）。调 `maxDepth` 是决策树最有效的第一个旋钮。

**可解释性怎么落地（第 7.2 题）**：

```php
use Phpml\Classification\DecisionTree;

$tree = new DecisionTree(4);
$tree->setColumnNames(['温度', '压力', '振动']);   // 要在 train 前设置，或设置后长度必须等于特征数
$tree->train($samples, $targets);

echo $tree->getHtml();                  // 直接出 HTML 规则表，一行行是 if/else
print_r($tree->getFeatureImportances()); // 各列重要性，已归一化、总和为 1，降序排列
```

`getHtml()` 输出的就是「列名 = 取值」「列名 <= 阈值」这种可读规则，每个内部结点还标了 Gini 值——巡检表、给业务方看、给审计看，这一招最直接。特征重要性用的是 MDI（平均不纯度下降），所以能回答「主要看哪几个指标」。

**什么时候用**：表格数据、需要规则/可解释、特征量纲差异大又懒得标准化（树只看大小顺序，不看绝对值）、有缺失以外的非线性关系。**什么时候别用**：高维稀疏文本（基尼在每个维度上都几乎没信息）、数据量很大又要高精度（单棵树方差大，换 `RandomForest`）。

---

### 3.4 线性三家：Perceptron / Adaline / LogisticRegression（对应第 1、2.2、5.2、5.4 题）

**共同点（怎么判）**：都是「权重 × 特征 + 偏置」得到一个分数，再按符号（或 sigmoid）判类别。决策边界是**直线/超平面**。所以它们都**不能**天然解决 XOR 这种非线性问题（多分类是靠 `OneVsRest` 拆成多个二分类）。

**差异（怎么学）**：

| 模型 | 学习规则 | 一句话 |
|---|---|---|
| `Perceptron` | 错分就调权重（感知机规则） | 最古老，只要线性可分就一定能收敛 |
| `Adaline` | 最小化**平方误差**的梯度下降 | 用连续输出算误差，比 Perceptron 稳 |
| `LogisticRegression` | 最小化**对数似然**（默认），输出 0~1 | 能给出「概率」感，实践最常用 |

`LogisticRegression` 默认参数（原文）：

```php
public function __construct(
    int $maxIterations = 500,
    bool $normalizeInputs = true,          // ← 第二个位置参数
    int $trainingType = self::CONJUGATE_GRAD_TRAINING,
    string $cost = 'log',
    string $penalty = 'L2'
)
```

所以第 5.4 题的 `new LogisticRegression(500, false)` 就是「500 次迭代 + **关掉**自动标准化」。`$normalizeInputs` 是**第二个位置参数**——这是读代码题的常见陷阱，别以为第二个参数是学习率。

**自动标准化到底做了什么（第 2.2、5.2 题）**：三家的构造函数里都有这个名字，实现是：

```php
// Perceptron::__construct
if ($normalizeInputs) {
    $this->normalizer = new Normalizer(Normalizer::NORM_STD);
}
```

注意——是 **`NORM_STD`（减均值除标准差）**，不是默认的 L2。训练时 `trainBinary()` 里对样本做 `transform()`（`Normalizer::transform()` 内部会先 `fit()`，而 `fit()` 有 `$fitted` 幂等保护，所以**只在第一次见到的训练数据上统计**），预测时 `checkNormalizedSample()` 复用同一套参数。因此线性三家的「自动标准化」是**训练集参数 + 预测复用**，逻辑是对的。

但 **SVC 和 KNN 没有这个开关**，它们原样吃数据。SVC 尤其敏感：间隔最大化对特征尺度极其敏感，不缩放的话「数值大的特征」几乎独占决定权。这就是第 2.2 题判「错」和第 5.2 题「C 自动、B 不缩放」的根据。

**什么时候用**：样本量中等、特征维度高（几千维稀疏也扛得住）、需要快、需要看权重解释方向（正负号 = 正负相关）。**什么时候别用**：明显非线性、特征要交互（比如「A 高且 B 低才异常」），这时上树或核方法。

---

### 3.5 SVC：借用外部程序的「最大间隔」（对应第 1、2.2、5.1、7.3 题）

**它其实不是纯 PHP**。`SVC extends SupportVectorMachine`，训练和预测都是拼命令行调 libsvm：

```php
$command = $this->buildTrainCommand($trainingSetFileName, $modelFileName);
exec(escapeshellcmd($command), $output);        // svm-train ...
// predict 时同样： sprintf('%ssvm-predict%s %s %s %s', ...) + exec
```

所以「SVC 是 PHP 扩展」「SVC 纯 PHP 实现」都是错的。它的真实约束见勘误 1：**exec 可用 + 二进制可执行 + `var/` 可写**。任何一条不满足，`train()` 就会因为「文件读不出来 / 模型为空」而崩，而且报错往往不直观（比如 `file_get_contents` 拿到空字符串）。所以生产环境用它之前，先做一次冒烟测试。

**核心思想**：在所有能分开两类的超平面里，挑「间隔最大」的那个；分不开时用 `cost`（C）控制「容忍多少错」。核函数把低维映射到高维：

| `Kernel` 常量 | 值 | 形状 | 适合 |
|---|---|---|---|
| `LINEAR` | 0 | 直线 | 高维稀疏、线性可分（默认） |
| `POLYNOMIAL` | 1 | 多项式 | 特征交互 |
| `RBF` | 2 | 径向基 | 通用首选，边界弯曲 |
| `SIGMOID` | 3 | tanh | 少见，类似神经网络 |

**必须配 `Normalizer(NORM_STD)`**（第 7.3 题）：SVC 不会自己缩放，而它的目标函数完全建立在「距离」上。做法：

```php
use Phpml\Classification\SVC;
use Phpml\Pipeline;
use Phpml\Preprocessing\Normalizer;
use Phpml\SupportVectorMachine\Kernel;

$pipeline = new Pipeline(
    [new Normalizer(Normalizer::NORM_STD)],   // 注意：不是 new Normalizer()（那是 L2）
    new SVC(Kernel::RBF, 1.0)
);
$pipeline->train($trainSamples, $trainLabels);
```

**什么时候用**：中小样本（几十到几千）、边界清晰但非线性、特征量纲差异巨大、没有别的调参预算。**什么时候别用**：超大数据（libsvm 训练是 O(n²)~O(n³)）、不能 exec 的环境、需要输出可靠概率（`probabilityEstimates` 默认 false）、需要解释。

---

### 3.6 AdaBoost：把「很弱的判断」加权串起来（对应第 1.2、6 题）

**只能二分类（第 1.2 题）**，源码第一段就拦：

```php
$this->labels = array_keys(array_count_values($targets));
if (count($this->labels) != 2) {
    throw new Exception('AdaBoost is a binary classifier and can classify between two classes only');
}
```

抛的是 `\Exception`，在 `train()` 里，不是在构造函数里。所以三分类数据（比如 Iris）直接喂给 `AdaBoost` 会在训练时炸——这是最容易在考场上写错的一条。

**怎么学（一轮的四个动作）**：

1. 每个样本给一个权重，初始全相等（`1/n`）；
2. 在当前权重下找「加权错误率最低」的弱分类器（默认基分类器 `DecisionStump`，即决策树桩 = 只看一列切一刀）；
3. 用错误率算这个弱分类器的「话语权」α；
4. 提高**分错样本**的权重、降低分对样本的权重，回到第 2 步。

**怎么判**：所有弱分类器投票，票的权重是 α，加权和 > 0 判为正类（源码 `predictSample` 里 `$sum += $h * $alpha`，`$h ∈ {-1, +1}`）。

**第 6 题一轮手算**：5 个样本，初重各 0.2；某个弱分类器错 2 个：

- 加权错误率 ε = 2 × 0.2 / (5 × 0.2) = **0.4**（源码 `evaluateClassifier()`：`$wrong / array_sum($this->weights)`，即「错分权重和 / 总权重」，所以权重没归一化也不影响 ε）
- 话语权 α = ½ · ln((1−ε)/ε) = ½ · ln(1.5) ≈ **0.2027**
- 更新权重：分对的乘 `e^(−α)` = 0.8167 → 0.2 × 0.8167 ≈ **0.1633**；分错的乘 `e^(+α)` = 1.2247 → 0.2 × 1.2247 ≈ **0.2450**
- 归一化（除以 0.1633×3 + 0.2450×2 ≈ 0.9799）：分对 ≈ **1/6**，分错 = **1/4**
- 错分样本的**总权重**从 0.4 变成 0.5（2 × 1/4）——「更受关注」了

关于源码的精度细节（可以放心按上面的整数结果答）：`updateWeights()` 里的除法用的是**更新前的权重总和**（`$sumOfWeights = array_sum($this->weights)`），所以严格说算出来的是相对权重（总和 ≈ 0.98 而不是正好 1）。这没关系，因为下一轮的 `evaluateClassifier()` 会再除以当前总权重，ε 仍然正确。

**ε = 0.5 时 α = 0**：½·ln(0.5/0.5) = 0，这个弱分类器**对投票完全无影响**（权重乘 `e^0 = 1`，样本权重也不变）。源码**没有提前停止**的逻辑：仍然会把它放进 `$this->classifiers[]`，也仍然会跑满 `maxIterations` 轮。这是实现层面的一个「浪费但无害」的细节，考判断题时别答成「会停止」。

**什么时候用**：二分类、样本量不大、基分类器很弱但你想凑出强分类器。**什么时候别用**：多分类（直接不支持）、标签噪声大（AdaBoost 会死盯错分样本，噪声会被越放越大）。

---

### 3.7 RandomForest / Bagging：多棵树投票（对应第 1.3 题）

**Bagging 的思路**：有放回抽样出若干份训练子集，每份训一个基分类器，预测时**多数投票**（源码 `predictSample` 里 `array_count_values` + `arsort`）。

**RandomForest = Bagging + 每次分裂只随机看一部分特征**。默认 50 棵树，特征子集比例默认 `'log'`（即 `log₂(特征数) + 1`），也支持 `'sqrt'` 或 0.1~1.0 的浮点比例。

**基分类器锁死（第 1.3 题）**：

```php
public function setClassifer(string $classifier, array $classifierOptions = [])
{
    if ($classifier != DecisionTree::class) {
        throw new Exception('RandomForest can only use DecisionTree as base classifier');
    }
    return parent::setClassifer($classifier, $classifierOptions);
}
```

只接受 `Phpml\Classification\DecisionTree::class`，其它一律抛异常。（顺带：方法名拼写就是 `setClassifer`，少一个 s，这是源码里的既有拼写，写代码时别「纠正」它。）

**什么时候用**：单棵树过拟合/不稳定、想要更高的准确率、同时还想保留「特征重要性」（`RandomForest::getFeatureImportances()` 是所有树重要性的平均并归一化）。**代价**：训练时间和内存按树的数量线性增长，可解释性从「一棵树能画出来」降成「一堆树投票」。

---

## 4. 易错点清单（对照题号速查）

| # | 易错说法 | 正确事实 | 出处 |
|---|---|---|---|
| 1 | 类名是 `Classification\DecisionTree\DecisionTree` | 是 `Classification\DecisionTree`；同名目录里只有 `DecisionTreeLeaf` | `DecisionTree.php` / `DecisionTree/DecisionTreeLeaf.php` |
| 2 | AdaBoost 可以多分类 | `count($labels) != 2` 就在 `train()` 抛异常 | `Ensemble/AdaBoost.php` |
| 3 | RandomForest 可以换任意基分类器 | 只能 `DecisionTree`，否则抛异常 | `Ensemble/RandomForest.php` |
| 4 | KNN 默认 k=5 / 默认曼哈顿距离 | `k = 3`，默认 `Euclidean` | `KNearestNeighbors.php` |
| 5 | 所有分类器都会自动标准化 | 只有线性三家（`normalizeInputs = true` → `NORM_STD`）；SVC/KNN/树/贝叶斯都不会 | `Linear/Perceptron.php` 等 |
| 6 | `train()` 会重置模型 | `Trainable` 用 `array_merge` **累加**，重复 train 是新旧样本一起 | `Helper/Trainable.php` |
| 7 | 决策树会扫所有阈值找最优切分 | 连续列按**中位数**二分，只有一个候选切分点；名义列按**众数**二分 | `DecisionTree::preprocess()` |
| 8 | `new Normalizer()` 就是标准化 | 默认是 **L2**；要标准化必须 `NORM_STD` | `Preprocessing/Normalizer.php` |
| 9 | SVC 是纯 PHP / 无需外部依赖 | `exec()` 调 `bin/libsvm/svm-train`、`svm-predict`，还需 `var/` 可写 | `SupportVectorMachine.php` |
| 10 | AdaBoost 遇到 ε=0.5 会停止 | α=0 但分类器仍入列，循环跑满 `maxIterations` | `Ensemble/AdaBoost.php` |
| 11 | 基尼是「两组各算各的」 | 必须按样本数**加权平均**：`(n₁·G₁ + n₂·G₂)/n` | `DecisionTree::getGiniIndex()` |
| 12 | 树模型的「切分点」是任意阈值 | 结果是 `<= 中位数` / `> 中位数` 这种二值字符串，可解释但粗糙 | `DecisionTreeLeaf::evaluate()` |

---

## 5. 读代码题怎么破（第 5 题）

四个片段其实各有一个「指纹」，认出来就赢一半：

| 片段 | 指纹 | 结论 |
|---|---|---|
| A | `new SVC(Kernel::RBF, 1000)` | SVC（核方法 + 外部 libsvm） |
| B | `new KNearestNeighbors(5)` | KNN（k=5，预测时才干活） |
| C | `new LogisticRegression()`（无参） | 逻辑回归，**默认自动 NORM_STD** |
| D | `new Pipeline([new Normalizer(NORM_STD)], new SVC(...))` | SVC **外面套了标准化** |

**5.1 谁会跑不通？** A 和 D。因为 `Pipeline` 只是把预处理和估计器串起来，它**不改变** SVC 依赖外部二进制的本质：训练时照样 `exec(svm-train)`。所以 D 修好了「尺度」，**没修好**「依赖」。当环境里 libsvm 二进制无法执行（或 `exec` 被禁、`var/` 不可写）时，A、D 都在 `train()` 阶段失败，而 B、C 是纯 PHP，照常跑完。

注意题干的条件句：「**在没有可执行 libsvm 二进制时**跑不通」——不是无条件跑不通。如果你在能跑 SVC 的机器上，A、D 都是好代码，D 甚至比 A 更正确。

**5.2 谁自动缩放？** C 自动（`normalizeInputs = true` 是默认值），B 不缩放。这一条和第 3 题「特征 2 放大 100 倍」是同一个知识点：KNN 必须自己缩放。

**5.3 `Normalizer` 在 `Pipeline` 里发生了什么？** 训练时 `fit` + `transform`，预测时**只** `transform`，且必须复用训练集学到的均值/标准差。原因：

- 如果预测时用测试集自己的统计量，训练和预测就在**两个不同的坐标系**里，权重/距离全部失配；
- 如果划分前在全量数据上 `fit`，测试集的均值方差信息就「泄漏」进训练，分数会虚高。

顺带一个有用的源码事实：`Normalizer::transform()` 内部会先调 `fit()`，而 `fit()` 有 `if ($this->fitted) return;` 的幂等保护。所以手动使用同一个 `Normalizer` 对象时，`fit($train)` 之后再 `transform($test)` 是**安全**的（不会用测试集统计量覆盖）；危险的是**另 new 一个** `Normalizer` 去处理测试集。

**5.4 `new LogisticRegression(500, false)` 什么意思？** 第二个位置参数是 `$normalizeInputs`，传 `false` = **关掉自动标准化**。这时你必须自己在 `Pipeline` 里补 `Normalizer(NORM_STD)`，否则量纲差异会直接毁掉梯度下降的收敛（学习率是按标准化后的尺度设的 0.001）。

```php
$pipeline = new Pipeline(
    [new Normalizer(Normalizer::NORM_STD)],
    new LogisticRegression(500, false)     // 关掉内部标准化，改由 Pipeline 统一做
);
```

---

## 6. 判断说明题怎么答（第 2 题）

「判断并说明理由」的评分点几乎总在**理由里的那个机制名词**上。模板：

> 判断：____。理由：源码里 ____ 在 ____ 处（哪个方法/哪个默认值）做了 ____，所以 ____；这与题干「____」不符/一致。

举例（第 2.4 题的标准答法）：

> 判断：错。理由：`DecisionTree::preprocess()` 对连续列用 `Mean::median()` 求中位数，把值压成 `<= 中位数` / `> 中位数` 两类，因此每个连续列只有**一个**候选切分点；名义列则取出现次数最多的取值做二分。题干说「会遍历所有可能切分点」，与源码不符。

记住三个「机制词」就够覆盖今天的判断题：**中位数二分**、**众数二分**、**权重加权（样本数 / 错误率）**。

---

## 7. 情境选型：先问四句话（第 7 题）

拿到一个场景，按顺序问自己：

1. **数据长什么样？** 维度高、稀疏、以词为主 → 贝叶斯；表格数值、维度中等 → 树/线性；小样本 + 边界弯 → SVC。
2. **要不要解释？** 要规则 → `DecisionTree`；要方向（正负相关）→ 线性；只要分数 → 随意。
3. **量纲差多少？** 差得多就必须缩放；不想手动缩放就选「自带标准化」的线性模型。
4. **环境允许什么？** 不能 `exec` → 直接排除 SVC。

对应三小问：

**7.1 3000 维稀疏文本 → `NaiveBayes`**
理由：维度极高、特征稀疏、样本量通常不大，贝叶斯的「频率表」在稀疏下依然稳定，训练是 O(n·d) 一趟过，且是文本分类的经典基线。两个提醒：①类别不平衡时看**召回率**而不是 accuracy（`getRecall()`）；②未见过的词命中 `EPSILON = 1e-10`，不是拉普拉斯平滑，所以词表覆盖要留意。

**7.2 需要可解释的巡检表 → `DecisionTree`**
用 `getHtml()` 直接产出「列名 + 阈值 + Gini」的规则表，用 `getFeatureImportances()` 给出各指标重要性排序。调 `maxDepth`（默认 10）控制复杂度：太浅欠拟合、太深过拟合。如果单棵树抖动太大，换 `RandomForest`（还能拿平均特征重要性），代价是「一棵树能画出来」变成「一堆树投票」。

**7.3 60 条小样本、边界清楚、量纲差异巨大 → `SVC` 或 `LogisticRegression`，两个都对**
判分点在于**你有没有说出前提**：

- 选 `SVC`：必须**先** `Normalizer(NORM_STD)`（可放 `Pipeline`），并且**准备 libsvm 二进制 + exec 权限 + 可写 `var/`**；
- 选 `LogisticRegression`：默认就自动标准化，可解释、无外部依赖，但边界只能是线性的；
- 60 条样本下，两者都容易过拟合，`DecisionTree` 单独用风险更大（会被少数样本带偏）。

---

## 8. 多模型对比的正确姿势（第 8 题）

同一份 Iris 上比较 `KNN`、`DecisionTree`、`NaiveBayes`，五步：

```php
use Phpml\Classification\DecisionTree;
use Phpml\Classification\KNearestNeighbors;
use Phpml\Classification\NaiveBayes;
use Phpml\CrossValidation\StratifiedRandomSplit;
use Phpml\Dataset\Demo\IrisDataset;
use Phpml\Metric\Accuracy;
use Phpml\Metric\ClassificationReport;

$dataset = new IrisDataset();

// ① 只划分一次（分层，保证每类比例一致）；seed 固定，结果可复现
$split = new StratifiedRandomSplit($dataset, 0.3, 42);
$trainSamples = $split->getTrainSamples();
$trainLabels  = $split->getTrainLabels();
$testSamples  = $split->getTestSamples();
$testLabels   = $split->getTestLabels();

// ② 在同一个划分上，训练每个模型（如有预处理，也在 Pipeline 里对训练集 fit）
$models = [
    'KNN(k=3)'      => new KNearestNeighbors(3),
    'DecisionTree'  => new DecisionTree(4),
    'NaiveBayes'    => new NaiveBayes(),
];

$results = [];
foreach ($models as $name => $model) {
    $model->train($trainSamples, $trainLabels);

    // ③ 在测试集上预测（不是训练集！）
    $predicted = $model->predict($testSamples);

    // ④ 多指标一起看
    $report = new ClassificationReport($testLabels, $predicted);
    $results[$name] = [
        'accuracy' => Accuracy::score($testLabels, $predicted),
        'macro_f1' => $report->getAverage()['f1score'],
        'recall'   => $report->getRecall(),
    ];
}

// ⑤ 选型 + 保存（ModelManager 昨天讲过）
```

**最容易让这个比较失效的四种做法**（题目问的就是这个）：

| 失效做法 | 为什么错 | 正确做法 |
|---|---|---|
| 每个模型各自重新划分一次 | 测试集不同，分数不可比（差异可能全来自数据难易，而不是模型） | **划分一次，所有人共用**同一份 train/test |
| 用训练集预测来自评 | 训练集分数是「背题得分」，树模型尤其虚高 | 只用 test 集算分 |
| 划分前在全量数据上 `fit` 预处理 | 测试集的均值/方差泄漏进训练 → 分数虚高（数据泄漏） | 预处理放进 `Pipeline`，`fit` 只碰 train |
| 只看 `accuracy` | 类别不平衡时 accuracy 会骗人（全猜多数类也很高） | 同时看 precision/recall/F1（`ClassificationReport`），必要时看混淆矩阵 |

补充两条实务建议：①比较时**只改一个变量**（其余超参固定），否则说不清差异来自哪；②Iris 只有 150 条、3 类均衡，分数本来就容易都到 0.93+，此时「谁更快、谁更好解释、谁更省依赖」比小数点后第二位更有决策价值。

---

## 9. 三个口头自检（不用写下来，心里过一遍）

1. 有人跟你说「php-ml 的 SVC 是纯 PHP 写的，装上就能跑」——你怎么用两句话纠正？
2. 你的 KNN 在文本数据上准确率只有 0.4，而逻辑回归有 0.85，最可能漏掉了哪一步？（提示：`new Normalizer()` 和 `new Normalizer(NORM_STD)` 的差别）
3. 把一个连续特征喂给 `DecisionTree`，它内部实际看到的是几个取值？这对「可解释性」和「精度」分别意味着什么？

---

## 10. 今天的小结

**六个要点**

1. **家族地图**：KNN（记账投票）、NaiveBayes（概率乘积）、DecisionTree（基尼切分）、线性三家（打分判符号）、SVC（最大间隔 + 外部程序）、AdaBoost/RandomForest（集成）。选型先看「数据形状 + 可解释性 + 量纲 + 环境」。
2. **类名与默认值要精确**：`Phpml\Classification\DecisionTree`（目录里只有 `DecisionTreeLeaf`）、KNN `k=3` + 欧氏、树 `maxDepth=10`、逻辑回归 `(maxIterations=500, normalizeInputs=true)`。
3. **只有线性三家自带 `NORM_STD`**；KNN、SVC、树、贝叶斯都要你自己在 `Pipeline` 里加 `Normalizer(Normalizer::NORM_STD)`（注意默认构造是 L2，不是标准化）。
4. **树的连续列只有中位数一个切分点**，名义列按众数二分；基尼要**按样本数加权**（0.4167 vs 0.4800 → 选 X）；`maxDepth=1` 是单层树，欠拟合。
5. **AdaBoost 只吃二分类**（否则 `train()` 抛异常）、α = ½·ln((1−ε)/ε)、ε=0.5 时 α=0 但代码不停止；**RandomForest 只能用 `DecisionTree`**；`train()` 在多数模型里是**累加**不是重置。
6. **SVC 的硬依赖是「exec + 可执行二进制 + 可写 var/」**，`Pipeline` 里的 `Normalizer` 修尺度、修不了依赖。

**一句话记忆**

> 贝叶斯看频率、KNN 看邻居、树看基尼、线性看权重、SVC 看间隔且要外挂二进制；**量纲不统一，除了线性三家和树，谁都别想跑好**；**比较模型只许划分一次、只在测试集算分**。

---

## 11. 做完这套题之后

### 按分数段

| 分数 | 说明 | 下一步建议 |
|---|---|---|
| **≥ 90** | 类名、默认值、公式都稳了 | 直接进下一主题（多模型对比 + 混淆矩阵读图）；顺手把第 8 题的流程代码在 Iris 上真跑一遍，验证分数是否和手算预期一致 |
| **75–89** | 概念清楚，个别细节（默认参数 / α 与权重的手算 / 基尼加权）掉分 | 重做错题 + 把「易错点清单」的 12 条逐条用自己的话复述一遍；重点补手算题，因为手算暴露的是理解不是记忆 |
| **60–74** | 知道各模型干什么，但 API 细节和「谁缩放」这类机制不稳 | 先把第 2、3、5 题重做；然后打开 `src/Phpml/Classification/` 对照本文读一遍源码（尤其 `Trainable`、`Normalizer`、`DecisionTree::preprocess`），把「文档说的」和「代码做的」对齐 |
| **< 60** | 概念还没落地 | 不要急着背参数，先只回答三个问题：每个模型「怎么学、怎么判、什么时候用」；建议从 KNN 和 DecisionTree 这两个「不靠数学」的开始，手工算一遍第 3、4 题 |

### 按错题类型

- **错在选择题（1.x）**：属于「事实记忆」，把第 4 节那张表抄一遍，每个事实旁边写上文件路径——记忆有出处才不容易串。
- **错在判断题理由（2.x）**：说明机制没打通。用「机制词」重写：中位数二分、众数二分、权重加权、`array_merge` 累加、`NORM_STD` 只在线性三家。
- **错在手算（3、4、6）**：不是数学问题，是**步骤没定型**。把三套手算各重做一遍，只写四行：距离/基尼/权重的公式 → 代入 → 中间值 → 结论。
- **错在读代码（5）**：练「指纹识别」——看到 `exec`、`Kernel::`、`k=`、`Normalizer(NORM_*`、`Pipeline(` 分别能立刻说出后果。
- **错在选型（7、8）**：说明你在「凭印象选模型」。用第 7 节的四问法，每题都写出「我为什么排除另外两个」，这比选对更有价值。

### 下一主题预告

**「同一份数据上的多模型对比与混淆矩阵读图」**：把今天第 8 题的流程做成可复用的对照实验，学会看 `ConfusionMatrix::compute()` 的矩阵结构（行=真实、列=预测），从「哪两类互相混淆」反推「该加什么特征、该换什么模型」，并用 `ClassificationReport` 的逐类 precision/recall 解释「为什么 accuracy 一样但业务效果差很多」。
