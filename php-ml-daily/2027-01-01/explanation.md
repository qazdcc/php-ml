# 2027-01-01 知识讲解：php-ml 预处理与 Pipeline 自测

今天练的这 8 道题，是把上一阶段"能跑通的最小流程"升级成"可复用、可复现、可保存"的流程：先弄清预处理到底在对哪个方向做缩放，再用 Pipeline 把预处理和模型绑成一个整体，然后用分层划分保证评估可信，用分类报告和准确率把结果量化，最后把整个 Pipeline 存成文件、下次直接加载使用。这条链路走通一次，你以后做任何数据集都只是换数据和换模型。

---

## 第 1 题：Normalizer 的三种模式与默认值

**是什么**
Normalizer 是 php-ml 里的"归一化器"，作用是把样本里的数字按比例缩放，让每个样本的"总长度"变成一个固定值（通常是 1）。它有三个常量可选：

- `Normalizer::NORM_L1 = 1`：按绝对值之和缩放；
- `Normalizer::NORM_L2 = 2`：按平方和开根号（欧氏长度）缩放；
- `Normalizer::NORM_STD = 3`：按列做中心化 + 除以标准差。

构造函数是 `__construct(int $norm = self::NORM_L2)`，参数是整数，不传就是 `NORM_L2`。源码里如果传入 1、2、3 之外的值，会抛 `NormalizerException::unknownNorm()`——所以**没有 NORM_MAX 这回事**，别被"听起来应该有"的名字骗了。

**为什么**
真实数据里，一行样本可能是一个用户的行为向量、一条文本的词频向量。数值大小天差地别时，距离计算会被大数字绑死。先统一"长度"，才能让后续算法公平地看待每个样本。

**怎么做（小例子）**
一个样本 `[3, -4, 0]`：
- L2 长度 = √(3² + (-4)² + 0²) = √25 = 5，所以每一维除以 5 → `[0.60, -0.80, 0.00]`；
- L1 长度 = |3| + |-4| + |0| = 7，每一维除以 7 → `[0.43, -0.57, 0.00]`。

**对应题目**
选 C。默认模式是 L2，含义是"对每个样本向量做 L2 归一化，使其 L2 范数为 1"。

**常见误区**
1. 以为默认是 L1 或"最大值归一化"。php-ml 没有按最大值缩放的选项。
2. 照官方文档抄代码：`docs/machine-learning/preprocessing/normalization.md` 里写的是 `$normalizer->preprocess($samples)`，但当前源码的接口是 `fit(array $samples)` 和 `transform(array &$samples)`，照着文档写会得到"调用未定义方法"。
3. 注意 `transform(array &$samples)` 是**引用传参**：它直接改写你传进去的数组，而且必须传变量，写 `$normalizer->transform([[3, -4, 0]])` 这种字面量会直接报错。

---

## 第 2 题：NORM_L2 不等于"标准化"

**是什么**
这是全卷最容易混淆的一点，关键在"方向"：

- `NORM_L2` / `NORM_L1` 是**逐样本（按行）**：拿同一个样本内部的所有特征，算一个长度，再整体缩小。每个样本各算各的，样本之间互不影响。
- `NORM_STD` 是**逐列**：拿某一列在整份数据上的均值和标准差，把这列平移到均值 0 附近、再按标准差缩放。它需要"看整列"，所以 `fit()` 必须先跑一遍统计。

**为什么**
量纲差异（厘米 vs 千克、金额 vs 次数）只能靠"按列缩放"来消除。按行缩放改的是"每个样本的整体大小"，改不掉"这一列天生比那一列大"。

**怎么做（类比）**
比较两个人的体型，身高用厘米（170 左右），体重用千克（60 左右）。直接算欧氏距离，距离几乎完全由身高决定，体重几乎不起作用——因为欧氏距离对每一维是等权相加的，大数值的那一维会主导结果。正确做法是把身高、体重各自换算成"偏离平均多少个标准差"，两者才有可比性。这正是 `NORM_STD` 干的事。

另外，**php-ml 里没有 StandardScaler 这个类**（`src/Phpml/Preprocessing` 下只有 `Imputer` 和 `Normalizer`）。别的库（比如 scikit-learn）叫 StandardScaler 的东西，在这里的角色由 `Normalizer(Normalizer::NORM_STD)` 承担。

**对应题目**
选 B。

**常见误区**
1. 以为 `NORM_L2` 能"消除量纲"——它只是把每个样本缩到单位长度，列与列之间的尺度差原样保留。
2. 以为 `NORM_STD` 会把数值压到 0~1。不会。标准化后的值可以是负数（低于均值就为负），也可以大于 1（偏离超过一个标准差）。
3. 一个源码细节，知道就好：`Normalizer` 调的是 `StandardDeviation::population($values)`，方法名虽然叫 population，但它的默认参数是 `bool $sample = true`，内部会 `--$n` 后才除，**实际算的是除以 n−1 的样本标准差**。样本量几百时和总体标准差的差别在小数点后第三位，不影响今天的计算题，但别把"方法名"当成数学定义。

---

## 第 3 题：Pipeline 的两条路径（重点易错）

**是什么**
Pipeline 把"一串预处理器 + 一个模型"打包成一个整体，它也实现了 `Estimator` 接口，所以对外长得就像一个模型：有 `train()` 和 `predict()`。

**为什么**
如果预处理和模型分开写，你很容易在预测时漏掉预处理，或者用错参数。打包之后，"训练时怎么处理数据，预测时就怎么处理"，不会走样。

**怎么做（源码事实）**
`src/Phpml/Pipeline.php` 里两个方法分工非常明确：

```php
public function train(array $samples, array $targets): void
{
    foreach ($this->transformers as $transformer) {
        $transformer->fit($samples);      // 学参数
        $transformer->transform($samples); // 用参数改数据
    }
    $this->estimator->train($samples, $targets);
}

public function predict(array $samples)
{
    $this->transformSamples($samples);   // 只有 transform，没有 fit
    return $this->estimator->predict($samples);
}
```

也就是说：**训练路径 = fit + transform + 训练模型；预测路径 = 只 transform + 预测。**

还有第二层保障：`Normalizer::fit()` 开头有 `if ($this->fitted) { return; }` 的守卫，一旦拟合过就不再重算均值和标准差。而且 `Normalizer::transform()` 内部本身会调用一次 `fit()`——这看起来矛盾，其实是"首次使用时自动拟合，之后一律复用"。

**对应题目**
"predict 只调用 transform，不调用 fit"这个说法是对的，但题目把它包装成了错误命题，所以答案是**错**（题目原陈述与源码不符）。判断这类题时，别看哪句"听起来合理"，要回到"哪个方法里出现了哪个调用"。

**常见误区**
1. 把 Pipeline 当成"会自动帮我 fit 的魔法"，于是在新数据上直接 `predict` 却忘了先 `train`——没训练过的 estimator 会报错或给出无意义结果。
2. 反过来的错误更隐蔽：以为 `predict` 会重新 fit，于是担心"预测时会污染训练好的参数"。不会，`predict` 路径里根本没有 `fit` 调用。
3. 真正的坑在这里：因为 `transform()` 内部会自动 `fit()`，如果你**在划分之前就手动对全量数据调用 transform**，第一次调用就会拿全量数据的统计量去拟合——这就是下一题说的信息泄漏的来源机制。

---

## 第 4 题：先划分，再让 Pipeline 只在训练集上 fit（重点易错）

**是什么**
正确顺序是：**先 divide（划分训练/测试）→ 再把 Normalizer 放进 Pipeline → 只把训练集喂给 `train()`**。这样 `NORM_STD` 用到的均值、标准差只来自训练集。

**为什么**
`fit()` 这个动作的本质是"从数据里学统计量"。测试集的设定是"模型从没见过的未来数据"，它不能参与任何学习，包括预处理的统计量。类比：老师只能按课本划复习范围（训练集），不能提前翻考卷（测试集）定重点；翻了考卷，平时测验分数就会虚高，真考试就露馅。

泄漏的后果不是"报错"，而是**评估偏乐观**：测试集的分布信息渗进了预处理，模型在测试集上的表现会比它真实能力更好看，上线就掉分。而且这种泄漏非常安静，指标只高一点点，最难发现。

**怎么做**
```php
$split = new StratifiedRandomSplit($dataset, 0.2, 42);
$pipeline = new Pipeline([new Normalizer(Normalizer::NORM_STD)], new KNearestNeighbors(3));
$pipeline->train($split->getTrainSamples(), $split->getTrainLabels()); // 只有训练集
$predicted = $pipeline->predict($split->getTestSamples());             // 预测时才见到测试集
```

**对应题目**
答案是**对**。

**这里必须如实提示：本仓库划分实现层面的一个限制**
`src/Phpml/CrossValidation/RandomSplit.php` 的抽样是这样的：

```php
for ($i = $datasetSize; $i > 0; --$i) {
    $key = mt_rand(0, $datasetSize - 1);   // 每次都在全体里随机取一个下标
    ...
}
```

它循环了"样本总数"次，但每次都是从 0 到 n−1 里**有放回**地随机取一个下标。带来两个后果：同一条样本可能被抽中多次（训练集里出现重复样本），也可能有些样本一次都没被抽中；分到训练组和测试组的记录在原始下标上**可能重叠**。`StratifiedRandomSplit` 只是先按类别分组、再对每一组套用同一套 `RandomSplit` 逻辑，所以它继承了这个特性：类别比例大致保持，但每类内部同样是有放回抽样，训练/测试仍可能重叠。顺带一提，`testSize` 是按"当前计数 / 总数 与目标比例比较"决定的，所以测试集大小是近似值，不保证精确等于 20%。

要分清楚：**这是"数据怎么分"的实现层面限制，和"预处理统计量从哪来"的泄漏是两件不同的事**。即便划分有重叠，只要你坚持"只把 `getTrainSamples()` 交给 Pipeline"，预处理层面的泄漏依然被挡住了。想更严格，可以自己实现无放回划分（打乱索引后切片）再把 `ArrayDataset` 交给 Pipeline；数据量小的时候也值得对 `getTrainSamples()` 与 `getTestSamples()` 做一次去重校验。

**常见误区**
1. 先对全量数据 `transform`，再划分——最经典的泄漏，而且因为 `transform` 内部会自动 `fit`，你甚至不用显式写 `fit` 就泄漏了。
2. 划分时不传 seed，每次都跑出不同结果，然后怀疑"模型不稳定"。`Split::__construct` 第三个参数是 `$seed`，内部 `mt_srand($seed)`；不传则 `mt_srand()` 随机。要复现就固定它，并且把 `testSize` 一起记录下来。
3. 以为 `NORM_L2` 也必须"只在训练集上 fit"——它是逐样本的，本身不学任何跨样本统计量，泄漏风险天然较低；但既然放进 Pipeline 统一管理，就不用为它单独开特例。

---

## 第 5 题：L1 / L2 手算，以及"整列相同"会怎样（重点易错）

**是什么**
三个公式，看清分母：

- L1：`x_i / Σ|x_j|`（绝对值求和）
- L2：`x_i / √(Σ x_j²)`（平方和开根号）
- STD：`(x_i − 该列均值) / 该列标准差`

**怎么做（把这题算一遍）**
样本 `[3, -4, 0]`：

| 模式 | 分母怎么来 | 分母 | 结果 |
|---|---|---|---|
| L2 | √(9 + 16 + 0) | 5 | `[0.60, -0.80, 0.00]` |
| L1 | \|3\| + \|-4\| + \|0\| | 7 | `[0.43, -0.57, 0.00]` |

手算时最容易错在：L1 的分母忘了取绝对值（直接 3 + (−4) + 0 = −1，全盘皆错）；L2 的分母忘了开根号（用 25 去除，得到 `[0.12, -0.16, 0]`）。

**第二问：如果训练集某一列取值完全相同**
这一列的标准差是 0，`(x − 均值) / 0` 会除零。源码给了保护分支：

```php
if ($this->std[$i] != 0) {
    $sample[$i] = ($sample[$i] - $this->mean[$i]) / $this->std[$i];
} else {
    // Same value for all samples.
    $sample[$i] = 0;
}
```

也就是说，**这一列在标准化后整列变成 0，等于被抹掉了，不再有任何区分能力**。这不是 bug，是"避免除零"的必然结果；但它提醒你：如果某个你依赖的特征恰好是常量列，标准化后它会"消失"。反过来说，本来就全程不变的特征，对区分样本也确实没有信息量。

（顺带记住另外两个保护分支，源码里的行为有点反直觉：L1 模式下如果整个样本全 0、绝对值之和为 0，会把每一维填成 `1/维数`；L2 模式下如果范数为 0，会把每一维填成 `1`，不是 0。）

**对应题目**
两问的答案就是上面表格与"全列变 0"。

**常见误区**
1. 把 L2 归一化后的向量拿去算距离，以为和原始距离等价。不等价：每个样本被除以了自己的长度，样本间的相对远近会被改变，KNN 的邻居顺序都可能变。
2. 以为 L1/L2 和 NORM_STD 都在"看整列"。前两个只看样本自己那一行，后面那个才看整列。
3. 以为标准化后一定能除，忘了常量列这个边界。

---

## 第 6 题：混淆矩阵读方向、算指标（重点易错）

**是什么**
混淆矩阵是一张"实际标签 × 预测标签"的计数表。约定：**行 = 实际，列 = 预测**。对角线是猜对的，非对角线是猜错的。

**为什么**
只看准确率会掩盖"错在哪"。三类问题里，模型可能把 B 和 C 混得一团糟但准确率仍有 70%，混淆矩阵能把这个结构暴露出来。

**怎么做（把数字走一遍）**
矩阵：

```
            预测A  预测B  预测C
实际A         3      1      0
实际B         0      2      1
实际C         1      0      2
```

- 行合计 = 该类的真实样本数 = **support**：A 是 3+1+0 = 4；B 是 0+2+1 = 3；C 是 1+0+2 = 3。总数 10。
- 对 A 类：
  - **precision** 看**列**：所有被判成 A 的样本里，真的是 A 的比例 = 列 A 命中 3 / 列 A 总数 (3+0+1) = 3/4 = **0.75**；
  - **recall** 看**行**：所有真的 A 里，被找出来的比例 = 行 A 命中 3 / 行 A 总数 4 = **0.75**；
  - **F1** = 2PR/(P+R) = 2×0.75×0.75/(1.5) = **0.75**。
- 对 B 类：列 B 总数 = 1+2+0 = 3，命中 2 → precision = 2/3 ≈ 0.67；行 B 总数 3 → recall = 2/3 ≈ 0.67；F1 ≈ 0.67。C 类同理，三个指标都是 2/3 ≈ 0.67。
- **宏平均 precision** = (0.75 + 0.6667 + 0.6667) / 3 ≈ **0.69**（宏平均 = 每个类各算一份，再对类别数取简单平均，不管每类样本多少）。
- **Accuracy** = 对角线之和 3+2+2 = 7，除以总数 10 = **0.7**。`Accuracy::score()` 的第三个参数 `normalize = false` 时返回的是"答对个数" 7，而不是 0.7。

记忆口诀：**precision 看列（"被判成我的，有几个真是我"），recall 看行（"真的是我的，被找出来几个"），support 看行合计（按真实标签数）。**

**对应题目**
A：P = R = F1 = 0.75，support 4；B、C：三项均 2/3，support 各 3；宏平均 precision ≈ 0.69；Accuracy = 0.7。

**常见误区**
1. precision 和 recall 记反。判断方法：precison 的分母是"预测成这个类的总数"（列），recall 的分母是"真的是这个类的总数"（行）。
2. support 用预测标签去数。support 的定义是"该类在**真实标签**里出现几次"，永远看行合计。
3. 把宏平均和加权平均搞混。宏平均是各类等权（样本少的类也算一票），加权平均按 support 加权。样本不均衡时两者差很多，报告里要写清用的是哪个。
4. 一个库实现细节，值得知道：`ClassificationReport::computeAverage()` 里用了 `array_filter` 过滤掉值为 0 的项再求平均，所以它的"宏平均"在某个类完全挂零时会**跳过这一类**，不是严格的所有类别平均。官方文档示例里 precision 为 `cat=0.5, ant=0.0, bird=1.0`，给出的平均是 0.75 = (0.5+1.0)/2，正好说明了这一点。今天这题没有 0 值，所以 0.69 不受影响；但遇到有类全错的情况，宏平均要自己手算复核。

---

## 第 7 题：模型持久化的真实方法名

**是什么**
`ModelManager` 只有两个方法，名字要记准：

- `saveToFile(Estimator $estimator, string $filepath): void`
- `restoreFromFile(string $filepath): Estimator`

**没有 `save()` 和 `load()`。** 写 `$mm->save()` 会直接报"调用未定义方法"，这是从别的库迁移过来时最常见的翻车点。

**为什么**
训练一次可能很花时间，线上不可能每次请求都重训。把训练好的对象落到磁盘，下次读回来直接用，是工程化的基本要求。

**怎么做**
```php
$modelManager = new ModelManager();
$modelManager->saveToFile($pipeline, '/tmp/iris.model');

$restored = $modelManager->restoreFromFile('/tmp/iris.model'); // 声明返回 Estimator
$restored->predict([[5.1, 3.5, 1.4, 0.2]]);                    // 直接喂原始样本
```

保存的是 Pipeline 时，Pipeline 内部持有的 `transformers` 数组（里面 `Normalizer` 的 `mean`、`std` 等私有属性）会同模型一起被序列化下来。所以恢复之后**可以直接对未归一化的原始样本调用 predict**，不需要再 fit 一次。这很关键：预处理参数是"学到的状态"，必须跟模型一起搬家。类比：光把做好的菜（模型）打包不够，还得把"口味基准"（均值、方差）一起带走，否则新原料按旧标准切就会错味。

**注意事项（都有源码依据）**
1. 保存时检查目录：`is_writable(dirname($filepath))` 不通过就抛 `FileException::cantSaveFile`。所以**给的是文件路径，要保证它的父目录可写**。
2. 写入失败（`file_put_contents` 返回 false）同样抛 `FileException`；序列化结果为空抛 `SerializeException`。
3. 读取时检查 `file_exists` 和 `is_readable`，否则抛 `FileException::cantOpenFile`；`unserialize` 失败抛 `SerializeException::cantUnserialize`。
4. 底层是 PHP 的 `serialize()`，它和**类定义（属性名）、库版本、PHP 版本**绑在一起。升级 PHP 或 php-ml 之后，旧模型文件可能反序列化失败或还原出不完整的对象——遇到这种情况只能重训。
5. **不要反序列化不可信来源的文件**。`unserialize` 会实例化文件里声明的类，恶意构造的文件可能触发对象注入。

**对应题目**
真实方法名是 `saveToFile` / `restoreFromFile`，返回的是 Estimator（实际对象是当初保存的那个 Pipeline）；能直接对原始样本预测，是因为 Pipeline 内部保存了已 fit 的 transformers。

**常见误区**
1. 写成 `save()` / `load()`。
2. 保存了模型却忘了 `Normalizer` 没进 Pipeline——恢复后模型期望的是标准化后的输入，你喂原始数据，预测结果离谱，还查不出原因。
3. 把模型存到不可写目录，或者存完不检查文件权限就上线。

---

## 第 8 题：Iris 端到端，以及为什么选 KNN 不选 SVC

**是什么**
把今天所有零件串成一条能复现的流水线：加载数据 → 分层划分 → 组装 Pipeline → 只用训练集训练 → 预测测试集 → 出报告 → 保存模型。

**怎么做（可直接跑的骨架）**
```php
use Phpml\Classification\KNearestNeighbors;
use Phpml\CrossValidation\StratifiedRandomSplit;
use Phpml\Dataset\CsvDataset;
use Phpml\Metric\Accuracy;
use Phpml\Metric\ClassificationReport;
use Phpml\ModelManager;
use Phpml\Pipeline;
use Phpml\Preprocessing\Normalizer;

$dataset = new CsvDataset('data/iris.csv', 4, true);   // 前 4 列是特征，第 5 列是标签，第一行是表头
$split   = new StratifiedRandomSplit($dataset, 0.2, 42); // 20% 做测试，seed 固定

$pipeline = new Pipeline(
    [new Normalizer(Normalizer::NORM_STD)],
    new KNearestNeighbors(3)
);

$pipeline->train($split->getTrainSamples(), $split->getTrainLabels());

$predicted = $pipeline->predict($split->getTestSamples());

$report   = new ClassificationReport($split->getTestLabels(), $predicted);
$accuracy = Accuracy::score($split->getTestLabels(), $predicted);

(new ModelManager())->saveToFile($pipeline, '/tmp/iris.model');
```

`CsvDataset` 的三个参数分别是：文件路径、特征列数（4）、是否有表头（true）。第 5 列会被当作标签，所以 `features = 4` 要写对，写成 5 会把标签也当成特征。

**为什么用 KNN 而不是 SVC**
`SVC` 继承自 `SupportVectorMachine`，它的 `train()` 和 `predict()` 都是 `exec()` 去调用外部可执行程序：

- 默认路径是 `<库根目录>/bin/libsvm/`，Linux 下程序名是 `svm-train`、`svm-predict`、`svm-scale`，Windows 加 `.exe`，macOS 加 `-osx`；
- 训练和预测中间要在 `<库根目录>/var/` 下写临时文件（`varPath` 必须可写）；
- `setBinPath()` 会校验这三个文件**存在且可执行**，否则抛 `InvalidArgumentException`。

也就是说，SVC 想跑起来，得先准备好 libsvm 的二进制文件，并保证 `var/` 可写。而 `KNearestNeighbors` 是纯 PHP 实现，默认用欧氏距离，零外部依赖——这也是"纸面可完成、最小环境可复现"场景下选它的理由。注意这不是说 SVC 不好，只是它多了一层"环境依赖"，出错时报的错也更偏环境问题，不适合作为第一次端到端练习。

**不泄漏、可复现的几个细节**
1. 只把 `getTrainSamples()/getTrainLabels()` 交给 `train()`，测试集在 `predict` 之前完全不出现。
2. 预处理放进 Pipeline，而不是"先对全量 transform 再划分"。
3. 固定 `seed = 42`，并把 `testSize = 0.2` 记录在实验笔记里，别人能复现同一份划分。
4. 评估时传入的真实标签与预测结果必须**数量一致、顺序对应**（`Accuracy::score` 会校验数量，不等直接抛 `arraySizeNotMatch`）。顺序错位不会报错，只会给出看起来"很差"的分数，非常难排查。
5. 如果要保存模型，保存的是**整个 Pipeline**，不是单独的 KNN，否则恢复后预处理参数丢失。
6. 因为本仓库的划分是有放回抽样（见第 4 题那段说明），Iris 上训练集与测试集可能存在少量重叠，测试集条数也只是近似 20%。想要严格无重叠，就自己打乱索引后切片，再包成 `ArrayDataset`。

**常见误区**
1. 先 `CsvDataset` → 立刻 `transform` 全量 → 再 `split`，泄漏。
2. 忘记 `headingRow = true`，把表头字符串当数据喂进去，或者忘了它会跳过第一行导致行数对不上。
3. 评估时把 `getTrainLabels()` 和测试集的预测结果配在一起，数量不等直接抛异常。
4. 用 SVC 却没配 libsvm，`train()` 里 `exec()` 静默失败，最后拿到一个空模型，报错信息离真正原因很远。

---

## 总结：把整条链路串起来

今天这 8 道题其实是一条链上的 8 个关节：

1. **认清工具**：Normalizer 三种模式（1/2/3，默认 L2，参数是 int），逐个样本缩长度用 L1/L2，消除量纲只能靠 NORM_STD；php-ml 没有 StandardScaler。
2. **认清方向**：L1/L2 是"按行、各算各的"，NORM_STD 是"按列、看整列统计量"。
3. **认清生命周期**：`train()` = fit + transform + 训练模型；`predict()` = 只 transform。参数只学一次，之后一直复用。
4. **认清边界**：fit 只能碰训练集；先划分再 Pipeline，是防泄漏的标准姿势（同时留意本仓库有放回划分这个实现层面的限制）。
5. **认清算法**：L1 分母是绝对值和，L2 分母是平方和开根号；常量列 std=0 时整列输出 0。
6. **认清指标**：precision 看列、recall 看行、support 看行合计，F1 = 2PR/(P+R)，宏平均是类别等权。
7. **认清持久化**：`saveToFile` / `restoreFromFile`（不是 save/load），存整个 Pipeline，序列化与版本绑定，别加载不可信文件。
8. **认清选型**：端到端先用零依赖的 KNN 跑通，SVC 要额外准备 libsvm 二进制和可写的 `var/`。

一句话：**预处理参数是"学来的状态"，所以它必须在训练集上学、必须随模型一起走、必须在预测时原样复用。** 记住这句，第 3、4、7 题的错误就都能自己推出来。

### 按错题分布选下一步重点

- **只错 1–2 题**：属于术语记忆层面。重读 `Normalizer` 的常量定义与构造函数，手写三遍"L2 默认、参数 int、没有 NORM_MAX"；再做 3 道三元素的归一化手算，重点确认"逐行 vs 逐列"的方向感。
- **错 3–4 题**：属于流程生命周期没打通。把 `src/Phpml/Pipeline.php` 的 `train()` 和 `predict()` 逐行读一遍，用一张纸画出"训练路径"和"预测路径"两条箭头；再回答自己一个问题——"如果我在划分之前先 transform 全量数据，第一次 fit 用的是谁的数据？"
- **错第 5 题**：属于公式记忆不牢。把 L1 / L2 / STD 三个公式抄在一张卡片上，注意 L1 的绝对值、L2 的开根号、STD 的"减均值"。再专门练两个边界：全零样本、常量列。
- **错第 6 题**：属于指标方向混淆。画一个 3×3 空表，反复念"看列是 precision、看行是 recall、行合计是 support"，然后分别手算一套宏平均和一套加权平均，体会两者差异。
- **错第 7 题**：属于 API 名称与环境问题。记住 `saveToFile` / `restoreFromFile` 两个名字，以及两个异常触发条件（目录不可写、文件不可读），再补一条"版本升级可能反序列化失败"的认知。
- **错第 8 题**：属于工程串联。重点复述"加载 → 划分 → 组装 Pipeline → 只用训练集 train → predict → 评估 → 保存"这个顺序；并说清 SVC 为什么会牵扯到 `bin/libsvm` 和 `var/` 目录。
- **全对**：进入下一层。建议做三件事：一是用 `ConfusionMatrix::compute()` 自己生成矩阵，再和手算的 precision/recall 交叉验证；二是在同一份 Iris 划分上做一次"无预处理 vs NORM_STD"的对照实验，亲眼看到量纲对 KNN 的影响；三是把 `KNearestNeighbors` 换成 `RandomForest` 或 `NaiveBayes`（都不需要外部二进制），体会"Pipeline 不变、只换 estimator"的复用价值。
