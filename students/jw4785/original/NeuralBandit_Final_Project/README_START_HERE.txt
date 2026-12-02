NeuralBandit Final Project — 项目总文件夹
整理日期：2026-10-06

放到 Mac 桌面：下载 NeuralBandit_Final_Project.zip，在 Finder 中移到 Desktop（桌面），双击解压。
得到的文件夹名为 NeuralBandit_Final_Project。双击 START_HERE.html 查看导航。

目录
00_Abstract_Current_191_words.txt：目前最新英文摘要，正文 191 词。
01_Stage1_Data_Audit/：阶段一报告、数据核对、评分规则、数据与准备代码。
02_Stage2_Baselines/：阶段二报告、算法、基线、数据、训练结果、模型和运行说明。

推荐阅读顺序
1. START_HERE.html
2. 00_Abstract_Current_191_words.txt
3. 01_Stage1_Data_Audit/NeuralBandit_Stage1_Report.html
4. 02_Stage2_Baselines/NeuralBandit_Stage2_Report.html
5. 02_Stage2_Baselines/README.md

摘要版本
请以根目录的 00_Abstract_Current_191_words.txt 为当前版本。
阶段一子目录的 abstract_updated.txt 是历史版本（187 词），为保留阶段一原始快照而保留。
原阶段一报告中“尚未训练路由器”的表述也属于当时状态；当前进度见阶段二报告。

当前进度
已完成数据可行性检查、选定动作反馈环境、NeuralBandit1、LinUCB、固定/随机/固定混合基线。
数学题完成 120 次训练和验证；Forest 完成 9 次有限初步实验；16 项检查通过。
尚未完成 NeuralBandit2/3、成本感知探索、完整长流/漂移复现与最终测试。
现阶段未证明上下文路由明显优于固定混合策略。

运行代码（在 Terminal 中）
cd ~/Desktop/NeuralBandit_Final_Project/02_Stage2_Baselines
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/demo.py
python scripts/verify_run.py

本项目已在 Python 3.12.14 验证；建议使用 Python 3.12。
报告可直接打开，不需要安装 Python。代码包有运行所需派生数据，不需要付费 LLM API 调用。
若要从阶段一重新生成数学题特征，在 02_Stage2_Baselines 中运行：
python scripts/prepare_router.py --stage1 ../01_Stage1_Data_Audit

保留的实验边界
阶段一包含完整派生反馈（包括内部测试数据）；第二阶段运行文件仅使用训练/验证数学题。
不要用阶段一测试结果选择参数。待最终方法和评估协议冻结后，再进行最终测试。
数学题指标是格式筛选子集上的数值答案匹配率；成本是历史估计。

文件完整性
两个阶段的原始 package_manifest.json 保留，可核验各阶段文件。
根目录 FILE_MANIFEST.json 记录整个导出文件夹的内容哈希。
原始大型下载缓存可由准备脚本重建，未重复放入此文件夹；已包括可运行的派生数据与全部已交付成果。
