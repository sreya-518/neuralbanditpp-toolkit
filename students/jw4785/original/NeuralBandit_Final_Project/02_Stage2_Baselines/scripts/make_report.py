"""Generate reproducible figures and the self-contained Chinese Stage 2 report."""
from pathlib import Path
import base64,csv,html,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
RESULT=ROOT/'results'

def j(name):return json.loads((RESULT/name).read_text())
def f(x,d=2):return f'{x:.{d}f}'
def image(path):return 'data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()
def table(headers,rows):
    return '<div class="tablewrap"><table><thead><tr>'+''.join('<th>'+html.escape(str(h))+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(c)+'</td>' for c in row)+'</tr>' for row in rows)+'</tbody></table></div>'

def main():
    r=j('router_summary.json');forest=j('forest_summary.json');verification=j('verification.json')
    selected=[x for x in r['selected_configurations'] if x['family']=='NeuralBandit1']
    static=[x for x in r['static_baselines'] if x['penalty']==0]
    instant=next(x for x in static if x['name']=='Fixed: claude-instant-v1')
    v2=next(x for x in static if x['name']=='Fixed: claude-v2')
    diag=[]
    for s in selected:
        cost=s['validation_cost_per_1000_mean'];weight=(cost-instant['cost_per_1000'])/(v2['cost_per_1000']-instant['cost_per_1000'])
        valid=0<=weight<=1
        mixture=instant['match_rate']+weight*(v2['match_rate']-instant['match_rate']) if valid else None
        diag.append({'penalty':s['penalty'],'mixture_v2_weight_at_same_mean_cost':float(weight) if valid else None,
                     'nb1_minus_interpolated_mixture_percentage_points':100*(s['validation_match_rate_mean']-mixture) if valid else None,
                     'scope':'posthoc validation cost-matched interpolation diagnostic, not significance test'})
    (RESULT/'mixture_diagnostic.json').write_text(json.dumps(diag,indent=2))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    colors=['#1d4ed8','#7c3aed','#d97706','#08916a']
    for ax in axes:
        ax.plot([instant['cost_per_1000'],v2['cost_per_1000']],[100*instant['match_rate'],100*v2['match_rate']],color='#64748b',ls='--',label='Fixed Instant/V2 mixture')
        fixed=[s for s in static if s['name'].startswith('Fixed:')]
        ax.scatter([s['cost_per_1000'] for s in fixed],[100*s['match_rate'] for s in fixed],marker='s',s=60,color='#334155',zorder=4,label='Fixed model')
        for s,c in zip(selected,colors):
            ax.errorbar(s['validation_cost_per_1000_mean'],100*s['validation_match_rate_mean'],
                        yerr=100*s['validation_match_rate_seed_sd'],fmt='o',color=c,capsize=3,
                        label=f'NB1: cost penalty {s["penalty"]:g}',zorder=5)
        ax.set_xlabel('Historical estimated USD per 1,000 queries')
        ax.set_ylabel('Numeric answer match (%)');ax.grid(alpha=.16)
    axes[0].set_xscale('log');axes[0].set_ylim(33,94);axes[0].set_xlim(.07,8)
    axes[0].set_title('All fixed models and selected NB1 policies')
    for s,label,offset in zip(fixed,['Mistral 7B','WizardLM 13B','Instant','V2'],[(7,6),(7,5),(-40,8),(-23,8)]):
        axes[0].annotate(label,(s['cost_per_1000'],100*s['match_rate']),xytext=offset,textcoords='offset points',fontsize=9)
    axes[1].set_xlim(.2,6.7);axes[1].set_ylim(75,92)
    axes[1].set_title('Closer view: no clear gain over the mixture')
    axes[1].legend(loc='lower right',fontsize=8,frameon=False)
    fig.savefig(RESULT/'router_validation.png',dpi=170);plt.close(fig)
    with (RESULT/'forest_training_curves.csv').open() as fp:curves=list(csv.DictReader(fp))
    fig,ax=plt.subplots(figsize=(10.5,4.2),layout='constrained')
    for name,color,label in [('NB1_eps0.005','#c2410c','NB1 epsilon = 0.005'),('NB1_eps0.1','#2563eb','NB1 epsilon = 0.1'),('LinUCB_alpha1','#059669','LinUCB alpha = 1')]:
        subset=[x for x in curves if x['configuration']==name]
        steps=sorted(set(int(x['step']) for x in subset))
        vals=np.array([[float(x['cumulative_match_rate'])*100 for x in subset if int(x['step'])==step] for step in steps])
        mean=vals.mean(axis=1);sd=vals.std(axis=1,ddof=1)
        ax.plot(steps,mean,color=color,label=label);ax.fill_between(steps,mean-sd,mean+sd,color=color,alpha=.12)
    ax.axhline(100*forest['baselines']['validation_majority_accuracy'],color='#64748b',ls='--',label='Fixed training-majority class (validation)')
    ax.set(xlabel='Training interactions',ylabel='Cumulative online accuracy (%)',title='Forest Cover Type: bounded stationary pilot')
    ax.grid(alpha=.16);ax.legend(loc='lower right',fontsize=9,frameon=False)
    fig.savefig(RESULT/'forest_learning.png',dpi=170);plt.close(fig)
    baseline_rows=[]
    short=['Mistral 7B','WizardLM 13B','Claude Instant','Claude V2','均匀随机','Instant/V2：25% V2','Instant/V2：50% V2','Instant/V2：75% V2']
    for name,s in zip(short,static):baseline_rows.append([name,f(100*s['match_rate'])+'%',f(s['cost_per_1000'],4)])
    router_rows=[]
    for s in selected:
        lin=next(x for x in r['selected_configurations'] if x['family']=='LinUCB' and x['penalty']==s['penalty'])
        for name,v in [('NeuralBandit1',s),('LinUCB',lin)]:
            router_rows.append([f(s['penalty'],2),name,f(100*v['validation_match_rate_mean'])+' ± '+f(100*v['validation_match_rate_seed_sd'])+'%',f(v['validation_cost_per_1000_mean'],4),f(v['validation_reward_mean'],4)])
    forest_rows=[[x['configuration'],f(100*x['validation_accuracy_mean'])+' ± '+f(100*x['validation_accuracy_seed_sd'])+'%',f(100*x['train_online_accuracy_mean'])+'%'] for x in forest['aggregate_configurations']]
    forest_rows.append(['固定训练集多数类',f(100*forest['baselines']['validation_majority_accuracy'])+'%','—'])
    forest_rows.append(['均匀随机（期望）',f(100/7)+'%','—'])
    small=next(x for x in selected if x['penalty']==.25)
    cost_reduction=100*(1-small['validation_cost_per_1000_mean']/v2['cost_per_1000'])
    accuracy_drop=100*(v2['match_rate']-small['validation_match_rate_mean'])
    content=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuralBandit 第二阶段报告</title>
<style>body{{margin:0;background:#f3f5f8;color:#172536;font:16px/1.75 system-ui,-apple-system,"Noto Sans CJK SC","Microsoft YaHei",sans-serif}}main{{max-width:1060px;margin:32px auto;padding:40px;background:white;border-radius:14px}}h1{{font-size:31px;line-height:1.3;margin:10px 0 16px}}h2{{font-size:23px;margin-top:38px;border-top:1px solid #e2e8f0;padding-top:24px}}h3{{font-size:18px}}p{{margin:12px 0}}.eyebrow{{font-size:13px;letter-spacing:1px;color:#2563eb}}.lead{{font-size:19px}}.note{{padding:16px 20px;background:#eff6ff;border-left:4px solid #2563eb;border-radius:4px}}.caution{{background:#fff7ed;border-left-color:#d97706}}.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:24px 0}}.card{{padding:18px;background:#f6f8fb;border-radius:8px}}.card strong{{font-size:27px;display:block;color:#1d4ed8}}.small{{font-size:13px;color:#526174}}table{{width:100%;border-collapse:collapse;font-size:14px}}th,td{{padding:11px;text-align:left;border-bottom:1px solid #e2e8f0}}th{{background:#eff3f8}}.tablewrap{{overflow:auto}}img{{width:100%;height:auto;margin:14px 0}}code{{background:#eef2f7;padding:2px 5px;border-radius:4px}}pre{{background:#172536;color:white;padding:18px;border-radius:8px;overflow:auto}}pre code{{background:none;padding:0}}a{{color:#1d4ed8}}li{{margin:8px 0}}footer{{margin-top:32px;color:#64748b;font-size:13px}}@media(max-width:700px){{main{{padding:22px;margin:0;border-radius:0}}.cards{{grid-template-columns:repeat(2,1fr)}}h1{{font-size:26px}}}}@media print{{main{{margin:0;max-width:none}}body{{background:white}}h2{{break-after:avoid}}tr,img{{break-inside:avoid}}}}</style>
<main><div class="eyebrow">COURSE PROJECT · STAGE 2 · 2026-10-06</div><h1>实验系统已经跑通，算法收益仍待验证</h1>
<p class="lead">已完成选定动作反馈环境、NeuralBandit1、LinUCB 和静态基线，实际运行了数学题训练/验证及 Forest Cover Type 的有限初步实验。</p>
<div class="note"><b>阶段判断：</b>可以进入下一阶段。当前结果支持“实现和基线已完成”，尚不支持“成本感知路由已经取得改进”。成本感知探索、NeuralBandit2/3 与完整论文复现仍待完成。</div>
<div class="cards"><div class="card"><strong>120</strong>数学题训练运行</div><div class="card"><strong>9</strong>Forest 初步运行</div><div class="card"><strong>{verification['tests_run']}</strong>检查全部通过</div><div class="card"><strong>0</strong>付费 LLM 调用</div></div>
<h2>1. 第二阶段完成了什么</h2>
{table(['任务','结果'],[['Bandit 交互','题目特征 → 选择一个动作 → 返回所选反馈 → 更新；每题只交互一次'],['NeuralBandit1','独立小型神经网络、sigmoid、平方损失、均匀探索、按动作概率修正 SGD'],['基线','固定四个模型、均匀随机、固定 Instant/V2 概率混合、LinUCB'],['数学题特征','71 维；词表、IDF、SVD 与统计缩放只用训练题拟合'],['评估与恢复','训练轨迹、全部运行指标、模型 checkpoint、命令行 demo、可重建报告'],['测试集边界','813 道数学题内部测试行从第二阶段工作数据排除；Forest 测试数组未用于运行']])}
<p>NeuralBandit1 按原论文算法实现；无独立 bias 参数的约定对应论文连接数，数学题通过显式常数输入提供截距。论文中动作指标记号存在不一致，代码更新实际采样动作，并保留当时的选择概率。详细约定见 <code>algorithm_notes.md</code>。</p>
<h2>2. 数学题：已能改变成本取舍，未见清晰的上下文收益</h2>
<p>沿用阶段一固定划分：<b>2,417 道训练题、798 道验证题</b>。每个设置训练一遍，用 5 个随机种子运行；4 个成本权重、4 组 NB1 设置、2 组 LinUCB 设置，共 120 次训练。结果只用于开发和配置选择。</p>
<h3>同一验证集上的静态基线</h3>{table(['策略','数值答案匹配率','历史估计成本 / 1,000 题（USD）'],baseline_rows)}
<h3>按验证集效用选出的配置</h3>{table(['成本权重 λ','方法','匹配率均值 ± 种子标准差','成本 / 1,000 题','有界效用'],router_rows)}
<p class="small">主表评估冻结贪心策略：NB1 关闭 ε 探索，LinUCB 移除 UCB bonus，均不更新参数。固定混合仍保留固定概率。原探索策略的验证分数另存 CSV。标准差是训练随机性，不能解释为题目泛化置信区间。</p>
<img src="{image(RESULT/'router_validation.png')}" alt="数学题验证集历史成本与数值匹配率；NB1 与固定混合线接近">
<p><b>怎样理解这张图：</b>在 λ = 0.25 时，NB1 达到 <b>{f(100*small['validation_match_rate_mean'])}%</b> 匹配率，成本约 <b>{f(small['validation_cost_per_1000_mean'],4)} USD / 1,000 题</b>。相对始终用 V2，成本下降 {f(cost_reduction)}%，同时匹配率下降 {f(accuracy_drop)} 个百分点。这是一种取舍。</p>
<div class="note caution"><b>关键结果：</b>与相同平均成本的 Instant/V2 连续混合线比较，λ = 0、0.1、0.25 的 NB1 匹配率差约为 +0.06、−0.20、+0.17 个百分点，尚无有说服力的上下文路由优势。这是事后验证集诊断，未做显著性主张。λ = 1 时约 99.85% 的选择都是 Instant，基本退化为固定模型。</div>
<p>NB1 在前三个成本权重下的验证效用均低于最好的固定模型；λ = 1 的效用差仅约 0.000023，不应包装为有意义的提升。特征表达、有限反馈和训练稳定性仍值得研究，但不能预先保证下一阶段改善。</p>
<h2>3. Forest Cover Type：学习流程有效，低探索率需要继续检查</h2>
<p>完整原始数据已转换为 <b>94 维二元特征、7 个动作</b>。当前初步实验使用 50,000 次训练交互、20,000 条独立验证行和 3 个随机种子；分箱边界只由训练行拟合。</p>
{table(['方法','冻结验证准确率：均值 ± 种子标准差','训练期间平均在线准确率'],forest_rows)}
<img src="{image(RESULT/'forest_learning.png')}" alt="Forest 短训练学习曲线，低探索率种子波动较大">
<p class="small">曲线是累计在线训练准确率，阴影为 3 个种子的标准差；横线是固定训练多数类在验证集上的参考分数。曲线与表格分别回答训练过程表现和训练后的验证表现。</p>
<p>ε = 0.1 的 NB1 确实学到了超过多数类的预测规则；ε = 0.005 在短训练中非常不稳定。较少探索与按概率放大的梯度可能相关，但当前实验没有单独确定原因。代码保留原始更新，没有用裁剪或其他优化器掩盖这个现象。</p>
<div class="note caution"><b>复现范围：</b>这是算法实现与短程 stationary pilot，尚未完成原论文的长流、循环、10 次重复、NB2/NB3 和标签漂移实验。本报告不以这些分数声称复现了原论文结果。</div>
<h2>4. 哪些检查已经通过</h2>
<ul><li>选中网络的解析梯度与数值差分一致；逆概率更新比例正确；未选网络参数不变。</li><li>改变每道合成题所有未选动作的分数和成本，完整动作轨迹、所选反馈及最终模型保持一致。</li><li>环境拒绝在同一道题上重复取得另一动作反馈；验证前后模型及随机状态不变。</li><li>LinUCB 的逐步更新与直接 ridge 解一致；奖励范围、选择概率和数据类型检查通过。</li><li>特征参数可保存并恢复；一份 checkpoint 从头重新训练后，其全部状态哈希完全一致。</li></ul>
<p>共 <b>{verification['tests_run']} 项检查通过</b>，并通过一次完整训练重现。这里验证的是程序和实验协议，不能替代答案评分的人类审计，也不能证明方法效果优于基线。</p>
<h2>5. 需要保留的研究限制</h2>
<ul><li>数学题来自原 GSM8K 训练集；本项目是题目不重叠的内部划分，不能报告为官方 GSM8K test 成绩。</li><li>阶段一只保留全部四个模型输出均可解析的 54.1% 题目，存在格式筛选偏差。数值匹配不检验推理过程，也可能受单位和表达方式影响。</li><li>成本为缓存中的历史估计。此阶段没有真实在线模型调用、延迟测量或实际支出。</li><li>同一验证集承担配置选择和结果展示，因此当前分数可能乐观。最终测试须待方法和协议冻结后运行。</li><li>阶段一曾检查来源级汇总，项目不能称为完全盲测；后续没有用测试集分数调参。</li><li>五个种子仍是同一批题，不是五倍独立样本。当前简单词面特征也未证明能识别模型能力差异。</li></ul>
<h2>6. 下一阶段的顺序</h2>
<ol><li><b>补齐 NeuralBandit2/3：</b>实现 EXP3 配置选择，核对共享所选反馈及行为概率。</li><li><b>扩大 Forest 复现：</b>继续检查训练长度、探索率与配置稳定性，再做原论文中的漂移设置。</li><li><b>加入项目扩展：</b>实现基于过去成本反馈的成本感知探索，与相同 reward 下的原探索公平比较，并加入消融。</li><li><b>完成评分审计与最终评估：</b>扩大训练/验证抽查，冻结选择后再评估内部测试集。</li></ol>
<p>选题可以保留，abstract 仍应表述为“检验是否改善成本与答案匹配的取舍”。第二阶段的负面或接近持平结果，也为下一阶段提供了明确且可复现的基线。</p>
<h2>7. 怎样使用代码包</h2>
<pre><code>python -m pip install -r requirements.txt
python scripts/demo.py
python scripts/verify_run.py
python scripts/run_router.py
python scripts/run_forest.py</code></pre>
<p>代码、精简数学题数据、Forest 特征数据、全部运行结果和 checkpoint 均在配套 ZIP 中。本次执行环境为 Python {verification['versions']['python']}，CPU 运行，无付费 LLM API 调用。数学题实验约 {f(r['seconds'],0)} 秒，Forest 约 {f(forest['seconds'],0)} 秒；耗时依电脑而异。</p>
<p class="small">来源：<a href="https://arxiv.org/abs/1409.8191">NeuralBandit 原论文</a> · <a href="https://arxiv.org/abs/1003.0146">LinUCB</a> · <a href="https://huggingface.co/datasets/withmartian/routerbench">RouterBench</a> · <a href="https://github.com/openai/grade-school-math">GSM8K</a> · <a href="https://doi.org/10.24432/C50K5N">UCI Covertype（Blackard, 1998；CC BY 4.0）</a>。数据版本、哈希、协议与依赖见配套代码包。</p>
<footer>所有结果来自此次实际执行。报告区分实现验证、验证集开发结果与尚未开展的最终测试。</footer></main></html>'''
    (ROOT/'NeuralBandit_Stage2_Report.html').write_text(content,encoding='utf-8')
    print(json.dumps({'report_bytes':len(content.encode()),'figures':2,'tests':verification['tests_run']}))

if __name__=='__main__':main()
