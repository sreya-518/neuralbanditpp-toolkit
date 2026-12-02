"""One-pass RouterBench training; validation only; no test access."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import argparse,csv,json,sys,time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from neuralbandit.agents import NeuralBandit1,LinUCB,FixedPolicy,FixedMixture,RandomPolicy
from neuralbandit.data import load_router_data
from neuralbandit.experiment import train_one_pass,evaluate_frozen,save_checkpoint,save_log


def tag(penalty):return str(penalty).replace('.','p')


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);args=p.parse_args()
    root=args.root;started=time.time();result_dir=root/'results';result_dir.mkdir(exist_ok=True)
    plan=json.loads((root/'experiment_plan.json').read_text())['router']
    config,sets=load_router_data(root/'data');cap=config['cost_normalization_cap_from_training']
    with np.load(root/'data/router_features.npz',allow_pickle=False) as arrays:
        for split in sets:
            sets[split]['X']=arrays['X_'+split].copy()
            assert sets[split]['ids']==arrays['ids_'+split].tolist()
    train,val=sets['train'],sets['validation'];d=train['X'].shape[1];k=len(config['models'])
    allruns=[];alltraces=[];aggregates=[];selected=[];baselines=[]
    specs=[]
    for lr in plan['nb1_learning_rates']:
        for eps in plan['nb1_epsilons']:
            specs.append(('NeuralBandit1',f'NB1_lr{lr}_eps{eps}',{'learning_rate':lr,'epsilon':eps,'hidden_size':plan['nb1_hidden_size']}))
    for alpha in plan['linucb_alphas']:
        specs.append(('LinUCB',f'LinUCB_alpha{alpha}',{'alpha':alpha}))
    for penalty in plan['cost_penalties']:
        retained={}
        for family,label,params in specs:
            runs=[]
            for seed in plan['seeds']:
                agent=(NeuralBandit1 if family=='NeuralBandit1' else LinUCB)(d,k,seed=seed,**params)
                tm,trace,log=train_one_pass(agent,train['X'],train['ids'],train['matches'],train['costs'],penalty,cap,seed,keep_log=(seed==0))
                vm=evaluate_frozen(agent,val['X'],val['matches'],val['costs'],penalty,cap,explore=False)
                em=evaluate_frozen(agent,val['X'],val['matches'],val['costs'],penalty,cap,explore=True)
                row={'family':family,'configuration':label,'penalty':penalty,'seed':seed,
                     **{'train_'+key:tm[key] for key in ('reward','match_rate','cost_per_1000')},
                     **{'validation_'+key:vm[key] for key in ('reward','match_rate','cost_per_1000')},
                     **{'validation_exploration_'+key:em[key] for key in ('reward','match_rate','cost_per_1000')},
                     'validation_action_fractions':json.dumps(vm['action_fractions'])}
                allruns.append(row);runs.append(row)
                alltraces.extend([{'family':family,'configuration':label,'penalty':penalty,'seed':seed,**r} for r in trace])
                if seed==0:retained[label]=(agent,log)
            agg={'family':family,'configuration':label,'penalty':penalty,'parameters':params,'seeds':len(runs)}
            for metric in ('reward','match_rate','cost_per_1000'):
                values=[r['validation_'+metric] for r in runs]
                agg['validation_'+metric+'_mean']=float(np.mean(values))
                agg['validation_'+metric+'_seed_sd']=float(np.std(values,ddof=1))
            agg['validation_action_fractions_mean']=np.mean([json.loads(r['validation_action_fractions']) for r in runs],axis=0).tolist()
            aggregates.append(agg)
            print(f'penalty={penalty} {label}: validation reward={agg["validation_reward_mean"]:.4f}, match={agg["validation_match_rate_mean"]:.4f}',flush=True)
        for family in ('NeuralBandit1','LinUCB'):
            candidates=[r for r in aggregates if r['penalty']==penalty and r['family']==family]
            winner=max(candidates,key=lambda r:r['validation_reward_mean'])
            selected.append(winner)
            agent,log=retained[winner['configuration']]
            filebase=f'{family}_lambda{tag(penalty)}_seed0'
            save_checkpoint(agent,root/'checkpoints'/f'{filebase}.npz',{
                'family':family,'parameters':winner['parameters'],'penalty':penalty,'seed':0,
                'n_features':d,'n_actions':k,'models':config['models'],
                'note':'seed 0 example checkpoint; hyperparameters selected on mean validation utility, not on test'})
            save_log(log,result_dir/f'{filebase}_training_log.jsonl.gz')
        static=[(f'Fixed: {model}',FixedPolicy(k,action=i)) for i,model in enumerate(config['models'])]
        static.append(('Uniform random',RandomPolicy(k)))
        for weight in (.25,.5,.75):
            static.append((f'Instant/V2 mixture: V2={weight}',FixedMixture([0,0,1-weight,weight])))
        for name,agent in static:
            metric=evaluate_frozen(agent,val['X'],val['matches'],val['costs'],penalty,cap)
            baselines.append({'name':name,'penalty':penalty,**metric})
    def csv_write(filename,rows):
        with (result_dir/filename).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    csv_write('router_all_runs.csv',allruns);csv_write('router_training_curves.csv',alltraces)
    summary={'stage':2,'training_questions':len(train['ids']),'validation_questions':len(val['ids']),
      'test_questions_excluded':813,'test_evaluated':False,'training_epochs':1,'seeds':plan['seeds'],
      'n_trained_runs':len(allruns),'feature_dimensions':d,'historical_cost_cap':cap,'models':config['models'],
      'selection':'per penalty/family maximum mean validation frozen-greedy utility across seeds; optimistic validation selection, no test result',
      'seed_sd_meaning':'variation due to random stream order/initialization/exploration; not independent question samples or a generalization confidence interval',
      'validation_metrics':'conditional numeric final-answer matching on Stage 1 format-filtered subset; full-cache expected scoring only after policy frozen',
      'feature_training':'vocabulary, IDF, SVD and structure scales fit only 2417 training questions; no gold/response/cost used as feature',
      'aggregate_configurations':aggregates,'selected_configurations':selected,'static_baselines':baselines,
      'seconds':time.time()-started}
    (result_dir/'router_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({'runs':len(allruns),'seconds':summary['seconds'],'test_evaluated':False}))

if __name__=='__main__':main()
