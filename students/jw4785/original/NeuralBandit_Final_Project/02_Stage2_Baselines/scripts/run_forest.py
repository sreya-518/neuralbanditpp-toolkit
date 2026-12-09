"""Stationary 50k-step pilot; deliberately not the paper's full stream replay."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import argparse,csv,json,sys,time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from neuralbandit.agents import NeuralBandit1,LinUCB,FixedPolicy,RandomPolicy
from neuralbandit.experiment import train_one_pass,evaluate_frozen,save_checkpoint


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);args=parser.parse_args()
    root=args.root;start=time.time();plan=json.loads((root/'experiment_plan.json').read_text())['forest']
    nt=plan['training_rows'];nv=plan['validation_rows']
    # NPZ is lazy: test arrays are never indexed or evaluated here.
    with np.load(root/'data/forest_prepared.npz',allow_pickle=False) as data:
        X=data['X_train'][:nt].astype(float);y=data['y_train'][:nt]
        V=data['X_validation'][:nv].astype(float);vy=data['y_validation'][:nv]
        ids=[str(i) for i in data['row_index_train'][:nt]]
    matches=np.eye(7,dtype=np.int8)[y];vmatches=np.eye(7,dtype=np.int8)[vy]
    costs=np.zeros_like(matches,dtype=float);vcosts=np.zeros_like(vmatches,dtype=float)
    runs=[];curves=[];summary=[]
    specs=[('NeuralBandit1',f'NB1_eps{eps}',{'epsilon':eps,'hidden_size':plan['nb1_hidden_size'],'learning_rate':plan['nb1_learning_rate']}) for eps in plan['nb1_epsilons']]
    specs.append(('LinUCB','LinUCB_alpha1',{'alpha':plan['linucb_alpha']}))
    for family,label,params in specs:
        local=[]
        for seed in plan['seeds']:
            agent=(NeuralBandit1 if family=='NeuralBandit1' else LinUCB)(94,7,seed=seed,**params)
            tm,trace,_=train_one_pass(agent,X,ids,matches,costs,0,1,seed,chunk_size=1000)
            metric=evaluate_frozen(agent,V,vmatches,vcosts,0,1,explore=False)
            exploration=evaluate_frozen(agent,V,vmatches,vcosts,0,1,explore=True)
            row={'family':family,'configuration':label,'seed':seed,'train_online_accuracy':tm['match_rate'],
                 'validation_greedy_accuracy':metric['match_rate'],
                 'validation_exploration_accuracy':exploration['match_rate']}
            runs.append(row);local.append(row)
            curves.extend([{'configuration':label,'seed':seed,**r} for r in trace])
            print(json.dumps(row),flush=True)
            if seed==0:save_checkpoint(agent,root/'checkpoints'/f'Forest_{label}_seed0.npz',{'family':family,'parameters':params,'n_features':94,'n_actions':7,'seed':0,'scope':'50k stationary pilot'})
        summary.append({'family':family,'configuration':label,'parameters':params,
                        'validation_accuracy_mean':float(np.mean([r['validation_greedy_accuracy'] for r in local])),
                        'validation_accuracy_seed_sd':float(np.std([r['validation_greedy_accuracy'] for r in local],ddof=1)),
                        'train_online_accuracy_mean':float(np.mean([r['train_online_accuracy'] for r in local]))})
    majority=int(np.argmax(np.bincount(y,minlength=7)))
    baseline={'training_majority_action':majority,'training_majority_original_class':majority+1,
              'validation_majority_accuracy':float(np.mean(vy==majority)),
              'uniform_random_expected_accuracy':1/7}
    for filename,rows in [('forest_all_runs.csv',runs),('forest_training_curves.csv',curves)]:
        with (root/'results'/filename).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    output={'stage':2,'scope':'Stationary pilot only; not full paper replication',
      'train_questions':nt,'validation_questions':nv,'features':94,'actions':7,
      'seeds':plan['seeds'],'test_evaluated':False,'epochs':1,
      'protocol_differences':['Train-only quantile fit with disjoint row validation','50,000 training interactions, no looping','3 seeds, not original 10 runs','No drift experiment or 93% offline-reference regret','Only NB1 and LinUCB; NB2/NB3 pending'],
      'aggregate_configurations':summary,'baselines':baseline,'seconds':time.time()-start}
    (root/'results/forest_summary.json').write_text(json.dumps(output,indent=2))
    print(json.dumps({'seconds':output['seconds'],'test_evaluated':False}))

if __name__=='__main__':main()
