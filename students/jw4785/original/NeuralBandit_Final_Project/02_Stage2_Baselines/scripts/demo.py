"""Inspect a trained router on a cached validation question or your own text."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import argparse,json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from neuralbandit.checkpoints import load_checkpoint
from neuralbandit.features import QuestionFeatures
from neuralbandit.data import load_router_data
from neuralbandit.environment import CachedBanditEnvironment


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--question',type=str,default=None);p.add_argument('--validation-index',type=int,default=0)
    p.add_argument('--checkpoint',default='NeuralBandit1_lambda0p25_seed0.npz');args=p.parse_args()
    cp=args.root/'checkpoints'/args.checkpoint
    agent=load_checkpoint(cp);meta=json.loads(cp.with_suffix('.json').read_text())
    encoder=QuestionFeatures.load(args.root/'checkpoints')
    if args.question is None:
        cfg,data=load_router_data(args.root/'data');ds=data['validation'];i=args.validation_index
        if not 0<=i<len(ds['ids']):p.error('validation-index outside available validation rows')
        question=ds['questions'][i]
    else:question=args.question
    x=encoder.transform([question])[0]
    action,propensity=agent.select(x,explore=False)
    output={'question':question,'chosen_model':meta['models'][action],
            'selection_probability':propensity,'predicted_bounded_rewards':agent.predict(x).tolist(),
            'cost_penalty':meta['penalty'],'mode':'frozen greedy; no network/model API call'}
    if args.question is None:
        env=CachedBanditEnvironment(x[None,:],[ds['ids'][i]],ds['matches'][i:i+1],ds['costs'][i:i+1],
                                   penalty=meta['penalty'],cost_cap=cfg['cost_normalization_cap_from_training'])
        env.next_context();feedback=env.step(action)
        output.update({'sample_id':feedback.sample_id,'selected_numeric_match':feedback.numeric_match,
                       'selected_historical_cost_usd':feedback.historical_cost_usd,'selected_reward':feedback.reward})
    else:output['feedback']='No cached response for a new question; routing decision only.'
    print(json.dumps(output,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
