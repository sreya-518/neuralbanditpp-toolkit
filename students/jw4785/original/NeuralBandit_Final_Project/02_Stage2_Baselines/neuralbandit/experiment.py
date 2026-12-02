"""Experiment orchestration and frozen-policy evaluation, outside learner code."""
import gzip,hashlib,json
from pathlib import Path
import numpy as np
from .environment import CachedBanditEnvironment,bounded_reward


def state_hash(agent):
    h=hashlib.sha256()
    for key,value in sorted(agent.state_dict().items()):
        h.update(key.encode())
        if isinstance(value,np.ndarray):
            h.update(str(value.dtype).encode());h.update(str(value.shape).encode());h.update(value.tobytes())
        else:h.update(json.dumps(value,sort_keys=True).encode())
    return h.hexdigest()


def train_one_pass(agent,X,ids,matches,costs,penalty,cap,seed,chunk_size=250,keep_log=False):
    order=np.random.default_rng(10000+seed).permutation(len(ids))
    env=CachedBanditEnvironment(X,ids,matches,costs,penalty=penalty,cost_cap=cap,order=order)
    rows=[];trace=[]; reward_sum=match_sum=cost_sum=0.; block_reward=0.
    counts=np.zeros(env.n_actions,dtype=int)
    for t in range(len(ids)):
        obs=env.next_context()
        action,propensity=agent.select(obs.x,explore=True)
        feedback=env.step(action)
        # This is the ONLY data passed to update. No label/cost vectors.
        agent.update(obs.x,action,feedback.reward,propensity)
        reward_sum+=feedback.reward;match_sum+=feedback.numeric_match;cost_sum+=feedback.historical_cost_usd
        block_reward+=feedback.reward;counts[action]+=1
        if keep_log:
            rows.append({'t':t+1,'sample_id':obs.sample_id,'action':action,'propensity':propensity,
                         'reward':feedback.reward,'numeric_match':feedback.numeric_match,
                         'historical_cost_usd':feedback.historical_cost_usd})
        if (t+1)%chunk_size==0 or t+1==len(ids):
            block_n=chunk_size if (t+1)%chunk_size==0 else (t+1)%chunk_size
            trace.append({'step':t+1,'cumulative_reward':reward_sum/(t+1),
                          'block_reward':block_reward/block_n,'cumulative_match_rate':match_sum/(t+1)})
            block_reward=0.
    assert env.interactions==len(ids)
    state=agent.state_dict()
    for v in state.values():
        if isinstance(v,np.ndarray) and not np.isfinite(v).all(): raise ArithmeticError('nonfinite trained parameters')
    return {'n':len(ids),'reward':reward_sum/len(ids),'match_rate':match_sum/len(ids),
            'cost_per_1000':1000*cost_sum/len(ids),'action_fractions':(counts/len(ids)).tolist()},trace,rows


def evaluate_frozen(agent,X,matches,costs,penalty,cap,explore=False):
    before=state_hash(agent)
    probabilities=np.asarray([agent.probabilities(x,explore=explore) for x in X])
    if probabilities.shape!=matches.shape or np.any(probabilities<0) or not np.allclose(probabilities.sum(axis=1),1):
        raise ValueError('invalid policy probabilities')
    reward=bounded_reward(matches,costs,penalty,cap)
    result={'n':len(X),'reward':float(np.mean(np.sum(probabilities*reward,axis=1))),
      'match_rate':float(np.mean(np.sum(probabilities*matches,axis=1))),
      'cost_per_1000':float(1000*np.mean(np.sum(probabilities*costs,axis=1))),
      'action_fractions':probabilities.mean(axis=0).tolist(),
      'evaluation':'exact conditional expectation under frozen policy; evaluator-only full cache'}
    if state_hash(agent)!=before:raise RuntimeError('validation changed learner state')
    return result


def save_checkpoint(agent,path,metadata):
    path=Path(path)
    np.savez_compressed(path,**agent.state_dict())
    path.with_suffix('.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')


def save_log(rows,path):
    with gzip.open(path,'wt',encoding='utf-8') as f:
        for r in rows:f.write(json.dumps(r)+'\n')
