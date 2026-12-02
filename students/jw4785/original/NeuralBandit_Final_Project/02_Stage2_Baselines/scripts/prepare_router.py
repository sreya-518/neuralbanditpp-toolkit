"""Export only Stage 1 train/validation data and build fixed question features."""
from pathlib import Path
import argparse,gzip,hashlib,json,shutil,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from neuralbandit.data import load_router_data
from neuralbandit.features import QuestionFeatures


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage1',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]);args=p.parse_args()
    out=args.output; data=out/'data'; data.mkdir(parents=True,exist_ok=True)
    conf=json.loads((args.stage1/'experiment_config.json').read_text())
    conf.update({'stage':2,'allowed_splits':['train','validation'],'sealed_test_questions':813})
    (data/'router_config.json').write_text(json.dumps(conf,indent=2))
    kept=[]; excluded=[]
    with (args.stage1/'data/learner_contexts.jsonl').open() as f, (data/'router_contexts.jsonl').open('w') as dest:
        for line in f:
            r=json.loads(line)
            if r['split']=='test': excluded.append(r['sample_id']);continue
            kept.append(r['sample_id']);dest.write(json.dumps(r,ensure_ascii=True)+'\n')
    exported=0
    with gzip.open(args.stage1/'data/evaluator_feedback.jsonl.gz','rt',encoding='utf-8') as f, gzip.open(data/'router_feedback.jsonl.gz','wt',encoding='utf-8') as dest:
        for line in f:
            r=json.loads(line)
            if r['split']=='test':continue
            safe={k:r[k] for k in ('sample_id','split','model','numeric_match','historical_cost_usd')}
            dest.write(json.dumps(safe,ensure_ascii=True)+'\n');exported+=1
    config,sets=load_router_data(data)
    encoder=QuestionFeatures().fit(sets['train']['questions'])
    encoder.save(out/'checkpoints')
    arrays={}
    for split,ds in sets.items():
        arrays['X_'+split]=encoder.transform(ds['questions'])
        arrays['ids_'+split]=np.asarray(ds['ids'])
    np.savez_compressed(data/'router_features.npz',**arrays)
    restored=QuestionFeatures.load(out/'checkpoints')
    assert np.allclose(restored.transform(sets['validation']['questions'][:5]),arrays['X_validation'][:5],atol=1e-12)
    provenance={'source_stage1_manifest_sha256':hashlib.sha256((args.stage1/'package_manifest.json').read_bytes()).hexdigest(),
      'exported_questions':len(kept),'exported_selected_model_rows':exported,'excluded_test_questions':len(excluded),
      'test_outcomes_aggregated':False,'feature_fit_ids_sha256':hashlib.sha256('\n'.join(sets['train']['ids']).encode()).hexdigest(),
      'features':71,'vectorizer_vocabulary_size':len(encoder.vectorizer.vocabulary_),
      'svd_explained_variance_ratio_sum':float(encoder.svd.explained_variance_ratio_.sum()),
      'feature_roundtrip_verified':True}
    (data/'router_preparation.json').write_text(json.dumps(provenance,indent=2))
    print(json.dumps(provenance,indent=2))

if __name__=='__main__':main()
