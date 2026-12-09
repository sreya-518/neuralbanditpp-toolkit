"""Question-only features. Vocabulary, IDF, SVD and scales fit on train only."""
import json
import re
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

NUMBER = re.compile(r'(?<!\w)-?\d+(?:,\d{3})*(?:\.\d+)?')


def structural_features(questions):
    rows = []
    for q in questions:
        values = [abs(float(v.replace(',',''))) for v in NUMBER.findall(q)]
        rows.append([np.log1p(len(q)), np.log1p(len(q.split())), np.log1p(len(values)),
                     np.log1p(max(values, default=0)), float('percent' in q.lower() or '%' in q),
                     float('$' in q or 'dollar' in q.lower())])
    return np.asarray(rows,dtype=float)


class QuestionFeatures:
    def __init__(self, components=64, max_features=3000, seed=42):
        self.components = components
        self.max_features = max_features
        self.seed = seed
        self.vectorizer = TfidfVectorizer(max_features=max_features, min_df=2,
                                          ngram_range=(1,2), sublinear_tf=True)
        self.svd = TruncatedSVD(n_components=components,random_state=seed,n_iter=7)

    def fit(self, questions):
        texts = list(questions)
        self.svd.fit(self.vectorizer.fit_transform(texts))
        self.scales = np.maximum(np.percentile(structural_features(texts),95,axis=0),1.)
        return self

    def transform(self, questions):
        texts = list(questions)
        semantic = normalize(self.svd.transform(self.vectorizer.transform(texts)))
        structural = np.clip(structural_features(texts) / self.scales,0,1)
        # Explicit intercept feature, also usable by the linear baseline.
        return np.column_stack([semantic,structural,np.ones(len(texts))]).astype(np.float64)

    def save(self, directory):
        directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
        config={'components':self.components,'max_features':self.max_features,'seed':self.seed,
                'vocabulary':{k:int(v) for k,v in self.vectorizer.vocabulary_.items()},
                'feature_count':self.components+7,
                'fit_split':'train','structural':['log_chars','log_words','log_numbers','log_max_number','has_percent','has_dollars'],
                'note':'64 L2-normalized SVD coordinates + 6 scaled question statistics + intercept'}
        (directory/'feature_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
        np.savez_compressed(directory/'feature_parameters.npz',idf=self.vectorizer.idf_,
                            components=self.svd.components_,scales=self.scales)

    @classmethod
    def load(cls, directory):
        directory=Path(directory)
        cfg=json.loads((directory/'feature_config.json').read_text())
        obj=cls(cfg['components'],cfg['max_features'],cfg['seed'])
        obj.vectorizer=TfidfVectorizer(vocabulary=cfg['vocabulary'],min_df=2,
                                       ngram_range=(1,2),sublinear_tf=True)
        with np.load(directory/'feature_parameters.npz',allow_pickle=False) as p:
            obj.vectorizer.idf_=p['idf'].copy()
            obj.svd.components_=p['components'].copy()
            obj.svd.n_features_in_=len(cfg['vocabulary'])
            obj.scales=p['scales'].copy()
        return obj
