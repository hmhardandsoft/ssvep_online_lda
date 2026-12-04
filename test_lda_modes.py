"""Both stacking modes retain the same deployment model structure."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from online_core import Config, EdgeModelBank, Epoch


class ModeTests(unittest.TestCase):
    def test_invalid_mode(self):
        with self.assertRaisesRegex(ValueError, 'lda_score_mode'):
            Config(lda_score_mode='unknown').validate()

    def test_in_sample_matches_reference_without_group_fold_requirement(self):
        cfg = replace(Config(), lda_score_mode='in_sample', window_size=8,
                      eeg_channels=(0,), bands=((5.,95.),(12.,95.)), min_samples=2)
        rng=np.random.default_rng(92)
        x=rng.normal(size=(32,2,1,4)); y=np.repeat(np.arange(4),8)
        bank=EdgeModelBank(cfg)
        for edge in range(4):
            for sample,label in zip(x,y):
                bank.collect(Epoch(edge,100,96,104,sample,int(label),int(label),True,False))
        real_fit=LinearDiscriminantAnalysis.fit
        calls=[]
        def counting_fit(model,a,b):
            calls.append((len(a),a.shape[1]))
            return real_fit(model,a,b)
        with patch.object(bank,'_oof_assignment',side_effect=AssertionError('in-sample must not split folds')), \
             patch.object(LinearDiscriminantAnalysis,'fit',counting_fit):
            self.assertTrue(bank.ready())
            bank.fit()
        self.assertEqual(len(calls),4*(2+1))
        self.assertEqual(bank.stacking['method'],'in_sample')
        self.assertEqual(bank.stacking['n_splits'],0)
        self.assertEqual(bank.stacking['segment_folds'],[])
        features=[]; test_features=[]; test=rng.normal(size=(2,1,4))
        for b in range(2):
            base=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto').fit(x[:,b].reshape(32,-1),y)
            features.append(base.decision_function(x[:,b].reshape(32,-1)))
            test_features.append(base.decision_function(test[b].reshape(1,-1)))
        final=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto').fit(np.concatenate(features,axis=1),y)
        expected=final.decision_function(np.concatenate(test_features,axis=1))[0]
        for edge in range(4):
            label,scores=bank.predict(edge,test)
            np.testing.assert_allclose(scores,expected)
            self.assertEqual(label,int(np.argmax(expected)))
        with self.assertRaises(RuntimeError):
            bank.fit()


if __name__=='__main__':
    unittest.main()
