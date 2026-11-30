import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import toolkit as T
R=Path(__file__).resolve().parents[3]
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.d=T.prepare(T.read_input_csv(R/'data/public/gothenburg/acoustic_hour_subset.csv','Gothenburg example'));cls.m=T.fit(cls.d)
    def test_duplicate_rejected(self):self.assertTrue(T.check(pd.concat([self.d,self.d.iloc[:1]]))['errors'])
    def test_zero_rejected(self):
        d=self.d.copy();d.loc[0,T.Y]=0;self.assertTrue(T.check(d)['errors'])
    def test_fractional_hour_rejected(self):
        d=self.d.copy();d['hour']=d.hour.astype(float);d.loc[0,'hour']=1.5;self.assertTrue(T.check(d)['errors'])
    def test_bad_coordinates(self):
        d=self.d.copy();d.loc[0,'latitude']=100;self.assertTrue(T.check(d)['errors'])
    def test_unknown_station(self):
        d=self.d.iloc[:1].copy();d['site_id_std']='UNKNOWN'
        with self.assertRaises(ValueError):T.predict(self.m,d)
    def test_training_prediction_equivalence(self):np.testing.assert_allclose(T.predict(self.m,self.d),self.m['f']['fittedvalues'],rtol=1e-10)
    def test_unseen_labels_do_not_affect_prediction(self):
        d=self.d.iloc[:10].copy();p=T.predict(self.m,d);d[T.Y]=999;np.testing.assert_array_equal(p,T.predict(self.m,d))
    def test_unobserved_hour_refused(self):
        tr=self.d[self.d.hour!=7];m=T.fit(tr);q=self.d[self.d.hour==7].iloc[:1];out=T.complete(m,tr,q);self.assertTrue(out.conditional_prediction.isna().all())
    def test_periodic_continuity(self):
        q=self.d.iloc[:1].copy();a=q.copy();b=q.copy();a.time_of_day=0;b.time_of_day=24;np.testing.assert_allclose(T.predict(self.m,a),T.predict(self.m,b),rtol=1e-10)
    def test_site_hour_fallback_positional(self):
        tr=pd.DataFrame({'site_id_std':['A','A','B'],'hour':[0,1,0],T.Y:[2,4,100]})
        te=pd.DataFrame({'site_id_std':['A','B'],'hour':[9,9]},index=[50,100])
        np.testing.assert_array_equal(T.baselines(tr,te)['site_hour'],[3,100])
    def test_observed_target_not_imputed(self):
        out=T.complete(self.m,self.d,self.d.iloc[:1][T.KEY]);self.assertEqual(out.route.iloc[0],'observed');self.assertFalse(out.is_model_estimate.iloc[0]);self.assertTrue(out.conditional_prediction.isna().all())
    def test_partial_missing_coordinates_still_checked(self):
        d=self.d.copy();d.loc[0,'latitude']=np.nan;d.loc[1,'latitude']=100;self.assertTrue(T.check(d)['errors'])
    def test_empty_dataset_rejected(self):self.assertTrue(T.check(self.d.iloc[:0])['errors'])
    def test_date_missing_rejected(self):
        d=self.d.iloc[:1].copy();d['date']=None
        with self.assertRaises(ValueError):T.prepare(d)
    def test_canonical_duplicate_detected(self):
        d=pd.concat([self.d.iloc[:1],self.d.iloc[:1]],ignore_index=True);d['date']=['2025-04-01','2025/04/01'];d['hour']=['1','1.0'];self.assertTrue(T.check(d)['errors'])
    def test_numeric_string_normalized(self):
        d=self.d.iloc[:2].copy();d['hour']=d.hour.astype(str);a=T.prepare(d);self.assertTrue(pd.api.types.is_integer_dtype(a.hour))
    def test_predeclared_baseline_no_test_selection(self):
        v=pd.DataFrame({'method':['joint','cyclic_linear','site_mean'],'RMSE':[1.,2.,.1]});route,_=T.decide({},v);self.assertEqual(route,'b_candidate')
    def test_absolute_error_gate(self):
        v=pd.DataFrame({'method':['joint','cyclic_linear'],'RMSE':[2.,3.]});self.assertEqual(T.decide({},v,max_rmse=1)[0],'c')
    def test_absolute_error_can_override_simple_preference(self):
        v=pd.DataFrame({'method':['joint','cyclic_linear'],'RMSE':[1.,1.04]});self.assertEqual(T.decide({},v,max_rmse=1.02)[0],'b_candidate')
    def test_missing_comparator_pending(self):
        self.assertEqual(T.decide({},pd.DataFrame({'method':['joint'],'RMSE':[1.]}))[0],'pending_validation')
    def test_negative_tolerance_rejected(self):
        with self.assertRaises(ValueError):T.decide({},None,tolerance=-1)
    def test_gothenburg_full_subset_fits(self):
        d=T.prepare(pd.read_csv(R/'data/public/gothenburg/acoustic_hour_subset.csv',dtype={'site_id_std':str}))
        self.assertEqual(len(d),3136);self.assertTrue(T.fit(d)['f']['converged'])
    def test_gothenburg_target_demo_completes_masked_rows(self):
        folder=R/'data/public/gothenburg'
        tr=T.prepare(pd.read_csv(folder/'acoustic_hour_demo_train.csv',dtype={'site_id_std':str}))
        targets=pd.read_csv(folder/'acoustic_hour_demo_targets.csv',dtype={'site_id_std':str})
        truth=pd.read_csv(folder/'acoustic_hour_demo_truth.csv',dtype={'site_id_std':str})
        self.assertEqual((len(tr),len(targets),len(truth)),(3104,32,32))
        self.assertFalse(set(map(tuple,tr[T.KEY].astype(str).to_numpy())) & set(map(tuple,targets[T.KEY].astype(str).to_numpy())))
        self.assertEqual(set(map(tuple,targets[T.KEY].astype(str).to_numpy())),set(map(tuple,truth[T.KEY].astype(str).to_numpy())))
        out=T.complete(T.fit(tr),tr,targets)
        self.assertTrue(out.conditional_prediction.notna().all());self.assertTrue(out.is_model_estimate.all())
if __name__=='__main__':unittest.main(verbosity=2)
