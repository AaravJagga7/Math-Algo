import {averagePrecision} from '../services/research.js'
import {Bars, Chart, Fields} from '../components/Results.jsx'

export default function Evaluation({data,calibrationOnly}){
  const m=data.metrics
  const calibration=data.calibration?.filter(b=>b.n>0)
  if(calibrationOnly)return <><div className="split">
    {calibration && <><Chart title="Calibration" x="Mean predicted probability" y="Observed fraction"
      series={[{name:'Nonempty bins',style:'scatter',points:calibration.map(b=>[b.probability_sum/b.n,b.positives/b.n])},{name:'Identity reference',points:[[0,0],[1,1]]}]}/>
      <Bars title="Calibration bin counts" entries={data.calibration.map(b=>[b.bin*10+'–'+(b.bin+1)*10+'%',b.n])}/></>}
    </div><p>Small bins may be unstable. Fixed-model resampling excludes refitting uncertainty.</p></>
  return <><div className="split"><div className="panel"><h3>Reserved outcomes</h3>
    <div className="confusion">{['tn','fp','fn','tp'].map(k=><div key={k}>{k.toUpperCase()} <b>{m[k]}</b></div>)}</div>
    <p>Rows show actual 0 and 1. Columns show predicted 0 and 1.</p>
    </div><Fields data={{accuracy:m.accuracy,balanced_accuracy:m.balanced_accuracy,precision:m.precision,
      recall:m.recall,specificity:m.specificity,F1:m.f1,ROC_AUC:m.auc,average_precision:averagePrecision(data.pr),log_loss:m.log_loss,Brier:m.brier}}/></div><div className="split">
    {data.roc && <><Chart title="Receiver operating characteristic" x="False positive rate" y="True positive rate" series={[{name:'ROC',points:data.roc}]}/>
    <Chart title="Precision–recall" x="Recall" y="Precision" series={[{name:'PR',points:data.pr}]}/></>}
    </div>{data.errors && <Chart title="Errors by probability bin" x="Predicted probability midpoint" y="Records"
      series={['fp','fn'].map(k=>({name:k.toUpperCase(),points:data.errors[k].map((n,i)=>[(data.errors.edges[i]+data.errors.edges[i+1])/2,n])}))}/>}
    {data.baseline && <details><summary>Constant training prevalence baseline</summary><Fields data={data.baseline}/></details>}
    <p>Previously inspected holdout. Average precision uses recall increments at tied score thresholds.</p></>
}
