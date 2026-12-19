import {averagePrecision,trapezoidArea} from '../services/research.js'
import {Bars, Chart, Confusion, Fields, Scores} from '../components/Results.jsx'

export default function Evaluation({data,calibrationOnly}){
  const m=data.metrics
  const calibration=data.calibration?.filter(b=>b.n>0)
  if(calibrationOnly)return <><div className="split">
    {calibration && <><Chart title="Calibration" x="Mean predicted probability" y="Observed fraction"
      series={[{name:'Nonempty bins',style:'scatter',points:calibration.map(b=>[b.probability_sum/b.n,b.positives/b.n])},{name:'Identity reference',points:[[0,0],[1,1]]}]}/>
      <Bars title="Calibration bin counts" entries={data.calibration.map(b=>[b.bin*10+'–'+(b.bin+1)*10+'%',b.n])}/></>}
    </div><p>Small bins may be unstable. Fixed-model resampling excludes refitting uncertainty.</p></>
  return <><div className="split"><div className="panel"><h3>Reserved outcomes</h3>
    <Confusion tn={m.tn} fp={m.fp} fn={m.fn} tp={m.tp}/>
    </div><Scores items={[
      ['Accuracy',m.accuracy,'percent'],
      ['Balanced accuracy',m.balanced_accuracy,'percent'],
      ['Precision',m.precision,'percent'],
      ['Recall',m.recall,'percent'],
      ['Specificity',m.specificity,'percent'],
      ['F1 score',m.f1,'percent'],
      ['ROC-AUC',m.auc],
      ['Average precision',averagePrecision(data.pr),'plain','Step-wise recall increments'],
      ['PR-AUC (trapezoidal)',trapezoidArea(data.pr)],
      ['Log loss',m.log_loss],
      ['Brier score',m.brier],
    ]}/></div><div className="split">
    {data.roc && <><Chart title="Receiver operating characteristic" x="False positive rate" y="True positive rate" series={[{name:'ROC',points:data.roc}]}/>
    <Chart title="Precision–recall" x="Recall" y="Precision" series={[{name:'PR',points:data.pr}]}/></>}
    </div>{data.errors && <Chart title="Errors by probability bin" x="Predicted probability midpoint" y="Records"
      series={['fp','fn'].map(k=>({name:k.toUpperCase(),points:data.errors[k].map((n,i)=>[(data.errors.edges[i]+data.errors.edges[i+1])/2,n])}))}/>}
    {data.baseline && <details><summary>Constant training prevalence baseline</summary><Fields data={data.baseline}/></details>}
    <p>Reserved holdout evaluation for the locked model. Average precision uses step-wise recall increments and differs from trapezoidal PR-AUC.</p></>
}
