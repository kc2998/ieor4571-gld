"""Fei Xue's causal ARIMA forecasts and GLD/cash backtest (moved unchanged from
studies/arima/scripts/gld_arima.py, which now re-exports it). Returns are fractions."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

CANDIDATES = {
 'ARIMA(0,0,0)': ((0,0,0),(0,0,0,0)),
 'ARIMA(1,0,0)': ((1,0,0),(0,0,0,0)),
 'ARIMA(0,0,1)': ((0,0,1),(0,0,0,0)),
 'ARIMA(1,0,1)': ((1,0,1),(0,0,0,0)),
 'SARIMA weekly': ((1,0,0),(1,0,0,5)),
}

def load_data(path):
 d=pd.read_csv(path,parse_dates=['Date']).set_index('Date')
 assert d.index.is_monotonic_increasing and d.index.is_unique
 assert np.isfinite(d[['Open','High','Low','Close','Volume']]).all().all()
 assert (d.Close>0).all()
 d['log_return']=np.log(d.Close).diff()
 d['simple_return']=d.Close.pct_change(fill_method=None)
 return d

def forecast_walk(d,name,start,end,refit_every=21, predictors=None):
 """Forecast at origin close, using only observations up to that close.
 Refit on an expanding history every 21 origins; update states every session.
 Target is the single return from origin+1 close to origin+2 close, not a
 cumulative two-session return. Fit percent log returns for numerical stability.
 """
 order,seasonal=CANDIDATES[name]
 # A return at date i uses predictor returns at i-2, known at both forecast horizons.
 def exog(a,b):
  if predictors is None:
   return {}
  assert a>=3
  return {'exog': x[a-2:b-2]}
 if predictors is not None:
  assert predictors.index.equals(d.index)
  x=predictors.to_numpy()*100
  assert np.isfinite(x[1:]).all()
 first=1 if predictors is None else 3
 targets=np.flatnonzero((d.index>=pd.Timestamp(start))&(d.index<=pd.Timestamp(end)))
 origins=targets-2
 assert len(origins) and origins.min()>200
 rows=[]; audit=[]; fit=None; last=None
 for k,j in enumerate(origins):
  history=d.log_return.iloc[first:j+1].to_numpy()*100
  if k%refit_every==0 or fit is None:
   with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    candidate=SARIMAX(history,**exog(first,j+1),order=order,seasonal_order=seasonal,trend='c',
      enforce_stationarity=True,enforce_invertibility=True).fit(disp=False,maxiter=150)
   converged=bool(candidate.mle_retvals.get('converged',False))
   audit.append({'model':name,'origin':str(d.index[j].date()),'nobs':len(history),
      'converged':converged,'warnings':' | '.join(str(w.message) for w in caught)})
   if not converged:
    # Retry the same specification; no test-based model search.
    with warnings.catch_warnings(record=True):
     candidate=SARIMAX(history,**exog(first,j+1),order=order,seasonal_order=seasonal,trend='c',
       enforce_stationarity=True,enforce_invertibility=True).fit(disp=False,maxiter=400,method='powell')
    if not candidate.mle_retvals.get('converged',False):
     raise RuntimeError(f'Failed fit: {name} at {d.index[j]}')
    audit[-1]['retry_converged']=True
   fit=candidate
  else:
   fit=fit.extend(d.log_return.iloc[last+1:j+1].to_numpy()*100,**exog(last+1,j+1))
  predicted=np.asarray(fit.forecast(steps=2,**exog(j+1,j+3)))/100
  rows.append({'target_date':d.index[j+2],'origin_date':d.index[j],
   'entry_date':d.index[j+1],'forecast_h1':predicted[0],'forecast_h2':predicted[1],
   'historical_mean':history.mean()/100,'actual_log_return':d.log_return.iloc[j+2],
   'actual_simple_return':d.simple_return.iloc[j+2]})
  last=j
 return pd.DataFrame(rows).set_index('target_date'),pd.DataFrame(audit)

def forecast_metrics(frame,column='forecast_h2'):
 y=frame.actual_log_return.to_numpy(); f=frame[column].to_numpy()
 return {'RMSE':np.sqrt(np.mean((y-f)**2)),'MAE':np.mean(abs(y-f)),
         'Direction_accuracy':np.mean((y>0)==(f>0)),'N':len(y)}

def simulate(frame,positions,cost=.0005,cash_annual=0.):
 """At each entry close, charge turnover, then earn the subsequent interval return.
 All portfolios begin in cash. Liquidate at final target close and charge exit.
 Binary positions avoid weight drift. Cash rate is an assumed 252-day effective rate.
 """
 p=np.asarray(positions,dtype=float)
 assert len(p)==len(frame) and np.isin(p,[0,1]).all()
 turnover=np.abs(np.diff(np.r_[0.,p]))
 cash_daily=(1+cash_annual)**(1/252)-1
 gross=p*frame.actual_simple_return.to_numpy()+(1-p)*cash_daily
 factor=(1-cost*turnover)*(1+gross)
 factor[-1]*=1-cost*p[-1]
 net=factor-1
 wealth=np.cumprod(factor)
 peak=np.maximum.accumulate(np.r_[1.,wealth])[1:]
 out=frame[['origin_date','entry_date','actual_simple_return']].copy()
 out['position']=p;out['entry_turnover']=turnover
 out['gross_return']=gross;out['net_return']=net;out['wealth']=wealth
 out['drawdown']=wealth/peak-1
 out['terminal_exit']=0.;out.iloc[-1,out.columns.get_loc('terminal_exit')]=p[-1]
 return out

def performance(bt):
 r=bt.net_return
 vol=r.std(ddof=1)*np.sqrt(252)
 return {'Daily_mean':r.mean(),'Daily_std':r.std(ddof=1),
  'Annualized_mean':r.mean()*252,'Annualized_volatility':vol,
  'Cumulative_return':bt.wealth.iloc[-1]-1,
  'CAGR_252_sessions':bt.wealth.iloc[-1]**(252/len(bt))-1,
  'Maximum_drawdown':bt.drawdown.min(),
  'Sharpe_zero_rate':r.mean()*252/vol if vol>0 else np.nan,
  'GLD_exposure':bt.position.mean(),
  'One_way_transactions':int(bt.entry_turnover.sum()+bt.terminal_exit.sum()),'Sessions':len(bt)}

def ma_positions(d,frame):
 signal=d.Close.rolling(50).mean()>d.Close.rolling(200).mean()
 return signal.reindex(pd.DatetimeIndex(frame.origin_date)).astype(int).to_numpy()

def accounting_checks():
 dates=pd.date_range('2020-01-01',periods=3)
 f=pd.DataFrame({'origin_date':dates-pd.Timedelta(days=2),'entry_date':dates-pd.Timedelta(days=1),
                 'actual_simple_return':[-.1,.2,-.05]},index=dates)
 bh=simulate(f,[1,1,1],cost=.01)
 assert np.isclose(bh.wealth.iloc[-1],.99*.9*1.2*.95*.99)
 assert np.isclose(bh.drawdown.iloc[0],.99*.9-1) # initial capital belongs in peak
 cash=simulate(f,[0,0,0],cost=.01)
 assert (cash.wealth==1).all()
 mixed=simulate(f,[1,0,1],cost=.01)
 assert np.isclose(mixed.wealth.iloc[-1],(.99*.9)*(.99)*(.99*.95*.99))
 assert int(mixed.entry_turnover.sum()+mixed.terminal_exit.sum())==4
 return 'Passed cash, holding, switches, entry/exit cost, and initial-peak drawdown checks.'
