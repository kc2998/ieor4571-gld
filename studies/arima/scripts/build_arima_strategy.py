from pathlib import Path
import nbformat as nf
root=Path(__file__).resolve().parents[1]
n=nf.v4.new_notebook();c=[]
def md(s):c.append(nf.v4.new_markdown_cell(s.strip()))
def code(s):c.append(nf.v4.new_code_cell(s.strip()))
md("# GLD ARIMA Forecasting and Cash Allocation\n\n## Summary\n\nValidation selected **ARIMA(1,0,1)** and a **0 bps** threshold. On test endpoints **2024-01-02–2026-11-11**, net return was **69.62%**, versus **90.83%** for buy-and-hold and **93.67%** for MA 50/200. ARIMA's maximum drawdown was **−33.01%**, versus **−28.26%** for buy-and-hold.\n\nARIMA held GLD for **94.6%** of intervals with **80** one-way trades. Test RMSE slightly beat zero forecasts but not historical-mean forecasts. Results do not demonstrate superior timing; assumptions are 5 bps one-way costs and zero cash interest.")
md("## Methods\n\n**Timing:** At close t, forecast the single-session return from **t+1 close to t+2 close** (h=2). Trade at t+1 close and earn that interval's return. This is not a cumulative two-session forecast. Positions are 100% GLD or cash, without leverage or shorting.\n\n- **Split:** train 2015–2021; validate 2022–2023; test 2024–2026-11-11.\n- **Candidates:** ARIMA(0,0,0), (1,0,0), (0,0,1), (1,0,1), and SARIMA(1,0,0)×(1,0,0,5), all with constants. Fit percent log returns without extra differencing.\n- **Updates:** expanding-window refits every 21 origins; daily state updates use available history only.\n- **Selection:** lowest validation h=2 RMSE, then highest validation net Sharpe among thresholds 0, 5, 10 bps. Hold GLD only above the threshold. Model ties follow candidate order; threshold ties favor the lowest. If all portfolios have constant returns, use zero.\n- **Accounting:** start in cash; charge 5 bps per one-way trade, including terminal liquidation. Base cash return is 0%. Validation and test accounts are separate.\n- **Metrics:** 252-session annualization; Sharpe uses a zero reference rate. Annualized arithmetic mean differs from CAGR.\n\nFive models and three thresholds are compared without test-based tuning; validation overfitting remains possible. Closing execution assumes attainable prices and omits variable spreads, auction slippage, and taxes. Data provenance and adjustments remain unverified.\n\nRun from the project directory with `.venv-eda/bin/python`; dependencies: `requirements-eda.txt`; engine: `scripts/gld_arima.py`.")
code('''from pathlib import Path
import sys, json, hashlib, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from scipy.stats import kruskal
from statsmodels.tsa.stattools import adfuller, kpss, acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX
from IPython.display import display, Markdown
sys.path.insert(0,str(Path('scripts').resolve()))
from gld_arima import (CANDIDATES, load_data, forecast_walk, forecast_metrics,
                       simulate, performance, ma_positions, accounting_checks)
OUT=Path('arima_outputs');OUT.mkdir(exist_ok=True)
DATA=Path('../../data/raw/GLD_daily_2015_2026.csv')
TRAIN_END='2021-12-31'; VALID_START='2022-01-03'; VALID_END='2023-12-29'
TEST_START='2024-01-02'; COST=.0005
THRESHOLDS=[0.,.0005,.001]
plt.rcParams.update({'figure.figsize':(11,4.5),'figure.dpi':120,'font.size':11,
 'axes.grid':True,'grid.alpha':.18,'axes.spines.top':False,'axes.spines.right':False})
def show(fig,name):
 fig.savefig(OUT/name,dpi=145,bbox_inches='tight');plt.show();plt.close(fig)
def note(s):display(Markdown(s))
d=load_data(DATA);train=d.loc[:TRAIN_END];tr=train.log_return.dropna()
print('Data range:',d.index[0].date(),'to',d.index[-1].date())
print(accounting_checks())
print('Training price rows:',len(train),'| Training return rows:',len(tr))''')
md('## Trend and seasonality\n\nUse training-only ADF/KPSS tests, weekday/month means, and return ACF at lags 5, 21, and 252. Log prices include constant+trend; returns include a constant.\n\nError bars (±1.96 SE) and Kruskal–Wallis tests are exploratory, not robust evidence of recurring seasonality. Calendar groups differ from fixed-session cycles. The weekly candidate must also compete on validation accuracy.')
code('''rows=[]
for label,s,reg in [('Log price',np.log(train.Close),'ct'),('Log return',tr,'c')]:
 with warnings.catch_warnings():
  warnings.simplefilter('ignore')
  a=adfuller(s,regression=reg,autolag='AIC');k=kpss(s,regression=reg,nlags='auto')
 rows.append({'Series':label,'ADF statistic':a[0],'ADF p':a[1],
              'KPSS statistic':k[0],'KPSS p bound': '<=0.01' if k[1]<=.01 else ('>=0.10' if k[1]>=.1 else str(k[1]))})
stationarity=pd.DataFrame(rows);display(stationarity);stationarity.to_csv(OUT/'stationarity.csv',index=False)
ac=acf(tr,nlags=252,fft=True)
season_lags=pd.DataFrame({'Lag':[5,21,252],'Return ACF':ac[[5,21,252]]})
display(season_lags);season_lags.to_csv(OUT/'seasonal_lags.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
season_tests=[]
for ax,group,labels,title in [(axes[0],tr.index.dayofweek,['Mon','Tue','Wed','Thu','Fri'],'Weekday'),
 (axes[1],tr.index.month,[str(i) for i in range(1,13)],'Calendar month')]:
 g=tr.groupby(group);stats=g.agg(['mean','std','count']);err=1.96*stats['std']/np.sqrt(stats['count'])
 ax.errorbar(range(len(stats)),stats['mean']*100,yerr=err*100,fmt='o',color='#176B8A',capsize=3)
 ax.axhline(0,color='black',lw=.8);ax.set_xticks(range(len(labels)),labels)
 ax.set(title=f'{title} means | Training 2015–2021',ylabel='Mean daily log return (%)')
 kw=kruskal(*[v.to_numpy() for _,v in g]);season_tests.append({'Grouping':title,'Kruskal statistic':kw.statistic,'p':kw.pvalue})
show(fig,'01_seasonality.png')
display(pd.DataFrame(season_tests))
note('Log-price trends are handled by modeling log differences. A constant in the return model allows a long-run average return; it is not a guarantee of a continuing price trend. Calendar patterns and isolated autocorrelation peaks are hypotheses, not established profitable signals.')''')
md('## Validation forecasts\n\nUse information available at each forecast origin; retain origin, entry, and target dates in the ledger. Errors are in log-return units. Zero forecasts count as “not positive” for direction accuracy. Lower forecast error does not guarantee better trading returns.')
code('''validation={}; audits=[];scores=[]
for name in CANDIDATES:
 print('Validation forecasts:',name,flush=True)
 frame,audit=forecast_walk(d,name,VALID_START,VALID_END)
 validation[name]=frame;audits.append(audit)
 frame.to_csv(OUT/('validation_'+name.replace('/','_').replace(' ','_')+'.csv'))
 scores.append({'Model':name,**forecast_metrics(frame)})
validation_scores=pd.DataFrame(scores).set_index('Model')
selected=validation_scores.RMSE.idxmin()
v=validation[selected].copy();v['zero']=0.
comparison=pd.concat([validation_scores,pd.DataFrame({
 'Zero return':forecast_metrics(v,'zero'),
 'Historical mean':forecast_metrics(v,'historical_mean')}).T])
display(comparison.style.format({'RMSE':'{:.6f}','MAE':'{:.6f}','Direction_accuracy':'{:.2%}','N':'{:.0f}'}))
comparison.to_csv(OUT/'validation_forecast_scores.csv')
note(f'**Frozen forecast-model choice:** {selected}, selected by validation h=2 RMSE. Baseline comparisons are reported even when they outperform the selected ARIMA-family model.')''')
md('### GLD/cash rule\n\nThe threshold is a decision rule, not an exact cost break-even level. Charge turnover when positions change and a final sale if invested.\n\nNet factor = `(1 − cost × turnover) × (1 + position × GLD_return + (1 − position) × cash_return)`, with terminal exit cost applied separately. Drawdown includes initial capital.')
code('''threshold_rows=[]
for threshold in THRESHOLDS:
 bt=simulate(v,(v.forecast_h2>threshold).astype(int),cost=COST)
 threshold_rows.append({'Threshold':threshold,**performance(bt)})
threshold_table=pd.DataFrame(threshold_rows).set_index('Threshold')
rank=threshold_table.Sharpe_zero_rate.dropna().sort_values(ascending=False,kind='stable')
threshold=float(rank.index[0]) if len(rank) else 0.
display(threshold_table.round(5));threshold_table.to_csv(OUT/'validation_thresholds.csv')
selection={'model':selected,'threshold':threshold,'refit_every':21,'one_way_cost':COST,
 'cash_annual':0.,'selection_rule':'validation h2 RMSE, then validation net Sharpe',
 'validation_start':VALID_START,'validation_end':VALID_END,'test_start':TEST_START,
 'test_end':str(d.index[-1].date()),'sha256':hashlib.sha256(DATA.read_bytes()).hexdigest()}
(OUT/'frozen_selection.json').write_text(json.dumps(selection,indent=2))
note(f'**Frozen allocation threshold:** {threshold*10000:.0f} bps. The test phase below uses this choice without adjustment.')''')
md('### Test forecasts and residuals\n\nFreeze model and threshold before testing. New observations enter later fits only after becoming available. Training residual diagnostics are descriptive and do not trigger retuning.')
code('''test,audit=forecast_walk(d,selected,TEST_START,str(d.index[-1].date()))
audits.append(audit);test['zero']=0.
test.to_csv(OUT/'test_forecast_ledger.csv')
test_scores=pd.DataFrame({selected:forecast_metrics(test),
 'Historical mean':forecast_metrics(test,'historical_mean'),'Zero return':forecast_metrics(test,'zero')}).T
display(test_scores);test_scores.to_csv(OUT/'test_forecast_scores.csv')
order,seasonal=CANDIDATES[selected]
with warnings.catch_warnings():
 warnings.simplefilter('ignore')
 train_fit=SARIMAX(tr.to_numpy()*100,order=order,seasonal_order=seasonal,trend='c').fit(disp=False,maxiter=400)
residuals=np.asarray(train_fit.resid)[10:]
model_df=sum(order[::2])+sum(seasonal[:3:2])
residual_check=acorr_ljungbox(residuals,lags=[10,20],model_df=model_df,return_df=True)
display(residual_check);residual_check.to_csv(OUT/'training_residual_ljung_box.csv')
all_audit=pd.concat(audits,ignore_index=True);all_audit.to_csv(OUT/'fit_audit.csv',index=False)
print('Refit records:',len(all_audit),'| Initial fits requiring retry:',int((~all_audit.converged).sum()))
fig,ax=plt.subplots(figsize=(11,4.5),layout='constrained')
ax.plot(test.index,test.actual_log_return*100,color='#888888',lw=.6,label='Actual interval return')
ax.plot(test.index,test.forecast_h2*100,color='#176B8A',lw=1,label='ARIMA-family h=2 forecast')
ax.set(title='Forecasts and realized log returns | Frozen test period',xlabel='Return end date',ylabel='Log return (%)')
ax.legend();show(fig,'02_test_forecasts.png')''')
md('### Portfolio comparisons\n\nAll portfolios share evaluation intervals, execution delay, and trading costs. MA 50/200 uses fixed windows; cash earns 0%. The historical-mean rule uses the selected threshold and, in this run, exactly matches buy-and-hold.')
code('''positions={
 'ARIMA cash/GLD':(test.forecast_h2>threshold).astype(int).to_numpy(),
 'Buy and hold GLD':np.ones(len(test),dtype=int),
 'MA 50/200':ma_positions(d,test),
 'Historical mean rule':(test.historical_mean>threshold).astype(int).to_numpy(),
 'Cash':np.zeros(len(test),dtype=int)}
portfolios={name:simulate(test,p,cost=COST) for name,p in positions.items()}
metrics=pd.DataFrame({name:performance(bt) for name,bt in portfolios.items()}).T
metrics.to_csv(OUT/'test_portfolio_metrics.csv');display(metrics[['Cumulative_return','Annualized_volatility','Maximum_drawdown','Sharpe_zero_rate','GLD_exposure','One_way_transactions']].rename(columns={
 'Cumulative_return':'Net cumulative','Annualized_volatility':'Annual volatility','Maximum_drawdown':'Max drawdown',
 'Sharpe_zero_rate':'Sharpe','GLD_exposure':'GLD exposure','One_way_transactions':'Trades'}).style.format({
 'Net cumulative':'{:.2%}','Annual volatility':'{:.2%}','Max drawdown':'{:.2%}',
 'Sharpe':'{:.3f}','GLD exposure':'{:.1%}','Trades':'{:.0f}'}))
for name,bt in portfolios.items():bt.to_csv(OUT/('portfolio_'+name.replace('/','_').replace(' ','_')+'.csv'))
fig,axes=plt.subplots(2,1,figsize=(11,8),sharex=True,layout='constrained')
colors=['#176B8A','#AC6200','#7C3F98','#397548','#777777']
for (name,bt),color,style in zip(portfolios.items(),colors,['-','-','--',':','--']):
 # Include starting wealth at the first entry date.
 dates=pd.DatetimeIndex([test.entry_date.iloc[0]]).append(bt.index)
 axes[0].plot(dates,np.r_[1,bt.wealth],label=name,color=color,ls=style,lw=1.3)
 axes[1].plot(dates,np.r_[0,bt.drawdown],label=name,color=color,ls=style,lw=1.1)
axes[0].set(title='Net portfolio wealth | Frozen test period',ylabel='Wealth per initial $1')
axes[0].legend(fontsize=9)
axes[1].set(title='Net drawdowns | Starting capital included',ylabel='Drawdown',xlabel='Date')
axes[1].yaxis.set_major_formatter(PercentFormatter(1));show(fig,'03_wealth_drawdown.png')
# Summarize exposure first; retain the full holding timeline for context.
import matplotlib.dates as mdates
allocation = portfolios['ARIMA cash/GLD']
held = allocation.position.to_numpy().astype(int)
starts = mdates.date2num(pd.to_datetime(allocation.entry_date).to_numpy())
ends = mdates.date2num(allocation.index.to_numpy())
assert np.all(ends > starts) and np.allclose(starts[1:], ends[:-1])
counts = np.array([(held == 1).sum(), (held == 0).sum()])
shares = counts / len(held) * 100
cash_runs = int(((held == 0) & (np.r_[1, held[:-1]] != 0)).sum())
colors = ['#176B8A', '#E5A33D']
fig, axes = plt.subplots(2, 1, figsize=(11, 5.6), gridspec_kw={'height_ratios':[2,1]})
fig.subplots_adjust(left=.1, right=.95, top=.76, bottom=.16, hspace=.8)
fig.suptitle(f'The strategy held GLD for {shares[0]:.1f}% of trading periods',
             fontsize=15, x=.1, ha='left', y=.98)
explanation = (f'It switched to cash {cash_runs} times, each for one trading period, before returning to GLD.'
               if cash_runs == counts[1] and held[0] == 1 and held[-1] == 1
               else f'Cash was held for {counts[1]} trading periods across {cash_runs} separate spells.')
fig.text(.1,.90,explanation,fontsize=10.5,color='#444444')
ax = axes[0]
ax.barh([1,0],shares,height=.48,color=colors)
ax.set_yticks([1,0],['GLD','Cash'])
ax.set_xlim(0,115)
for y,share,count in zip([1,0],shares,counts):
    ax.text(share+1.5,y,f'{share:.1f}% ({count} periods)',va='center',fontsize=11)
ax.set_title('Share of 719 trading periods' if len(held)==719 else f'Share of {len(held)} trading periods',
             loc='left',fontsize=11,pad=10)
ax.set_xticks([])
ax.grid(False)
for spine in ax.spines.values():spine.set_visible(False)
ax = axes[1]
for state,color,hatch in [(1,colors[0],None),(0,colors[1],'///')]:
    spans=[(starts[i],ends[i]-starts[i]) for i in range(len(held)) if held[i]==state]
    ax.broken_barh(spans,(.3,.4),facecolors=color,
                  edgecolors='#5E420E' if state==0 else color,linewidth=0,hatch=hatch)
ax.set_xlim(starts[0],ends[-1]);ax.set_ylim(0,1);ax.set_yticks([])
ax.set_title('When the strategy held GLD (blue) or cash (orange)',loc='left',fontsize=11,pad=10)
ax.xaxis_date();ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7]))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.grid(False)
for spine in ['left','right','top']:ax.spines[spine].set_visible(False)
ax.spines['bottom'].set_color('#BBBBBB')
fig.text(.1,.035,'One trading period = one close-to-close holding interval. Timeline widths include weekends.',
         fontsize=9,color='#555555')
show(fig,'04_allocations.png')
note(f"The ARIMA account is invested in GLD for {metrics.loc['ARIMA cash/GLD','GLD_exposure']:.1%} of test intervals and makes "
     f"{metrics.loc['ARIMA cash/GLD','One_way_transactions']:.0f} one-way transactions, including initial entry and terminal liquidation where applicable.")''')
md('### Sensitivity\n\nKeep positions fixed while varying one-way costs (0, 5, 10 bps) and annual cash interest (0%, 3%). The 3% rate is a constant scenario, converted over 252 sessions—not historical Treasury data. No strategy is reselected.')
code('''sensitivity=[]
for cost in [0.,.0005,.001]:
 for cash_rate in [0.,.03]:
  for name in ['ARIMA cash/GLD','Buy and hold GLD','MA 50/200']:
   sensitivity.append({'Portfolio':name,'Cost_bps':cost*10000,'Cash_annual':cash_rate,
      **performance(simulate(test,positions[name],cost=cost,cash_annual=cash_rate))})
sensitivity=pd.DataFrame(sensitivity)
display(sensitivity[['Portfolio','Cost_bps','Cash_annual','Cumulative_return','Annualized_volatility','Maximum_drawdown']].round(5))
sensitivity.to_csv(OUT/'sensitivity.csv',index=False)''')
md('## Verification\n\nCheck entry/switch/exit costs, cash and holding portfolios, initial-capital drawdowns, and `origin < entry < target`. Removing future data must leave earlier forecasts unchanged. Reconcile buy-and-hold wealth with its price ratio and two transaction costs.')
code('''print(accounting_checks())
short_end=v.index[9]
short,_=forecast_walk(d.loc[:short_end],selected,VALID_START,str(short_end.date()))
assert np.allclose(short.forecast_h2,v.loc[short.index,'forecast_h2'],rtol=1e-9,atol=1e-10)
assert (test.origin_date<test.entry_date).all()
assert (test.entry_date.to_numpy()<test.index.to_numpy()).all()
expected_bh=d.Close.loc[test.index[-1]]/d.Close.loc[test.entry_date.iloc[0]]*(1-COST)**2
assert np.isclose(portfolios['Buy and hold GLD'].wealth.iloc[-1],expected_bh)
assert all(bt.index.equals(test.index) for bt in portfolios.values())
assert all(np.isfinite(bt.net_return).all() for bt in portfolios.values())
assert hashlib.sha256(DATA.read_bytes()).hexdigest()==selection['sha256']
print('Passed prefix invariance, strict chronology, common intervals, buy-and-hold reconciliation, and source integrity.')''')
md('## Conclusion and limitations\n\nARIMA remained mostly invested but earned less and had a deeper drawdown than buy-and-hold. Historical-mean forecasts also had lower test RMSE. This run does not establish useful ARIMA timing or stable seasonality.\n\nLimitations: one asset and split, limited model search, selection uncertainty, assumed execution/costs, unverified data adjustments, and no formal performance-significance test. Verify the retained **−10.27% return on 2026-01-30** and surrounding prices before final submission. No rule was retuned on test results.')
code('''a=metrics.loc['ARIMA cash/GLD'];b=metrics.loc['Buy and hold GLD']
forecast_better=test_scores.loc[selected,'RMSE']<test_scores.loc['Zero return','RMSE']
portfolio_better=a.Cumulative_return>b.Cumulative_return
note(f"**Selected specification:** {selected}; allocation threshold {threshold*10000:.0f} bps. "
 f"Test endpoints: {test.index[0]:%Y-%m-%d} to {test.index[-1]:%Y-%m-%d}. "
 f"First actual entry: {test.entry_date.iloc[0]:%Y-%m-%d}.\\n\\n"
 f"**Forecast comparison:** selected-model test RMSE is {test_scores.loc[selected,'RMSE']:.6f}, "
 f"versus {test_scores.loc['Zero return','RMSE']:.6f} for zero returns "
 f"({'lower' if forecast_better else 'not lower'}).\\n\\n"
 f"**Portfolio comparison:** net cumulative return is {a.Cumulative_return:.2%} versus {b.Cumulative_return:.2%} "
 f"for buy-and-hold ({'higher' if portfolio_better else 'not higher'}). "
 f"ARIMA annualized volatility is {a.Annualized_volatility:.2%}, and maximum drawdown is {a.Maximum_drawdown:.2%}. "
 f"These are historical, cost-assumption-dependent outcomes, not evidence of guaranteed future profitability.")
print('Completed. Forecast ledgers, fit audit, frozen choices, metrics, and plots saved in arima_outputs/.')''')
n.cells=c;n.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}}
nf.validate(n);nf.write(n,root/'02_gld_arima_strategy.ipynb');print('Created',len(c),'cells')
