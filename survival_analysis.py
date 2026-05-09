# ============================================================
# Survival Analysis | Telco Churn Dataset
# Narek Dilbaryan | Homework 3
# ============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lifelines import (WeibullAFTFitter, LogNormalAFTFitter, LogLogisticAFTFitter,
                       KaplanMeierFitter)
import warnings
warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────
# 1. Load & Prepare Data
# ──────────────────────────────────────────────
df = pd.read_csv('telco.csv')
df['event'] = (df['churn'] == 'Yes').astype(int)
df['T'] = df['tenure']

# Full encoding (for initial model comparison)
cats_all = ['region','marital','ed','retire','gender','voice','internet','forward','custcat']
df_enc = pd.get_dummies(df.drop(columns=['ID','churn','tenure']), columns=cats_all, drop_first=True)
df_enc['T'] = df['T']; df_enc['event'] = df['event']
df_enc[df_enc.select_dtypes('bool').columns] = df_enc.select_dtypes('bool').astype(int)
df_enc.columns = [c.replace(' ','_').replace('-','_') for c in df_enc.columns]

# ──────────────────────────────────────────────
# 2. Fit & Compare AFT Models
# ──────────────────────────────────────────────
models = {
    'Weibull AFT':     WeibullAFTFitter(),
    'LogNormal AFT':   LogNormalAFTFitter(),
    'LogLogistic AFT': LogLogisticAFTFitter()
}
for name, m in models.items():
    m.fit(df_enc, duration_col='T', event_col='event')

print("Model Comparison:")
print(f"{'Model':<18} {'AIC':>10}  {'C-index':>10}")
for name, m in models.items():
    print(f"{name:<18} {m.AIC_:>10.2f}  {m.concordance_index_:>10.4f}")

# Visualize all survival curves
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ax = axes[0]
km = KaplanMeierFitter()
km.fit(df['T'], event_observed=df['event'])
km.plot_survival_function(ax=ax, label='Kaplan-Meier', color='black', linestyle='--', ci_show=False)
t = np.linspace(1, 72, 200)
for (name, m), color in zip(models.items(), ['#e63946','#2a9d8f','#f4a261']):
    mean_row = df_enc.drop(columns=['T','event']).mean().to_frame().T
    sf = m.predict_survival_function(mean_row, times=t)
    ax.plot(t, sf.values.flatten(), label=f"{name} (AIC={m.AIC_:.0f})", color=color)
ax.set_title('AFT Model Comparison (Mean Profile)'); ax.set_xlabel('Tenure (months)')
ax.set_ylabel('S(t)'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax2 = axes[1]
for (cat, grp), col in zip(df.groupby('custcat'), ['#264653','#2a9d8f','#e9c46a','#e63946']):
    km_c = KaplanMeierFitter()
    km_c.fit(grp['T'], event_observed=grp['event'])
    km_c.plot_survival_function(ax=ax2, label=cat, ci_show=False, color=col)
ax2.set_title('KM by Customer Category'); ax2.set_xlabel('Tenure (months)')
ax2.set_ylabel('S(t)'); ax2.legend(fontsize=8); ax2.grid(alpha=0.3)
plt.tight_layout(); plt.savefig('survival_curves.png', dpi=150, bbox_inches='tight')
print("\nSaved: survival_curves.png")

# ──────────────────────────────────────────────
# 3. Final Model: LogNormal AFT (significant features only)
# ──────────────────────────────────────────────
# Significant features identified from initial full model (p < 0.05):
# address, age, custcat, internet, marital, voice
df_final = df[['T','event','address','age','custcat','internet','marital','voice']].copy()
df_final = pd.get_dummies(df_final, columns=['custcat','internet','marital','voice'], drop_first=True)
df_final[df_final.select_dtypes('bool').columns] = df_final.select_dtypes('bool').astype(int)
df_final.columns = [c.replace(' ','_').replace('-','_') for c in df_final.columns]

final_model = LogNormalAFTFitter()
final_model.fit(df_final, duration_col='T', event_col='event')
print(f"\nFinal LogNormal AFT — AIC: {final_model.AIC_:.2f}, C-index: {final_model.concordance_index_:.4f}")
print("\nCoefficients:")
print(final_model.summary[['coef','exp(coef)','p']].to_string())

# ──────────────────────────────────────────────
# 4. CLV Calculation
# ──────────────────────────────────────────────
ARPU = {'Basic service': 30, 'E-service': 40, 'Plus service': 55, 'Total service': 80}  # Monthly $
DISCOUNT_RATE = 0.01  # 1% monthly

df_input = df_final.drop(columns=['T','event'])
predicted_median = final_model.predict_median(df_input)

df_clv = df[['ID','custcat','tenure']].copy()
df_clv['predicted_median_tenure'] = predicted_median.values
df_clv['arpu'] = df_clv['custcat'].map(ARPU)
df_clv['CLV'] = df_clv.apply(
    lambda r: r['arpu'] * (1 - (1/(1+DISCOUNT_RATE))**max(r['predicted_median_tenure'],0)) / DISCOUNT_RATE, axis=1)

print("\nMean CLV by Customer Category:")
print(df_clv.groupby('custcat')['CLV'].mean().round(0))

# ──────────────────────────────────────────────
# 5. At-Risk Subscribers & Retention Budget
# ──────────────────────────────────────────────
sf_now   = np.diag(final_model.predict_survival_function(df_input, times=df['T'].values).values)
sf_plus12 = np.diag(final_model.predict_survival_function(df_input, times=(df['T']+12).values).values)
df_clv['churn_prob_12mo'] = np.where(sf_now > 0, (sf_now - sf_plus12) / sf_now, 0)

at_risk = df_clv[df_clv['churn_prob_12mo'] > 0.30]
print(f"\nAt-risk customers (churn prob >30% in 12mo): {len(at_risk)}")
print(f"At-risk CLV:          ${at_risk['CLV'].sum():>10,.0f}")
print(f"Retention budget (20%): ${0.20*at_risk['CLV'].sum():>9,.0f}")
print(f"\nTotal portfolio CLV:  ${df_clv['CLV'].sum():>10,.0f}")

# CLV plots
fig2, axes2 = plt.subplots(1, 2, figsize=(13, 5))
df_clv.groupby('custcat')['CLV'].mean().sort_values().plot(kind='barh', ax=axes2[0], color='#2a9d8f')
axes2[0].set_title('Mean CLV by Customer Category'); axes2[0].set_xlabel('Mean CLV ($)'); axes2[0].grid(alpha=0.3,axis='x')

for (cat, grp), col in zip(df_clv.groupby('custcat'), ['#264653','#2a9d8f','#e9c46a','#e63946']):
    axes2[1].scatter(grp['predicted_median_tenure'], grp['CLV'], alpha=0.4, label=cat, color=col, s=20)
axes2[1].set_xlabel('Predicted Median Tenure (months)'); axes2[1].set_ylabel('CLV ($)')
axes2[1].set_title('CLV vs Predicted Tenure by Segment'); axes2[1].legend(fontsize=8); axes2[1].grid(alpha=0.3)
plt.tight_layout(); plt.savefig('clv_analysis.png', dpi=150, bbox_inches='tight')
print("\nSaved: clv_analysis.png")

df_clv.to_csv('clv_results.csv', index=False)
print("Saved: clv_results.csv")
