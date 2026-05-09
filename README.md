# Survival Analysis – Telco Churn
**Narek Dilbaryan | Homework 3**

## Overview
Parametric survival (AFT) models are used to analyze churn risk in a telco subscriber dataset (n=1,000). The goal is to estimate customer lifetime, compute Customer Lifetime Value (CLV), and identify high-risk segments for targeted retention.

## Files
| File | Description |
|------|-------------|
| `survival_analysis.py` | Full analysis pipeline |
| `clv_results.csv` | Per-customer CLV and 12-month churn probability |
| `survival_curves.png` | AFT model comparison + KM by custcat |
| `clv_analysis.png` | CLV distributions by segment |
| `requirements.txt` | Python dependencies |

## Usage
```bash
pip install -r requirements.txt
python survival_analysis.py
```

## Key Findings

### Model Comparison
| Model | AIC | C-index |
|-------|-----|---------|
| Weibull AFT | 2964.34 | 0.7838 |
| **LogNormal AFT** | **2954.02** | **0.7872** |
| LogLogistic AFT | 2956.21 | 0.7872 |

**LogNormal AFT** was selected as the final model (lowest AIC, highest C-index, and a heavy-tailed distribution appropriate for telecom churn where many customers stay very long).

### Significant Features (LogNormal AFT, p < 0.05)
| Feature | Exp(coef) | Direction | Interpretation |
|---------|-----------|-----------|----------------|
| `custcat_E_service` | 2.79 | ↑ longer | E-service customers last ~2.8× longer vs Basic |
| `custcat_Total_service` | 2.75 | ↑ longer | Total service customers last ~2.75× longer vs Basic |
| `custcat_Plus_service` | 2.28 | ↑ longer | Plus service customers last ~2.3× longer vs Basic |
| `age` | 1.04 | ↑ longer | Each year of age → 4% longer tenure |
| `address` | 1.04 | ↑ longer | Each year at same address → 4% longer tenure (stability signal) |
| `internet_Yes` | 0.43 | ↓ shorter | Internet subscribers churn ~2.3× faster |
| `voice_Yes` | 0.63 | ↓ shorter | Voice subscribers churn ~1.6× faster |
| `marital_Unmarried` | 0.64 | ↓ shorter | Unmarried customers churn ~1.6× faster |

### CLV by Segment
| Segment | Mean CLV | Median CLV | Total CLV |
|---------|----------|------------|-----------|
| Basic service | $1,281 | $1,058 | $340,773 |
| E-service | $2,746 | $2,825 | $595,914 |
| Plus service | $4,173 | $4,446 | $1,172,645 |
| Total service | $4,168 | $3,781 | $983,558 |

**Most valuable segment:** Plus service and Total service customers, with mean CLV ~$4,150.

### Retention Budget
- At-risk customers (churn probability >30% within 12 months): **63 customers**
- Total CLV at risk: **$38,587**
- Suggested annual retention budget (20% of at-risk CLV): **~$7,717**

## Report

### Findings & Interpretation
The LogNormal AFT model (AIC=2944, C-index=0.78) reveals that subscriber tenure is most strongly shaped by service tier and demographic stability. Customers on bundled service plans (E-service, Plus, Total) survive 2.3–2.8× longer than Basic service customers, likely because switching costs are higher and perceived value is greater with multi-product bundles. Conversely, internet-only or voice-add-on subscribers churn at roughly twice the rate — these may be customers who signed up for promotional rates and have less long-term commitment. Demographic factors also matter: older subscribers and those with longer address tenure (a proxy for life stability) churn significantly less, suggesting that transient, younger customers require more targeted engagement.

### Most Valuable Segments
The most valuable customers combine high ARPU with long predicted tenure: **Plus service** and **Total service** subscribers, both yielding mean CLV around $4,150. E-service customers are moderately valuable ($2,746 mean CLV). "Valuable" here means high CLV — both a function of monthly revenue and duration. To maximize portfolio value, the priority should be retaining Total and Plus service customers, even a small reduction in their churn rate translates to large portfolio gains given their absolute numbers.

### Annual Retention Budget
Assuming the 1,000-record dataset represents the full subscriber base, approximately 63 customers have a >30% probability of churning within the next 12 months, placing roughly $38,600 in CLV at risk. A reasonable retention investment ceiling is **20% of at-risk CLV ≈ $7,700/year** — spent on targeted offers for these customers (discounts, loyalty rewards, proactive service calls). In practice the budget should be higher since this analysis used conservative churn probability thresholds.

### Additional Retention Suggestions
- **Internet subscribers**: Highest churn risk — consider bundling incentives or offering premium tiers.
- **Young & mobile customers**: Younger, unmarried, shorter-address-tenure customers churn faster; target with 12–24 month lock-in offers.
- **Basic service customers**: Despite low CLV, they represent high churn volume (n=50 at-risk); up-selling to E-service would simultaneously reduce churn and increase ARPU.
- **Predictive scoring**: Deploy the model in production to score newly onboarded customers at month 3–6 and trigger proactive retention workflows.
