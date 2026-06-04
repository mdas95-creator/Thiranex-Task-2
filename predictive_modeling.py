import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, roc_curve, auc,
                              precision_score, recall_score, f1_score)
import warnings
warnings.filterwarnings('ignore')

print("=" * 65)
print("   TASK 2: PREDICTIVE MODELING USING MACHINE LEARNING")
print("=" * 65)

# ============================================================
# STEP 1: GENERATE DATASET (Customer Churn Prediction)
# ============================================================
np.random.seed(42)
n = 1000

age         = np.random.randint(18, 70, n)
tenure      = np.random.randint(1, 72, n)          # months
monthly_fee = np.random.uniform(20, 120, n).round(2)
num_products= np.random.randint(1, 5, n)
support_calls=np.random.randint(0, 10, n)
satisfaction= np.random.randint(1, 6, n)
has_contract= np.random.choice([0, 1], n, p=[0.4, 0.6])
internet_gb = np.random.uniform(5, 200, n).round(1)

# Churn logic: realistic business rules
churn_prob = (
    0.15
    + 0.25 * (satisfaction <= 2).astype(float)
    + 0.20 * (support_calls >= 7).astype(float)
    + 0.15 * (tenure <= 6).astype(float)
    + 0.15 * (monthly_fee >= 90).astype(float)
    - 0.20 * has_contract
    - 0.10 * (num_products >= 3).astype(float)
    + np.random.normal(0, 0.05, n)
)
churn_prob = np.clip(churn_prob, 0.02, 0.98)
churn = (np.random.rand(n) < churn_prob).astype(int)

df = pd.DataFrame({
    'Age': age, 'Tenure_Months': tenure,
    'Monthly_Fee': monthly_fee, 'Num_Products': num_products,
    'Support_Calls': support_calls, 'Satisfaction_Score': satisfaction,
    'Has_Contract': has_contract, 'Internet_GB': internet_gb,
    'Churn': churn
})

print(f"\nDataset Shape: {df.shape}")
print(f"Churn Rate: {churn.mean()*100:.1f}%  |  No Churn: {(1-churn).mean()*100:.1f}%")
print(f"\nFeature Summary:\n{df.describe().round(2).to_string()}")

# ============================================================
# STEP 2: PREPROCESSING
# ============================================================
X = df.drop('Churn', axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"\nTrain size: {len(X_train)} | Test size: {len(X_test)}")

# ============================================================
# STEP 3: TRAIN 3 MODELS
# ============================================================
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree':       DecisionTreeClassifier(max_depth=6, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
}

results = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    Xtr = X_train_sc if name == 'Logistic Regression' else X_train
    Xte = X_test_sc  if name == 'Logistic Regression' else X_test

    model.fit(Xtr, y_train)
    y_pred  = model.predict(Xte)
    y_proba = model.predict_proba(Xte)[:, 1]

    cv_scores = cross_val_score(model,
                    X_train_sc if name=='Logistic Regression' else X_train,
                    y_train, cv=cv, scoring='accuracy')

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    cm = confusion_matrix(y_test, y_pred)

    results[name] = {
        'model': model, 'y_pred': y_pred, 'y_proba': y_proba,
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'roc_auc': roc_auc, 'fpr': fpr, 'tpr': tpr,
        'cm': cm, 'cv_mean': cv_scores.mean(), 'cv_std': cv_scores.std()
    }
    print(f"\n{'─'*50}")
    print(f"  {name}")
    print(f"  Accuracy : {results[name]['accuracy']*100:.2f}%")
    print(f"  Precision: {results[name]['precision']*100:.2f}%")
    print(f"  Recall   : {results[name]['recall']*100:.2f}%")
    print(f"  F1-Score : {results[name]['f1']*100:.2f}%")
    print(f"  ROC-AUC  : {results[name]['roc_auc']:.4f}")
    print(f"  CV Acc   : {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")

# Best model
best_name = max(results, key=lambda k: results[k]['roc_auc'])
print(f"\n🏆 Best Model: {best_name} (AUC={results[best_name]['roc_auc']:.4f})")

# Feature importances (Random Forest)
rf_imp = pd.Series(
    results['Random Forest']['model'].feature_importances_,
    index=X.columns).sort_values(ascending=False)

# ============================================================
# STEP 4: VISUALIZATIONS
# ============================================================
C = {'p':'#1A3C5E','s':'#2E86AB','a':'#A8DADC','l':'#E8F4F8','bg':'#F5F9FC',
     'dk':'#0D1F2D','r':'#E63946','o':'#F4A261','g':'#2D6A4F','pu':'#6A4C93',
     'gr':'#95A5A6'}

plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})

fig = plt.figure(figsize=(20, 26))
fig.patch.set_facecolor(C['bg'])
fig.text(0.5, 0.99, '🤖 Predictive Modeling — Customer Churn Prediction',
         fontsize=26, fontweight='bold', ha='center', va='top', color=C['dk'])
fig.text(0.5, 0.975,
         'Algorithms: Logistic Regression  |  Decision Tree  |  Random Forest   '
         f'   Dataset: {n} customers   |   Best Model: {best_name}',
         fontsize=12, ha='center', va='top', color=C['s'])

gs = GridSpec(4, 3, figure=fig, hspace=0.44, wspace=0.33,
              top=0.965, bottom=0.03, left=0.07, right=0.97)

model_names  = list(results.keys())
short_names  = ['Log. Reg.', 'Dec. Tree', 'Rand. Forest']
bar_colors   = [C['s'], C['o'], C['g']]

# 1 — Accuracy Comparison
ax = fig.add_subplot(gs[0, 0])
accs = [results[m]['accuracy']*100 for m in model_names]
bars = ax.bar(short_names, accs, color=bar_colors, edgecolor='white', linewidth=1.2)
for b, v in zip(bars, accs):
    ax.text(b.get_x()+b.get_width()/2., b.get_height()+0.3, f'{v:.1f}%',
            ha='center', fontsize=10, fontweight='bold')
ax.set_ylim(0, 105); ax.set_ylabel('Accuracy (%)'); ax.set_facecolor('#fff')
ax.set_title('Model Accuracy Comparison', fontsize=11, fontweight='bold', color=C['dk'])

# 2 — ROC Curves
ax = fig.add_subplot(gs[0, 1])
for name, col in zip(model_names, bar_colors):
    r = results[name]
    ax.plot(r['fpr'], r['tpr'], color=col, lw=2,
            label=f"{name.split()[0]} (AUC={r['roc_auc']:.3f})")
ax.plot([0,1],[0,1],'--', color=C['gr'], lw=1.2, label='Random (AUC=0.500)')
ax.fill_between(results['Random Forest']['fpr'],
                results['Random Forest']['tpr'], alpha=0.08, color=C['g'])
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves — All Models', fontsize=11, fontweight='bold', color=C['dk'])
ax.legend(fontsize=8); ax.set_facecolor('#fff')

# 3 — Metrics Radar (bar grouped)
ax = fig.add_subplot(gs[0, 2])
metrics = ['Accuracy','Precision','Recall','F1','ROC-AUC']
x = np.arange(len(metrics)); w = 0.22
for i, (name, col) in enumerate(zip(model_names, bar_colors)):
    r = results[name]
    vals = [r['accuracy'], r['precision'], r['recall'], r['f1'], r['roc_auc']]
    ax.bar(x + i*w, vals, w, label=name.split()[0]+' '+name.split()[1] if len(name.split())>1 else name,
           color=col, edgecolor='white', alpha=0.9)
ax.set_xticks(x+w); ax.set_xticklabels(metrics, fontsize=8)
ax.set_ylim(0, 1.1); ax.set_ylabel('Score')
ax.set_title('All Metrics Comparison', fontsize=11, fontweight='bold', color=C['dk'])
ax.legend(fontsize=7); ax.set_facecolor('#fff')

# 4,5,6 — Confusion Matrices
for idx, (name, col) in enumerate(zip(model_names, bar_colors)):
    ax = fig.add_subplot(gs[1, idx])
    cm = results[name]['cm']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                linewidths=1, linecolor='white',
                xticklabels=['No Churn','Churn'], yticklabels=['No Churn','Churn'],
                annot_kws={'size':13,'weight':'bold'})
    ax.set_title(f'Confusion Matrix\n{name}', fontsize=11, fontweight='bold', color=C['dk'])
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')

# 7 — Feature Importance (Random Forest)
ax = fig.add_subplot(gs[2, 0])
colors_fi = [C['g'] if v == rf_imp.max() else C['s'] for v in rf_imp.values]
bars_fi = ax.barh(rf_imp.index[::-1], rf_imp.values[::-1], color=colors_fi[::-1], edgecolor='white')
for b, v in zip(bars_fi, rf_imp.values[::-1]):
    ax.text(b.get_width()+0.002, b.get_y()+b.get_height()/2, f'{v:.3f}', va='center', fontsize=8)
ax.set_title('Feature Importance (Random Forest)', fontsize=11, fontweight='bold', color=C['dk'])
ax.set_xlabel('Importance Score'); ax.set_facecolor('#fff')

# 8 — Cross-Validation Scores
ax = fig.add_subplot(gs[2, 1])
cv_means = [results[m]['cv_mean']*100 for m in model_names]
cv_stds  = [results[m]['cv_std']*100 for m in model_names]
bars8 = ax.bar(short_names, cv_means, color=bar_colors, edgecolor='white',
               yerr=cv_stds, capsize=6, error_kw={'elinewidth':2,'ecolor':C['dk']})
for b, v, s in zip(bars8, cv_means, cv_stds):
    ax.text(b.get_x()+b.get_width()/2., b.get_height()+s+0.5, f'{v:.1f}%',
            ha='center', fontsize=9, fontweight='bold')
ax.set_ylim(0, 105); ax.set_ylabel('CV Accuracy (%)')
ax.set_title('5-Fold Cross-Validation Accuracy', fontsize=11, fontweight='bold', color=C['dk'])
ax.set_facecolor('#fff')

# 9 — Churn Probability Distribution
ax = fig.add_subplot(gs[2, 2])
rf_proba = results['Random Forest']['y_proba']
ax.hist(rf_proba[y_test==0], bins=25, alpha=0.7, color=C['s'], label='No Churn', edgecolor='white')
ax.hist(rf_proba[y_test==1], bins=25, alpha=0.7, color=C['r'], label='Churn', edgecolor='white')
ax.axvline(0.5, color=C['dk'], ls='--', lw=1.5, label='Threshold=0.5')
ax.set_xlabel('Predicted Churn Probability'); ax.set_ylabel('Count')
ax.set_title('Churn Probability Distribution\n(Random Forest)', fontsize=11, fontweight='bold', color=C['dk'])
ax.legend(fontsize=8); ax.set_facecolor('#fff')

# 10 — Satisfaction vs Churn Rate
ax = fig.add_subplot(gs[3, 0])
churn_by_sat = df.groupby('Satisfaction_Score')['Churn'].mean() * 100
bars10 = ax.bar(churn_by_sat.index, churn_by_sat.values,
                color=[C['r'],C['o'],C['s'],C['g'],C['p']], edgecolor='white')
for b, v in zip(bars10, churn_by_sat.values):
    ax.text(b.get_x()+b.get_width()/2., b.get_height()+0.5, f'{v:.1f}%',
            ha='center', fontsize=9, fontweight='bold')
ax.set_xlabel('Satisfaction Score (1=Low, 5=High)'); ax.set_ylabel('Churn Rate (%)')
ax.set_title('Churn Rate by Satisfaction Score', fontsize=11, fontweight='bold', color=C['dk'])
ax.set_facecolor('#fff')

# 11 — Tenure vs Churn Rate
ax = fig.add_subplot(gs[3, 1])
df['Tenure_Group'] = pd.cut(df['Tenure_Months'], bins=[0,12,24,36,48,72],
                             labels=['0-12m','13-24m','25-36m','37-48m','49-72m'])
churn_by_ten = df.groupby('Tenure_Group', observed=True)['Churn'].mean() * 100
bars11 = ax.bar(churn_by_ten.index, churn_by_ten.values, color=C['pu'], alpha=0.85, edgecolor='white')
for b, v in zip(bars11, churn_by_ten.values):
    ax.text(b.get_x()+b.get_width()/2., b.get_height()+0.5, f'{v:.1f}%',
            ha='center', fontsize=9, fontweight='bold')
ax.set_xlabel('Tenure Group'); ax.set_ylabel('Churn Rate (%)')
ax.set_title('Churn Rate by Customer Tenure', fontsize=11, fontweight='bold', color=C['dk'])
ax.set_facecolor('#fff')

# 12 — Model Summary KPI Box
ax = fig.add_subplot(gs[3, 2])
ax.axis('off')
ax.add_patch(plt.Rectangle((0,0),1,1, transform=ax.transAxes,
             fill=True, facecolor='#E8F4FC', edgecolor=C['s'], linewidth=2))
ax.set_title('Model Performance Summary', fontsize=11, fontweight='bold', color=C['dk'], pad=10)
best = results[best_name]
kpis = [
    ('Best Model', best_name.replace(' ','\n')),
    ('Accuracy',   f"{best['accuracy']*100:.2f}%"),
    ('Precision',  f"{best['precision']*100:.2f}%"),
    ('Recall',     f"{best['recall']*100:.2f}%"),
    ('F1-Score',   f"{best['f1']*100:.2f}%"),
    ('ROC-AUC',    f"{best['roc_auc']:.4f}"),
    ('CV Accuracy',f"{best['cv_mean']*100:.2f}% ± {best['cv_std']*100:.2f}%"),
    ('Dataset Size',f"{n} customers"),
]
for i,(lbl,val) in enumerate(kpis):
    y_pos = 0.91 - i*0.115
    ax.text(0.04, y_pos, f"▸ {lbl}:", transform=ax.transAxes,
            fontsize=9, color=C['s'], fontweight='bold')
    ax.text(0.97, y_pos, str(val), transform=ax.transAxes,
            fontsize=9, color=C['dk'], ha='right', fontweight='bold')

plt.savefig('/home/claude/task2/ml_dashboard.png', dpi=150, bbox_inches='tight', facecolor=C['bg'])
df.drop(columns=['Tenure_Group']).to_csv('/home/claude/task2/churn_dataset.csv', index=False)
print("\n✅ Dashboard saved: ml_dashboard.png")
print("✅ Dataset saved:   churn_dataset.csv")
