# data checks and charts, run from the project folder: python src/explore.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

train = pd.read_csv('data/workforce_train_data.csv')
classes = ['High Demand', 'Transforming', 'Stable', 'At Risk / Declining']

# inspection
train.info()
print(train.describe().T)
print('missing values:', train.isna().sum().sum())
print('duplicated rows:', train.duplicated().sum())
print('duplicated ids:', train['job_id'].duplicated().sum())

# columns that only repeat other columns
print(train.groupby('job_title')[['industry', 'top_skills_required']].nunique().max())
hybrid = train['employment_type'] == 'Hybrid/Flexible'
formula = 0.2 + 0.6 * train['remote_work_ratio'] + 0.2 * hybrid
print('flexibility index, max difference:', (formula - train['workplace_flexibility_index']).abs().max())

# outliers with the IQR rule
for col in ['median_salary_usd', 'estimated_openings_2030']:
    q1 = train[col].quantile(0.25)
    q3 = train[col].quantile(0.75)
    iqr = q3 - q1
    outliers = (train[col] < q1 - 1.5 * iqr) | (train[col] > q3 + 1.5 * iqr)
    print(col, 'outliers:', outliers.sum())


def save(name):
    plt.savefig('figures/' + name + '.png', dpi=130, bbox_inches='tight')
    plt.close()


# 1. target
sns.countplot(data=train, x='future_outlook', order=classes)
plt.title('Number of jobs in each class')
save('01_target')
print(train['future_outlook'].value_counts(normalize=True))

# 2. numeric features for each class
cols = ['automation_risk_pct', 'projected_growth_2030', 'estimated_openings_2030',
        'retraining_feasibility_score', 'median_salary_usd', 'remote_work_ratio']
plt.figure(figsize=(16, 9))
for i, col in enumerate(cols):
    plt.subplot(2, 3, i + 1)
    sns.boxplot(data=train, x='future_outlook', y=col, order=classes)
    plt.title(col)
    plt.xlabel('')
    plt.ylabel('')
    plt.xticks(fontsize=8)
save('02_boxplots')
print(train.groupby('future_outlook')[cols].mean().round(2))

# 3. correlation
plt.figure(figsize=(9, 7))
sns.heatmap(train.drop(columns='workplace_flexibility_index').corr(numeric_only=True),
            annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Correlation between numeric features')
save('03_correlation')

# 4. job title
title_share = pd.crosstab(train['job_title'], train['future_outlook'], normalize='index')[classes]
plt.figure(figsize=(8, 8))
sns.heatmap(title_share.sort_values('High Demand'), annot=True, fmt='.2f', cmap='Blues')
plt.title('Share of each class inside every job title')
save('04_job_title')

# 5. other categorical columns
cat_cols = ['required_education', 'ai_adoption_level', 'experience_level',
            'country', 'employment_type', 'company_size']
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
for col, ax in zip(cat_cols, axes.flatten()):
    share = pd.crosstab(train[col], train['future_outlook'], normalize='index')[classes]
    share.plot.bar(stacked=True, ax=ax, legend=False, title=col, xlabel='', rot=20)
    print(share.round(2))
axes[0, 2].legend(loc='upper left', bbox_to_anchor=(1, 1))
plt.tight_layout()
save('05_categories')
