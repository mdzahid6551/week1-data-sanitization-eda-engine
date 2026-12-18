# Data Sanitization & EDA Audit Report

**Source Dataset**: `data\raw\messy_ecommerce_sales.csv`

### Dataset Health Comparison (Before vs. After)

| Metric | Before (Raw) | After (Sanitized) |
| --- | ---: | ---: |
| Rows | 23 | 20 |
| Columns | 10 | 10 |
| Total Missing Cells | 4 (1.74%) | 0 (0.00%) |
| Exact Duplicate Rows | 3 | 0 |

### Numeric Range Comparison (Min / Max)

| Column | Before Min | Before Max | After Min | After Max |
| --- | ---: | ---: | ---: | ---: |
| `Units_Sold` | -3 | 15 | 0 | 9.875 |
| `Unit_Price` | 400 | 45,000 | 400 | 43,862.5 |
| `Revenue` | -4,500 | 375,000 | 0 | 69,675 |
| `Customer_Age` | -5 | 999 | 10.125 | 57.125 |

### Exported Artifacts

- **Sanitized CSV**: `data\processed\cleaned_ecommerce_sales.csv`
- **Audit Report**: `sanitization_audit_report.md`
- **EDA Chart (300 DPI)**: `eda_outputs\distribution.png`
- **EDA Chart (300 DPI)**: `eda_outputs\categorical_breakdown.png`
- **EDA Chart (300 DPI)**: `eda_outputs\correlation_heatmap.png`

### Key EDA Business Insights

- Distribution of 'Revenue': mean=21,283.75 vs median=20,500.00 (right-skewed (positive), skewness=+0.97, n=20).
- Category breakdown of 'Revenue' by 'Payment_Mode': 'UPI' leads (total=237,875.00, 55.9% share of total across 3 groups).
- Strongest positive correlation: 'Unit_Price' and 'Revenue' (r = +0.79).
- Strongest negative correlation: 'Units_Sold' and 'Unit_Price' (r = -0.40).

## Stage 1: Raw Data Profile (Before)

```text
================================================================================
INITIAL DATA PROFILING REPORT
Dataset: data\raw\messy_ecommerce_sales.csv
================================================================================

1. Dataset Shape
--------------------------------------------------------------------------------
Rows (observations) : 23
Columns (features)  : 10
Shape               : (23, 10)
Total cells         : 230

2. Dataset Info (df.info())
--------------------------------------------------------------------------------
<class 'pandas.DataFrame'>
RangeIndex: 23 entries, 0 to 22
Data columns (total 10 columns):
 #   Column         Non-Null Count  Dtype  
---  ------         --------------  -----  
 0   Order_ID       23 non-null     str    
 1   Order_Date     23 non-null     str    
 2   Customer_Name  22 non-null     str    
 3   Category       23 non-null     str    
 4   Region         23 non-null     str    
 5   Payment_Mode   22 non-null     str    
 6   Units_Sold     23 non-null     int64  
 7   Unit_Price     23 non-null     int64  
 8   Revenue        22 non-null     float64
 9   Customer_Age   22 non-null     float64
dtypes: float64(2), int64(2), str(6)
memory usage: 1.9 KB

3. Missing Values per Column
--------------------------------------------------------------------------------
Columns with missing values : 4 / 10
Total missing cells         : 4 / 230 (1.74%)

                 Dtype Non-Null Count Missing Count Missing (%)
column                                                         
Customer_Name      str             22             1       4.35%
Payment_Mode       str             22             1       4.35%
Revenue        float64             22             1       4.35%
Customer_Age   float64             22             1       4.35%
Order_ID           str             23             0       0.00%
Order_Date         str             23             0       0.00%
Category           str             23             0       0.00%
Region             str             23             0       0.00%
Units_Sold       int64             23             0       0.00%
Unit_Price       int64             23             0       0.00%

4. Exact Duplicate Rows
--------------------------------------------------------------------------------
Total exact duplicate rows : 3 (13.04% of 23 rows)
Unique rows                : 20

5. Numeric Columns Summary (df.describe())
--------------------------------------------------------------------------------
       Units_Sold    Unit_Price        Revenue  Customer_Age
count   23.000000     23.000000      22.000000     22.000000
mean     4.130435  10882.608696   34018.181818     75.409091
std      4.192031  11235.876070   77563.550819    206.553961
min     -3.000000    400.000000   -4500.000000     -5.000000
25%      2.000000   1150.000000    4800.000000     27.250000
50%      3.000000   9500.000000   20500.000000     32.000000
75%      5.000000  17250.000000   30000.000000     38.750000
max     15.000000  45000.000000  375000.000000    999.000000

6. Categorical Columns Summary (df.describe())
--------------------------------------------------------------------------------
        Order_ID  Order_Date    Customer_Name  Category Region Payment_Mode
count         23          23               22        23     23           22
unique        20          20               19        10      9            4
top     ORD-1001  2026-01-05    rohan sharma   Clothing  North          UPI
freq           2           2                2         5      5            7
```

## Stage 2: Data Cleaning Audit

```text
================================================================================
DATA CLEANING AUDIT REPORT
Dataset: data\raw\messy_ecommerce_sales.csv
================================================================================

1. Cleaning Overview
--------------------------------------------------------------------------------
Initial shape              : (23, 10)
Final shape                : (20, 10)
Exact duplicates dropped   : 3
Placeholders normalized    : 1

2. Placeholder Normalization
--------------------------------------------------------------------------------
  - Customer_Name: 1 converted to pd.NA

3. Date Parsing
--------------------------------------------------------------------------------
  - Order_Date: 22 valid timestamps (1 coerced to NaT) -> datetime64[us]

4. Numeric Median Imputation
--------------------------------------------------------------------------------
  - Customer_Age: filled 1 missing with median 33

5. Categorical Mode Imputation
--------------------------------------------------------------------------------
  - Customer_Name: filled 2 missing with mode 'Amit Kumar'
  - Payment_Mode: filled 1 missing with mode 'UPI'

Case Normalization
--------------------------------------------------------------------------------
  - Customer_Name: standardized 7 value(s)
  - Category: standardized 8 value(s)
  - Region: standardized 7 value(s)
  - Payment_Mode: standardized 4 value(s)

Missing Date Handling
--------------------------------------------------------------------------------
  - Order_Date: median applied to 1 NaT row(s) with 2026-01-14 00:00:00

Derived Arithmetic Columns
--------------------------------------------------------------------------------
  - Revenue: derived 1 missing value(s) via (Units_Sold * Unit_Price)
```

## Stage 3: Outlier Mitigation Audit

```text
================================================================================
OUTLIER HANDLING AUDIT REPORT
Dataset: data\raw\messy_ecommerce_sales.csv
================================================================================

1. Outlier Handling Overview
--------------------------------------------------------------------------------
Shape                    : (20, 10)
IQR multiplier (k)       : 1.5
Domain values clipped    : 4
IQR outliers capped      : 7

2. Domain / Structural Bounds
--------------------------------------------------------------------------------
  - Units_Sold [0, +inf]: clipped 1 (low=1, high=0)
  - Unit_Price [0, +inf]: clipped 0 (low=0, high=0)
  - Revenue [0, +inf]: clipped 1 (low=1, high=0)
  - Customer_Age [0, 120]: clipped 2 (low=1, high=1)

3. Statistical Outliers (IQR Winsorization)
--------------------------------------------------------------------------------
  - Units_Sold: Q1=1.75, Q3=5, IQR=3.25, fences=[-3.125, 9.875], capped=3 (low=0, high=3) [cast Int -> Float64]
  - Unit_Price: Q1=1175, Q3=18250, IQR=17075, fences=[-24437.5, 43862.5], capped=1 (low=0, high=1) [cast Int -> Float64]
  - Revenue: Q1=4800, Q3=30750, IQR=25950, fences=[-34125, 69675], capped=1 (low=0, high=1)
  - Customer_Age: Q1=27.75, Q3=39.5, IQR=11.75, fences=[10.125, 57.125], capped=2 (low=1, high=1)
```

## Stage 4: Post-Sanitization Data Profile (After)

```text
================================================================================
INITIAL DATA PROFILING REPORT
Dataset: data\processed\cleaned_ecommerce_sales.csv
================================================================================

1. Dataset Shape
--------------------------------------------------------------------------------
Rows (observations) : 20
Columns (features)  : 10
Shape               : (20, 10)
Total cells         : 200

2. Dataset Info (df.info())
--------------------------------------------------------------------------------
<class 'pandas.DataFrame'>
RangeIndex: 20 entries, 0 to 19
Data columns (total 10 columns):
 #   Column         Non-Null Count  Dtype         
---  ------         --------------  -----         
 0   Order_ID       20 non-null     str           
 1   Order_Date     20 non-null     datetime64[us]
 2   Customer_Name  20 non-null     str           
 3   Category       20 non-null     str           
 4   Region         20 non-null     str           
 5   Payment_Mode   20 non-null     str           
 6   Units_Sold     20 non-null     float64       
 7   Unit_Price     20 non-null     float64       
 8   Revenue        20 non-null     float64       
 9   Customer_Age   20 non-null     float64       
dtypes: datetime64[us](1), float64(4), str(5)
memory usage: 1.7 KB

3. Missing Values per Column
--------------------------------------------------------------------------------
Columns with missing values : 0 / 10
Total missing cells         : 0 / 200 (0.00%)

                        Dtype Non-Null Count Missing Count Missing (%)
column                                                                
Order_ID                  str             20             0       0.00%
Order_Date     datetime64[us]             20             0       0.00%
Customer_Name             str             20             0       0.00%
Category                  str             20             0       0.00%
Region                    str             20             0       0.00%
Payment_Mode              str             20             0       0.00%
Units_Sold            float64             20             0       0.00%
Unit_Price            float64             20             0       0.00%
Revenue               float64             20             0       0.00%
Customer_Age          float64             20             0       0.00%

4. Exact Duplicate Rows
--------------------------------------------------------------------------------
Total exact duplicate rows : 0 (0.00% of 20 rows)
Unique rows                : 20

5. Numeric Columns Summary (df.describe())
--------------------------------------------------------------------------------
       Units_Sold    Unit_Price       Revenue  Customer_Age
count   20.000000     20.000000     20.000000     20.000000
mean     3.781250  11595.625000  21283.750000     33.762500
std      3.200245  11430.824033  18240.188918     10.088172
min      0.000000    400.000000      0.000000     10.125000
25%      1.750000   1175.000000   4800.000000     27.750000
50%      2.500000  11000.000000  20500.000000     33.000000
75%      5.000000  18250.000000  30750.000000     39.500000
max      9.875000  43862.500000  69675.000000     57.125000

6. Categorical Columns Summary (df.describe())
--------------------------------------------------------------------------------
        Order_ID Customer_Name     Category Region Payment_Mode
count         20            20           20     20           20
unique        20            18            4      4            3
top     ORD-1001    Amit Kumar  Electronics  North          UPI
freq           1             3            7      5            9

7. Datetime Columns Summary (df.describe())
--------------------------------------------------------------------------------
                Order_Date
count                   20
mean   2026-01-18 21:36:00
min    2026-01-05 00:00:00
25%    2026-01-09 18:00:00
50%    2026-01-14 00:00:00
75%    2026-01-18 06:00:00
max    2026-05-01 00:00:00
```

## Stage 5: Automated EDA Summary

```text
================================================================================
AUTOMATED EDA REPORT
Dataset: data\processed\cleaned_ecommerce_sales.csv
================================================================================

1. EDA Overview
--------------------------------------------------------------------------------
Shape            : (20, 10)
Output directory : eda_outputs
Plots generated  : 3

2. Key Business Insights
--------------------------------------------------------------------------------
  - Distribution of 'Revenue': mean=21,283.75 vs median=20,500.00 (right-skewed (positive), skewness=+0.97, n=20).
  - Category breakdown of 'Revenue' by 'Payment_Mode': 'UPI' leads (total=237,875.00, 55.9% share of total across 3 groups).
  - Strongest positive correlation: 'Unit_Price' and 'Revenue' (r = +0.79).
  - Strongest negative correlation: 'Units_Sold' and 'Unit_Price' (r = -0.40).

3. Generated Plot Artifacts (300 DPI)
--------------------------------------------------------------------------------
  - eda_outputs\distribution.png
  - eda_outputs\categorical_breakdown.png
  - eda_outputs\correlation_heatmap.png
```
