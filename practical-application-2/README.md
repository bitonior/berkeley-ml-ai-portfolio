# What Drives the Price of a Car?

## Project Overview

This project is part of the UC Berkeley Professional Certificate in Machine Learning and Artificial Intelligence.

The goal was to understand what factors drive the price of a used car and provide recommendations to help a used car dealership fine-tune its inventory and make more informed pricing decisions.

I followed the six phases of the Cross-Industry Standard Process for Data Mining (CRISP-DM), from understanding the business problem and exploring the data to developing pricing models, evaluating their performance, and presenting recommendations to the dealership.

## Dataset

The original dataset provided for this project contains 426,880 used vehicle listings and 18 variables and is a subset of a larger dataset from Kaggle.

As I explored the data, I realized that a significant part of this project would involve understanding and improving the quality of the data before developing a pricing model.

Some of the challenges I encountered included:

- Unusual vehicle prices, model years, and odometer readings.
- Missing information and inconsistent manufacturer and model names.
- Potentially incorrect vehicle classifications.
- Repeated listings of the same vehicle across different regions and states.

## Data Exploration and Preparation

### Understanding Numerical and Categorical Variables

I started by looking at the distributions of vehicle prices, model years, and odometer readings. Listed prices ranged from $0 to approximately $3.74 billion.

Rather than simply removing statistical outliers, I examined the underlying vehicle listings to better understand whether these values were potentially inaccurate or represented legitimate vehicles.

Based on these investigations and the dealership's business objective, I restricted the analysis to vehicles priced between $1,000 and $150,000, model years 1990 through 2021, and odometer readings between 10 and 400,000 miles.

Applying these restrictions reduced the dataset by 64,993 records (15.22%). Although some excluded records may represent legitimate vehicles, these restrictions helped reduce the influence of potentially unreliable values while focusing the analysis on vehicles more relevant to the dealership's business.

I also explored categorical variables and their relationships with vehicle prices. Some of the findings were different from what I initially expected.

For example, vehicles in good condition had a higher median price than vehicles in excellent condition. Further investigation showed that vehicles in good condition tended to be newer and had lower mileage.

This helped me understand the importance of considering multiple vehicle characteristics together.

### Addressing Data Quality Issues

I investigated inconsistencies in manufacturer and model names, including vehicles that appeared to be incorrectly classified.

For example, I examined 130 records classified under Harley-Davidson. Rather than removing all these records, I investigated their vehicle descriptions and VINs, corrected 17 manufacturer values to Ford, removed 62 motorcycles, and excluded 51 records whose classifications I could not reliably determine.

### Investigating Repeated Vehicle Listings

One of the most significant findings was the extent of repeated vehicle listings. Approximately 45% of the records after applying the numerical restrictions were associated with repeated VINs.

I wanted to understand whether these listings were identical, differed because of missing information, or contained meaningful differences in vehicle characteristics or prices.

Rather than simply removing all records with repeated VINs, I developed a cleaning approach that allowed me to consolidate redundant listings while preserving useful information.

| Data Preparation Stage | Records Remaining |
|---|---:|
| Original dataset | 426,880 |
| Numerical restrictions | 361,887 |
| Categorical cleaning | 361,772 |
| Repeated listing cleaning | 224,378 |

Through the repeated listing investigation and cleaning, I was able to:

- Remove 137,394 redundant or potentially duplicate listings.
- Recover 298 missing attribute values using information from other listings of the same vehicle.
- Retain at least one listing for each of the 98,545 unique VINs present before repeated listing cleaning.
- Retain distinct listings associated with 4,840 VINs that contained differences in non-missing attributes.

Although the final dataset contains approximately 53% of the original records, about 68% of the overall reduction came from addressing repeated vehicle listings rather than applying numerical restrictions or addressing categorical inconsistencies.

My goal was to improve data quality while preserving as much useful vehicle information as possible.

## Minimizing Data Leakage

Since some vehicles remained represented by multiple listings, I recognized that a conventional random split could result in listings of the same vehicle appearing in both the training and test datasets.

To minimize this risk, I established two grouping criteria:

- For records with VINs, I grouped listings associated with the same VIN.
- For records without VINs, I grouped listings with identical values across the 13 selected predictors, including matching missing values.

I also excluded geographic attributes from the predictors because I questioned whether they reliably represented a vehicle's actual location when the same vehicle was advertised across multiple markets.

Using GroupShuffleSplit, I separated the cleaned dataset into 179,705 training records and 44,673 test records. I verified that there were no overlapping group identifiers or record indices between the two datasets.

I also used five-fold GroupKFold cross-validation during model development and hyperparameter tuning.

Preprocessing steps that required learning from the data were incorporated into modeling pipelines so that they were fitted independently within each training fold.

## Model Development

I selected Mean Absolute Error (MAE) as my primary evaluation metric because it measures prediction errors in dollars, making the results easier for the dealership to understand. I also used RMSE and R² to assess model performance.

I started with baseline models before evaluating Linear Regression and Ridge Regression.

During model development, I investigated two feature engineering strategies:

- Grouping less common vehicle models to reduce the number of encoded features. Interestingly, this increased prediction errors, so I decided to retain individual vehicle model categories.
- Introducing polynomial features to better capture the nonlinear relationships between vehicle year, mileage, and price.

| Model | Cross-Validation MAE |
|---|---:|
| Median baseline | $9,800.18 |
| Linear Regression | $4,313.54 |
| Ridge Regression, degree 1 | $4,320.31 |
| Ridge Regression, degree 2 | $4,139.61 |
| Ridge Regression, degree 3 | $4,045.75 |
| Ridge Regression after tuning | $3,975.57 |

I used GridSearchCV to evaluate 15 combinations of polynomial degree and regularization strength using five-fold group-based cross-validation.

I also examined training and validation errors to better understand the effects of regularization and potential overfitting and underfitting.

![Model selection](images/model_selection.png)

*Training and validation MAE across different polynomial degrees and regularization strengths.*

The selected model was Ridge Regression with third-degree polynomial features and an alpha value of 0.1. It reduced MAE by approximately 59% compared with the median baseline.

I also explored Lasso Regression but did not complete the experiments due to computational time.

## Model Evaluation

After selecting the final model, I evaluated its performance using the held-out test dataset.

| Evaluation Metric | Cross-Validation | Test Dataset |
|---|---:|---:|
| MAE | $3,975.57 | $3,914.55 |
| RMSE | $6,681.91 | $6,507.63 |
| R² | 0.775 | 0.775 |

The results were similar to those obtained during cross-validation.

On average, the model's estimated vehicle prices differ from the actual listed prices by approximately $3,915.

However, I wanted to better understand whether this level of accuracy would be acceptable from the dealership's perspective.

For example, a $4,000 prediction error represents 40% of the price of a $10,000 vehicle but only 8% of the price of a $50,000 vehicle.

I therefore examined prediction errors across different vehicle price ranges.

- Below $10,000, the average absolute percentage error was approximately 79%, with the model tending to overestimate prices.
- Between $20,000 and $50,000, the average absolute percentage errors were approximately 13% to 14%.
- At $50,000 and above, the average absolute percentage error increased to approximately 27%, with the model tending to underestimate prices.

![Prediction errors across price ranges](images/prediction_errors.png)

*Comparison of prediction errors across vehicle price ranges in the test dataset.*

These findings would not have been apparent from the overall evaluation metrics alone.

## What I Found

I examined the model coefficients and how estimated prices changed when varying selected vehicle characteristics while keeping other characteristics unchanged.

For example, using a Ford F-150 as a reference vehicle, I found that increasing the odometer reading from 70,000 to 160,000 miles reduced its estimated price from approximately $25,252 to $19,708.

![Estimated price by mileage](images/price_vs_mileage.png)

*Effect of mileage on the estimated price of a reference Ford F-150.*

Some of my key findings from data exploration and modeling include:

- Newer vehicles and vehicles with lower mileage are generally associated with higher prices, although these relationships are nonlinear.
- Manufacturer and individual vehicle model provide useful information when estimating prices.
- Diesel vehicles and four-wheel-drive vehicles tend to be associated with higher prices than gasoline and front-wheel-drive vehicles, respectively.
- Vehicle condition and title status contribute to differences in estimated prices.
- Pickup trucks and trucks tend to have higher median listed prices than sedans.

These findings represent relationships observed in the data and learned by the model. They do not necessarily establish causal relationships.

## My Takeaways and Recommendations

One thing that stood out to me was how much the quality and interpretation of the underlying data mattered before developing a pricing model.

I also found that overall model performance alone does not provide a complete picture of how useful a model may be to a business.

Based on my findings, I recommend that the dealership:

**Inventory selection**

- Consider vehicle age, mileage, manufacturer, model, condition, and title status together when evaluating potential inventory purchases.
- Explore opportunities involving diesel vehicles, four-wheel-drive vehicles, pickup trucks, and trucks while considering acquisition costs and local demand.

**Vehicle pricing**

- Compare vehicles with similar characteristics when determining listing prices.
- Use the pricing model as a starting point, particularly for vehicles expected to be priced between $20,000 and $50,000.
- Exercise greater care when estimating prices for lower-priced and higher-priced vehicles.

**Inventory management**

- Track actual selling prices, acquisition costs, and time in inventory to better understand consumer demand and profitability.

## Limitations and Next Steps

An important consideration is that the dataset contains listed prices rather than actual selling prices. Higher listed prices do not necessarily mean that vehicles are in greater demand or will generate higher profits.

Although I used group-based splitting to minimize data leakage, repeated vehicles without VINs may not have been fully identified. Some data exploration also occurred before separating the training and test datasets.

If I were to continue this analysis, I would:

- Investigate whether separate pricing models could improve accuracy across vehicle price ranges.
- Examine additional interactions between vehicle characteristics, such as mileage and fuel type.
- Revisit Lasso Regression and explore other modeling approaches.
- Evaluate the model using more recent vehicle listings.
- Incorporate actual selling prices, acquisition costs, and time in inventory to better understand sales opportunities and profitability.

## Tools Used

- Python
- NumPy
- pandas
- Matplotlib
- Seaborn
- scikit-learn
- Google Colab

## Notebook

[View my analysis](Practical_Application_2.ipynb)

## Data Source

[Used Cars Dataset](https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data) by Austin Reese, available on Kaggle.

The dataset used in this project was provided as part of the course and contains a subset of the original dataset's variables.
