# Forest Cover Type Classification 🌲

## Project Overview
This project predicts the type of forest cover for a given 30x30 meter cell based on cartographic and environmental variables. The dataset contains over 580,000 instances, and the goal is to classify each instance into one of seven forest cover types using machine learning algorithms.

## Dataset
* **Source:** [UCI Machine Learning Repository - Covertype Dataset](https://archive.ics.uci.edu/dataset/31/covertype)
* **Instances:** 581,012
* **Features:** 54 (including Elevation, Aspect, Slope, Hillshade, Soil Type, and Wilderness Area)
* **Target:** `Cover_Type` (Classes 1 through 7)

## Tools & Libraries Used
* **Language:** Python 3
* **Data Manipulation:** Pandas, NumPy
* **Machine Learning:** Scikit-learn, XGBoost (`ucimlrepo` for data fetching)
* **Data Visualization:** Matplotlib, Seaborn

## Workflow & Methodology
1. **Data Acquisition:** Imported the dataset directly using the `ucimlrepo` API.
2. **Data Preprocessing:** * Segregated the dataset into Features (`X`) and Target (`y`).
   * Split the data into Training (60%), Validation (20%), and Testing (20%) sets.
   * Applied `StandardScaler` to normalize the numerical features.
3. **Model Training (Multi-Class Classification):**
   * Trained a **Random Forest Classifier** as the baseline tree-based model.
   * Trained an **XGBoost Classifier** to compare gradient boosting performance.
4. **Evaluation & Visualization:**
   * Evaluated models using Accuracy, Precision, Recall, F1-Score, and Confusion Matrices.
   * Visualized the Confusion Matrix using Seaborn heatmaps.
   * Plotted the Top 15 Feature Importances to understand model decision-making.
5. **Hyperparameter Tuning (Bonus):**
   * Utilized `RandomizedSearchCV` on the Random Forest model to efficiently find optimal hyperparameters without the massive computational cost of an exhaustive grid search.

## Results & Model Comparison
| Model | Test Accuracy | Execution Time |
| :--- | :--- | :--- |
| **Random Forest** | 94.83% | ~ 2 mins |
| **XGBoost (Baseline)** | 86.46% | ~ 46 secs |

**Conclusion:** Random Forest provided an excellent out-of-the-box accuracy of 94.83% for this specific task. While XGBoost had a lower baseline accuracy without extensive tuning, it demonstrated significantly faster training speeds due to its optimized gradient boosting architecture. 

## How to Run
1. Clone this repository.
2. Ensure you have the required libraries installed (`pip install pandas numpy scikit-learn xgboost matplotlib seaborn ucimlrepo`).
3. Open the Jupyter Notebook (`forest_classification.ipynb`) and run the cells sequentially.