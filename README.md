# MedCamp: Predicting Health Camp Attendance

## Predict the probability that a patient who registered for a MedCamp health camp will actually attend and have a favourable outcome, so the organization can plan how much medical inventory to carry. The final model is a LightGBM classifier (an average of 10 seeds) on 163 features. On forward-in-time validation (training on earlier camps, validating on later camps) it reaches a ROC-AUC of about 0.83 to 0.84.

### 1. Problem statement

MedCamp is a not-for-profit organization that runs health camps in cities with a poor work-life balance, aimed at working professionals. Over about 4 years it has run 65 camps and stored about 110,000 registrations. Many people who register never show up, and this is expensive:

Carrying too much inventory (medical tests, supplies) wastes money.
Carrying too little gives attendees a bad experience.

MedCamp runs three camp formats. The first two give attendees an instant health score. The third gives information about several health issues through awareness stalls. A favourable outcome means:

#### Formats 1 and 2: the patient received a health score.
#### Format 3: the patient visited at least one stall.

The task is to predict, for every registration in the test set, the probability of a favourable outcome.

Things to note from the problem statement:

MedCamp usually has little profile information about the people who register.
For a few camps there was a hardware failure and some registration dates were lost (334 training registrations have no date).
Patient_ID and Health_Camp_ID are not sequential and cannot be used as model features.
Train / test split by time: camps that started on or before 31 March 2006 are in train; camps from 1 April 2006 onward are in test.
Task: binary classification with predicted probabilities.
Metric used in this project: ROC-AUC.

### 2. Dataset
File	Rows	Description
Train.csv	75,278	Registrations of 44 training camps: Patient_ID, Health_Camp_ID, Registration_Date, Var1 to Var5
test_l0Auv8Q.csv	35,249	Registrations of 21 test camps, same columns
Health_Camp_Detail.csv	65	Camp start and end dates and categories (44 First, 11 Second, 10 Third format)
Patient_Profile.csv	37,633	Social media activity, income, education, age, first interaction date, city type, employer category
First_Health_Camp_Attended.csv	6,218	Attendees of first-format camps (donation, health score)
Second_Health_Camp_Attended.csv	7,819	Attendees of second-format camps (health score)
Third_Health_Camp_Attended.csv	6,515	Attendees of third-format camps (stalls visited)
sample_submmission.csv	35,249	Format of the submission file (Patient_ID, Health_Camp_ID, Outcome)

The target is built from the attendance files. A training registration gets 1 if the pair (patient, camp) appears in the first or second file, or in the third file with at least one stall visited. Everything else is 0. This gives 27.3% positives.

What the data shows:

The test set contains 21 completely new camps that start after every training camp (2 April 2006 to 30 January 2007). 8,460 patients appear in both train and test.
The camp type matters a lot: first-format camps have about 12.5% attendance, second about 52% and third about 63%.
Attendance grows over time (12% for 2003 camps, 14% in 2004, 31% in 2005 and 52% in 2006), so the test period will look different from early training years.
Patients registering after the camp has already started are common (about 47,000 registrations).

### 3. Approach
Inspection: check how train and test relate (patients, camps, time).
Target: build the favourable-outcome label from the three attendance files.
Feature engineering (163 features, no IDs):
Patient profile: online activity score, income, education score, age, city type, employer category, first interaction date parts.
Camp details: duration, camp type, start and end date parts.
Registration: date parts, days since the previous and until the next registration of the same patient, distinct camps, years, months and days per patient, number of patients per camp.
Patient aggregates: count, mean, max, min and sum of every numeric column per patient.
Lead time: days from registration to camp start.
Per-patient and per-camp features are computed on train and test together (they use no labels).
Validation: forward in time by camp start date. Train on camps that started before a cut date and validate on camps that started after it, with two different cut dates.
Final model: 10 LightGBM models with 200 trees and different random seeds, averaged. Test predictions are written in the order of the sample submission.

### 4. Results
Validation	Trees	ROC-AUC
Version 1 split (by day of month, not time)	450	0.845
Forward: train before Jun 2005, validate on later camps	450	0.824
Forward: train before Jun 2005, validate on later camps	200	0.831
Forward: train before Sep 2005, validate on later camps	450	0.833
Forward: train before Sep 2005, validate on later camps	200	0.841

The model is good, but the realistic score on future camps is about 0.83 to 0.84, a little below the 0.845 reported by version 1's split. The AUC peaks at about 100 to 200 trees and then declines, so 200 trees are used.

The test predictions average about 0.385, higher than the 27% training rate. This is expected because attendance keeps rising over time.

### 5. Important fixes: what was wrong in version 1
#	Problem in version 1	Why it was wrong	Fix
1	train['Camp_Start_Date'] < '2005-11-01' on text dates such as 16-Aug-03	Python compares characters, so the split separates camps by day of the month (start days 1 to 20 versus 21 to 31), not by time. Both parts contain camps from 2003 to 2006, so the AUC of about 0.846 did not measure performance on future camps	Forward validation by real camp start date
2	450 trees chosen from that flawed validation	On later camps the AUC peaks at 100 to 200 trees and then declines	200 trees
3	Per-patient features computed separately for train and test	A patient in both files got incomplete neighbours (days since last or next registration, counts)	Computed on train and test together (uses no labels)
4	early_stopping_rounds and verbose in fit()	No longer supported in current LightGBM	Updated code
5	Unused imports, wildcard from sklearn.preprocessing import *, large blocks of commented-out code	Hard to read and maintain	Clean, step-by-step notebook
6	Hard-coded folder paths such as Data/Train/...	Only work with one folder layout	Files in the same folder as the notebook

Things that were tested and did not help, so they are not in the model: each patient's past attendance history from earlier camps, and several variations of the time features.

### 6. How to run
bash
git clone <your-repo-url>
cd <repo-name>
pip install pandas numpy scikit-learn lightgbm matplotlib seaborn jupyter
jupyter notebook HealthCamp_corrected.ipynb

Keep all the CSV files in the same folder as the notebook. Running all cells prints the validation scores and writes my_submission_improved.csv.

### 7. Repository structure
   HealthCamp_corrected.ipynb                # final notebook, split into steps
   Train.csv
   test_l0Auv8Q.csv
   Health_Camp_Detail.csv
   Patient_Profile.csv
   First_Health_Camp_Attended.csv
   Second_Health_Camp_Attended.csv
   Third_Health_Camp_Attended.csv
   sample_submmission.csv
   my_submission_healthcamp_improved.csv     # predictions (the notebook writes it as my_submission_improved.csv)
   README.md

If you keep the first notebook (lgbm.ipynb), move it to an old_version/ folder and mention that it contains the problems listed in section 5.

### 8. Future improvements
Tune the LightGBM settings with forward-in-time validation (learning rate, leaves, regularization).
Try other models (XGBoost, CatBoost) and blend them.
Use camp-level features, such as the expected attendance rate of similar camps, to handle the rising attendance trend.
Confirm the official competition metric and report it if it is not ROC-AUC.
9. Tech stack

Python, pandas, NumPy, scikit-learn, LightGBM, Matplotlib, Seaborn, Jupyter Notebook.
