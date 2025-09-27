# Student Performance Prediction

This project uses machine learning to predict whether a student will pass or fail based on study habits and other factors.

## Dataset

- **File:** [student_data.csv](student_data.csv)
- **Features:** StudyHours, Attendance, PastScore, Internet, SleepHours
- **Target:** Passed (Yes/No)

## Workflow

1. **Data Preprocessing**
   - Label encoding for categorical features (`Internet`, `Passed`)
   - Feature scaling for numerical features

2. **Model Training**
   - Logistic Regression is used for classification
   - Data is split into training and test sets

3. **Evaluation**
   - Classification report and confusion matrix are displayed

4. **User Prediction**
   - User inputs their own data to get a pass/fail prediction

## Usage

1. Install dependencies:
   ```sh
   pip install pandas numpy scikit-learn matplotlib seaborn
   ```

2. Run the script:
   ```sh
   python Student_Prediction.py
   ```

3. Enter your study details when prompted to get a prediction.

## Output

- Classification metrics for model performance
- Confusion matrix visualization
- Interactive prediction for user input

## Files

- [Student_Prediction.py](Student_Prediction.py): Main script for training and prediction
- [student_data.csv](student_data.csv): Dataset

## Example

```
Enter study hours: 5
Enter attendance: 80
Enter past_score: 60
Enter sleep hours: 6
Prediction Based on input: Pass
```

### Fail Condition

If the model predicts `0` for your input, the result will be "Fail".  
Typical fail conditions include low study hours, low attendance, low past scores, or low sleep hours.  
For example:
```
Enter study hours: 2
Enter attendance: 55
Enter past_score: 35
Enter sleep hours: 4
Prediction Based on input: Fail
```

## License

This project is for educational purposes.