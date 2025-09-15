
## 📊 Model Evaluation

The classification model was evaluated using multiple standard metrics on the test dataset to assess performance and reliability.

- **Accuracy**: 85%

- **Confusion Matrix**:
  
  ```
  [[TN  FP]
   [FN  TP]]
  ```

- **Classification Report**:

  | Class | Precision | Recall | F1-Score |
  |-------|-----------|--------|----------|
  | 0     | 0.83      | 0.87   | 0.85     |
  | 1     | 0.86      | 0.82   | 0.84     |

- **ROC-AUC Score**: 0.90

The ROC curve shows the model’s ability to distinguish between the positive and negative classes.

> 📌 Note: Metrics may vary based on dataset splits and hyperparameters. Further tuning and advanced models (e.g., XGBoost, BERT) can improve performance.
