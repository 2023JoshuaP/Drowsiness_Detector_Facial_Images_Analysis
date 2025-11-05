import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os
from sklearn.metrics import confusion_matrix, classification_report, f1_score, precision_score, recall_score

DATA_DIR = r"D:\Detector Somnolencia\data_frames"
MODEL_PATH = r"D:\Detector Somnolencia\models\mobilenetv2_best.keras"
IMG_SIZE = (160, 160)
BATCH_SIZE = 32
SEED = 42
RESULTS_DIR = r"D:\Detector Somnolencia\results"

os.makedirs(RESULTS_DIR, exist_ok=True)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

class_names = val_ds.class_names
print("Class names detected:", class_names)

model = tf.keras.models.load_model(MODEL_PATH)
print(f"\nModel loaded from {MODEL_PATH}")

loss, accuracy = model.evaluate(val_ds, verbose=1)
print(f"\nEvaluation general:")
print(f"    - Loss (val_loss): {loss:.4f}")
print(f"    - Accuracy (val_accuracy): {accuracy:.4f}")

y_true = np.concatenate([y for x, y in val_ds], axis=0)
y_pred_probs = model.predict(val_ds)

if len(class_names) == 2:
    y_pred = (y_pred_probs > 0.5).astype("int32").flatten()
else:
    y_pred = np.argmax(y_pred_probs, axis=1)
    
confuse_matrix = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(confuse_matrix, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicho')
plt.xlabel('Real')
plt.title('Matriz de Confusión')
plt.tight_layout()

confuse_matrix_path = os.path.join(RESULTS_DIR, 'confusion_matrix.png')
plt.savefig(confuse_matrix_path)
plt.show()
print(f"\nConfusion matrix saved to {confuse_matrix_path}")

report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
print("\nClassification Report:")
for cls, metrics in report.items():
    if cls in class_names:
        print(f"{cls:>12}: "
              f"Precision={metrics['precision']:.4f}, "
              f"Recall={metrics['recall']:.4f}, "
              f"F1={metrics['f1-score']:.4f}")
        
metric_per_class = {cls: [report[cls]['precision'], report[cls]['recall'], report[cls]['f1-score']] for cls in class_names}
metrics_array = np.array(list(metric_per_class.values()))

plt.figure(figsize=(8, 5))
x = np.arange(len(class_names))
plt.bar(x - 0.2, metrics_array[:, 0], 0.2, label='Precision')
plt.bar(x, metrics_array[:, 1], 0.2, label='Recall')
plt.bar(x + 0.2, metrics_array[:, 2], 0.2, label='F1-Score')
plt.xticks(x, class_names)
plt.ylim(0, 1.05)
plt.ylabel('Valor')
plt.title('Métricas por Clase')
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
metrics_plot_path = os.path.join(RESULTS_DIR, 'metrics_per_class.png')
plt.savefig(metrics_plot_path)
plt.show()
print(f"Metrics per class plot saved to {metrics_plot_path}")

f1_macro = f1_score(y_true, y_pred, average='macro')
f1_weighted = f1_score(y_true, y_pred, average='weighted')
precision_macro = precision_score(y_true, y_pred, average='macro')
recall_macro = recall_score(y_true, y_pred, average='macro')

labels = ['F1 Macro', 'F1 Weighted', 'Precision Macro', 'Recall Macro']
values = [f1_macro, f1_weighted, precision_macro, recall_macro]

plt.figure(figsize=(6, 4))
sns.barplot(x=labels, y=values, palette='coolwarm')
plt.ylim(0, 1.05)
plt.ylabel('Valor')
plt.title('Resumen de Métricas Globales')
plt.xticks(rotation=15)
plt.tight_layout()
global_metrics_path = os.path.join(RESULTS_DIR, 'global_metrics.png')
plt.savefig(global_metrics_path)
plt.show()
print(f"Global metrics plot saved to {global_metrics_path}")

report_path = os.path.join(RESULTS_DIR, 'classification_report.txt')
with open(report_path, 'w') as f:
    for cls, metrics in report.items():
        if cls in class_names:
            f.write(f"{cls}: ")
            f.write(f"  Precision={metrics['precision']:.4f}, ")
            f.write(f"  Recall={metrics['recall']:.4f}, ")
            f.write(f"  F1={metrics['f1-score']:.4f}\n")
    
    f.write("Average Globals\n")
    f.write(f"F1-score (macro): {f1_macro:.4f}\n")
    f.write(f"F1-score (weighted): {f1_weighted:.4f}\n")
    f.write(f"Precision (macro): {precision_macro:.4f}\n")
    f.write(f"Recall (macro): {recall_macro:.4f}\n")
    
print(f"\nClassification report saved to {report_path}")
print("\nEvaluation complete.")