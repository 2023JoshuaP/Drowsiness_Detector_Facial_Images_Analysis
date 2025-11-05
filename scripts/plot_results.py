import os
import matplotlib.pyplot as plt

# Crear carpeta 'results' si no existe
os.makedirs("results", exist_ok=True)

# === DATOS TOMADOS DE LA CONSOLA ===
epochs = list(range(1, 16))
train_acc = [0.8293, 0.9278, 0.9526, 0.9630, 0.9722, 0.9768, 0.9822, 0.9825, 0.9856, 0.9875, 0.9882, 0.9902, 0.9915, 0.9918, 0.9930]
val_acc   = [0.9302, 0.9530, 0.9639, 0.9721, 0.9761, 0.9789, 0.9806, 0.9826, 0.9843, 0.9857, 0.9850, 0.9881, 0.9850, 0.9908, 0.9905]

train_loss = [0.3950, 0.2190, 0.1576, 0.1262, 0.1012, 0.0866, 0.0724, 0.0655, 0.0567, 0.0503, 0.0461, 0.0392, 0.0359, 0.0319, 0.0286]
val_loss   = [0.2465, 0.1716, 0.1319, 0.1078, 0.0924, 0.0797, 0.0697, 0.0633, 0.0550, 0.0544, 0.0490, 0.0439, 0.0453, 0.0370, 0.0359]

# === GRÁFICA DE ACCURACY ===
plt.figure(figsize=(8,5))
plt.plot(epochs, train_acc, 'bo-', label='Entrenamiento')
plt.plot(epochs, val_acc, 'ro-', label='Validación')
plt.title('Exactitud durante el entrenamiento')
plt.xlabel('Épocas')
plt.ylabel('Exactitud')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('results/accuracy_curve.png')
plt.show()

# === GRÁFICA DE LOSS ===
plt.figure(figsize=(8,5))
plt.plot(epochs, train_loss, 'bo-', label='Entrenamiento')
plt.plot(epochs, val_loss, 'ro-', label='Validación')
plt.title('Pérdida durante el entrenamiento')
plt.xlabel('Épocas')
plt.ylabel('Pérdida')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('results/loss_curve.png')
plt.show()